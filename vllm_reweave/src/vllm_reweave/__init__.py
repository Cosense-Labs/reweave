# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin for the Reweave memory augmented model.

Registers:
* ``ReweaveConfig`` for ``model_type="reweave"`` in ``config.json``.
* ``ReweaveForCausalLM`` in the model registry.
* The ``memory_layer`` multimodal modality.
"""


def load_plugin():
    """Entry point for the ``vllm.general_plugins`` group.

    Called once per process by ``vllm.plugins.load_general_plugins``; all
    registrations are idempotent.
    """
    from transformers import AutoConfig

    from .config import ReweaveConfig

    AutoConfig.register(ReweaveConfig.model_type, ReweaveConfig)

    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model(
        "ReweaveForCausalLM", "vllm_reweave.modeling_reweave:ReweaveForCausalLM"
    )

    # Attach the multimodal processor to the model class. Done here (rather
    # than via decorator in modeling_reweave) so the model module stays
    # importable without the multimodal stack.
    from vllm.multimodal import MULTIMODAL_REGISTRY

    from .modeling_reweave import ReweaveForCausalLM
    from .processor import (
        ReweaveDummyInputsBuilder,
        ReweaveMultiModalProcessor,
        ReweaveMultiModalProcessorInfo,
    )

    MULTIMODAL_REGISTRY.register_processor(
        ReweaveMultiModalProcessor,
        info=ReweaveMultiModalProcessorInfo,
        dummy_inputs=ReweaveDummyInputsBuilder,
    )(ReweaveForCausalLM)

    _patch_mm_data_stripping()
    _patch_encoder_input_updates()
    _patch_encoder_block_allocation()
    _patch_mm_block_hash_keys()
    _patch_decoder_cache_hit_limit()


def _patch_mm_block_hash_keys() -> None:
    """Drop ``memory_layer`` mm identifiers from decoder block hashes.

    vLLM mixes ``("mm", identifier, offset)`` extra keys into prefix-cache
    block hashes for every block overlapping an mm item's ``mm_position``.
    For encoder-decoder Reweave those positions live in encoder-prompt
    coordinates, so they poison the first ``memory_len / block_size``
    decoder blocks — and since ``hash_block_tokens`` chains over the parent
    hash, one poisoned block changes every later hash, defeating decoder
    prefix caching whenever the memory text changes.

    This is safe *only* because ``ReweavePrefixCacheManager`` caps cached
    blocks at the last ``<|im_start|>assistant`` marker: cached decoder KV
    is group-1, which attends the constant empty memory and is therefore
    memory-independent. mm keys for any other modality are preserved.
    """
    try:
        from vllm.v1.core import kv_cache_utils

        orig = kv_cache_utils._gen_mm_extra_hash_keys
        if getattr(orig, "_reweave_patched", False):
            return

        def _patched(request, start_token_idx, end_token_idx, start_mm_idx):
            extra_keys, new_mm_idx = orig(
                request, start_token_idx, end_token_idx, start_mm_idx
            )
            if not extra_keys:
                return extra_keys, new_mm_idx
            mem_key_offsets = {
                (
                    f.identifier,
                    f.mm_position.offset - start_token_idx,
                )
                for f in getattr(request, "mm_features", None) or []
                if getattr(f, "modality", None) == "memory_layer"
                and f.mm_position.offset < end_token_idx
                and start_token_idx < f.mm_position.offset + f.mm_position.length
            }
            if not mem_key_offsets:
                return extra_keys, new_mm_idx
            return [
                k
                for k in extra_keys
                if not (
                    isinstance(k, tuple)
                    and len(k) >= 3
                    and k[0] == "mm"
                    and (k[1], k[2]) in mem_key_offsets
                )
            ], new_mm_idx

        _patched._reweave_patched = True  # type: ignore[attr-defined]
        kv_cache_utils._gen_mm_extra_hash_keys = _patched
    except Exception:
        pass


def _patch_decoder_cache_hit_limit() -> None:
    """Cap decoder prefix-cache reads at the last assistant marker.

    ``ReweavePrefixCacheManager.cache_blocks`` only *writes* blocks before
    the last ``<|im_start|>assistant`` marker, but vLLM's cache lookup does
    not know about that boundary. Once memory identifiers no longer poison
    the hashes, a longer request can cache tokens that are group-1 history
    for it but group-2 current-turn tokens for a shorter request sharing the
    same token prefix. Capping the lookup keeps reads within the same
    memory-independent region as writes.
    """
    try:
        from vllm.v1.core.sched.scheduler import Scheduler

        from .modeling_reweave import ReweavePrefixCacheManager

        orig = Scheduler._get_local_prefix_cache_hit
        if getattr(orig, "_reweave_patched", False):
            return

        def _patched(self, request, max_cache_hit_length=None):
            if _is_reweave_scheduler(self):
                cache_limit = ReweavePrefixCacheManager._find_cache_limit(
                    getattr(request, "prompt_token_ids", None)
                )
                bound = request.get_max_cache_hit_length(max_cache_hit_length)
                max_cache_hit_length = min(bound, cache_limit)
            return orig(self, request, max_cache_hit_length)

        _patched._reweave_patched = True  # type: ignore[attr-defined]
        Scheduler._get_local_prefix_cache_hit = _patched
    except Exception:
        pass


def _patch_encoder_block_allocation() -> None:
    """Allocate cross-attention KV blocks for decoder prefix-cache hits.

    ``Scheduler.schedule`` only counts ``num_encoder_tokens`` when encoder
    inputs are scheduled *this* step. A decoder prefix-cache hit makes the
    request's first step start with ``num_computed_tokens > 0``, so the
    encoder-decoder skip in ``_try_schedule_encoder_inputs`` fires, no
    encoder inputs are scheduled, and ``num_encoder_tokens`` stays 0 — the
    ``CrossAttentionManager`` then allocates zero KV blocks for the request.
    The cross-attention block table row is empty and encoder K/V has nowhere
    to land.

    ``KVCacheManager.allocate_slots`` receives the ``Request`` itself, so we
    wrap it: whenever an encoder-decoder request with mm features is allocated
    with ``num_encoder_tokens == 0``, substitute the request's full encoder
    embed count. Cross-attention allocation is idempotent (it tops up to the
    required block count), so passing the total on every step is harmless —
    after the first allocation it contributes 0 additional blocks. For
    decoder-only requests ``has_encoder_inputs`` is False and nothing changes.
    """
    try:
        from vllm.v1.core.kv_cache_manager import KVCacheManager

        orig = KVCacheManager.allocate_slots
        if getattr(orig, "_reweave_patched", False):
            return

        def _patched(
            self,
            request,
            num_new_tokens,
            *args,
            num_encoder_tokens=0,
            **kwargs,
        ):
            if (
                not num_encoder_tokens
                and getattr(request, "has_encoder_inputs", False)
            ):
                try:
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in range(request.num_encoder_inputs)
                    )
                except Exception:
                    pass
            return orig(
                self,
                request,
                num_new_tokens,
                *args,
                num_encoder_tokens=num_encoder_tokens,
                **kwargs,
            )

        _patched._reweave_patched = True  # type: ignore[attr-defined]
        KVCacheManager.allocate_slots = _patched
    except Exception:
        pass


def _is_reweave_scheduler(scheduler) -> bool:
    try:
        hf_config = scheduler.vllm_config.model_config.hf_config
        return getattr(hf_config, "model_type", None) == "reweave"
    except Exception:
        return False


def _patch_encoder_input_updates() -> None:
    """Stop the scheduler from clearing mm payloads for Reweave.

    ``Scheduler._get_encoder_input_updates`` sends ``data=None`` updates for
    encoder-decoder requests as soon as ``num_computed_tokens > 0``, on the
    assumption that the encoder already ran during the first prefill step.
    A decoder prefix-cache hit violates that assumption: the request's first
    step starts with ``num_computed_tokens > 0`` and the encoder must still
    run (decoder and encoder prefix caches are independent). Dropping the
    ``None`` updates keeps ``mm_feature.data`` alive on the worker so the
    lazy-encode path in ``ReweaveModelState.prepare_inputs`` can consume it.
    """
    try:
        from vllm.v1.core.sched.scheduler import Scheduler

        if getattr(
            Scheduler._get_encoder_input_updates, "_reweave_patched", False
        ):
            return
        orig = Scheduler._get_encoder_input_updates

        def _patched(self, scheduled, new_requests, scheduled_encoder_inputs):
            updates = orig(self, scheduled, new_requests, scheduled_encoder_inputs)
            if _is_reweave_scheduler(self):
                for req_id in list(updates):
                    items = updates[req_id]
                    for input_id in [k for k, v in items.items() if v is None]:
                        del items[input_id]
                    if not items:
                        del updates[req_id]
            return updates

        _patched._reweave_patched = True  # type: ignore[attr-defined]
        Scheduler._get_encoder_input_updates = _patched
    except Exception:
        pass


def _patch_mm_data_stripping() -> None:
    """Keep mm payloads on decoder prefix-cache hits.

    ``vllm.v1.core.sched.output.NewRequestData.from_request`` calls
    ``strip_covered_mm_data``, which nulls ``MultiModalFeatureSpec.data``
    whenever the item's placeholder span is fully inside the
    prefix-cache-covered region. That is only valid for models whose encoder
    outputs are shared through the mm/encoder caches; for Reweave the memory
    encoder must run for *every* request (decoder prefix hits are independent
    of encoder state), so the payload must reach the worker intact.

    The patch is process-global but harmless for non-Reweave models served
    with this plugin loaded: it only retains tensor data that would
    otherwise be dropped, and non-Reweave mm items are still deduplicated by
    ``prepare_mm_inputs`` via ``encoder_cache.encoder_outputs``.
    """
    try:
        import vllm.v1.core.sched.output as sched_output
        from vllm.multimodal.utils import strip_covered_mm_data as _orig

        if getattr(sched_output.strip_covered_mm_data, "_reweave_passthrough", False):
            return

        import os

        if os.environ.get("REWEAVE_DEBUG"):
            print(
                f"[reweave-plugin] patching strip_covered_mm_data "
                f"in pid={os.getpid()}",
                flush=True,
            )

        def _passthrough(mm_features, num_computed_tokens, uses_mrope=False):
            if os.environ.get("REWEAVE_DEBUG"):
                print(
                    f"[reweave-plugin] strip bypassed nc={num_computed_tokens} "
                    f"pid={os.getpid()}",
                    flush=True,
                )
            return mm_features

        _passthrough._reweave_passthrough = True  # type: ignore[attr-defined]
        _passthrough._reweave_orig = _orig  # type: ignore[attr-defined]
        sched_output.strip_covered_mm_data = _passthrough
    except Exception:
        # Schedulers that never import this module are unaffected.
        pass
