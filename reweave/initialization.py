import os
import re

import torch
import torch.nn as nn
from safetensors import safe_open

from .config import Qwen3ModelConfig, ReweaveConfig

_MODEL_PREFIX = "model."
_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)")

# The base model the Reweave checkpoints are trained against.
BASE_MODEL_ID = "cosense-labs/Qwen3-4B-Thinking-2507"


def _check_safetensors_dir(path_to_safetensors: str, number_of_safetensors: int) -> None:
    """Fail fast with a download hint when the base-model shard dir is missing."""
    expected = [
        f"model-{i + 1:05d}-of-{number_of_safetensors:05d}.safetensors"
        for i in range(number_of_safetensors)
    ]
    if not os.path.isdir(path_to_safetensors):
        raise FileNotFoundError(
            "\n".join(
                [
                    f"Base model directory not found: {path_to_safetensors}",
                    f"Download {BASE_MODEL_ID} into it first, e.g.:",
                    f"  hf download {BASE_MODEL_ID} --local-dir {path_to_safetensors}",
                ]
            )
        )
    missing = [n for n in expected if not os.path.exists(os.path.join(path_to_safetensors, n))]
    if missing:
        raise FileNotFoundError(
            "\n".join(
                [
                    f"Base model safetensors missing in {path_to_safetensors}: {', '.join(missing)}",
                    f"Re-download {BASE_MODEL_ID} into that directory (hf download {BASE_MODEL_ID} --local-dir {path_to_safetensors}).",
                ]
            )
        )


def _remap_file_state_dict(
    file_state_dict: dict[str, torch.Tensor],
    num_encoder_layers: int,
    cross_by_source: dict[int, list[int]],
    tied_extra_by_source: dict[int, list[tuple[int, str]]],
    cross_attn_o_proj_init_scale: float,
) -> dict[str, torch.Tensor]:
    """
    Expand one safetensors file's tensors with the Reweave-specific keys.

    - ``layers.{i}.*`` (i < num_encoder_layers) is duplicated into
      ``encoder_block.encoder_layers.{i}.*`` (shared storage, no copy).
    - ``layers.{i}.self_attn.*`` is copied to ``layers.{L}.cross_attn.*`` for
      every cross decoder layer L whose attention source is i (o_proj is
      scaled by ``cross_attn_o_proj_init_scale``).
    - For each KV-tied pair (src_cross, dst_cross), the destination's
      ``k_proj``/``v_proj``/``k_norm`` are emitted from the tied source
      cross layer's attention source (same tensors the source's cross_attn
      copies receive — k/v/norm are never scaled).
    """
    mapped = dict(file_state_dict)
    for key, tensor in file_state_dict.items():
        m = _LAYER_RE.match(key)
        if m is None:
            continue
        layer_idx, suffix = int(m.group(1)), m.group(2)

        if layer_idx < num_encoder_layers:
            mapped[f"encoder_block.encoder_layers.{layer_idx}.{suffix}"] = tensor

        if not suffix.startswith("self_attn."):
            continue
        attn_suffix = suffix[len("self_attn.") :]

        is_o_proj = attn_suffix == "o_proj.weight"
        for cross_idx in cross_by_source.get(layer_idx, ()):
            mapped[f"layers.{cross_idx}.cross_attn.{attn_suffix}"] = tensor * cross_attn_o_proj_init_scale if is_o_proj else tensor

        for dst_idx, tied_name in tied_extra_by_source.get(layer_idx, ()):
            if attn_suffix == tied_name:
                mapped[f"layers.{dst_idx}.cross_attn.{tied_name}"] = tensor

    return mapped


def _iter_base_file_state_dicts(
    path_to_safetensors: str,
    number_of_safetensors: int,
    device,
):
    """Yield one safetensors shard's state dict at a time.

    Streaming per file keeps peak memory at model + one shard instead of
    model + all shards.
    """
    for i in range(number_of_safetensors):
        file_path = f"{path_to_safetensors}/model-{i + 1:05d}-of-{number_of_safetensors:05d}.safetensors"
        print(f"Loading weights from {file_path}")
        file_state_dict = {}
        with safe_open(file_path, framework="pt", device=device) as f:
            for key in f.keys():
                file_state_dict[key.removeprefix(_MODEL_PREFIX)] = f.get_tensor(key)
        yield file_state_dict


def _load_state_dicts_iter(
    model: nn.Module,
    state_dicts,
) -> tuple[set[str], set[str]]:
    """
    Feed state dicts through ``load_state_dict`` one at a time.

    ``state_dicts`` may be any iterable (e.g. a generator), so callers can
    stream shards without holding them all in memory. ``strict=False`` is
    used for every call. A key counts as missing only if it is absent from
    every dict (missing sets are intersected across calls, since a key in a
    later shard shows up as missing in earlier calls); unexpected keys are
    unioned. The attention modules' ``_load_from_state_dict`` hooks still
    fuse split q/k/v projections per call.
    """
    missing_keys: set[str] | None = None
    unexpected_keys: set[str] = set()
    for state_dict in state_dicts:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        missing_keys = (
            set(missing) if missing_keys is None else missing_keys & set(missing)
        )
        unexpected_keys.update(unexpected)
        del state_dict

    missing_keys = missing_keys or set()

    if missing_keys:
        print("\nMissing keys:")
        for key in sorted(missing_keys):
            print(f"  {key}")

    if unexpected_keys:
        print("\nUnexpected keys:")
        for key in sorted(unexpected_keys):
            print(f"  {key}")

    return missing_keys, unexpected_keys


def _print_reweave_missing_hint(missing_keys: set[str]) -> None:
    """Explain missing Reweave-specific weights after a base-weight load."""
    reweave_missing = sorted(
        key
        for key in missing_keys
        if "encoder_block." in key or "cross_attn." in key
    )
    if not reweave_missing:
        return
    print(
        "\n".join(
            [
                "Note: the weights below are Reweave-specific (memory encoder block or cross-attention) and have no counterpart in the base Qwen checkpoint. This is expected for parameters that keep their initialization and are later overwritten by the Reweave training checkpoint (e.g. cross-attention layernorms). If you expected trained Reweave weights to come from this load, the checkpoint may be incomplete:",
                "",
            ]
        )
    )
    for key in reweave_missing:
        print(f"  {key}")


def load_reweave_from_qwen_4b_weights(
    model: nn.Module, config: ReweaveConfig, number_of_safetensors: int, path_to_safetensors: str, device="cpu"
):

    _check_safetensors_dir(path_to_safetensors, number_of_safetensors)

    # The cross_attn_layernorm in the memory cross decoder layer is not initialized
    # from the original model — it keeps its default init and is later overwritten
    # by the reweave checkpoint / trained directly. Same applies to the memory
    # encoder block's final output norm.

    cross_decoder_config = config.cross_decoder_config
    num_encoder_layers = config.encoder_config.num_hidden_layers

    cross_indices = cross_decoder_config.get_cross_decoder_layer_indices()
    source_indices = cross_decoder_config.get_cross_decoder_attn_source_layer_indices()
    tied_pairs = cross_decoder_config.get_cross_decoder_kv_tied_pairs()
    o_proj_init_scale = cross_decoder_config.cross_attn_o_proj_init_scale

    # Invert source-layer -> cross layers for the per-file remap.
    cross_by_source: dict[int, list[int]] = {}
    for cross_idx, source_idx in zip(cross_indices, source_indices):
        cross_by_source.setdefault(source_idx, []).append(cross_idx)

    # For a tied pair (src_cross, dst_cross), the destination's k/v/norm must
    # equal the source cross layer's values, which are copied from the source
    # cross layer's own attention source. Emit those keys while processing the
    # file that contains that attention source's self_attn weights.
    position_of_cross = {idx: pos for pos, idx in enumerate(cross_indices)}
    tied_extra_by_source: dict[int, list[tuple[int, str]]] = {}
    for src_cross, dst_cross in tied_pairs:
        src_self = source_indices[position_of_cross[src_cross]]
        for tied_name in ("k_proj.weight", "v_proj.weight", "k_norm.weight"):
            tied_extra_by_source.setdefault(src_self, []).append((dst_cross, tied_name))

    def _remapped_shards():
        for file_state_dict in _iter_base_file_state_dicts(
            path_to_safetensors, number_of_safetensors, device
        ):
            yield _remap_file_state_dict(
                file_state_dict,
                num_encoder_layers,
                cross_by_source,
                tied_extra_by_source,
                o_proj_init_scale,
            )

    missing_keys, _ = _load_state_dicts_iter(model, _remapped_shards())
    _print_reweave_missing_hint(missing_keys)

    return model


def load_qwen_model_weights(
    model: nn.Module,
    config: Qwen3ModelConfig,
    number_of_safetensors: int,
    path_to_safetensors: str,
    device="cpu",
):
    """Load plain Qwen3 base weights into ``model`` (used for the baseline)."""
    _check_safetensors_dir(path_to_safetensors, number_of_safetensors)
    _load_state_dicts_iter(
        model,
        _iter_base_file_state_dicts(path_to_safetensors, number_of_safetensors, device),
    )
    return model
