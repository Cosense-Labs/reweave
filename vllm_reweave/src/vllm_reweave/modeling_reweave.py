# SPDX-License-Identifier: Apache-2.0
"""Reweave model implementation for vLLM V1.

Architecture (see ``reweave/`` in the training code repo):

* ``embed_tokens`` shared between encoder and decoder (tied ``lm_head``).
* ``encoder_block``: causal memory encoder with an incremental
  per-sequence KV cache (see ``encoder.py``).
* ``layers``: a single interleaved decoder stack of
  ``total_base_lm_decoder_layers`` layers. Positions listed in the config's
  ``cross_decoder_layer_indices`` are cross-decoder layers
  (self-attn -> cross-attn -> MLP); all others are plain decoder layers —
  mirroring ``ReweaveLM.layers`` in the training code.

Cross-attention semantics (must match ``reweave/attention.py``):

* Encoder K is RoPE-rotated at positions ``0..n_i-1`` per memory sequence.
* Decoder queries before the last ``<|im_start|>assistant`` marker ("group 1")
  are unrotated and attend a shared constant "empty memory" context.
* Queries at/after the marker ("group 2") are rotated at ``n_i + j`` and
  attend that request's memory through vLLM's paged cross-attention KV cache.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention, CrossAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
)
from vllm.v1.kv_cache_interface import CrossAttentionSpec, FullAttentionSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request

from .encoder import ReweaveEncoder, apply_rope_positions, apply_rope_varlen

IM_START_TOKEN_ID = 151644  # <|im_start|>
ASSISTANT_TOKEN_ID = 77091  # "assistant"


def _rope_parameters(config) -> dict:
    return {
        "rope_type": "default",
        "rope_theta": getattr(config, "rope_theta", 5_000_000),
    }


@dataclass(frozen=True, kw_only=True)
class ReweavePrefixCacheSpec(FullAttentionSpec):
    pass


@dataclass(frozen=True, kw_only=True)
class ReweaveNonPrefixCacheSpec(ReweavePrefixCacheSpec):
    @property
    def prefix_cacheable(self) -> bool:
        return False


@dataclass(frozen=True)
class ReweaveCrossAttentionSpec(CrossAttentionSpec):
    @property
    def prefix_cacheable(self) -> bool:
        return False


class ReweavePrefixCacheManager(FullAttentionManager):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._prompt_cache_limits: dict[str, int] = {}

    @staticmethod
    def _find_cache_limit(prompt_ids: Sequence[int] | None) -> int:
        if prompt_ids is None:
            return 0
        for index in range(len(prompt_ids) - 2, -1, -1):
            if (
                prompt_ids[index] == IM_START_TOKEN_ID
                and prompt_ids[index + 1] == ASSISTANT_TOKEN_ID
            ):
                return index
        return 0

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        request_id = request.request_id
        if request_id not in self._prompt_cache_limits:
            self._prompt_cache_limits[request_id] = self._find_cache_limit(
                request.prompt_token_ids
            )
        cache_limit = self._prompt_cache_limits[request_id]
        if cache_limit:
            super().cache_blocks(
                request,
                min(num_tokens, cache_limit),
                retention_interval,
                replay_boundaries=replay_boundaries,
            )

    def free(self, request_id: str) -> None:
        self._prompt_cache_limits.pop(request_id, None)
        super().free(request_id)


class ReweaveCrossAttentionManager(CrossAttentionManager):
    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        return


def _register_reweave_cache_specs(vllm_config) -> None:
    # Ensure vLLM's built-in specs are registered before adding this custom
    # spec; its registry lazily loads the built-ins only when initially empty.
    KVCacheSpecRegistry._ensure_registered(vllm_config)
    KVCacheSpecRegistry.register(
        ReweavePrefixCacheSpec,
        ReweavePrefixCacheManager,
    )
    KVCacheSpecRegistry.register(
        ReweaveNonPrefixCacheSpec,
        ReweavePrefixCacheManager,
    )
    KVCacheSpecRegistry.register(
        ReweaveCrossAttentionSpec,
        ReweaveCrossAttentionManager,
    )


def _reweave_cache_spec(spec: FullAttentionSpec, cacheable: bool, vllm_config):
    _register_reweave_cache_specs(vllm_config)
    spec_class = ReweavePrefixCacheSpec if cacheable else ReweaveNonPrefixCacheSpec
    return spec_class(
        **{
            field.name: getattr(spec, field.name)
            for field in fields(spec)
            if field.init
        }
    )


class ReweaveCrossAttentionCache(CrossAttention):
    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
        _register_reweave_cache_specs(vllm_config)
        reweave_spec = ReweaveCrossAttentionSpec(
            **{
                field.name: getattr(spec, field.name)
                for field in fields(spec)
                if field.init
            }
        )
        # Remember the paged block size so the model can compute cross-KV
        # slot mappings itself for decoder prefix-cache-hit requests.
        self._reweave_block_size = reweave_spec.block_size
        return reweave_spec


class ReweavePrefixCacheAttention(Attention):
    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
        if spec is None or not isinstance(spec, FullAttentionSpec):
            return spec
        return _reweave_cache_spec(
            spec, cacheable=True, vllm_config=vllm_config
        )


class ReweaveNonPrefixCacheAttention(Attention):
    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
        if spec is None or not isinstance(spec, FullAttentionSpec):
            return spec
        return _reweave_cache_spec(
            spec, cacheable=False, vllm_config=vllm_config
        )


class ReweaveSelfAttention(nn.Module):
    """Qwen3-style self attention: fused QKV + per-head QK RMSNorm + RoPE."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_position: int,
        eps: float,
        rope_parameters: dict,
        cache_config=None,
        quant_config=None,
        prefix: str = "",
        prefix_cacheable: bool = True,
    ):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        assert num_heads % tp == 0
        if num_kv_heads >= tp:
            assert num_kv_heads % tp == 0
        else:
            assert tp % num_kv_heads == 0
        self.num_heads = num_heads // tp
        self.num_kv_heads = max(1, num_kv_heads // tp)
        self.head_dim = head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        self.scaling = head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            head_dim,
            num_heads,
            num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_dim,
            max_position=max_position,
            rope_parameters=rope_parameters,
        )
        attention_cls = (
            ReweavePrefixCacheAttention
            if prefix_cacheable
            else ReweaveNonPrefixCacheAttention
        )
        self.attn = attention_cls(
            self.num_heads,
            head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        T = q.shape[0]
        q = self.q_norm(q.view(T, self.num_heads, self.head_dim))
        k = self.k_norm(k.view(T, self.num_kv_heads, self.head_dim))
        q = q.reshape(T, -1)
        k = k.reshape(T, -1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class ReweaveMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


class ReweaveDecoderLayer(nn.Module):
    def __init__(self, config, cache_config=None, quant_config=None, prefix=""):
        super().__init__()
        hidden = config.hidden_size
        self.self_attn = ReweaveSelfAttention(
            hidden,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.max_position_embeddings,
            config.rms_norm_eps,
            _rope_parameters(config),
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = ReweaveMLP(
            hidden,
            config.intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class ReweaveCrossAttention(nn.Module):
    """Cross-attention between decoder queries and encoder memory.

    Group-2 (assistant-turn) queries use vLLM's paged ``CrossAttention``
    against the per-request memory K/V. Group-1 (pre-assistant-turn) queries
    are unrotated and attend a constant "empty memory" context, matching
    ``reweave/attention.py``.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        cache_config=None,
        quant_config=None,
        prefix: str = "",
        kv_sharing_target_layer_name: str | None = None,
    ):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        assert num_heads % tp == 0
        if num_kv_heads >= tp:
            assert num_kv_heads % tp == 0
        else:
            assert tp % num_kv_heads == 0
        self.num_heads = num_heads // tp
        self.num_kv_heads = max(1, num_kv_heads // tp)
        self.head_dim = head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        self.scaling = head_dim**-0.5
        self.q_per_kv = self.num_heads // self.num_kv_heads

        self.q_proj = ColumnParallelLinear(
            hidden_size,
            num_heads * head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        self.kv_proj = ColumnParallelLinear(
            hidden_size,
            2 * num_kv_heads * head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)
        self.attn = ReweaveCrossAttentionCache(
            self.num_heads,
            head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
        )

        # Constant "empty memory" K/V buffers for group-1 queries.
        self._empty_key: torch.Tensor | None = None
        self._empty_value: torch.Tensor | None = None
        self._empty_ready = False

    # ------------------------------------------------------------------
    def ensure_empty_kv(
        self,
        empty_encoder_hidden: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
    ) -> None:
        """(Re)build the constant empty-context K/V buffers."""
        kv, _ = self.kv_proj(empty_encoder_hidden)
        k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim))
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        E = k.shape[0]
        cu = torch.tensor([0, E], dtype=torch.int32, device=k.device)
        # Positions 0..E-1 within the single empty sequence.
        k = apply_rope_varlen(k, cu, E, cos_cache, sin_cache)
        self._empty_key = k.contiguous()
        self._empty_value = v.contiguous()
        self._empty_ready = True

    def _attend_empty(self, q1: torch.Tensor) -> torch.Tensor:
        """Group-1 attention vs the constant empty context.

        ``q1``: [G1, num_heads, head_dim] unrotated -> same shape out.
        """
        if not self._empty_ready or self._empty_key is None:
            return torch.zeros_like(q1)
        k = self._empty_key
        v = self._empty_value
        out = q1.new_zeros(q1.shape[0], self.num_heads, self.head_dim)
        chunk = 8192
        for s in range(0, q1.shape[0], chunk):
            qc = q1[s : s + chunk]
            g = qc.shape[0]
            qg = qc.view(g, self.num_kv_heads, self.q_per_kv, self.head_dim)
            scores = torch.einsum("gahd,ead->gahe", qg, k) * self.scaling
            probs = torch.softmax(scores.float(), dim=-1).to(qc.dtype)
            o = torch.einsum("gahe,ead->gahd", probs, v)
            out[s : s + g] = o.reshape(g, self.num_heads, self.head_dim)
        return out

    # ------------------------------------------------------------------
    def forward(
        self,
        hidden_states: torch.Tensor,  # [T, hidden]
        encoder_cross_states: list[torch.Tensor] | None,  # per-item [L_i, hidden]
        positions: torch.Tensor,  # [T] absolute decoder positions
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        cross_ctx: dict,
    ) -> torch.Tensor:
        T = hidden_states.shape[0]
        q = self.q_proj(hidden_states)[0]
        q = q.view(T, self.num_heads, self.head_dim)
        q = self.q_norm(q)

        if cross_ctx.get("fast"):
            # Pure decode step: every token is group 2. Rotary positions and
            # the empty-memory mask were precomputed once per step.
            q = apply_rope_positions(q, cross_ctx["rot_pos"], cos_cache, sin_cache)
            out = self.attn(q.reshape(T, -1), None, None)
            out = out.reshape(T, self.num_heads, self.head_dim)
            empty_mask = cross_ctx["empty_g2"]
            # Keep this tensor-only for decode CUDA-graph capture. Requests
            # without memory use the constant empty K/V from training.
            empty_out = self._attend_empty(q)
            out = torch.where(empty_mask[:, None, None], empty_out, out)
            return self.o_proj(out.reshape(T, -1))[0]

        plan = cross_ctx["plan"]

        # Encoder K/V for this layer (only on steps where encoder outputs
        # were produced, i.e. the request's first decoder step). vLLM's
        # CrossAttention writes them into the paged cross-attention KV cache
        # via the standard attention path — but only for rows with
        # num_computed_tokens == 0. Requests whose decoder prompt was served
        # from the prefix cache arrive with num_computed_tokens > 0 on their
        # first step; the scheduler still runs the encoder for them (see
        # ReweaveModelState) but CrossAttentionBuilder zeroes their
        # encoder_seq_lens, so no slot_mapping is generated and the stock
        # write is skipped. Those items are written manually below.
        k_enc = v_enc = None
        if encoder_cross_states is not None:
            import os
            if os.environ.get("REWEAVE_DEBUG"):
                print(
                    f"[reweave] enc_states items "
                    f"{[tuple(t.shape) for t in encoder_cross_states]} "
                    f"enc_seq_lens {plan['enc_seq_lens'].tolist()} "
                    f"T={T}",
                    flush=True,
                )
            enc_rows = plan.get("enc_rows")
            enc_manual = plan.get("enc_manual")
            backend_items: list[torch.Tensor] = []
            manual_items: list[tuple[torch.Tensor, int]] = []
            if (
                enc_rows is not None
                and enc_manual is not None
                and len(enc_rows) == len(encoder_cross_states)
                and len(enc_manual) == len(encoder_cross_states)
            ):
                for item, is_manual, row in zip(
                    encoder_cross_states, enc_manual, enc_rows
                ):
                    if is_manual:
                        manual_items.append((item, int(row)))
                    else:
                        backend_items.append(item)
            else:
                backend_items = list(encoder_cross_states)
            import os as _os
            if _os.environ.get("REWEAVE_DEBUG"):
                print(
                    f"[reweave] enc split backend={len(backend_items)} "
                    f"manual={len(manual_items)} rows={[r for _, r in manual_items]} "
                    f"bt={plan.get('block_table') is not None} "
                    f"bs={getattr(self.attn, '_reweave_block_size', None)} "
                    f"kvc={self.attn.kv_cache.shape if self.attn.kv_cache is not None else None} "
                    f"tied={self.attn.kv_sharing_target_layer_name}",
                    flush=True,
                )

            def _project(item: torch.Tensor):
                kv, _ = self.kv_proj(item)
                k = kv[:, : self.kv_size]
                v = kv[:, self.kv_size :]
                k = self.k_norm(
                    k.view(-1, self.num_kv_heads, self.head_dim)
                )
                v = v.view(-1, self.num_kv_heads, self.head_dim)
                pos = torch.arange(
                    k.shape[0], dtype=torch.int32, device=k.device
                )
                k = apply_rope_positions(k, pos, cos_cache, sin_cache)
                return k.contiguous(), v.contiguous()

            k_parts, v_parts = [], []
            for item in backend_items:
                k, v = _project(item)
                k_parts.append(k)
                v_parts.append(v)
            if k_parts:
                k_enc = torch.cat(k_parts, dim=0)
                v_enc = torch.cat(v_parts, dim=0)

            # encoder_outputs is a list of per-item [L_i, hidden] tensors.
            # vLLM may deliver items for different requests on different
            # steps, so positions must restart at 0 within each item.
            for item, row in manual_items:
                k, v = _project(item)
                self._write_manual_cross_kv(k, v, row, plan)

        # Run the standard cross-attention over ALL scheduled tokens. Group-2
        # outputs are used directly; group-1 outputs are overwritten below
        # with the constant empty-context attention. Rotary positions for
        # group-1 rows are clamped to 0 (their attention output is discarded).
        q_rot = apply_rope_positions(
            q, plan["rot_pos"], cos_cache, sin_cache
        )
        attn_out = self.attn(q_rot.reshape(T, -1), k_enc, v_enc)
        out = attn_out.view(T, self.num_heads, self.head_dim)

        # Group 1 -> constant empty context (unrotated queries).
        g1 = plan["g1_idx"]
        if g1.numel() > 0:
            q1 = q.index_select(0, g1)
            o1 = self._attend_empty(q1)
            out.index_copy_(0, g1, o1)

        # Group-2 tokens with no memory_layer attend the constant empty
        # K/V buffers (same as training's wrapped-empty memory), not zeros.
        empty_g2 = plan["empty_g2"]
        if empty_g2.any():
            idx = empty_g2.nonzero(as_tuple=True)[0]
            qe = q_rot.index_select(0, idx)
            oe = self._attend_empty(qe)
            out.index_copy_(0, idx, oe)

        return self.o_proj(out.reshape(T, -1))[0]

    def _write_manual_cross_kv(
        self,
        k: torch.Tensor,  # [L, num_kv_heads, head_dim], RoPE applied
        v: torch.Tensor,
        row: int,  # request row in the batch / block_table
        plan: dict,
    ) -> None:
        """Write encoder K/V into the paged cross-attention cache for a
        request whose decoder prefix was a cache hit (num_computed_tokens > 0
        on its first step). The stock CrossAttentionBuilder skips generating
        a slot_mapping for such rows, so we replicate it here."""
        if self.attn.kv_sharing_target_layer_name is not None:
            # KV-tied destination: shares the source layer's cache, which is
            # written when the source layer runs.
            return
        block_table = plan.get("block_table")
        block_size = getattr(self.attn, "_reweave_block_size", None)
        if block_table is None or not block_size or self.attn.kv_cache.numel() == 0:
            return
        L = k.shape[0]
        nblocks = (L + block_size - 1) // block_size
        blocks = block_table[row, :nblocks].to(torch.long)
        idx = torch.arange(L, device=k.device)
        slot_mapping = (
            blocks[idx // block_size] * block_size + idx % block_size
        ).to(torch.int64)
        self.attn.impl.do_kv_cache_update(
            self.attn, k, v, self.attn.kv_cache, slot_mapping
        )


class ReweaveCrossDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        cache_config=None,
        quant_config=None,
        prefix="",
        prefix_cacheable: bool = True,
        kv_sharing_target_layer_name: str | None = None,
    ):
        super().__init__()
        hidden = config.hidden_size
        self.self_attn = ReweaveSelfAttention(
            hidden,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.max_position_embeddings,
            config.rms_norm_eps,
            _rope_parameters(config),
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            prefix_cacheable=prefix_cacheable,
        )
        self.cross_attn = ReweaveCrossAttention(
            hidden,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.rms_norm_eps,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.cross_attn",
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
        )
        self.mlp = ReweaveMLP(
            hidden,
            config.intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.cross_attn_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        encoder_cross_states: list[torch.Tensor] | None,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        cross_ctx: dict,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.cross_attn_layernorm(hidden_states)
        hidden_states = self.cross_attn(
            hidden_states,
            encoder_cross_states,
            positions,
            cos_cache,
            sin_cache,
            cross_ctx,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class ReweaveForCausalLM(nn.Module, SupportsMultiModal):
    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config

        self.config = config
        hidden = config.hidden_size
        head_dim = getattr(config, "head_dim", hidden // config.num_attention_heads)
        eps = config.rms_norm_eps

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, hidden
        )

        total_dec = getattr(
            config, "total_base_lm_decoder_layers", config.num_hidden_layers
        )
        # Single interleaved decoder stack, mirroring training's
        # ``ReweaveLM.layers``: position i is a cross-decoder layer when i is
        # a configured cross index, else a plain decoder layer.
        self.cross_decoder_layer_indices = tuple(
            config.get_cross_decoder_layer_indices()
        )
        cross_set = frozenset(self.cross_decoder_layer_indices)
        # Tied cross-attention pairs share one kv_proj and one k_norm, so the
        # destination's cached K/V are identical to the source's. vLLM's
        # ``kv_sharing_target_layer_name`` makes the destination layer skip
        # its own KV-cache spec/allocation and alias the source's cache.
        kv_share_target: dict[int, int] = {}
        if getattr(config, "cross_decoder_kv_tied_pairs", None) is not None:
            for src_idx, dst_idx in config.get_cross_decoder_kv_tied_pairs():
                kv_share_target[int(dst_idx)] = int(src_idx)
        self.layers = nn.ModuleList(
            [
                (
                    ReweaveCrossDecoderLayer(
                        config,
                        cache_config=cache_config,
                        quant_config=quant_config,
                        prefix=f"{prefix}.layers.{i}",
                        # Every self-attention layer is prefix-cacheable:
                        # cached blocks only ever cover pre-assistant-marker
                        # tokens, which are provably memory-independent.
                        prefix_cacheable=True,
                        kv_sharing_target_layer_name=(
                            f"{prefix}.layers.{kv_share_target[i]}.cross_attn.attn"
                            if i in kv_share_target
                            else None
                        ),
                    )
                    if i in cross_set
                    else ReweaveDecoderLayer(
                        config,
                        cache_config=cache_config,
                        quant_config=quant_config,
                        prefix=f"{prefix}.layers.{i}",
                    )
                )
                for i in range(total_dec)
            ]
        )
        # Cross-attention submodules for the empty-KV ensure loop and the
        # cross-context probe (plain tuple; already registered via self.layers).
        self._cross_attn_modules = tuple(
            self.layers[i].cross_attn
            for i in self.cross_decoder_layer_indices
        )
        self._is_cross_layer = [i in cross_set for i in range(total_dec)]
        self.norm = RMSNorm(hidden, eps=eps)

        num_enc = getattr(config, "num_encoder_layers", 12)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder_block = ReweaveEncoder(
            hidden_size=hidden,
            intermediate_size=config.intermediate_size,
            num_layers=num_enc,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            eps=eps,
            rope_cache_size=getattr(config, "rope_cache_size", 524288),
            rope_theta=config.rope_theta,
            max_states=getattr(config, "max_encoder_cache_states", 64),
            max_cache_bytes=getattr(
                config, "encoder_cache_bytes", 4 * 1024**3
            ),
            cache_dtype=vllm_config.model_config.dtype,
            device=device,
        )
        # The encoder tower uses plain nn.Linear modules; cast to the model
        # dtype so it matches the parallel decoder layers.
        self.encoder_block.to(vllm_config.model_config.dtype)
        self.encoder_block._embed_fn = self.embed_tokens

        # Empty-context token ids ("<|im_start|>memory_layer\n<|im_end|>").
        self._empty_context_ids = getattr(
            config, "empty_context_token_ids", None
        )
        if not self._empty_context_ids:
            import warnings

            warnings.warn(
                "[reweave] empty_context_token_ids missing from config; "
                "requests without memory_layer (and all group-1 queries) "
                "will get zeroed cross-attention outputs.",
                stacklevel=2,
            )
        self._empty_encoder_hidden: torch.Tensor | None = None

        # Tied output head (base_llm_word_embeddings_tied=True in all current
        # checkpoints).
        self.lm_head = ParallelLMHead(config.vocab_size, hidden)
        self.lm_head = self.lm_head.tie_weights(self.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    # ------------------------------------------------------------------
    def _build_cross_ctx(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor],
        reweave_ctx: dict | None,
    ) -> dict:
        """Compute everything the cross-attention layers need, once per step.

        Returns {"fast": True, ...} for pure decode steps (tensor-only decode
        path intended for CUDA-graph capture) or {"fast": False, "plan": ...}
        for prefill/mixed steps.
        """
        ctx = get_forward_context()
        attn_metadata = ctx.attn_metadata
        device = positions.device
        if attn_metadata is None:
            # Memory-profiling dummy run skips attention metadata entirely;
            # return a benign decode-style plan so shapes still work.
            return {
                "fast": True,
                "rot_pos": torch.zeros_like(positions, dtype=torch.int32),
                "empty_g2": torch.zeros_like(positions, dtype=torch.bool),
            }
        if isinstance(attn_metadata, list):
            attn_metadata = attn_metadata[0]
        # Probe the first cross layer's metadata: for the cross-attention
        # group, seq_lens == per-request encoder lengths and
        # query_start_loc == decoder query boundaries.
        probe_name = self._cross_attn_modules[
            0
        ].attn.layer_name
        meta = attn_metadata.get(probe_name)
        if meta is None:
            # Cross-attention group produced no metadata for this step
            # (e.g. profiling). Benign decode-style plan.
            return {
                "fast": True,
                "rot_pos": torch.zeros_like(positions, dtype=torch.int32),
                "empty_g2": torch.zeros_like(positions, dtype=torch.bool),
            }
        enc_seq_lens = meta.seq_lens  # [num_reqs(+pad)] encoder lengths
        qsl = meta.query_start_loc  # decoder cu_seqlens [num_reqs(+pad)+1]

        device = positions.device
        token_idx = torch.arange(positions.shape[0], device=device)
        req_idx = torch.searchsorted(
            qsl[1:].to(torch.long), token_idx.to(torch.long), right=True
        )
        # Full-graph padding can extend positions past qsl[-1]; keep those
        # rows in the captured shape but prevent them from gathering request data.
        valid_token_mask = (
            ~ctx.is_padding
            if ctx.is_padding is not None
            else torch.ones_like(positions, dtype=torch.bool)
        )
        safe_req_idx = torch.where(
            valid_token_mask, req_idx, torch.zeros_like(req_idx)
        )

        reweave_ctx = reweave_ctx or {}
        assistant_start = reweave_ctx.get("assistant_start")

        if assistant_start is None:
            # No state available (shouldn't happen in practice): treat every
            # token as group 2 with offset = encoder len.
            m_tok = torch.full_like(positions, -1)
        else:
            m_tok = assistant_start[safe_req_idx].to(torch.long)

        enc_len_tok = enc_seq_lens[safe_req_idx].to(torch.long)
        empty_enc_tok = (enc_len_tok == 0) & valid_token_mask
        # Requests with no memory_layer (modality absent entirely) get
        # encoder length 0. Treat them as the wrapped empty memory
        # "<|im_start|>memory_layer\n<|im_end|>" — identical to training's
        # `context or ''` — by substituting the empty context's token count
        # for rotary positions and flagging the tokens so cross-attention
        # routes them to the constant empty K/V buffers.
        if self._empty_context_ids is not None:
            e_len = len(self._empty_context_ids)
            enc_len_tok = torch.where(
                empty_enc_tok,
                torch.full_like(enc_len_tok, e_len),
                enc_len_tok,
            )
        rot_pos = torch.where(
            valid_token_mask,
            enc_len_tok + positions.to(torch.long) - m_tok,
            torch.zeros_like(enc_len_tok),
        )

        has_prefill = bool(reweave_ctx.get("has_prefill", False))
        encoder_present = len(encoder_outputs) > 0

        if not has_prefill and not encoder_present:
            # Pure decode step -> fast path.
            return {
                "fast": True,
                "rot_pos": rot_pos.to(torch.int32),
                "empty_g2": empty_enc_tok,
            }

        # ---- full plan for prefill / mixed steps (eager only) ----
        pos_local = positions.to(torch.long)
        group1_mask = pos_local < m_tok
        group2_mask = ~group1_mask
        g1_idx = group1_mask.nonzero(as_tuple=True)[0]

        # Rotary positions are only meaningful for group-2 tokens; clamp
        # group-1 rows to 0 (their attention outputs are discarded anyway).
        rot_pos_safe = torch.where(group1_mask, torch.zeros_like(rot_pos), rot_pos)

        plan = {
            "g1_idx": g1_idx,
            "rot_pos": rot_pos_safe.to(torch.int32),
            "empty_g2": group2_mask & empty_enc_tok,
            "enc_seq_lens": enc_seq_lens,
            # encoder_outputs item -> request row / manual-write flag, plus
            # the cross-attention block table for manual KV writes.
            "enc_rows": reweave_ctx.get("enc_rows"),
            "enc_manual": reweave_ctx.get("enc_manual"),
            "block_table": getattr(
                meta, "block_table", getattr(meta, "block_table_tensor", None)
            ),
        }
        return {"fast": False, "plan": plan}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor] | None = None,
        reweave_ctx: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        encoder_outputs = encoder_outputs or []
        import os
        if os.environ.get("REWEAVE_DEBUG") and encoder_outputs:
            print(
                "[reweave] encoder_outputs:",
                [tuple(t.shape) for t in encoder_outputs],
                flush=True,
            )
        enc_states = encoder_outputs if len(encoder_outputs) else None

        cross_ctx = self._build_cross_ctx(
            input_ids, positions, encoder_outputs, reweave_ctx
        )

        # Lazily build the constant empty-context encoder hidden states and
        # per-layer empty K/V buffers (needed whenever group-1 queries exist).
        if (
            not cross_ctx.get("fast")
            and self._empty_encoder_hidden is None
            and self._empty_context_ids
        ):
            ids = torch.tensor(
                self._empty_context_ids, dtype=torch.long, device=input_ids.device
            )
            lens = torch.tensor([ids.numel()], dtype=torch.long, device=ids.device)
            self._empty_encoder_hidden = self.encoder_block.encode_memory(
                ids, lens
            )[0]

        hidden = self.embed_tokens(input_ids)
        cos_cache = self.encoder_block.cos_cache
        sin_cache = self.encoder_block.sin_cache

        if not cross_ctx.get("fast") and self._empty_encoder_hidden is not None:
            for cross_attn in self._cross_attn_modules:
                if not cross_attn._empty_ready:
                    cross_attn.ensure_empty_kv(
                        self._empty_encoder_hidden, cos_cache, sin_cache
                    )

        for i, layer in enumerate(self.layers):
            if self._is_cross_layer[i]:
                hidden = layer(
                    positions,
                    hidden,
                    enc_states,
                    cos_cache,
                    sin_cache,
                    cross_ctx,
                )
            else:
                hidden = layer(positions, hidden)
        return self.norm(hidden)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def embed_multimodal(self, **kwargs) -> MultiModalEmbeddings:
        input_ids = kwargs.get("memory_input_ids")
        seq_lens = kwargs.get("memory_seq_lens")
        assert input_ids is not None and seq_lens is not None
        input_ids = input_ids.to(torch.long).reshape(-1)
        seq_lens = seq_lens.reshape(-1)
        import os
        if os.environ.get("REWEAVE_DEBUG"):
            print(
                "[reweave] embed_multimodal seq_lens",
                seq_lens.tolist(),
                "ids",
                input_ids[:10].tolist(),
                flush=True,
            )
        dev = self.embed_tokens.weight.device
        input_ids = input_ids.to(dev)
        seq_lens = seq_lens.to(dev)
        outputs = self.encoder_block.encode_memory(input_ids, seq_lens)
        return outputs

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_model_state_cls(self):
        from .model_state import ReweaveModelState

        return ReweaveModelState

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        from vllm.model_executor.models.utils import AutoWeightsLoader

        def _map(kv):
            name, w = kv
            # HF-style names carry a leading "model." that does not exist in
            # the module tree. vLLM linear weights are [out, in] like
            # nn.Linear, matching the checkpoint layout.
            if name.startswith("model."):
                name = name[len("model."):]
            return name, w

        items = [_map(kv) for kv in weights]
        # Checkpoints store MLP gate/up as separate projections; the module
        # uses a fused gate_up_proj ([gate; up] rows) + SiluAndMul, matching
        # stock vLLM dense models. Concatenate here.
        by_name = {n: w for n, w in items}
        gate_names = {
            n for n in by_name if n.endswith(".mlp.gate_proj.weight")
        }
        consumed_up = {
            n[: -len("gate_proj.weight")] + "up_proj.weight"
            for n in gate_names
            if (n[: -len("gate_proj.weight")] + "up_proj.weight") in by_name
        }
        fused: list[tuple[str, torch.Tensor]] = []
        for name, w in items:
            if name in consumed_up:
                continue
            if name.endswith(".mlp.gate_proj.weight"):
                up_name = name.replace("gate_proj.weight", "up_proj.weight")
                if up_name in by_name:
                    fused.append(
                        (
                            name.replace(
                                "mlp.gate_proj.weight", "mlp.gate_up_proj.weight"
                            ),
                            torch.cat([w, by_name[up_name]], dim=0),
                        )
                    )
                    continue
            fused.append((name, w))
        loader = AutoWeightsLoader(self)
        return loader.load_weights(iter(fused))
