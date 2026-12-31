# SPDX-License-Identifier: Apache-2.0
"""Reweave memory encoder for vLLM.

The encoder is a causal transformer tower that shares the decoder's token
embedding. Every layer uses full causal attention, exactly like
``reweave/encoder.py`` in the training repo.

Unlike the training implementation, this module keeps a persistent
block-pooled KV cache (see ``encoder_cache.py``) so that when a memory
context grows by appending new tokens at the end, only the suffix has to
be re-encoded. Blocks are shared across requests by token-prefix hash: a
new memory that extends a cached one only encodes the appended suffix,
and memories sharing a prefix store that prefix's K/V and hidden states
exactly once.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding import get_rope

from .encoder_cache import DEFAULT_BLOCK_SIZE, EncoderCache

from quack.rotary import apply_rotary_emb as _quack_apply_rotary_emb

from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func


def apply_rope_positions(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to ``x`` [total_tokens, num_heads, head_dim] at arbitrary
    per-token positions (non-interleaved / rotate-half convention)."""
    half = x.shape[-1] // 2
    pos = positions.to(device=x.device, dtype=torch.long)
    cos = cos_cache[pos]
    sin = sin_cache[pos]
    cos = torch.cat([cos, cos], dim=-1).unsqueeze(1)  # [n, 1, head_dim]
    sin = torch.cat([sin, sin], dim=-1).unsqueeze(1)
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos.to(x.dtype) + rot * sin.to(x.dtype)


def apply_rope_varlen(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    seqlen_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply RoPE where a token's position = its index within its packed
    sequence + ``seqlen_offsets[seq_idx]`` (0 if not given).

    ``x`` is [total_tokens, num_heads, head_dim]; ``cu_seqlens`` is int32
    [num_seqs + 1].
    """
    return _quack_apply_rotary_emb(
        x,
        cos_cache,
        sin_cache,
        cu_seqlens=cu_seqlens.to(torch.int32),
        max_seqlen=max_seqlen,
        seqlen_offsets=(
            None
            if seqlen_offsets is None
            else seqlen_offsets.to(torch.int32)
        ),
    )


class ReweaveEncoderAttention(nn.Module):
    """Causal self-attention for the memory encoder (eager, non-paged)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5

        qkv_size = (num_heads + 2 * num_kv_heads) * head_dim
        self.qkv_proj = nn.Linear(hidden_size, qkv_size, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)

    def project_qkv(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (q, k, v) each shaped [total_tokens, heads, head_dim]."""
        qkv = self.qkv_proj(hidden_states)
        q, k, v = torch.unsafe_split_with_sizes(
            qkv,
            [
                self.num_heads * self.head_dim,
                self.num_kv_heads * self.head_dim,
                self.num_kv_heads * self.head_dim,
            ],
            dim=-1,
        )
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim))
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim))
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        return q, k, v


class ReweaveEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
    ):
        super().__init__()
        self.self_attn = ReweaveEncoderAttention(
            hidden_size, num_heads, num_kv_heads, head_dim, eps
        )
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(
            hidden_size, 2 * intermediate_size, bias=False
        )
        self.mlp.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.mlp.act_fn = SiluAndMul()
        self.input_layernorm = RMSNorm(hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=eps)


def _mlp(layer: ReweaveEncoderLayer, hidden: torch.Tensor) -> torch.Tensor:
    chunk_size = 4096
    outputs = []
    for start in range(0, hidden.shape[0], chunk_size):
        hn = layer.post_attention_layernorm(hidden[start : start + chunk_size])
        activated = layer.mlp.act_fn(layer.mlp.gate_up_proj(hn))
        outputs.append(layer.mlp.down_proj(activated))
    return torch.cat(outputs, dim=0)


class ReweaveEncoder(nn.Module):
    """Memory encoder tower with incremental per-sequence KV caching."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        rope_cache_size: int,
        rope_theta: float,
        max_states: int = 64,
        max_cache_bytes: int = 4 * 1024**3,
        cache_block_size: int = DEFAULT_BLOCK_SIZE,
        cache_dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.eps = eps
        if max_states < 0 or max_cache_bytes < 0:
            raise ValueError("encoder cache limits must be non-negative")

        self.encoder_layers = nn.ModuleList(
            [
                ReweaveEncoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=eps)

        # vLLM rotary for encoder self-attention (same convention as the
        # decoder layers). Positions run 0..(encoder_len + decoder_len), so
        # the cache is sized generously; same theta as training
        # (rope_theta=5_000_000).
        self.rotary_emb = get_rope(
            head_dim,
            max_position=rope_cache_size,
            rope_parameters={"rope_type": "default", "rope_theta": rope_theta},
        )
        self._embed_fn = None  # injected by the parent model

        self._cache = EncoderCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            device=device or torch.device("cpu"),
            block_size=cache_block_size,
            max_states=max_states,
            max_cache_bytes=max_cache_bytes,
            dtype=cache_dtype,
        )

    # ------------------------------------------------------------------
    # Shared RoPE caches consumed by cross-attention's positional rotary helper.
    # vLLM's cos_sin_cache is [max_position, rotary_dim] = cat(cos, sin), so
    # the two halves map directly onto the (cos, sin) pair quack expects.
    # ------------------------------------------------------------------
    @property
    def cos_cache(self) -> torch.Tensor:
        half = self.rotary_emb.rotary_dim // 2
        return self.rotary_emb.cos_sin_cache[:, :half]

    @property
    def sin_cache(self) -> torch.Tensor:
        half = self.rotary_emb.rotary_dim // 2
        return self.rotary_emb.cos_sin_cache[:, half:]

    # ------------------------------------------------------------------
    # Core layer pass helpers
    # ------------------------------------------------------------------
    def _layer_qkv_rope(
        self,
        layer: ReweaveEncoderLayer,
        hidden: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = layer.self_attn
        q, k, v = attn.project_qkv(layer.input_layernorm(hidden))
        T = q.shape[0]
        q = q.reshape(T, -1)
        k = k.reshape(T, -1)
        q, k = self.rotary_emb(positions, q, k)
        q = q.reshape(T, self.num_heads, self.head_dim)
        k = k.reshape(T, self.num_kv_heads, self.head_dim)
        return q, k, v

    # ------------------------------------------------------------------
    # Public entry point used by embed_multimodal
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def encode_memory(
        self,
        input_ids: torch.Tensor,  # [total_tokens] int64, packed sequences
        seq_lens: torch.Tensor,  # [num_items]
    ) -> list[torch.Tensor]:
        """Encode all memory sequences; returns one [L_i, hidden] tensor
        per item, in item order."""
        device = self.cos_cache.device
        input_ids = input_ids.to(device=device, dtype=torch.long)
        seq_lens = seq_lens.to(device=device, dtype=torch.long)
        n_items = seq_lens.numel()
        cu = torch.zeros(n_items + 1, dtype=torch.int64, device=device)
        cu[1:] = torch.cumsum(seq_lens, dim=0)

        cache = self._cache
        ids_cpu = input_ids.cpu()

        # Classify each item against the block cache: exact hit (reuse
        # hidden states), prefix hit (encode only the suffix), or miss
        # (full encode, packed below for efficiency).
        outputs: list[torch.Tensor | None] = [None] * n_items
        need_full: list[int] = []
        suffix_jobs: list[tuple[int, list[int], list, int]] = []
        for i in range(n_items):
            s, e = int(cu[i]), int(cu[i + 1])
            n = e - s
            if n == 0:
                outputs[i] = torch.empty(
                    0, self.hidden_size, device=device, dtype=torch.bfloat16
                )
                continue
            item_ids = ids_cpu[s:e].tolist()  # type: ignore[index]
            res = cache.lookup(item_ids)
            if res.kind == "exact":
                outputs[i] = cache.gather_hidden(res.sequence.blocks)  # type: ignore[union-attr]
            elif res.kind == "prefix":
                suffix_jobs.append(
                    (i, item_ids, res.prefix_blocks, res.prefix_len)  # type: ignore[arg-type]
                )
            else:
                need_full.append(i)

        # Pin suffix-job prefix blocks up front: the stores below may evict
        # under memory pressure, and these blocks must stay alive until the
        # suffix pass has read them.
        for _, _, pb, _ in suffix_jobs:
            cache.retain_blocks(pb)  # type: ignore[arg-type]
        try:
            # ---- full (re)compute for uncached items, packed varlen ----
            if need_full:
                packed_lens = torch.tensor(
                    [int(seq_lens[i]) for i in need_full],
                    dtype=torch.int32,
                    device=device,
                )
                packed_cu = torch.zeros(
                    len(need_full) + 1, dtype=torch.int32, device=device
                )
                packed_cu[1:] = torch.cumsum(packed_lens, dim=0)
                packed_max = int(packed_lens.max().item())

                # Gather packed ids.
                total = int(packed_lens.sum().item())
                packed_ids = torch.empty(total, dtype=torch.long, device=device)
                pos = 0
                for i in need_full:
                    s, e = int(cu[i]), int(cu[i + 1])
                    n = e - s
                    packed_ids[pos : pos + n] = input_ids[s:e]
                    pos += n

                # Per-token rotary positions: index within each packed sequence.
                seq_ids = torch.repeat_interleave(
                    torch.arange(len(need_full), device=device),
                    packed_lens.to(torch.long),
                )
                positions = torch.arange(total, device=device) - packed_cu[
                    :-1
                ].to(torch.long)[seq_ids]

                hidden = self._embed_fn(packed_ids)
                layer_keys: list[torch.Tensor] = []
                layer_values: list[torch.Tensor] = []
                for li, layer in enumerate(self.encoder_layers):
                    residual = hidden
                    q, k, v = self._layer_qkv_rope(layer, residual, positions)
                    layer_keys.append(k)
                    layer_values.append(v)
                    out = flash_attn_varlen_func(
                        q,
                        k,
                        v,
                        cu_seqlens_q=packed_cu,
                        cu_seqlens_k=packed_cu,
                        max_seqlen_q=packed_max,
                        max_seqlen_k=packed_max,
                        softmax_scale=layer.self_attn.scaling,
                        causal=True,
                    )
                    hidden = residual + layer.self_attn.o_proj(
                        out.reshape(out.shape[0], -1)
                    )
                    hidden = hidden + _mlp(layer, hidden)

                hidden = self.norm(hidden)

                # Split packed outputs back per item; store each into the
                # block cache.
                row_start = 0
                hpos = 0
                for j, i in enumerate(need_full):
                    n = int(seq_lens[i])
                    item_hidden = hidden[hpos : hpos + n].contiguous()
                    hpos += n
                    s, e = int(cu[i]), int(cu[i + 1])
                    item_ids = input_ids[s:e].cpu().tolist()

                    keys_i = [
                        kl[row_start : row_start + n] for kl in layer_keys
                    ]
                    values_i = [
                        vl[row_start : row_start + n] for vl in layer_values
                    ]
                    cache.store_sequence(
                        item_ids, [], keys_i, values_i, item_hidden
                    )
                    outputs[i] = item_hidden
                    row_start += n

            # ---- incremental suffix encoding (batched) ----
            encode_jobs: list[tuple[int, list[int], list, int]] = []
            for i, item_ids, prefix_blocks, prefix_len in suffix_jobs:
                if prefix_len >= len(item_ids):
                    # Fully covered by shared full blocks (block-aligned
                    # prefix of a longer cached sequence): no encode needed.
                    outputs[i] = cache.gather_hidden(prefix_blocks)  # type: ignore[union-attr]
                else:
                    encode_jobs.append(
                        (i, item_ids, prefix_blocks, prefix_len)
                    )
            if encode_jobs:
                outs = self._encode_suffixes(encode_jobs, input_ids, cu)
                for (i, *_), o in zip(encode_jobs, outs):
                    outputs[i] = o
        finally:
            for _, _, pb, _ in suffix_jobs:
                cache.release_blocks(pb)  # type: ignore[arg-type]

        return [o for o in outputs]  # type: ignore[return-value]

    # ------------------------------------------------------------------
    def _encode_suffixes(
        self,
        jobs: list[tuple[int, list[int], list, int]],
        input_ids: torch.Tensor,  # [total_tokens] int64, packed sequences
        cu: torch.Tensor,  # [n_items + 1] int64
    ) -> list[torch.Tensor]:
        """Encode the appended suffix of several memories in one pass.

        ``jobs`` are ``(item_idx, item_ids, prefix_blocks, prefix_len)``.
        All suffix tokens are packed into a single varlen forward pass;
        each item's key/value sequence is its cached prefix K/V followed by
        its fresh suffix K/V, so ``flash_attn_varlen_func`` with independent
        ``cu_seqlens_q``/``cu_seqlens_k`` handles every item at once.
        ``causal=True`` bottom-right-aligns each query sequence, giving
        suffix query ``j`` of item ``i`` the keys ``0..prefix_len_i + j`` —
        exactly the training semantics.

        Returns one ``[L_i, hidden]`` output tensor per job, in job order.
        """
        cache = self._cache
        device = input_ids.device
        J = len(jobs)
        prefix_lens = [pl for (_, _, _, pl) in jobs]
        suffix_lens_list = [len(ids) - pl for (_, ids, _, pl) in jobs]

        pre_lens = torch.tensor(prefix_lens, dtype=torch.long, device=device)
        suf_lens = torch.tensor(suffix_lens_list, dtype=torch.long, device=device)
        pre_cu = torch.zeros(J + 1, dtype=torch.long, device=device)
        pre_cu[1:] = torch.cumsum(pre_lens, dim=0)
        suf_cu = torch.zeros(J + 1, dtype=torch.long, device=device)
        suf_cu[1:] = torch.cumsum(suf_lens, dim=0)
        total_pre = int(pre_cu[-1])
        total_suf = int(suf_cu[-1])
        total_k = total_pre + total_suf

        # Pack suffix token ids.
        packed_ids = torch.empty(total_suf, dtype=torch.long, device=device)
        for j, (i, _, _, pl) in enumerate(jobs):
            s, e = int(cu[i]), int(cu[i + 1])
            a, b = int(suf_cu[j]), int(suf_cu[j + 1])
            packed_ids[a:b] = input_ids[s + pl : e]

        # Rotary positions: absolute index within the memory = prefix_len + j.
        seq_ids = torch.repeat_interleave(
            torch.arange(J, device=device), suf_lens
        )
        local = torch.arange(total_suf, device=device) - suf_cu[:-1][seq_ids]
        positions = local + pre_lens[seq_ids]

        # Permutation merging cat([prefix_K, suffix_K]) into per-item
        # [prefix_i ++ suffix_i] key sequences.
        perm = torch.empty(total_k, dtype=torch.long, device=device)
        dst = 0
        for j in range(J):
            plen = int(pre_lens[j])
            slen = int(suf_lens[j])
            p0 = int(pre_cu[j])
            perm[dst : dst + plen] = torch.arange(p0, p0 + plen, device=device)
            s0 = total_pre + int(suf_cu[j])
            perm[dst + plen : dst + plen + slen] = torch.arange(
                s0, s0 + slen, device=device
            )
            dst += plen + slen

        cu_q = suf_cu.to(torch.int32)
        k_lens = pre_lens + suf_lens
        cu_k = torch.zeros(J + 1, dtype=torch.int64, device=device)
        cu_k[1:] = torch.cumsum(k_lens, dim=0)
        cu_k = cu_k.to(torch.int32)
        max_q = int(suf_lens.max().item())
        max_k = int(k_lens.max().item())

        hidden = self._embed_fn(packed_ids)
        layer_keys: list[torch.Tensor] = []
        layer_values: list[torch.Tensor] = []
        kv_heads, head_dim = self.num_kv_heads, self.head_dim
        for li, layer in enumerate(self.encoder_layers):
            attn = layer.self_attn
            residual = hidden
            q, k, v = self._layer_qkv_rope(layer, residual, positions)
            layer_keys.append(k)
            layer_values.append(v)

            # Gather this layer's prefix K/V for all jobs (job-major),
            # then interleave with the suffix K/V via ``perm``.
            k_pre = torch.empty(
                total_pre, kv_heads, head_dim, dtype=k.dtype, device=device
            )
            v_pre = torch.empty_like(k_pre)
            for j, (_, _, pb, _) in enumerate(jobs):
                a, b = int(pre_cu[j]), int(pre_cu[j + 1])
                k_pre[a:b] = torch.cat([blk.keys[li] for blk in pb], dim=0)  # type: ignore[index]
                v_pre[a:b] = torch.cat([blk.values[li] for blk in pb], dim=0)  # type: ignore[index]
            k_full = torch.cat([k_pre, k], dim=0).index_select(0, perm)
            v_full = torch.cat([v_pre, v], dim=0).index_select(0, perm)

            out = flash_attn_varlen_func(
                q,
                k_full,
                v_full,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max_q,
                max_seqlen_k=max_k,
                softmax_scale=attn.scaling,
                causal=True,
            )
            hidden = residual + attn.o_proj(out.reshape(total_suf, -1))
            hidden = hidden + _mlp(layer, hidden)

        hidden = self.norm(hidden)

        # Split packed outputs per job, store suffix K/V + hidden, and
        # return each item's full-length hidden states.
        outputs: list[torch.Tensor] = []
        for j, (_, item_ids, pb, _) in enumerate(jobs):
            a, b = int(suf_cu[j]), int(suf_cu[j + 1])
            keys_j = [kl[a:b] for kl in layer_keys]
            values_j = [vl[a:b] for vl in layer_values]
            seq = cache.store_sequence(
                item_ids, pb, keys_j, values_j, hidden[a:b]
            )
            if seq is not None:
                outputs.append(cache.gather_hidden(seq.blocks))
            else:
                # Sequence didn't fit in the encoder cache — still return
                # correct outputs, just without caching for reuse.
                outputs.append(
                    torch.cat(
                        [cache.gather_hidden(pb), hidden[a:b]], dim=0  # type: ignore[arg-type]
                    )
                )
        return outputs
