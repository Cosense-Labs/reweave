# SPDX-License-Identifier: Apache-2.0
"""Block-pooled incremental KV cache for the Reweave memory encoder.

This mirrors the design of vLLM's ``BlockPool`` / prefix caching
(``vllm/v1/core/block_pool.py``, ``kv_cache_utils.py``) but scoped to the
encoder's access pattern: encoder K/V is consumed once per request by
cross-attention and reused *across requests* when a new memory shares a
token prefix with a cached one.

Design:

* Memory sequences are split into fixed-size blocks of ``block_size``
  tokens. Each block stores, for every encoder layer, the post-RoPE K and
  raw V for its positions plus the final (post-norm) encoder hidden states.
* Blocks are views into three flat buffers (``max_blocks`` slots each for
  K/V and hidden) allocated eagerly at construction — the same layout as
  vLLM's paged KV cache: one big tensor per tensor-kind, logical
  ``block_size``-token pages. Eager allocation means the encoder's memory
  budget is occupied *before* vLLM's profiling step sizes the decoder KV
  pool, so the two budgets can never overlap.
* Only *full* blocks are hashed and shared. A block's hash chains over its
  parent block's hash and its token ids (``hash(parent, tokens)``), so a
  hash uniquely fingerprints the entire prefix ending at that block —
  identical semantics to vLLM's ``hash_block_tokens``.
* A sequence is an ordered list of block references. Sequences that share
  a prefix share the same block objects (``ref_cnt``); the shared prefix
  is stored exactly once regardless of how many memories extend it.
* The last block of a sequence may be partial (``length < block_size``);
  partial blocks are never hashed and never shared.
* Eviction is two-level: memory pressure first evicts least-recently-used
  unreferenced (``ref_cnt == 0``) blocks — the pure prefix cache — then
  least-recently-used sequences, which releases their block references.
  ``max_states`` caps the number of live sequences.

Correctness note: blocks written by a suffix encode are read by other
requests later, so suffix-encoded K/V must be identical to a full re-encode
of the same tokens. The encoder's causal attention makes this exact in
principle; it has been verified numerically within bf16 tolerance.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Sequence

import torch

DEFAULT_BLOCK_SIZE = 64
_HASH_DIGEST_SIZE = 16
_NONE_HASH = b"\x00" * _HASH_DIGEST_SIZE


def _pack_token_ids(token_ids: Sequence[int]) -> bytes:
    # Token ids fit in int32 for all supported vocabs.
    return struct.pack(f"<{len(token_ids)}i", *token_ids)


def hash_block_tokens(parent_hash: bytes | None, token_ids: Sequence[int]) -> bytes:
    """Hash a block's contents chained over its parent block's hash.

    Equivalent to vLLM's ``hash_block_tokens``: the hash fingerprints the
    token ids of this block plus, transitively, every preceding block.
    """
    h = hashlib.blake2b(digest_size=_HASH_DIGEST_SIZE)
    h.update(parent_hash if parent_hash is not None else _NONE_HASH)
    h.update(_pack_token_ids(token_ids))
    return h.digest()


class EncoderCacheBlock:
    """One fixed-size token block of encoder state.

    ``keys``/``values``/``hidden`` are views into the cache's flat
    pre-allocated buffers: ``keys``/``values`` are ``[num_layers,
    block_size, num_kv_heads, head_dim]`` (post-RoPE K, raw V) and
    ``hidden`` is ``[block_size, hidden_size]`` post-norm encoder outputs.
    Only the first ``length`` entries along dim 1 are valid;
    ``length == block_size`` once full.
    """

    __slots__ = (
        "block_id",
        "token_ids",
        "block_hash",
        "ref_cnt",
        "length",
        "keys",
        "values",
        "hidden",
        "last_used",
    )

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.token_ids: tuple[int, ...] = ()
        self.block_hash: bytes | None = None
        self.ref_cnt = 0
        self.length = 0
        self.last_used = 0
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.hidden: torch.Tensor | None = None

    def bind(
        self,
        keys_buf: torch.Tensor,
        values_buf: torch.Tensor,
        hidden_buf: torch.Tensor,
    ) -> None:
        """Point this block at its slot in the flat pool buffers."""
        i = self.block_id
        self.keys = keys_buf[i]
        self.values = values_buf[i]
        self.hidden = hidden_buf[i]

    def release_tensors(self) -> None:
        self.keys = None
        self.values = None
        self.hidden = None


class EncoderSequence:
    """A cached memory sequence: ordered block refs + identity."""

    __slots__ = ("ids", "blocks", "last_used")

    def __init__(self, ids: tuple[int, ...], blocks: list[EncoderCacheBlock]):
        self.ids = ids
        self.blocks = blocks
        self.last_used = 0


@dataclass
class CacheLookup:
    kind: str  # "exact" | "prefix" | "miss"
    sequence: EncoderSequence | None = None
    prefix_blocks: list[EncoderCacheBlock] | None = None
    prefix_len: int = 0


class EncoderCache:
    """LRU block pool + prefix-hash index for encoder memory sequences."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        device: torch.device,
        block_size: int = DEFAULT_BLOCK_SIZE,
        max_states: int = 64,
        max_cache_bytes: int = 4 * 1024**3,
        bytes_per_element: int = 2,
        dtype: torch.dtype | None = None,
    ):
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.device = device
        self.max_states = max_states

        # Per-block footprint: K+V for all layers plus hidden states.
        elem = dtype.itemsize if dtype is not None else bytes_per_element
        tokens_per_block_tensors = (
            2 * num_layers * num_kv_heads * head_dim + hidden_size
        )
        self._bytes_per_block = (
            block_size * tokens_per_block_tensors * elem
        )
        self.max_blocks = max(1, max_cache_bytes // self._bytes_per_block)

        # Flat backing store, allocated eagerly when ``dtype`` is known so
        # the memory is reserved *before* vLLM's profiling step sizes the
        # decoder KV pool — the encoder budget is then subtracted from the
        # GPU's free memory automatically, exactly like vLLM's own KV
        # cache. Blocks are views into these buffers (same layout as
        # vLLM's paged KV: one big tensor, logical 64-token pages).
        self._keys_buf: torch.Tensor | None = None
        self._values_buf: torch.Tensor | None = None
        self._hidden_buf: torch.Tensor | None = None
        self._buffers_ready = False
        if dtype is not None:
            self._allocate_buffers(dtype, device)

        self._blocks: dict[int, EncoderCacheBlock] = {}
        self._free_ids: list[int] = []
        self._next_block_id = 0
        self._hash_to_block: dict[bytes, EncoderCacheBlock] = {}
        self._seqs: dict[tuple[int, ...], EncoderSequence] = {}
        self._tick = 0

    def _allocate_buffers(self, dtype: torch.dtype, device: torch.device) -> None:
        B, L = self.block_size, self.num_layers
        H, D, HD = self.num_kv_heads, self.head_dim, self.hidden_size
        n = self.max_blocks
        self._keys_buf = torch.empty(
            n, L, B, H, D, dtype=dtype, device=device
        )
        self._values_buf = torch.empty_like(self._keys_buf)
        self._hidden_buf = torch.empty(n, B, HD, dtype=dtype, device=device)
        self._buffers_ready = True

    def _ensure_buffers(self, dtype: torch.dtype, device: torch.device) -> None:
        """Lazy fallback for callers that don't pass ``dtype`` up front."""
        if not self._buffers_ready:
            self._allocate_buffers(dtype, device)

    # ------------------------------------------------------------------
    # Hashing / lookup
    # ------------------------------------------------------------------
    def lookup(self, ids: Sequence[int]) -> CacheLookup:
        """Classify ``ids`` against the cache.

        * ``exact`` — the full sequence is cached; use ``sequence.blocks``.
        * ``prefix`` — ``prefix_len`` leading tokens are covered by shared
          full blocks; encode only the suffix.
        * ``miss`` — nothing reusable; full encode.
        """
        key = tuple(ids)
        seq = self._seqs.get(key)
        if seq is not None:
            self._touch_sequence(seq)
            return CacheLookup("exact", sequence=seq)

        prefix_blocks, prefix_len = self.find_prefix(ids)
        if prefix_len:
            return CacheLookup(
                "prefix",
                prefix_blocks=prefix_blocks,
                prefix_len=prefix_len,
            )
        return CacheLookup("miss")

    def find_prefix(
        self, ids: Sequence[int]
    ) -> tuple[list[EncoderCacheBlock], int]:
        """Longest run of full-block hash hits from the start of ``ids``."""
        B = self.block_size
        n_full = len(ids) // B
        parent_hash: bytes | None = None
        matched: list[EncoderCacheBlock] = []
        for j in range(n_full):
            chunk = ids[j * B : (j + 1) * B]
            block_hash = hash_block_tokens(parent_hash, chunk)
            blk = self._hash_to_block.get(block_hash)
            # Verify token ids: guards against hash collisions ever
            # serving wrong K/V silently.
            if blk is None or blk.token_ids != tuple(chunk):
                break
            matched.append(blk)
            parent_hash = block_hash
        if matched:
            self._tick += 1
            for blk in matched:
                blk.last_used = self._tick
        return matched, len(matched) * B

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------
    def store_sequence(
        self,
        ids: Sequence[int],
        prefix_blocks: Sequence[EncoderCacheBlock],
        keys_list: Sequence[torch.Tensor],
        values_list: Sequence[torch.Tensor],
        hidden: torch.Tensor,
    ) -> EncoderSequence | None:
        """Store encoder outputs for ``ids`` and register the sequence.

        ``keys_list``/``values_list`` are per-layer ``[S, num_kv_heads,
        head_dim]`` tensors (post-RoPE K, raw V) and ``hidden`` is
        ``[S, hidden_size]`` post-norm, covering the ``S`` suffix tokens —
        i.e. everything after ``len(prefix_blocks) * block_size``.

        Returns ``None`` when the sequence can never fit in the cache (or
        cannot be accommodated even after evicting everything evictable).
        Caching is an optimization only — callers still hold the encoder
        outputs and can proceed without a stored sequence.
        """
        prefix_blocks = list(prefix_blocks)
        start = len(prefix_blocks) * self.block_size
        S = len(ids) - start
        if S != hidden.shape[0]:
            raise ValueError(
                f"hidden covers {hidden.shape[0]} tokens but suffix is {S}"
            )
        if S != keys_list[0].shape[0]:
            raise ValueError("keys/values length mismatch with suffix")

        dtype = keys_list[0].dtype
        device = keys_list[0].device
        self._ensure_buffers(dtype, device)
        B = self.block_size
        needed = (S + B - 1) // B
        if needed > self.max_blocks:
            # Can never fit, even in an empty cache — skip caching entirely.
            return None
        seq_blocks = list(prefix_blocks)
        parent_hash = (
            prefix_blocks[-1].block_hash if prefix_blocks else None
        )

        # Protect shared prefix blocks for the duration of this store: the
        # pre-reserve/alloc evictions below could otherwise drop their last
        # sequence reference and free them mid-store.
        self.retain_blocks(prefix_blocks)
        try:
            # Pre-reserve capacity for all suffix blocks up front.
            # _alloc_block evicts when the pool is full; doing that *inside*
            # the loop below could free blocks this sequence is still
            # building (fresh blocks have ref_cnt == 0 and last_used == 0,
            # making them the preferred victims). Reserving first means no
            # eviction happens mid-store.
            while len(self._blocks) + needed > self.max_blocks:
                try:
                    self._evict_one()
                except RuntimeError:
                    # Pool is saturated by pinned/retained blocks; skip
                    # caching rather than fail the encode.
                    return None

            off = 0
            while off < S:
                n = min(B, S - off)
                chunk_ids = ids[start + off : start + off + n]
                blk = self._alloc_block()
                # Pin immediately as well: belt-and-suspenders against any
                # eviction path that could still run during this loop.
                blk.ref_cnt += 1
                blk.length = n
                blk.token_ids = tuple(chunk_ids)
                k_stack = torch.stack(
                    [kl[off : off + n] for kl in keys_list], dim=0
                )
                v_stack = torch.stack(
                    [vl[off : off + n] for vl in values_list], dim=0
                )
                blk.keys[:, :n] = k_stack  # type: ignore[index]
                blk.values[:, :n] = v_stack  # type: ignore[index]
                blk.hidden[:n] = hidden[off : off + n]  # type: ignore[index]
                if n == B:
                    blk.block_hash = hash_block_tokens(parent_hash, chunk_ids)
                    # Keep the first registration on a (verified-identical)
                    # hash collision; this block stays valid for this seq.
                    self._hash_to_block.setdefault(blk.block_hash, blk)
                    parent_hash = blk.block_hash
                seq_blocks.append(blk)
                off += n
        finally:
            self.release_blocks(prefix_blocks)

        seq = EncoderSequence(tuple(int(t) for t in ids), seq_blocks)
        self._tick += 1
        seq.last_used = self._tick
        # New blocks were pinned at allocation above; only the shared prefix
        # blocks still need their sequence reference here.
        for blk in prefix_blocks:
            blk.ref_cnt += 1
            blk.last_used = self._tick
        # Identical ids stored twice (e.g. duplicated within one batch)
        # replace the old entry rather than leaking its references.
        old = self._seqs.get(seq.ids)
        if old is not None:
            self._release_sequence(old)
        self._seqs[seq.ids] = seq
        self._evict_sequences_if_needed()
        return seq

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    @staticmethod
    def gather_hidden(blocks: Sequence[EncoderCacheBlock]) -> torch.Tensor:
        """Concatenate post-norm hidden states ``[total_len, hidden]``."""
        return torch.cat([b.hidden[: b.length] for b in blocks], dim=0)

    def retain_blocks(self, blocks: Sequence[EncoderCacheBlock]) -> None:
        """Pin blocks against eviction (e.g. across a multi-item encode)."""
        for blk in blocks:
            blk.ref_cnt += 1

    def release_blocks(self, blocks: Sequence[EncoderCacheBlock]) -> None:
        for blk in blocks:
            blk.ref_cnt -= 1

    # ------------------------------------------------------------------
    # Eviction / lifecycle
    # ------------------------------------------------------------------
    def _touch_sequence(self, seq: EncoderSequence) -> None:
        self._tick += 1
        seq.last_used = self._tick
        for blk in seq.blocks:
            blk.last_used = self._tick

    def _alloc_block(self) -> EncoderCacheBlock:
        assert self._keys_buf is not None
        while len(self._blocks) >= self.max_blocks:
            self._evict_one()
        if self._free_ids:
            block_id = self._free_ids.pop()
        else:
            block_id = self._next_block_id
            self._next_block_id += 1
        blk = EncoderCacheBlock(block_id)
        blk.bind(self._keys_buf, self._values_buf, self._hidden_buf)  # type: ignore[arg-type]
        self._blocks[block_id] = blk
        return blk

    def _free_block(self, blk: EncoderCacheBlock) -> None:
        if blk.block_hash is not None and self._hash_to_block.get(blk.block_hash) is blk:
            del self._hash_to_block[blk.block_hash]
        blk.release_tensors()
        blk.token_ids = ()
        blk.block_hash = None
        blk.length = 0
        blk.ref_cnt = 0
        del self._blocks[blk.block_id]
        self._free_ids.append(blk.block_id)

    def _evict_one(self) -> None:
        """Free one block worth of memory.

        Prefers unreferenced blocks (pure prefix cache, LRU first); if
        every block is referenced, evicts the LRU sequence instead, which
        releases its blocks for a subsequent call.
        """
        orphan = min(
            (b for b in self._blocks.values() if b.ref_cnt == 0),
            key=lambda b: b.last_used,
            default=None,
        )
        if orphan is not None:
            self._free_block(orphan)
            return
        if self._seqs:
            seq = min(self._seqs.values(), key=lambda s: s.last_used)
            self._release_sequence(seq)
            return
        raise RuntimeError("encoder cache exhausted with no evictable entries")

    def _release_sequence(self, seq: EncoderSequence) -> None:
        self._seqs.pop(seq.ids, None)
        for blk in seq.blocks:
            blk.ref_cnt -= 1

    def _evict_sequences_if_needed(self) -> None:
        while len(self._seqs) > self.max_states:
            seq = min(self._seqs.values(), key=lambda s: s.last_used)
            self._release_sequence(seq)

    def clear(self) -> None:
        for seq in list(self._seqs.values()):
            self._release_sequence(seq)
        for blk in list(self._blocks.values()):
            self._free_block(blk)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def num_sequences(self) -> int:
        return len(self._seqs)

    @property
    def num_blocks(self) -> int:
        return len(self._blocks)
