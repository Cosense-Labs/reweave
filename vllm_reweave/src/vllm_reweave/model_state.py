# SPDX-License-Identifier: Apache-2.0
"""ModelState for Reweave encoder-decoder serving.

Extends ``EncoderDecoderModelState`` to additionally provide, per step:

* ``assistant_start``: per-request local position of the last
  ``<|im_start|>assistant`` marker (needed for the group1/group2 split and
  cross-attention RoPE offsets). Computed once per request at prefill and
  cached by request id; stored in a persistent buffer so CUDA-graph capture
  sees a stable address.
* ``dec_seq_lens`` / ``query_start_loc``: persistent ``InputBatch`` tensors
  forwarded to the model (same buffer objects every step).
* ``has_prefill``: whether this step contains any prefill rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.encoder_decoder import (
    EncoderDecoderModelState,
)
from vllm.v1.worker.gpu.states import RequestState

IM_START_TOKEN_ID = 151644
ASSISTANT_TOKEN_ID = 77091


class ReweaveModelState(EncoderDecoderModelState):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Local position of the last <|im_start|>assistant marker per request,
        # -1 when absent. Sized with slack for cudagraph padding rows.
        self._assistant_start = torch.full(
            (self.max_num_reqs + 64,), -1, dtype=torch.int32, device=self.device
        )
        # request_id -> local marker position
        self._assistant_start_map: dict[str, int] = {}
        # request_id -> (base_offset, list of CPU token-id chunks scanned so
        # far). base_offset is the decoder position of the first scanned
        # token (0 for a prompt that starts at the beginning of the request).
        self._prefill_scan: dict[str, tuple[int, list[np.ndarray]]] = {}
        # request_ids whose encoder inputs the scheduler scheduled this step
        # (filled by prepare_inputs_embeds).
        self._enc_sched_req_ids: set[str] = set()
        # request_ids whose memory encoder outputs were already delivered to
        # the model (normally or via the lazy prefix-hit path).
        self._enc_delivered: set[str] = set()
        # Persistent InputBatch tensor references (stable addresses).
        self._qs_loc = None
        self._seq_lens = None

    # ------------------------------------------------------------------
    def _compute_marker_positions(self, input_batch: InputBatch) -> None:
        """Update ``_assistant_start_map`` for requests whose prompt finished
        prefill during this step."""
        ids = input_batch.input_ids
        qs = input_batch.query_start_loc_np
        n_sched = input_batch.num_scheduled_tokens
        num_computed = input_batch.num_computed_tokens_np
        prefill_len = input_batch.prefill_len_np
        is_prefilling = input_batch.is_prefilling_np

        for i, req_id in enumerate(input_batch.req_ids):
            a, b = int(qs[i]), int(qs[i + 1])
            sched = ids[a:b].cpu().numpy()
            if is_prefilling[i]:
                if req_id in self._prefill_scan:
                    base, chunks = self._prefill_scan[req_id]
                    chunks.append(sched)
                else:
                    base = int(num_computed[i])
                    self._prefill_scan[req_id] = (base, [sched])
                if num_computed[i] + n_sched[i] < prefill_len[i]:
                    continue  # prompt not fully scheduled yet
            if req_id in self._assistant_start_map:
                continue
            if req_id in self._prefill_scan:
                base, chunks = self._prefill_scan.pop(req_id)
                sched = np.concatenate(chunks)
            elif is_prefilling[i]:
                # Prompt finished prefill in a single chunk.
                base = int(num_computed[i])
            else:
                # Pure decode token for a request we never saw prefill for;
                # leave the marker unset (-1 => all tokens group 2).
                continue
            m = _last_marker_pos(sched)
            # marker pos is relative to the start of the scanned tokens;
            # add the decoder position of the first scanned token.
            self._assistant_start_map[req_id] = int(m) + base

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ):
        self._enc_sched_req_ids = set(scheduled_encoder_inputs.keys())
        return super().prepare_inputs_embeds(
            scheduled_encoder_inputs, input_batch, req_states
        )

    def _encode_request_memory(
        self, req_id: str, mm_features: list
    ) -> list[torch.Tensor]:
        """Run the memory encoder for one request outside the scheduler's
        encoder-input path (used when decoder prefix caching made
        ``num_computed_tokens > 0`` on the request's first step, which makes
        the stock scheduler skip encoder scheduling entirely)."""
        _, mm_kwargs = self.encoder_runner.prepare_mm_inputs(
            {req_id: list(range(len(mm_features)))}
        )
        import os
        debug = bool(os.environ.get("REWEAVE_DEBUG"))
        if debug:
            info = [
                (
                    getattr(f, "modality", "?"),
                    str(getattr(f, "identifier", "?"))[:12],
                    getattr(f, "data", None) is not None,
                    getattr(f, "identifier", "?")
                    in self.encoder_cache.encoder_outputs,
                )
                for f in mm_features
            ]
            print(
                f"[reweave-ms] lazy encode {req_id[:20]} "
                f"mm_kwargs={len(mm_kwargs)} feats={info} "
                f"enc_out_keys={len(self.encoder_cache.encoder_outputs)}",
                flush=True,
            )
        if not mm_kwargs:
            return []
        with self.encoder_runner.timed_encoder_operation([req_id]):
            return self.encoder_runner.execute_mm_encoder(mm_kwargs)

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)

        # ---- encoder outputs for prefix-cache-hit requests ----
        # The stock encoder-decoder scheduler only schedules encoder inputs
        # while num_computed_tokens == 0. A decoder prefix-cache hit makes the
        # request's first step start with num_computed_tokens > 0, so the
        # encoder would never run and the cross-attention KV would never be
        # populated. Run the encoder here instead; the encoder's own
        # incremental cache still dedupes repeated/extended memories.
        base_outputs = model_inputs.get("encoder_outputs") or []
        scheduled = self._enc_sched_req_ids
        self._enc_sched_req_ids = set()

        merged: list[torch.Tensor] = []
        enc_rows: list[int] = []
        enc_manual: list[bool] = []
        normal_iter = iter(base_outputs)
        num_reqs = min(input_batch.num_reqs, len(input_batch.req_ids))
        num_computed = input_batch.num_computed_tokens_np
        import os
        debug = bool(os.environ.get("REWEAVE_DEBUG"))
        for row in range(num_reqs):
            req_id = input_batch.req_ids[row]
            feats = self.encoder_cache.mm_features.get(req_id)
            if debug and feats is not None:
                print(
                    f"[reweave-ms] row={row} req={req_id[:20]} "
                    f"nc={num_computed[row]} feats={len(feats)} "
                    f"scheduled={req_id in scheduled} "
                    f"delivered={req_id in self._enc_delivered} "
                    f"base_outs={len(base_outputs)}",
                    flush=True,
                )
            if not feats or req_id in self._enc_delivered:
                continue
            if req_id in scheduled:
                try:
                    merged.append(next(normal_iter))
                except StopIteration:
                    pass
                enc_rows.append(row)
                enc_manual.append(bool(num_computed[row] > 0))
                self._enc_delivered.add(req_id)
                continue
            outs = self._encode_request_memory(req_id, feats)
            for _ in outs:
                enc_rows.append(row)
                # num_computed > 0 => the stock CrossAttentionBuilder zeroed
                # this row's encoder_seq_lens, so no paged-KV write happens;
                # the model writes it manually instead.
                enc_manual.append(bool(num_computed[row] > 0))
            merged.extend(outs)
            self._enc_delivered.add(req_id)
        leftover = list(normal_iter)
        if leftover:
            # Scheduled encoder outputs with no matching request row; keep
            # them appended so ordering is not silently dropped.
            merged.extend(leftover)
        model_inputs["encoder_outputs"] = merged

        # Stash persistent tensor refs (same objects every step).
        self._qs_loc = input_batch.query_start_loc
        self._seq_lens = input_batch.seq_lens

        self._compute_marker_positions(input_batch)

        n = input_batch.num_reqs_after_padding
        buf = self._assistant_start[:n]
        arr = np.full(n, -1, dtype=np.int32)
        for i, req_id in enumerate(input_batch.req_ids[:n]):
            arr[i] = self._assistant_start_map.get(req_id, -1)
        buf.copy_(torch.from_numpy(arr).to(self.device, non_blocking=True))

        model_inputs["reweave_ctx"] = {
            "assistant_start": self._assistant_start,
            "dec_seq_lens": self._seq_lens,
            "query_start_loc": self._qs_loc,
            "has_prefill": bool(input_batch.has_prefill),
            # Per encoder_outputs item: request row index and whether the
            # stock cross-attention KV write was skipped for it (decoder
            # prefix-cache hit => num_computed_tokens > 0 on first step).
            "enc_rows": enc_rows,
            "enc_manual": enc_manual,
        }
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        model_inputs["reweave_ctx"] = {
            "assistant_start": self._assistant_start,
            "dec_seq_lens": self._seq_lens,
            "query_start_loc": self._qs_loc,
            "has_prefill": False,
        }
        return model_inputs

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        self._assistant_start_map.pop(new_req_data.req_id, None)
        self._prefill_scan.pop(new_req_data.req_id, None)
        self._enc_delivered.discard(new_req_data.req_id)

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self._assistant_start_map.pop(req_id, None)
        self._prefill_scan.pop(req_id, None)
        self._enc_delivered.discard(req_id)


def _last_marker_pos(token_ids: np.ndarray) -> int:
    """Index of the last <|im_start|> in the last <|im_start|>assistant
    pattern, or -1. Mirrors
    ``reweave.generate.get_last_assistant_turn_start_pos_packed_fast``."""
    if token_ids.size < 2:
        return -1
    t = token_ids[:-1]
    n = token_ids[1:]
    hits = np.nonzero((t == IM_START_TOKEN_ID) & (n == ASSISTANT_TOKEN_ID))[0]
    if hits.size == 0:
        return -1
    return int(hits[-1])
