import json
import math
import queue
import random
import threading
from typing import List

import numpy as np
import polars as pl
import torch
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from .generate import (
    _apply_chat_template_batch,
    _get_cross_repad_args_packed,
    _unpad_tokenizer_output_args,
    get_last_assistant_turn_start_pos_packed_fast,
    tokenize_encoder_context,
)

PAD_ID = 0
IGNORE = -100


class DynamicBatchSampler:
    def __init__(
        self,
        buckets: list[int],
        batch_size_per_bucket: dict[int, int],
        bucket_sampler_probs: dict[int, float],
        bucket_dfs: dict[int, list[pl.DataFrame]],
        static_random_seed: int | None = None,  # For val dataloader
    ):

        self.buckets = buckets
        self.batch_size_per_bucket = batch_size_per_bucket

        assert abs(sum(bucket_sampler_probs.values()) - 1.0) < 1e-6, "Bucket sampler probabilities must sum to 1"

        self.bucket_sampler_probs = bucket_sampler_probs

        self.bucket_datasets_paraquet: dict[int, list[tuple[pl.DataFrame, int]]] = {
            bucket: [(df, df.height) for df in bucket_dfs[bucket]] for bucket in self.buckets
        }

        # Expose iteration state so it can be saved/restored
        self.bucket_ds_idx = {}
        self.bucket_ds_order = {}
        self.bucket_ds_lens = {}
        self.static_random_seed = static_random_seed
        self._rng_seed = None
        self._resume_state = None

    def __len__(self):
        """Rough upper bound (used by DataLoader for progress bars)."""
        total = 0
        for bucket, content in self.bucket_datasets_paraquet.items():
            total_samples = sum(length for _, length in content)
            total += math.ceil(total_samples / self.batch_size_per_bucket[bucket])  # it is math ceil because i included partial batches.
        return total

    def state_dict(self) -> dict:
        """Call this mid-training to snapshot sampler position."""
        if not self.bucket_ds_idx:
            return {}

        return {
            "rng_seed": self._rng_seed,
            "bucket_ds_idx": {b: idx.tolist() for b, idx in self.bucket_ds_idx.items()},
        }

    def load_state_dict(self, state: dict):
        """Call before __iter__ to resume from a checkpoint."""
        self._resume_state = state

    def _init_bucket_state(self, rng, resume):
        """Build per-bucket lengths, shuffled orders, and cursors (restored from resume if present)."""

        resume_bucket_idx = resume.get("bucket_ds_idx", {}) if resume else {}
        for bucket, content in self.bucket_datasets_paraquet.items():
            ds_lens = np.array([height for _, height in content])

            self.bucket_ds_lens[bucket] = ds_lens
            self.bucket_ds_order[bucket] = [rng.permutation(n) for n in ds_lens]
            if bucket in resume_bucket_idx and len(resume_bucket_idx[bucket]) == len(ds_lens):
                self.bucket_ds_idx[bucket] = np.array(resume_bucket_idx[bucket])
            else:
                self.bucket_ds_idx[bucket] = np.zeros_like(ds_lens)

    def _has_remaining(self, bucket):
        return bool(np.any(self.bucket_ds_idx[bucket] < self.bucket_ds_lens[bucket]))

    def __iter__(self):
        resume = self._resume_state

        # Seed priority: static (val loader) > resume > fresh random.
        if self.static_random_seed is not None:
            self._rng_seed = self.static_random_seed
        elif resume:
            self._rng_seed = resume["rng_seed"]
        else:
            self._rng_seed = random.randint(0, 1_000_000)

        rng = np.random.default_rng(self._rng_seed)
        py_rng = random.Random(self._rng_seed)

        self._init_bucket_state(rng, resume)
        self._resume_state = None  # Next epoch starts fresh.

        active = [b for b in self.buckets if self._has_remaining(b)]

        while active:
            # random.choices normalizes weights, so no renormalization is needed
            # as buckets drop out.
            weights = [self.bucket_sampler_probs[b] for b in active]
            bucket = py_rng.choices(active, weights=weights, k=1)[0]

            batch_indices_per_ds, self.bucket_ds_idx[bucket] = self.get_bucket_batch_indices(
                self.bucket_ds_order[bucket],
                self.bucket_ds_idx[bucket],
                self.bucket_ds_lens[bucket],
                self.batch_size_per_bucket[bucket],
                rng,
            )

            # No batch returned or bucket now drained -> stop sampling from it.
            if batch_indices_per_ds is None or not self._has_remaining(bucket):
                active.remove(bucket)

            if batch_indices_per_ds is not None:
                yield bucket, batch_indices_per_ds

    def get_bucket_batch_indices(self, ds_order, ds_idx, ds_lens, batch_size, rng: np.random.Generator):

        num_of_ds = len(ds_lens)
        available = ds_lens - ds_idx  # rows left in each dataset

        if not np.any(available > 0):
            return None, ds_idx

        final_counts = np.zeros(num_of_ds, dtype=int)
        remaining = batch_size

        while remaining > 0:
            # datasets that still have rows not yet reserved
            active = np.where(final_counts < available)[0]
            if len(active) == 0:
                break  # everything exhausted

            base, extra = divmod(remaining, len(active))

            # even split, leftover goes +1 to a few datasets
            alloc = np.full(len(active), base, dtype=int)
            if extra > 0:
                lucky = rng.choice(len(active), size=extra, replace=False)
                alloc[lucky] += 1

            # cap by what each dataset actually has left
            cap = available[active] - final_counts[active]
            take = np.minimum(alloc, cap)

            final_counts[active] += take
            remaining -= take.sum()

        # 3. Extract slices using direct Numpy slicing
        batch_indices_across_ds = []
        for i in range(num_of_ds):
            if final_counts[i] > 0:
                start = ds_idx[i]
                end = start + final_counts[i]
                batch_indices_across_ds.append(ds_order[i][start:end])
                ds_idx[i] = end
            else:
                batch_indices_across_ds.append(np.array([], dtype=int))

        return batch_indices_across_ds, ds_idx


class ThreadedDataLoader:
    def __init__(self, sampler, tokenizer, prefetch_factor: int = 4, device: str = "cuda"):
        self.sampler: DynamicBatchSampler = sampler
        self.tokenizer: TokenizersBackend = tokenizer
        self.prefetch_factor: int = prefetch_factor
        self.device: torch.device | str = device

    def fetch_batch(self, batch_meta) -> list[tuple[list[dict[str, str]], str | None, list[dict] | None]] | None:
        # batch_meta is the tuple: (bucket, batch_indices_per_ds)
        bucket, batch_indices_per_ds = batch_meta
        ds_list = self.sampler.bucket_datasets_paraquet[bucket]

        batch_parts: list[tuple[list[dict[str, str]], str | None, list[dict] | None]] = []

        for ds, indices in zip(ds_list, batch_indices_per_ds):
            if len(indices) == 0:
                continue

            df = ds[0]

            tools_column = pl.col("tools") if "tools" in df.columns else pl.lit(None).alias("tools")
            part_ds = df.select("conversations", "context", tools_column)[indices]
            for conversation, context, tools in part_ds.rows():
                if tools is not None:
                    tools = [json.loads(tool) if isinstance(tool, str) else tool for tool in tools]
                batch_parts.append((conversation, context, tools))

        return batch_parts or None

    @staticmethod
    def _train_unpad_tokenizer_output_args(
        tokenizer: TokenizersBackend,
        conversations: tuple[list[dict[str, str]], ...],
        tools_batch: tuple[list[dict] | None, ...],
        device="cpu",
    ):

        batch_size = len(conversations)
        batch_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        input_ids_tensor_list = []
        target_ids_tensor_list = []

        tokenizer_outputs = _apply_chat_template_batch(
            tokenizer,
            conversations,
            tools_batch=tools_batch,
            add_generation_prompt=False,  # Because this is training and they already have the last assistant response.
            return_assistant_tokens_mask=False,
            return_dict=True,
            padding=False,
            tokenize=True,
        )
        for i, tokenizer_output in enumerate(tokenizer_outputs):
            _output = tokenizer_output["input_ids"]
            # Because ChatML templates append "\n" after every <|im_end|>, including the last one,
            # to remove the "\n" we do [:-2] instead of [:-1] for decoder input
            input_ids_tensor_list.append(torch.tensor(_output[:-2], dtype=torch.long, device=device))
            target_ids_tensor_list.append(torch.tensor(_output[1:-1], dtype=torch.long, device=device))
            batch_seqlens[i] = len(input_ids_tensor_list[i])

        input_ids_tensor = torch.cat(input_ids_tensor_list, dim=0)
        target_ids_tensor = torch.cat(target_ids_tensor_list, dim=0)

        last_assistant_turn_start_pos = get_last_assistant_turn_start_pos_packed_fast(
            input_ids_tensor,
            batch_seqlens,
        )

        # Start conditioning on the <think> token, which is 3 tokens after the last assistant turn start.
        train_start_pos = last_assistant_turn_start_pos + 3

        targets_start_pos = train_start_pos - 1  # Because targets was shifted forward by 1 for all before we packed them.

        target_ignore_mask = torch.arange(batch_seqlens.sum().item(), device=device) < torch.repeat_interleave(
            targets_start_pos,
            batch_seqlens,
        )

        target_ids_tensor.masked_fill_(target_ignore_mask, IGNORE)

        cross_repad_args = _get_cross_repad_args_packed(
            batch_seqlens,
            last_assistant_turn_start_pos,
            device=device,
        )

        # calculate cu_seqlens and max_seqlen normally.
        cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        cu_seqlens[1:] = torch.cumsum(batch_seqlens, dim=0)
        unpad_args = {
            "batch_seqlens": batch_seqlens.pin_memory(),
            "cu_seqlens": cu_seqlens.pin_memory(),
            "max_seqlen": batch_seqlens.max().item(),
            "cu_seqlens_cpu": cu_seqlens.cpu(),
        }

        return input_ids_tensor.pin_memory(), target_ids_tensor.pin_memory(), unpad_args, cross_repad_args

    @staticmethod
    def collate_batch(
        batch_tuple: List[tuple[List[dict[str, str]], str | None, list[dict] | None]],
        tokenizer,
    ) -> dict:
        """Runs in background thread — convert & pad, then pin for fast H2D copy."""
        conversations, contexts, tools = zip(*batch_tuple)
        batch_size = len(conversations)

        decoder_packed_input, decoder_packed_targets, decoder_unpad_args, cross_repad_args = (
            ThreadedDataLoader._train_unpad_tokenizer_output_args(
                tokenizer,
                conversations,
                tools,
                device="cpu",
            )
        )

        encoder_context_tokenized = tokenize_encoder_context(tokenizer, contexts)
        encoder_packed_input, encoder_unpad_args = _unpad_tokenizer_output_args(
            batch_size + 1,
            encoder_context_tokenized,
            device="cpu",
        )

        # Pin memory of unpad args dict.
        encoder_unpad_args = {
            k: v.pin_memory() if isinstance(v, torch.Tensor) and "cpu" not in k else v for k, v in encoder_unpad_args.items()
        }
        cross_repad_args = {k: v.pin_memory() if isinstance(v, torch.Tensor) else v for k, v in cross_repad_args.items()}

        return {
            "encoder_input_ids": encoder_packed_input.pin_memory(),
            "decoder_input_ids": decoder_packed_input,  # already pinned
            "decoder_targets": decoder_packed_targets,  # already pinned
            "encoder_unpad_args": encoder_unpad_args,
            "decoder_unpad_args": decoder_unpad_args,
            "cross_repad_args": cross_repad_args,
        }

    def __iter__(self):
        q = queue.Queue(maxsize=self.prefetch_factor)
        sentinel = object()

        def worker():
            try:
                for batch_meta in self.sampler:
                    batch_tuple: list[tuple[list[dict[str, str]], str | None, list[dict] | None]] | None = self.fetch_batch(batch_meta)

                    if batch_tuple is None:
                        continue

                    # Tensor conversion happens here in background
                    tensors_dict = ThreadedDataLoader.collate_batch(
                        batch_tuple,
                        self.tokenizer,
                    )
                    q.put(tensors_dict)

            except Exception as e:
                q.put(e)
            finally:
                q.put(sentinel)

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        while True:
            item: dict[str, torch.Tensor | dict] = q.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item

            # Non-blocking async GPU transfer (overlaps with forward pass)
            for k, v in item.items():
                if isinstance(v, torch.Tensor):
                    item[k] = v.to(self.device, non_blocking=True)
                elif isinstance(v, dict):
                    item[k] = {
                        dict_key: dict_value.to(self.device, non_blocking=True)
                        if isinstance(dict_value, torch.Tensor) and "cpu" not in dict_key
                        else dict_value
                        for dict_key, dict_value in v.items()
                    }
            yield item

        t.join()

    def __len__(self):
        return len(self.sampler)
