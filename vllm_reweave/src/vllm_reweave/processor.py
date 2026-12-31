# SPDX-License-Identifier: Apache-2.0
"""Multimodal processor plumbing for the Reweave ``memory_layer`` modality.

Users pass the memory text inside ``multi_modal_data`` as
``{"memory_layer": "..."}`` (or a single-element list). The processor
tokenizes it with the ``<|im_start|>memory_layer\\n...<|im_end|>`` wrapper,
exactly like ``reweave.generate.tokenize_encoder_context``, and exposes the
flat token ids + per-item lengths to ``embed_multimodal``.

The memory tokens never appear in the decoder prompt: the encoder-side
prompt is a single dummy token which the prompt update replaces with
``len(ids)`` placeholder positions. Those placeholders only exist to give
the encoder-decoder machinery the correct per-request encoder length
(``encoder_seq_lens``); the real token ids travel through ``mm_kwargs``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from transformers import BatchFeature

from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import (
    ModalityData,
    ModalityDataItems,
    MultiModalDataParser,
    MultiModalDataItems,
    ProcessorBatchItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseProcessingInfo,
    EncDecMultiModalProcessor,
    PromptReplacement,
    PromptUpdate,
)
from vllm.multimodal.processing.processor import HFMultiModalInputs

MEMORY_MODALITY = "memory_layer"

MEMORY_WRAPPER_PREFIX = "<|im_start|>memory_layer\n"
MEMORY_WRAPPER_SUFFIX = "<|im_end|>"


def wrap_memory_text(text: str | None) -> str:
    return f"{MEMORY_WRAPPER_PREFIX}{text or ''}{MEMORY_WRAPPER_SUFFIX}"


class MemoryLayerItems(ProcessorBatchItems[str]):
    """Raw memory strings; all real work happens in the processor."""

    def get_processor_data(self) -> Mapping[str, object]:
        return {}

    def get_passthrough_data(self) -> Mapping[str, object]:
        # Non-empty sentinel: forces BaseMultiModalProcessor to skip the
        # mm-processor cache path, which cannot handle modalities whose
        # fields are produced outside an HF processor (all-cache-hit
        # requests yield an empty BatchFeature and crash
        # _get_mm_fields_config).
        return {"memory_layer_passthrough": True}


class ReweaveMultiModalDataParser(MultiModalDataParser):
    """Stock parser plus a ``memory_layer`` subparser for raw strings."""

    def _parse_memory_layer_data(
        self, data: ModalityData[Any]
    ) -> ModalityDataItems[Any, Any] | None:
        if data is None:
            return None
        if isinstance(data, str):
            items = [data]
        elif isinstance(data, (list, tuple)):
            # None entries become "" (matches training's `context or ''`).
            items = ["" if t is None else str(t) for t in data]
        else:
            items = ["" if data is None else str(data)]
        return MemoryLayerItems(items, modality=MEMORY_MODALITY)

    def _get_subparsers(self):
        subparsers = dict(super()._get_subparsers())
        subparsers[MEMORY_MODALITY] = self._parse_memory_layer_data
        return subparsers


class ReweaveMultiModalProcessor(EncDecMultiModalProcessor):
    """EncDec processor feeding memory text to the Reweave encoder."""

    skip_decoder_start_token = True

    def create_encoder_prompt(
        self,
        prompt: list[int],
        mm_items: MultiModalDataItems,
    ) -> list[int]:
        # Dummy encoder prompt; the prompt update expands the single
        # placeholder into ``len(memory_ids)`` positions.
        return [0]

    def _tokenize_memories(
        self, mm_items: MultiModalDataItems
    ) -> list[list[int]]:
        items = mm_items[MEMORY_MODALITY]
        texts = [str(t) for t in items.get_all()]
        tokenizer = self.info.get_tokenizer()
        wrapped = [wrap_memory_text(t) for t in texts]
        enc = tokenizer(
            wrapped, add_special_tokens=False, padding=False, return_tensors=None
        )
        return enc["input_ids"]

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        import os

        if os.environ.get("REWEAVE_DEBUG"):
            print(f"[proc] _get_hf_mm_inputs keys={list(mm_items.keys())}")
        if MEMORY_MODALITY not in mm_items:
            return HFMultiModalInputs(hf_data={}, hf_kwargs={}, passthrough_data={})

        all_ids = self._tokenize_memories(mm_items)
        lens = torch.tensor([len(x) for x in all_ids], dtype=torch.int64)
        flat = (
            torch.tensor([t for ids in all_ids for t in ids], dtype=torch.int64)
            if all_ids
            else torch.empty(0, dtype=torch.int64)
        )
        return HFMultiModalInputs(
            hf_data={},
            hf_kwargs={},
            passthrough_data={
                "memory_input_ids": flat,
                "memory_seq_lens": lens,
            },
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        import os

        if os.environ.get("REWEAVE_DEBUG"):
            print(f"[proc] _get_mm_fields_config keys={list(hf_inputs.keys())}")
        return {
            "memory_input_ids": MultiModalFieldConfig.flat_from_sizes(
                MEMORY_MODALITY, hf_inputs["memory_seq_lens"].cpu()
            ),
            "memory_seq_lens": MultiModalFieldConfig.batched(MEMORY_MODALITY),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs,
    ) -> Sequence[PromptUpdate]:
        if MEMORY_MODALITY not in mm_items:
            return []
        all_ids = self._tokenize_memories(mm_items)

        def _replacement(item_idx: int) -> list[int]:
            return [0] * len(all_ids[item_idx])

        return [
            PromptReplacement(
                modality=MEMORY_MODALITY,
                target=[0],
                replacement=_replacement,
            )
        ]


class ReweaveMultiModalProcessorInfo(BaseProcessingInfo):
    """Processing info; all real work lives in the processor."""

    @property
    def skip_prompt_length_check(self) -> bool:
        return True

    def get_data_parser(self) -> MultiModalDataParser:
        return ReweaveMultiModalDataParser(
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {MEMORY_MODALITY: 1}


class ReweaveDummyInputsBuilder(BaseDummyInputsBuilder):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return ""

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            MEMORY_MODALITY: ["dummy memory context"]
            * mm_counts.get(MEMORY_MODALITY, 0)
        }
