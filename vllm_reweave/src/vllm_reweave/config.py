# SPDX-License-Identifier: Apache-2.0
"""HF config for Reweave models served through vLLM.

The config.json produced by ``convert_checkpoint.py`` uses
``"model_type": "reweave"``. All Reweave-specific fields are stored as
top-level attributes and read with ``getattr`` defaults in the model code,
so older checkpoints without them still load.
"""

from transformers import PretrainedConfig


class ReweaveConfig(PretrainedConfig):
    model_type = "reweave"
    # The memory encoder + cross-attention decoder makes this an
    # encoder-decoder model for scheduling purposes: vLLM must schedule the
    # encoder on every request's first step instead of deduplicating encoder
    # inputs across requests by content hash, because each request needs its
    # own cross-attention KV cache populated.
    is_encoder_decoder = True

    def __init__(self, **kwargs):
        # Standard fields (mirror Qwen3-4B so generic tooling keeps working).
        self.hidden_size = kwargs.pop("hidden_size", 2560)
        self.intermediate_size = kwargs.pop("intermediate_size", 9728)
        self.num_attention_heads = kwargs.pop("num_attention_heads", 32)
        self.num_key_value_heads = kwargs.pop("num_key_value_heads", 8)
        self.num_hidden_layers = kwargs.pop("num_hidden_layers", 36)
        self.head_dim = kwargs.pop("head_dim", 128)
        self.rms_norm_eps = kwargs.pop("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.pop("rope_theta", 5_000_000)
        self.max_position_embeddings = kwargs.pop("max_position_embeddings", 262144)
        self.vocab_size = kwargs.pop("vocab_size", 151936)
        self.bos_token_id = kwargs.pop("bos_token_id", 151643)
        self.eos_token_id = kwargs.pop("eos_token_id", 151645)
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", True)
        self.torch_dtype = kwargs.pop("torch_dtype", "bfloat16")

        # Reweave-specific fields.
        # Number of layers in the memory encoder tower.
        self.num_encoder_layers = kwargs.pop("num_encoder_layers")
        # Total decoder layers (= base decoder layers + cross decoder layers).
        self.total_base_lm_decoder_layers = kwargs.pop("total_base_lm_decoder_layers")
        # Token ids of "<|im_start|>memory_layer\n<|im_end|>" -- the shared
        # empty memory context that group-1 (pre-assistant-turn) queries attend
        # to in every cross-attention layer. Computed by convert_checkpoint.py.
        self.empty_context_token_ids = kwargs.pop(
            "empty_context_token_ids", None
        )
        # Size of the RoPE cos/sin cache. Cross-attention rotary positions go
        # up to encoder_len + decoder_len, so this must exceed the sum of the
        # encoder and decoder context budgets.
        self.rope_cache_size = kwargs.pop("rope_cache_size", 524288)
        # Cap on the number of encoder KV-cache states kept for incremental
        # memory encoding (LRU eviction beyond this).
        self.max_encoder_cache_states = kwargs.pop(
            "max_encoder_cache_states", 64
        )
        # Approximate GPU tensor memory retained by the encoder's LRU.
        self.encoder_cache_bytes = kwargs.pop(
            "encoder_cache_bytes", 6 * 1024**3
        )

        # Interleaved cross-decoder layout, mirroring
        # ``reweave.config.MemoryCrossDecoderConfig``.
        self.cross_decoder_layer_indices = kwargs.pop(
            "cross_decoder_layer_indices", None
        )
        self.cross_decoder_kv_tied_pairs = kwargs.pop(
            "cross_decoder_kv_tied_pairs", None
        )

        super().__init__(**kwargs)
        # Must be instance attributes: PretrainedConfig.__init__ resets the
        # class-level defaults.
        self.is_encoder_decoder = True

    # ------------------------------------------------------------------
    # Cross-decoder layout helpers (mirror reweave.config.MemoryCrossDecoderConfig)
    # ------------------------------------------------------------------
    @property
    def num_cross_decoder_layers(self) -> int:
        return len(set(self.get_cross_decoder_layer_indices()))

    def get_cross_decoder_layer_indices(self) -> tuple[int, ...]:
        if self.cross_decoder_layer_indices is None:
            raise ValueError("cross_decoder_layer_indices must be specified.")

        indices = tuple(int(i) for i in self.cross_decoder_layer_indices)
        total = self.total_base_lm_decoder_layers
        if len(indices) != len(set(indices)):
            raise ValueError(
                "cross_decoder_layer_indices must not contain duplicates"
            )
        if indices != tuple(sorted(indices)):
            raise ValueError("cross_decoder_layer_indices must be sorted")
        if indices and (indices[0] < 0 or indices[-1] >= total):
            raise ValueError(
                "cross_decoder_layer_indices must be within "
                "total_base_lm_decoder_layers"
            )
        return indices

    def get_base_decoder_layer_indices(self) -> tuple[int, ...]:
        cross_layer_index_set = set(self.get_cross_decoder_layer_indices())
        return tuple(
            layer_idx
            for layer_idx in range(self.total_base_lm_decoder_layers)
            if layer_idx not in cross_layer_index_set
        )

    def get_cross_decoder_kv_tied_pairs(self) -> tuple[tuple[int, int], ...]:
        if self.cross_decoder_kv_tied_pairs is None:
            return ()

        cross_layer_index_set = set(self.get_cross_decoder_layer_indices())
        tied_pairs = tuple(
            (int(pair[0]), int(pair[1]))
            for pair in self.cross_decoder_kv_tied_pairs
        )
        destination_indices = {destination_idx for _, destination_idx in tied_pairs}
        if len(destination_indices) != len(tied_pairs):
            raise ValueError(
                "cross_decoder_kv_tied_pairs must not contain duplicate "
                "destination layers"
            )
        for source_idx, destination_idx in tied_pairs:
            if (
                source_idx == destination_idx
                or source_idx not in cross_layer_index_set
                or destination_idx not in cross_layer_index_set
                or source_idx in destination_indices
            ):
                raise ValueError(
                    "cross_decoder_kv_tied_pairs must contain distinct "
                    "cross decoder layer indices"
                )
        return tied_pairs
