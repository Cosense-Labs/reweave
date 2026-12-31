from dataclasses import dataclass
from typing import Optional


@dataclass
class Qwen3ModelConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    num_key_value_heads: int
    rope_theta: int
    tie_word_embeddings: bool

    attention_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int = 151643
    eos_token_id: int = 151645
    head_dim: int = 128
    initializer_range: float = 0.02
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-06
    rope_scaling = None
    sliding_window = None
    torch_dtype: str = "bfloat16"
    vocab_size: int = 151936


@dataclass
class MemoryEncoderConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int  # correspond to num_encoder_layers here.
    rope_theta: int
    head_dim: int = 128
    rms_norm_eps: float = 1e-06


@dataclass
class MemoryCrossDecoderConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int  # correspond to number of cross decoder layers.
    rope_theta: int
    total_base_lm_decoder_layers: int

    cross_decoder_layer_indices: Optional[tuple[int, ...]] = None
    cross_decoder_attn_source_layer_indices: Optional[tuple[int, ...]] = None
    # (source_layer_idx, destination_layer_idx) pairs whose cross_attn.kv_proj weights are tied.
    cross_decoder_kv_tied_pairs: Optional[tuple[tuple[int, int], ...]] = None
    cross_attn_o_proj_init_scale: float = 0.15

    head_dim: int = 128
    rms_norm_eps: float = 1e-06

    def get_cross_decoder_layer_indices(self) -> tuple[int, ...]:
        if self.cross_decoder_layer_indices is None:
            raise ValueError("At least one cross decoder layer must be specified.")

        indices = tuple(self.cross_decoder_layer_indices)
        if len(indices) != self.num_hidden_layers or len(set(indices)) != len(indices):
            raise ValueError("cross_decoder_layer_indices must contain num_hidden_layers unique entries")
        if indices != tuple(sorted(indices)):
            raise ValueError("cross_decoder_layer_indices must be sorted")
        if indices and (indices[0] < 0 or indices[-1] >= self.total_base_lm_decoder_layers):
            raise ValueError("cross_decoder_layer_indices must be within total_base_lm_decoder_layers")
        return indices

    def get_base_decoder_layer_indices(self) -> tuple[int, ...]:
        cross_layer_index_set = set(self.get_cross_decoder_layer_indices())
        return tuple(layer_idx for layer_idx in range(self.total_base_lm_decoder_layers) if layer_idx not in cross_layer_index_set)

    def get_cross_decoder_attn_source_layer_indices(self) -> tuple[int, ...]:
        layer_indices = self.get_cross_decoder_layer_indices()
        if self.cross_decoder_attn_source_layer_indices is None:
            return layer_indices

        source_indices = tuple(self.cross_decoder_attn_source_layer_indices)
        if len(source_indices) != self.num_hidden_layers:
            raise ValueError("cross_decoder_attn_source_layer_indices must contain num_hidden_layers entries")
        if any(source_idx < 0 or source_idx >= self.total_base_lm_decoder_layers for source_idx in source_indices):
            raise ValueError("cross_decoder_attn_source_layer_indices must be within total_base_lm_decoder_layers")
        return source_indices

    def get_cross_decoder_kv_tied_pairs(self) -> tuple[tuple[int, int], ...]:
        if self.cross_decoder_kv_tied_pairs is None:
            return ()

        cross_layer_index_set = set(self.get_cross_decoder_layer_indices())
        tied_pairs = tuple(self.cross_decoder_kv_tied_pairs)
        destination_indices = {destination_idx for _, destination_idx in tied_pairs}
        if len(destination_indices) != len(tied_pairs):
            raise ValueError("cross_decoder_kv_tied_pairs must not contain duplicate destination layers")
        for source_idx, destination_idx in tied_pairs:
            if (
                source_idx == destination_idx
                or source_idx not in cross_layer_index_set
                or destination_idx not in cross_layer_index_set
                or source_idx in destination_indices
            ):
                raise ValueError("cross_decoder_kv_tied_pairs must contain distinct cross decoder layer indices")
        return tied_pairs


@dataclass
class ReweaveConfig:
    encoder_config: MemoryEncoderConfig
    cross_decoder_config: MemoryCrossDecoderConfig

    base_llm_word_embeddings_tied: bool

    bos_token_id: int = 151643
    eos_token_id: int = 151645
    max_position_embeddings: int = 262144
    torch_dtype: str = "bfloat16"
    vocab_size: int = 151936
