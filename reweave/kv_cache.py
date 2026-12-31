import torch
import torch.nn.functional as F


class DecoderKVCache:
    def __init__(
        self,
        batch_size: int,
        num_layers: int,
        max_seq_len: int,
        max_output_tokens: int,
        num_key_value_heads: int,
        head_dim: int,
        device: torch.device,
    ):

        self.key_cache: torch.Tensor = torch.zeros(
            (
                num_layers,
                batch_size,
                max_seq_len + max_output_tokens,
                num_key_value_heads,
                head_dim,
            ),
            device=device,
            dtype=torch.bfloat16,
        )
        self.value_cache: torch.Tensor = torch.zeros_like(self.key_cache)

        self.kv_seqlens = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self.batch_size = batch_size

    def reset_kv_cache_pointers(self):
        self.kv_seqlens.zero_()
        self.key_cache.zero_()
        self.value_cache.zero_()

    def extend_cache_size(self, extension_size: int):
        # new size: (num_layers, batch_size, former_size + extension_size, num_key_value_heads, head_dim)
        self.key_cache = F.pad(self.key_cache, (0, 0, 0, 0, 0, extension_size, 0, 0, 0, 0), value=0)
        self.value_cache = F.pad(self.value_cache, (0, 0, 0, 0, 0, extension_size, 0, 0, 0, 0), value=0)

    @staticmethod
    @torch.compiler.disable
    def prefill_update(
        key_states: torch.Tensor,  # (total_toks, num_key_value_heads, head_dim)
        value_states: torch.Tensor,
        decoder_batch_seqlens: torch.Tensor,  # (batch_size,)
        key_cache_view: torch.Tensor,
        value_cache_view: torch.Tensor,
        seqlens_kv_view: torch.Tensor,
        cu_seqlens_cpu: torch.Tensor,
    ):
        """
        Prefill the key and value cache with the key_states and value_states.
        """

        for idx in range(len(decoder_batch_seqlens)):
            seqlen_new_i = decoder_batch_seqlens[idx]
            start = cu_seqlens_cpu[idx]
            end = cu_seqlens_cpu[idx + 1]

            key_cache_view[idx, :seqlen_new_i] = key_states[start:end]
            value_cache_view[idx, :seqlen_new_i] = value_states[start:end]

            seqlens_kv_view[idx] = seqlen_new_i  # update kv seqlen. as prefill stage we can just set.

    def iterative_pos_increment(self):
        self.kv_seqlens += 1


class MemoryCrossAttnKVCache:
    def __init__(
        self,
        encoder_batch_size: int,
        num_layers: int,
        max_seq_len: int,
        num_key_value_heads: int,
        head_dim: int,
        device: torch.device,
    ):

        self.key_cache: torch.Tensor = torch.zeros(
            (
                num_layers,
                encoder_batch_size,
                max_seq_len,
                num_key_value_heads,
                head_dim,
            ),
            device=device,
            dtype=torch.bfloat16,
        )

        self.value_cache: torch.Tensor = torch.zeros_like(self.key_cache)

        self.kv_seqlens = torch.zeros(encoder_batch_size, device=device, dtype=torch.int32)
        self.encoder_batch_size = encoder_batch_size
        self.is_initialized = False

    def reset_kv_cache_pointers(self):
        self.is_initialized = False
        self.kv_seqlens.zero_()
        self.key_cache.zero_()
        self.value_cache.zero_()

    @staticmethod
    @torch.compiler.disable
    def set_layer_cache(
        cross_key_states: torch.Tensor,
        cross_value_states: torch.Tensor,
        encoder_batch_seqlens: torch.Tensor,  # (batch_size_adjusted,) Note: with empty encoder seqlen at idx = 0.
        cross_key_cache_view: torch.Tensor,
        cross_value_cache_view: torch.Tensor,
        cross_seqlens_kv_view: torch.Tensor,
        encoder_cu_seqlens_cpu: torch.Tensor,
    ):
        """
        Set the cross key and value cache with the cross_key_states and cross_value_states.
        """

        for idx in range(len(encoder_batch_seqlens)):
            seqlen = encoder_batch_seqlens[idx]
            start = encoder_cu_seqlens_cpu[idx]
            end = encoder_cu_seqlens_cpu[idx + 1]

            cross_key_cache_view[idx, :seqlen] = cross_key_states[start:end]
            cross_value_cache_view[idx, :seqlen] = cross_value_states[start:end]

            cross_seqlens_kv_view[idx] = seqlen  # set kv seqlen.
