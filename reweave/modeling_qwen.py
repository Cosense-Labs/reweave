import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen3ModelConfig
from .decoder import DecoderLayer
from .kv_cache import DecoderKVCache
from .norm import RMSNormWrapper
from .outputs import LMOutput
from .rope import RotaryEmbedding


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3ModelConfig, device: torch.device):
        super().__init__()
        self.padding_idx = None  # config.pad_token_id
        self.vocab_size = config.vocab_size
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)

        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNormWrapper(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.rotary_emb = RotaryEmbedding(config=config, device=device)

    def link_all_decoder_layers_to_kv_cache(self, decoder_kv_cache: DecoderKVCache):
        for layer_idx, decoder_layer in enumerate(self.layers):
            key_cache_view = decoder_kv_cache.key_cache[layer_idx]
            value_cache_view = decoder_kv_cache.value_cache[layer_idx]
            seqlens_kv_view = decoder_kv_cache.kv_seqlens
            decoder_layer.link_attn_to_kv_cache(key_cache_view, value_cache_view, seqlens_kv_view)

    def unlink_all_decoder_layers_from_kv_cache(self):
        for decoder_layer in self.layers:
            decoder_layer.unlink_attn_from_kv_cache()

    def forward(
        self,
        input_ids: torch.LongTensor,
        iterative_decode_batch: bool = False,  # batch where all query are seqlen of 1 which is the previous predicted token.
        decoder_unpad_args: dict | None = None,
    ) -> LMOutput:

        inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb.get_embedding_cache

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                iterative_decode_batch=iterative_decode_batch,
                position_embeddings=position_embeddings,
                decoder_unpad_args=decoder_unpad_args,
            )

        hidden_states = self.norm(hidden_states)

        # Only compute necessary logits, if we are doing inference then just the last token in the seqlength.
        if not iterative_decode_batch:
            indices = decoder_unpad_args["cu_seqlens"][1:] - 1
            selected_hidden_states = hidden_states[indices]
        else:
            selected_hidden_states = hidden_states[:, -1]

        logits = F.linear(selected_hidden_states, self.embed_tokens.weight)  # LM output Head

        return LMOutput(logits=logits)
