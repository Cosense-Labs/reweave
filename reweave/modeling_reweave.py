import os

import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from cut_cross_entropy import linear_cross_entropy
from torch.utils.checkpoint import checkpoint

from .config import ReweaveConfig
from .decoder import DecoderLayer, MemoryCrossDecoderLayer
from .encoder import MemoryEncoderBlock
from .kv_cache import DecoderKVCache, MemoryCrossAttnKVCache
from .lora import LoRAConfig
from .norm import RMSNormWrapper
from .outputs import LMOutput
from .rope import RotaryEmbedding


@torch.compiler.disable
def fused_linear_cross_entropy(
    hidden_states: torch.Tensor,  # (total_toks, dim)
    labels: torch.LongTensor,  # (total_toks,)
    output_weight: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "sum",
) -> torch.Tensor:
    """Compute exact LM loss without materializing the vocabulary logits tensor."""
    return linear_cross_entropy(
        hidden_states,
        output_weight,
        labels,
        ignore_index=ignore_index,
        reduction=reduction,
        impl="cce",
    )


class ReweaveLM(nn.Module):
    def __init__(self, config: ReweaveConfig, device: torch.device):
        super().__init__()

        encoder_config = config.encoder_config
        cross_decoder_config = config.cross_decoder_config

        self.padding_idx = None  # config.pad_token_id
        self.vocab_size = config.vocab_size
        self.base_llm_word_embeddings_tied = config.base_llm_word_embeddings_tied

        self.embed_tokens = nn.Embedding(self.vocab_size, cross_decoder_config.hidden_size, self.padding_idx)

        self.encoder_block: MemoryEncoderBlock = MemoryEncoderBlock(encoder_config, device)

        # Single interleaved decoder stack: position i is a MemoryCrossDecoderLayer
        # when i is a configured cross-decoder layer index, else a plain DecoderLayer.
        self.cross_decoder_layer_indices = cross_decoder_config.get_cross_decoder_layer_indices()
        cross_layer_index_set = frozenset(self.cross_decoder_layer_indices)
        self.layers = nn.ModuleList(
            [
                MemoryCrossDecoderLayer(cross_decoder_config, device)
                if layer_idx in cross_layer_index_set
                else DecoderLayer(cross_decoder_config, device)
                for layer_idx in range(cross_decoder_config.total_base_lm_decoder_layers)
            ]
        )

        # (source, destination) pairs share one kv_proj Parameter and one
        # cross_attn k_norm Parameter (tied, not just copied), so their cached
        # cross-attention K/V are identical and can share KV cache memory.
        for source_idx, destination_idx in cross_decoder_config.get_cross_decoder_kv_tied_pairs():
            self.layers[destination_idx].cross_attn.kv_proj.weight = self.layers[source_idx].cross_attn.kv_proj.weight
            self.layers[destination_idx].cross_attn.k_norm.weight = self.layers[source_idx].cross_attn.k_norm.weight

        self.norm = RMSNormWrapper(
            hidden_size=cross_decoder_config.hidden_size,
            eps=cross_decoder_config.rms_norm_eps,
            device=device,
        )
        self.rotary_emb = RotaryEmbedding(config=cross_decoder_config, device=device)

        self.config = config
        self.device = device

    @torch.no_grad()
    def save_full_model(self, tag: str, checkpoint_dir="reweave_checkpoints"):
        self.merge_and_remove_lora()
        path = os.path.join(checkpoint_dir, f"reweave_full_model_{tag}.pt")
        torch.save(self.state_dict(), path)

    @torch.no_grad()
    def load_full_model(self, path: str, device="cpu"):
        self.load_state_dict(torch.load(path, map_location=device, mmap=True))

    def get_additional_cross_decoder_params(self):
        additional_params_df = []
        total_params = 0
        kv_tied_destination_indices = {
            destination_idx for _, destination_idx in self.config.cross_decoder_config.get_cross_decoder_kv_tied_pairs()
        }
        for layer_idx in self.cross_decoder_layer_indices:
            layer_params_df, layer_total = self.layers[layer_idx].get_additional_cross_decoder_params(
                layer_idx, include_kv_proj_and_norm=layer_idx not in kv_tied_destination_indices
            )
            additional_params_df.append(layer_params_df)
            total_params += layer_total

        additional_params_df = pl.concat(additional_params_df)
        return additional_params_df, total_params

    def initialize_trainable_params(
        self,
        encoder_lora_config: LoRAConfig,
        decoder_lora_config: LoRAConfig,
        cross_dec_lora_config: LoRAConfig,
        device: torch.device,
    ):

        self.encoder_block.initialize_trainable_params(encoder_lora_config, device)
        for layer in self.layers:
            if isinstance(layer, MemoryCrossDecoderLayer):
                layer.initialize_trainable_params(cross_dec_lora_config, device)
            else:
                layer.initialize_trainable_params(decoder_lora_config, device)
        self.norm.weight.requires_grad_(True)

    @torch.no_grad()
    def merge_and_remove_lora(self):
        self.encoder_block.merge_and_remove_lora()
        for layer in self.layers:
            if layer.has_lora_layers:
                layer.merge_and_remove_lora()

    @torch.no_grad()
    def merge_lora_with_base(self):
        self.encoder_block.merge_lora_with_base()
        for layer in self.layers:
            if layer.has_lora_layers:
                layer.merge_lora_with_base()

        torch.cuda.synchronize()  # Will wait for the transfers to cpu.

    @torch.no_grad()
    def unmerge_lora_from_base(self):
        self.encoder_block.unmerge_lora_from_base()
        for layer in self.layers:
            if layer.has_lora_layers:
                layer.unmerge_lora_from_base()

        torch.cuda.synchronize()  # Will wait for the copy from Cpu to GPU.

    @torch.no_grad()
    def get_trainable_state_dict(self):
        state_dict = {}
        state_dict.update(self.encoder_block.get_trainable_state_dict("reweave.encoder_block"))
        kv_tied_destination_indices = {
            destination_idx for _, destination_idx in self.config.cross_decoder_config.get_cross_decoder_kv_tied_pairs()
        }
        for i, layer in enumerate(self.layers):
            if not layer.has_lora_layers:
                continue
            if isinstance(layer, MemoryCrossDecoderLayer):
                state_dict.update(
                    layer.get_trainable_state_dict(
                        f"reweave.layers.{i}",
                        include_kv_proj_and_norm=i not in kv_tied_destination_indices,
                    )
                )
            else:
                state_dict.update(layer.get_trainable_state_dict(f"reweave.layers.{i}"))
        state_dict["reweave.norm.weight"] = self.norm.weight.detach().to(dtype=torch.float32)
        return state_dict

    @torch.no_grad()
    def load_trainable_from_state_dict(self, state_dict: dict):
        self.encoder_block.load_trainable_from_state_dict(state_dict, prefix="reweave.encoder_block")

        kv_tied_destination_indices = {
            destination_idx for _, destination_idx in self.config.cross_decoder_config.get_cross_decoder_kv_tied_pairs()
        }
        for i, layer in enumerate(self.layers):
            if isinstance(layer, MemoryCrossDecoderLayer):
                layer.load_trainable_from_state_dict(
                    state_dict,
                    prefix=f"reweave.layers.{i}",
                    include_kv_proj_and_norm=i not in kv_tied_destination_indices,
                )
            else:
                layer.load_trainable_from_state_dict(state_dict, prefix=f"reweave.layers.{i}")

        self.norm.weight.data.copy_(state_dict["reweave.norm.weight"])

    def link_all_cross_layers_to_cross_cache(self, cross_cache: MemoryCrossAttnKVCache):
        for cross_position, layer_idx in enumerate(self.cross_decoder_layer_indices):
            cross_decoder_layer = self.layers[layer_idx]
            cross_key_cache_view = cross_cache.key_cache[cross_position]
            cross_value_cache_view = cross_cache.value_cache[cross_position]
            cross_seqlens_kv_view = cross_cache.kv_seqlens
            cross_decoder_layer.link_cross_attn_to_cross_cache(
                cross_key_cache_view,
                cross_value_cache_view,
                cross_seqlens_kv_view,
            )

    def link_all_decoder_layers_to_kv_cache(self, decoder_kv_cache: DecoderKVCache):
        for layer_idx, decoder_layer in enumerate(self.layers):
            key_cache_view = decoder_kv_cache.key_cache[layer_idx]
            value_cache_view = decoder_kv_cache.value_cache[layer_idx]
            seqlens_kv_view = decoder_kv_cache.kv_seqlens
            decoder_layer.link_attn_to_kv_cache(
                key_cache_view,
                value_cache_view,
                seqlens_kv_view,
            )

    def unlink_all_cross_layers_from_cross_cache(self):
        for layer_idx in self.cross_decoder_layer_indices:
            self.layers[layer_idx].unlink_cross_attn_from_cross_cache()

    def unlink_all_decoder_layers_from_kv_cache(self):
        for decoder_layer in self.layers:
            decoder_layer.unlink_attn_from_kv_cache()

    def forward(
        self,
        encoder_input_ids: torch.LongTensor | None,
        decoder_input_ids: torch.LongTensor,
        iterative_decode_batch: bool = False,
        encoder_unpad_args: dict | None = None,
        decoder_unpad_args: dict | None = None,
        cross_repad_args: dict | None = None,
        cross_kv_cache_is_initialized: bool = False,
        cross_q_positions: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        loss_reduction: str = "sum",
    ) -> LMOutput:

        encoder_outputs = None
        if self.training or (not cross_kv_cache_is_initialized):
            encoder_inputs_embeds = self.embed_tokens(encoder_input_ids)
            encoder_position_embeddings = self.rotary_emb.get_embedding_cache

            encoder_outputs = self.encoder_block(
                inputs_embeds=encoder_inputs_embeds,
                position_embeddings=encoder_position_embeddings,
                encoder_unpad_args=encoder_unpad_args,
            )

        decoder_inputs_embeds = self.embed_tokens(decoder_input_ids)
        hidden_states: torch.Tensor = decoder_inputs_embeds
        decoder_position_embeddings = self.rotary_emb.get_embedding_cache

        for decoder_layer in self.layers:
            if isinstance(decoder_layer, MemoryCrossDecoderLayer):
                layer_kwargs = {
                    "hidden_states": hidden_states,
                    "encoder_cross_states": encoder_outputs,
                    "iterative_decode_batch": iterative_decode_batch,
                    "base_llm_query_position_embeddings": decoder_position_embeddings,
                    "cross_position_embeddings": decoder_position_embeddings,
                    "encoder_unpad_args": encoder_unpad_args,
                    "decoder_unpad_args": decoder_unpad_args,
                    "cross_repad_args": cross_repad_args,
                    "cross_kv_cache_is_initialized": cross_kv_cache_is_initialized,
                    "cross_q_positions": cross_q_positions,
                }
            else:
                layer_kwargs = {
                    "hidden_states": hidden_states,
                    "iterative_decode_batch": iterative_decode_batch,
                    "position_embeddings": decoder_position_embeddings,
                    "decoder_unpad_args": decoder_unpad_args,
                }

            if self.training and torch.is_grad_enabled():
                hidden_states = checkpoint(decoder_layer, use_reentrant=False, **layer_kwargs)  # type: ignore
            else:
                hidden_states = decoder_layer(**layer_kwargs)

        hidden_states = self.norm(hidden_states)

        if labels is not None:
            loss = fused_linear_cross_entropy(
                hidden_states=hidden_states,
                labels=labels,
                output_weight=self.embed_tokens.weight,
                reduction=loss_reduction,
            )
            return LMOutput(loss=loss)

        # Only compute necessary logits, for inference because training would have exited above.
        if not iterative_decode_batch:
            indices = decoder_unpad_args["cu_seqlens"][1:] - 1
            selected_hidden_states = hidden_states[indices]
        else:
            selected_hidden_states = hidden_states[:, -1]

        logits = F.linear(selected_hidden_states, self.embed_tokens.weight)  # LM output Head

        return LMOutput(logits=logits)
