import polars as pl
import torch
import torch.nn as nn

from .attention import DecoderAttention, MemoryCrossAttention
from .config import MemoryCrossDecoderConfig
from .lora import LoRAConfig, LoRALinear, LoRAQKVLinear
from .mlp import MLP
from .norm import RMSNormWrapper


class DecoderLayer(nn.Module):
    def __init__(self, decoder_config, device="cuda"):
        super().__init__()
        self.self_attn = DecoderAttention(decoder_config, device)
        self.mlp = MLP(decoder_config)
        self.input_layernorm = RMSNormWrapper(
            hidden_size=decoder_config.hidden_size,
            eps=decoder_config.rms_norm_eps,
            device=device,
        )
        self.post_attention_layernorm = RMSNormWrapper(
            hidden_size=decoder_config.hidden_size,
            eps=decoder_config.rms_norm_eps,
            device=device,
        )

        self.has_lora_layers: bool = False
        self.config = decoder_config

    def initialize_trainable_params(self, lora_config: LoRAConfig, device: torch.device):

        self.has_lora_layers = True

        self.self_attn.qkv_proj = LoRAQKVLinear(
            self.self_attn.qkv_proj,
            (
                self.config.num_attention_heads * self.config.head_dim,
                self.config.num_key_value_heads * self.config.head_dim,
                self.config.num_key_value_heads * self.config.head_dim,
            ),
            lora_config,
            device,
        )
        self.self_attn.o_proj = LoRALinear(self.self_attn.o_proj, lora_config, device)
        self.self_attn.q_norm.weight.requires_grad_(True)
        self.self_attn.k_norm.weight.requires_grad_(True)

        self.mlp.gate_proj = LoRALinear(self.mlp.gate_proj, lora_config, device)
        self.mlp.up_proj = LoRALinear(self.mlp.up_proj, lora_config, device)
        self.mlp.down_proj = LoRALinear(self.mlp.down_proj, lora_config, device)

        self.input_layernorm.weight.requires_grad_(True)
        self.post_attention_layernorm.weight.requires_grad_(True)

    def merge_lora_with_base(self):
        if self.has_lora_layers:
            self.self_attn.qkv_proj.merge_with_base_linear()
            self.self_attn.o_proj.merge_with_base_linear()

            self.mlp.gate_proj.merge_with_base_linear()
            self.mlp.up_proj.merge_with_base_linear()
            self.mlp.down_proj.merge_with_base_linear()
        else:
            raise ValueError("No LoRA layers to merge.")

    def merge_and_remove_lora(self):
        self.merge_lora_with_base()
        self.self_attn.qkv_proj = self.self_attn.qkv_proj.base_linear
        self.self_attn.o_proj = self.self_attn.o_proj.base_linear

        self.has_lora_layers = False

        self.mlp.gate_proj = self.mlp.gate_proj.base_linear
        self.mlp.up_proj = self.mlp.up_proj.base_linear
        self.mlp.down_proj = self.mlp.down_proj.base_linear

    def unmerge_lora_from_base(self):
        if self.has_lora_layers:
            self.self_attn.qkv_proj.unmerge_from_base_linear()
            self.self_attn.o_proj.unmerge_from_base_linear()

            self.mlp.gate_proj.unmerge_from_base_linear()
            self.mlp.up_proj.unmerge_from_base_linear()
            self.mlp.down_proj.unmerge_from_base_linear()

        else:
            raise ValueError("No LoRA layers to unmerge.")

    def get_trainable_state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        state_dict = {}
        if self.has_lora_layers:
            state_dict.update(self.self_attn.qkv_proj.get_lora_state_dict(f"{prefix}.self_attn.qkv_proj"))
            state_dict.update(self.self_attn.o_proj.get_lora_state_dict(f"{prefix}.self_attn.o_proj"))

            state_dict.update(self.mlp.gate_proj.get_lora_state_dict(f"{prefix}.mlp.gate_proj"))
            state_dict.update(self.mlp.up_proj.get_lora_state_dict(f"{prefix}.mlp.up_proj"))
            state_dict.update(self.mlp.down_proj.get_lora_state_dict(f"{prefix}.mlp.down_proj"))

            state_dict[f"{prefix}.self_attn.q_norm.weight"] = self.self_attn.q_norm.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.self_attn.k_norm.weight"] = self.self_attn.k_norm.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.input_layernorm.weight"] = self.input_layernorm.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.post_attention_layernorm.weight"] = self.post_attention_layernorm.weight.detach().to(dtype=torch.float32)
        else:
            raise ValueError("No LoRA layers to get state dict from.")
        return state_dict

    def load_trainable_from_state_dict(self, state_dict: dict[str, torch.Tensor], prefix: str = "") -> None:
        if self.has_lora_layers:
            self.self_attn.qkv_proj.load_lora_from_state_dict(state_dict, f"{prefix}.self_attn.qkv_proj")
            self.self_attn.o_proj.load_lora_from_state_dict(state_dict, f"{prefix}.self_attn.o_proj")

            self.mlp.gate_proj.load_lora_from_state_dict(state_dict, f"{prefix}.mlp.gate_proj")
            self.mlp.up_proj.load_lora_from_state_dict(state_dict, f"{prefix}.mlp.up_proj")
            self.mlp.down_proj.load_lora_from_state_dict(state_dict, f"{prefix}.mlp.down_proj")

            self.self_attn.q_norm.weight.data.copy_(state_dict[f"{prefix}.self_attn.q_norm.weight"])
            self.self_attn.k_norm.weight.data.copy_(state_dict[f"{prefix}.self_attn.k_norm.weight"])
            self.input_layernorm.weight.data.copy_(state_dict[f"{prefix}.input_layernorm.weight"])
            self.post_attention_layernorm.weight.data.copy_(state_dict[f"{prefix}.post_attention_layernorm.weight"])
        else:
            raise ValueError("No LoRA layers to load.")

    def link_attn_to_kv_cache(self, key_cache_view: torch.Tensor, value_cache_view: torch.Tensor, seqlens_kv_view: torch.Tensor):
        self.self_attn.register_buffer("key_cache_view", key_cache_view, persistent=False)
        self.self_attn.register_buffer("value_cache_view", value_cache_view, persistent=False)
        self.self_attn.register_buffer("seqlens_kv_view", seqlens_kv_view, persistent=False)

    def unlink_attn_from_kv_cache(self):
        self.self_attn.key_cache_view = None
        self.self_attn.value_cache_view = None
        self.self_attn.seqlens_kv_view = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        iterative_decode_batch: bool = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        decoder_unpad_args: dict | None = None,
    ) -> torch.Tensor:

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            iterative_decode_batch=iterative_decode_batch,
            decoder_unpad_args=decoder_unpad_args,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states
        return hidden_states


class MemoryCrossDecoderLayer(nn.Module):
    def __init__(self, config: MemoryCrossDecoderConfig, device="cuda"):
        super().__init__()

        self.self_attn = DecoderAttention(config, device)
        self.cross_attn = MemoryCrossAttention(config, device)

        self.mlp = MLP(config)
        self.input_layernorm = RMSNormWrapper(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            device=device,
        )
        self.cross_attn_layernorm = RMSNormWrapper(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            device=device,
        )
        self.post_attention_layernorm = RMSNormWrapper(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            device=device,
        )

        self.has_lora_layers: bool = False
        self.config = config

    def get_additional_cross_decoder_params(self, idx: int, include_kv_proj_and_norm: bool = True) -> tuple[pl.DataFrame, int]:
        rows = []
        total_params = 0

        for name, param in self.cross_attn.named_parameters():
            if not include_kv_proj_and_norm and name in ("kv_proj.weight", "k_norm.weight"):
                continue
            n_params = param.numel()
            rows.append({"Layer / Parameter": f"cross_decoder.{idx}.{name}", "Shape": list(param.shape), "Params": n_params})
            total_params += n_params

        layernorm_weight_count = self.cross_attn_layernorm.weight.numel()
        total_params += layernorm_weight_count
        rows.append(
            {
                "Layer / Parameter": f"cross_decoder.{idx}.cross_attn_layernorm.weight",
                "Shape": self.cross_attn_layernorm.weight.shape,
                "Params": layernorm_weight_count,
            }
        )

        result_df = pl.DataFrame(rows)

        return result_df, total_params

    def initialize_trainable_params(self, lora_config: LoRAConfig, device: torch.device):

        self.has_lora_layers = True

        self.self_attn.qkv_proj = LoRAQKVLinear(
            self.self_attn.qkv_proj,
            (
                self.config.num_attention_heads * self.config.head_dim,
                self.config.num_key_value_heads * self.config.head_dim,
                self.config.num_key_value_heads * self.config.head_dim,
            ),
            lora_config,
            device,
        )
        self.self_attn.o_proj = LoRALinear(self.self_attn.o_proj, lora_config, device)
        self.self_attn.q_norm.weight.requires_grad_(True)
        self.self_attn.k_norm.weight.requires_grad_(True)

        self.mlp.gate_proj = LoRALinear(self.mlp.gate_proj, lora_config, device)
        self.mlp.up_proj = LoRALinear(self.mlp.up_proj, lora_config, device)
        self.mlp.down_proj = LoRALinear(self.mlp.down_proj, lora_config, device)

        # Cross-attention projections are fully fine-tuned (no LoRA).
        self.cross_attn.q_proj.weight.requires_grad_(True)
        self.cross_attn.kv_proj.weight.requires_grad_(True)
        self.cross_attn.o_proj.weight.requires_grad_(True)

        # Enable grad on cross attention norms.
        self.cross_attn.q_norm.weight.requires_grad_(True)
        self.cross_attn.k_norm.weight.requires_grad_(True)

        # Enable rmsnorm requires_grad for cross attention.
        self.input_layernorm.weight.requires_grad_(True)
        self.cross_attn_layernorm.weight.requires_grad_(True)
        self.post_attention_layernorm.weight.requires_grad_(True)

    def merge_lora_with_base(self):
        if self.has_lora_layers:
            self.self_attn.qkv_proj.merge_with_base_linear()
            self.self_attn.o_proj.merge_with_base_linear()

            # Cross-attention projections are plain full weights; nothing to merge.
            self.mlp.gate_proj.merge_with_base_linear()
            self.mlp.up_proj.merge_with_base_linear()
            self.mlp.down_proj.merge_with_base_linear()

        else:
            raise ValueError("No LoRA layers to merge.")

    def merge_and_remove_lora(self):
        self.merge_lora_with_base()
        self.self_attn.qkv_proj = self.self_attn.qkv_proj.base_linear
        self.self_attn.o_proj = self.self_attn.o_proj.base_linear

        self.has_lora_layers = False

        self.mlp.gate_proj = self.mlp.gate_proj.base_linear
        self.mlp.up_proj = self.mlp.up_proj.base_linear
        self.mlp.down_proj = self.mlp.down_proj.base_linear

    def unmerge_lora_from_base(self):
        if self.has_lora_layers:
            self.self_attn.qkv_proj.unmerge_from_base_linear()
            self.self_attn.o_proj.unmerge_from_base_linear()

            self.mlp.gate_proj.unmerge_from_base_linear()
            self.mlp.up_proj.unmerge_from_base_linear()
            self.mlp.down_proj.unmerge_from_base_linear()

        else:
            raise ValueError("No LoRA layers to unmerge.")

    def get_trainable_state_dict(self, prefix: str = "", include_kv_proj_and_norm: bool = True) -> dict[str, torch.Tensor]:
        state_dict = {}
        if self.has_lora_layers:
            state_dict.update(self.self_attn.qkv_proj.get_lora_state_dict(f"{prefix}.self_attn.qkv_proj"))
            state_dict.update(self.self_attn.o_proj.get_lora_state_dict(f"{prefix}.self_attn.o_proj"))

            # Cross-attention projections are full fine-tuned weights.
            state_dict[f"{prefix}.cross_attn.q_proj.weight"] = self.cross_attn.q_proj.weight.detach().to(dtype=torch.float32)
            if include_kv_proj_and_norm:
                state_dict[f"{prefix}.cross_attn.kv_proj.weight"] = self.cross_attn.kv_proj.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.cross_attn.o_proj.weight"] = self.cross_attn.o_proj.weight.detach().to(dtype=torch.float32)

            state_dict.update(self.mlp.gate_proj.get_lora_state_dict(f"{prefix}.mlp.gate_proj"))
            state_dict.update(self.mlp.up_proj.get_lora_state_dict(f"{prefix}.mlp.up_proj"))
            state_dict.update(self.mlp.down_proj.get_lora_state_dict(f"{prefix}.mlp.down_proj"))

            state_dict[f"{prefix}.self_attn.q_norm.weight"] = self.self_attn.q_norm.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.self_attn.k_norm.weight"] = self.self_attn.k_norm.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.cross_attn.q_norm.weight"] = self.cross_attn.q_norm.weight.detach().to(dtype=torch.float32)
            if include_kv_proj_and_norm:
                state_dict[f"{prefix}.cross_attn.k_norm.weight"] = self.cross_attn.k_norm.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.input_layernorm.weight"] = self.input_layernorm.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.cross_attn_layernorm.weight"] = self.cross_attn_layernorm.weight.detach().to(dtype=torch.float32)
            state_dict[f"{prefix}.post_attention_layernorm.weight"] = self.post_attention_layernorm.weight.detach().to(dtype=torch.float32)
        else:
            raise ValueError("No LoRA layers to get state dict from.")
        return state_dict

    def load_trainable_from_state_dict(
        self, state_dict: dict[str, torch.Tensor], prefix: str = "", include_kv_proj_and_norm: bool = True
    ) -> None:
        if self.has_lora_layers:
            self.self_attn.qkv_proj.load_lora_from_state_dict(state_dict, f"{prefix}.self_attn.qkv_proj")
            self.self_attn.o_proj.load_lora_from_state_dict(state_dict, f"{prefix}.self_attn.o_proj")

            # Cross-attention projections are full fine-tuned weights.
            self.cross_attn.q_proj.weight.data.copy_(state_dict[f"{prefix}.cross_attn.q_proj.weight"])
            if include_kv_proj_and_norm:
                self.cross_attn.kv_proj.weight.data.copy_(state_dict[f"{prefix}.cross_attn.kv_proj.weight"])
            self.cross_attn.o_proj.weight.data.copy_(state_dict[f"{prefix}.cross_attn.o_proj.weight"])

            self.mlp.gate_proj.load_lora_from_state_dict(state_dict, f"{prefix}.mlp.gate_proj")
            self.mlp.up_proj.load_lora_from_state_dict(state_dict, f"{prefix}.mlp.up_proj")
            self.mlp.down_proj.load_lora_from_state_dict(state_dict, f"{prefix}.mlp.down_proj")

            norm_keys = {
                "self_attn.q_norm": self.self_attn.q_norm,
                "self_attn.k_norm": self.self_attn.k_norm,
                "cross_attn.q_norm": self.cross_attn.q_norm,
                "cross_attn.k_norm": self.cross_attn.k_norm,
                "input_layernorm": self.input_layernorm,
                "cross_attn_layernorm": self.cross_attn_layernorm,
                "post_attention_layernorm": self.post_attention_layernorm,
            }
            for norm_name, norm in norm_keys.items():
                if norm_name == "cross_attn.k_norm" and not include_kv_proj_and_norm:
                    continue
                key = f"{prefix}.{norm_name}.weight"
                norm.weight.data.copy_(state_dict[key])
        else:
            raise ValueError("No LoRA layers to load.")

    def link_attn_to_kv_cache(self, key_cache_view: torch.Tensor, value_cache_view: torch.Tensor, seqlens_kv_view: torch.Tensor):
        self.self_attn.register_buffer("key_cache_view", key_cache_view, persistent=False)
        self.self_attn.register_buffer("value_cache_view", value_cache_view, persistent=False)
        self.self_attn.register_buffer("seqlens_kv_view", seqlens_kv_view, persistent=False)

    def unlink_attn_from_kv_cache(self):
        self.self_attn.key_cache_view = None
        self.self_attn.value_cache_view = None
        self.self_attn.seqlens_kv_view = None

    def link_cross_attn_to_cross_cache(
        self, cross_key_cache_view: torch.Tensor, cross_value_cache_view: torch.Tensor, cross_seqlens_kv_view: torch.Tensor
    ):
        self.cross_attn.register_buffer("cross_key_cache_view", cross_key_cache_view, persistent=False)
        self.cross_attn.register_buffer("cross_value_cache_view", cross_value_cache_view, persistent=False)
        self.cross_attn.register_buffer("cross_seqlens_kv_view", cross_seqlens_kv_view, persistent=False)

    def unlink_cross_attn_from_cross_cache(self):
        self.cross_attn.cross_key_cache_view = None
        self.cross_attn.cross_value_cache_view = None
        self.cross_attn.cross_seqlens_kv_view = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_cross_states: torch.Tensor | None,
        iterative_decode_batch: bool = False,
        base_llm_query_position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cross_position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        encoder_unpad_args: dict | None = None,
        decoder_unpad_args: dict | None = None,
        cross_repad_args: dict | None = None,
        cross_kv_cache_is_initialized: bool = False,
        cross_q_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=base_llm_query_position_embeddings,
            iterative_decode_batch=iterative_decode_batch,
            decoder_unpad_args=decoder_unpad_args,
        )
        hidden_states = residual + hidden_states

        # Cross Attention
        residual = hidden_states
        hidden_states = self.cross_attn_layernorm(hidden_states)
        hidden_states = self.cross_attn(
            query_hidden_states=hidden_states,
            encoder_cross_states=encoder_cross_states,
            iterative_decode_batch=iterative_decode_batch,
            encoder_unpad_args=encoder_unpad_args,
            cross_repad_args=cross_repad_args,
            cross_kv_cache_is_initialized=cross_kv_cache_is_initialized,
            position_embeddings=cross_position_embeddings,
            cross_q_positions=cross_q_positions,
        )
        # This hidden state now contains information from the encoder and decoder.
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states
        return hidden_states
