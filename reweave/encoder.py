import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .attention import MemoryEncoderAttention
from .config import MemoryEncoderConfig
from .lora import LoRAConfig, LoRALinear, LoRAQKVLinear
from .mlp import MLP
from .norm import RMSNormWrapper


class MemoryEncoderLayer(nn.Module):
    def __init__(self, config: MemoryEncoderConfig, device="cuda"):
        super().__init__()
        self.self_attn = MemoryEncoderAttention(config, device)

        self.mlp = MLP(config)

        self.input_layernorm = RMSNormWrapper(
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        encoder_unpad_args: dict | None = None,
    ) -> torch.Tensor:

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            encoder_unpad_args=encoder_unpad_args,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states
        return hidden_states


class MemoryEncoderBlock(nn.Module):
    def __init__(self, config: MemoryEncoderConfig, device="cuda"):
        super().__init__()

        self.encoder_layers: list[MemoryEncoderLayer] = nn.ModuleList(
            [MemoryEncoderLayer(config, device) for _ in range(config.num_hidden_layers)]
        )

        self.norm = RMSNormWrapper(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            device=device,
        )

    def initialize_trainable_params(self, lora_config: LoRAConfig, device: torch.device):
        self.norm.weight.requires_grad_(True)
        for encoder_layer in self.encoder_layers:
            encoder_layer.initialize_trainable_params(lora_config, device)

    def merge_lora_with_base(self):
        for encoder_layer in self.encoder_layers:
            encoder_layer.merge_lora_with_base()

    def merge_and_remove_lora(self):
        for encoder_layer in self.encoder_layers:
            encoder_layer.merge_and_remove_lora()

    def unmerge_lora_from_base(self):
        for encoder_layer in self.encoder_layers:
            encoder_layer.unmerge_lora_from_base()

    def get_trainable_state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        state_dict = {}
        state_dict[f"{prefix}.norm.weight"] = self.norm.weight.detach().to(dtype=torch.float32)
        for idx, encoder_layer in enumerate(self.encoder_layers):
            state_dict.update(encoder_layer.get_trainable_state_dict(f"{prefix}.{idx}"))
        return state_dict

    def load_trainable_from_state_dict(self, state_dict: dict[str, torch.Tensor], prefix: str = "") -> None:
        self.norm.weight.data.copy_(state_dict[f"{prefix}.norm.weight"])
        for idx, encoder_layer in enumerate(self.encoder_layers):
            encoder_layer.load_trainable_from_state_dict(state_dict, f"{prefix}.{idx}")

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_embeddings: torch.Tensor,
        encoder_unpad_args: dict | None = None,
    ) -> torch.Tensor:

        hidden_states = inputs_embeds

        for encoder_layer in self.encoder_layers:
            layer_kwargs = {
                "hidden_states": hidden_states,
                "position_embeddings": position_embeddings,
                "encoder_unpad_args": encoder_unpad_args,
            }
            if self.training and torch.is_grad_enabled():
                hidden_states = checkpoint(encoder_layer, use_reentrant=False, **layer_kwargs)
            else:
                hidden_states = encoder_layer(**layer_kwargs)

        hidden_states = self.norm(hidden_states)

        return hidden_states
