from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers.utils.generic import maybe_autocast


@dataclass
class LoRAConfig:
    r: int
    alpha: int


class LoRALinear(nn.Module):
    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    def __init__(self, base_linear: nn.Linear, lora_config: LoRAConfig, device: torch.device):
        super().__init__()

        self.base_linear = base_linear
        in_features = base_linear.in_features
        out_features = base_linear.out_features
        self.r = lora_config.r
        self.alpha = lora_config.alpha
        self.scaling = lora_config.alpha / lora_config.r
        self.is_merged_with_base_linear: bool = False

        # Freeze the original weights so they don't update during backprop
        self.base_linear.requires_grad_(False)

        self.lora_A: nn.Linear = nn.Linear(in_features, self.r, bias=False, dtype=torch.float32, device=device)
        self.lora_B: nn.Linear = nn.Linear(self.r, out_features, bias=False, dtype=torch.float32, device=device)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=torch.math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_merged_with_base_linear:
            return self._merged_lora_forward(x)
        else:
            return self._unmerged_lora_forward(x)

    def _unmerged_lora_forward(self, x: torch.Tensor) -> torch.Tensor:
        with maybe_autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=True):
            # 1. Compute the original frozen path: W_0 * x
            original_out = self.base_linear(x)

            # Pass through A (down-projection), then B (up-projection)
            lora_out = self.lora_B(self.lora_A(x))

            # 3. Add them together, scaling the LoRA update
            return original_out + (lora_out * self.scaling)  # will be bf16 due to autocast.

    def _merged_lora_forward(self, x: torch.Tensor) -> torch.Tensor:
        with maybe_autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=True):
            original_out = self.base_linear(x)
            return original_out

    @torch.no_grad()
    def merge_with_base_linear(self):
        if not self.is_merged_with_base_linear:
            self.base_before_merge = self.base_linear.weight.data.clone().to("cpu", non_blocking=True)
            delta = (self.lora_B.weight.float() * self.scaling) @ self.lora_A.weight.float()
            self.base_linear.weight.copy_(self.base_linear.weight.float() + delta)
            self.is_merged_with_base_linear = True

    @torch.no_grad()
    def unmerge_from_base_linear(self):
        if self.is_merged_with_base_linear:
            self.base_linear.weight.data.copy_(self.base_before_merge, non_blocking=True)
            self.is_merged_with_base_linear = False

    def get_weight_as_merged(self) -> torch.Tensor:
        return self.base_linear.weight + (self.lora_B.weight @ self.lora_A.weight * self.scaling)

    @torch.no_grad()
    def get_lora_state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.lora_A.weight": self.lora_A.weight.detach().to(dtype=torch.float32),
            f"{prefix}.lora_B.weight": self.lora_B.weight.detach().to(dtype=torch.float32),
        }

    @torch.no_grad()
    def load_lora_from_state_dict(self, state_dict: dict[str, torch.Tensor], prefix: str = "") -> None:
        self.lora_A.weight.data.copy_(state_dict[f"{prefix}.lora_A.weight"])
        self.lora_B.weight.data.copy_(state_dict[f"{prefix}.lora_B.weight"])

    def freeze_lora(self):
        self.lora_A.requires_grad_(False)
        self.lora_B.requires_grad_(False)

    def unfreeze_lora(self):
        self.lora_A.requires_grad_(True)
        self.lora_B.requires_grad_(True)


class LoRAQKVLinear(nn.Module):
    """
    Wraps a frozen, fused QKV Linear. LoRA down-projections (A) are fused into
    one GEMM since they share the same input x. Up-projections (B) stay split
    since they must not mix across q/k/v branches.
    """

    def __init__(
        self,
        qkv_proj: nn.Linear,
        split_sizes: tuple[int, int, int],
        lora_config: LoRAConfig,
        device: torch.device,
    ):
        super().__init__()

        self.base_linear = qkv_proj
        self.split_sizes = split_sizes  # (q_dim, k_dim, v_dim)
        self.r = lora_config.r
        self.scaling = lora_config.alpha / lora_config.r
        self.is_merged_with_base_linear: bool = False

        self.base_linear.requires_grad_(False)
        in_features = qkv_proj.in_features

        # Fused down-projection: one GEMM instead of three, exact equivalent
        # since all three branches share x.
        self.lora_A = nn.Linear(
            in_features,
            3 * self.r,
            bias=False,
            dtype=torch.float32,
            device=device,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=torch.math.sqrt(5))

        q_dim, k_dim, v_dim = split_sizes
        self.lora_B_q = nn.Linear(self.r, q_dim, bias=False, dtype=torch.float32, device=device)
        self.lora_B_k = nn.Linear(self.r, k_dim, bias=False, dtype=torch.float32, device=device)
        self.lora_B_v = nn.Linear(self.r, v_dim, bias=False, dtype=torch.float32, device=device)
        for b in (self.lora_B_q, self.lora_B_k, self.lora_B_v):
            nn.init.zeros_(b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_merged_with_base_linear:
            return self._merge_lora_forward(x)
        else:
            return self._unmerge_lora_forward(x)

    def _unmerge_lora_forward(self, x):
        with maybe_autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=True):
            base_out = self.base_linear(x)  # single fused, frozen GEMM

            z = self.lora_A(x)  # single GEMM, (..., 3r)
            z_q, z_k, z_v = z.chunk(3, dim=-1)

            lora_out = torch.cat([self.lora_B_q(z_q), self.lora_B_k(z_k), self.lora_B_v(z_v)], dim=-1) * self.scaling

            return base_out + lora_out

    def _merge_lora_forward(self, x):
        with maybe_autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=True):
            base_out = self.base_linear(x)
            return base_out

    @torch.no_grad()
    def merge_with_base_linear(self):
        if not self.is_merged_with_base_linear:
            self.base_before_merge = self.base_linear.weight.data.clone().to("cpu", non_blocking=True)
            A_q, A_k, A_v = self.lora_A.weight.float().chunk(3, dim=0)

            delta_q = (self.lora_B_q.weight.float() @ A_q) * self.scaling  # (q_dim, in)
            delta_k = (self.lora_B_k.weight.float() @ A_k) * self.scaling  # (k_dim, in)
            delta_v = (self.lora_B_v.weight.float() @ A_v) * self.scaling  # (v_dim, in)

            delta_w = torch.cat([delta_q, delta_k, delta_v], dim=0)  # (out_total, in), matches qkv_proj.weight rows
            self.base_linear.weight.copy_(self.base_linear.weight.float() + delta_w)
            self.is_merged_with_base_linear = True

    @torch.no_grad()
    def unmerge_from_base_linear(self):
        if self.is_merged_with_base_linear:
            self.base_linear.weight.data.copy_(self.base_before_merge, non_blocking=True)
            self.is_merged_with_base_linear = False

    @torch.no_grad()
    def get_lora_state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        out = {f"{prefix}.lora_A.weight": self.lora_A.weight.detach().to(torch.float32)}
        for name, layer in (("q", self.lora_B_q), ("k", self.lora_B_k), ("v", self.lora_B_v)):
            out[f"{prefix}.lora_B.{name}.weight"] = layer.weight.detach().to(torch.float32)
        return out

    @torch.no_grad()
    def load_lora_from_state_dict(self, state_dict: dict[str, torch.Tensor], prefix: str = "") -> None:
        self.lora_A.weight.data.copy_(state_dict[f"{prefix}.lora_A.weight"])
        for name, layer in (("q", self.lora_B_q), ("k", self.lora_B_k), ("v", self.lora_B_v)):
            layer.weight.data.copy_(state_dict[f"{prefix}.lora_B.{name}.weight"])

    def freeze_lora(self):
        self.lora_A.requires_grad_(False)
        self.lora_B_q.requires_grad_(False)
        self.lora_B_k.requires_grad_(False)
        self.lora_B_v.requires_grad_(False)

    def unfreeze_lora(self):
        self.lora_A.requires_grad_(True)
        self.lora_B_q.requires_grad_(True)
        self.lora_B_k.requires_grad_(True)
        self.lora_B_v.requires_grad_(True)


class LoRAKVLinear(nn.Module):
    """
    Wraps a frozen, fused KV Linear (reference implementation, currently unused).
    LoRA down-projections (A) are fused into one GEMM since they share the same
    input x. Up-projections (B) stay split per k/v branch.
    """

    def __init__(
        self,
        kv_proj: nn.Linear,
        split_sizes: tuple[int, int],
        lora_config: LoRAConfig,
        device: torch.device,
        enable_lora: bool = True,
    ):
        super().__init__()

        self.base_linear = kv_proj
        self.split_sizes = split_sizes  # (k_dim, v_dim)
        self.enable_lora = enable_lora
        self.r = lora_config.r
        self.scaling = lora_config.alpha / lora_config.r
        self.is_merged_with_base_linear: bool = False

        self.base_linear.requires_grad_(False)
        in_features = kv_proj.in_features

        # Fused down-projection: one GEMM instead of three, exact equivalent
        # since all three branches share x.
        self.lora_A = nn.Linear(
            in_features,
            2 * self.r,
            bias=False,
            dtype=torch.float32,
            device=device,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=torch.math.sqrt(5))

        k_dim, v_dim = split_sizes
        self.lora_B_k = nn.Linear(self.r, k_dim, bias=False, dtype=torch.float32, device=device)
        self.lora_B_v = nn.Linear(self.r, v_dim, bias=False, dtype=torch.float32, device=device)
        for b in (self.lora_B_k, self.lora_B_v):
            nn.init.zeros_(b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_merged_with_base_linear:
            return self._merge_lora_forward(x)
        else:
            return self._unmerge_lora_forward(x)

    def _unmerge_lora_forward(self, x):
        with maybe_autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=True):
            base_out = self.base_linear(x)  # single fused, frozen GEMM

            z = self.lora_A(x)  # single GEMM, (..., 2r)
            z_k, z_v = z.chunk(2, dim=-1)

            lora_out = torch.cat([self.lora_B_k(z_k), self.lora_B_v(z_v)], dim=-1) * self.scaling

            return base_out + lora_out

    def _merge_lora_forward(self, x):
        with maybe_autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=True):
            base_out = self.base_linear(x)
            return base_out

    @torch.no_grad()
    def merge_with_base_linear(self):
        if not self.is_merged_with_base_linear:
            self.base_before_merge = self.base_linear.weight.data.clone().to("cpu", non_blocking=True)
            A_k, A_v = self.lora_A.weight.float().chunk(2, dim=0)

            delta_k = (self.lora_B_k.weight.float() @ A_k) * self.scaling  # (k_dim, in)
            delta_v = (self.lora_B_v.weight.float() @ A_v) * self.scaling  # (v_dim, in)

            delta_w = torch.cat([delta_k, delta_v], dim=0)  # (out_total, in), matches kv_proj.weight rows
            self.base_linear.weight.copy_(self.base_linear.weight.float() + delta_w)
            self.is_merged_with_base_linear = True

    @torch.no_grad()
    def unmerge_from_base_linear(self):
        if self.is_merged_with_base_linear:
            self.base_linear.weight.data.copy_(self.base_before_merge, non_blocking=True)
            self.is_merged_with_base_linear = False

    @torch.no_grad()
    def get_lora_state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        out = {f"{prefix}.lora_A.weight": self.lora_A.weight.detach().to(torch.float32)}
        for name, layer in (("k", self.lora_B_k), ("v", self.lora_B_v)):
            out[f"{prefix}.lora_B.{name}.weight"] = layer.weight.detach().to(torch.float32)
        return out

    @torch.no_grad()
    def load_lora_from_state_dict(self, state_dict: dict[str, torch.Tensor], prefix: str = "") -> None:
        self.lora_A.weight.data.copy_(state_dict[f"{prefix}.lora_A.weight"])
        for name, layer in (("k", self.lora_B_k), ("v", self.lora_B_v)):
            layer.weight.data.copy_(state_dict[f"{prefix}.lora_B.{name}.weight"])

    def freeze_lora(self):
        self.lora_A.requires_grad_(False)
        self.lora_B_k.requires_grad_(False)
        self.lora_B_v.requires_grad_(False)

    def unfreeze_lora(self):
        self.lora_A.requires_grad_(True)
        self.lora_B_k.requires_grad_(True)
        self.lora_B_v.requires_grad_(True)
