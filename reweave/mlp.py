import torch
import torch.nn as nn
from quack.mlp import mlp_func
from torch.utils.checkpoint import checkpoint

from .lora import LoRALinear

# quack's fused GEMM only implements sm_90+; on older archs (e.g. sm_86/A6000)
# gemm_sm80 raises NotImplementedError. For those we use liger-kernel's fused
# SiLU*mul Triton kernel (works on sm_80+) plus chunked checkpointing, which
# still avoids materializing the full (tokens, intermediate) activations.
_CAPABILITY: tuple[int, int] | None = None
_LIGER_SILU_MUL = None
_LIGER_IMPORT_FAILED = False


def _capability() -> tuple[int, int]:
    global _CAPABILITY
    if _CAPABILITY is None:
        _CAPABILITY = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
    return _CAPABILITY


def _liger_silu_mul_fn():
    global _LIGER_SILU_MUL, _LIGER_IMPORT_FAILED
    if _LIGER_SILU_MUL is None and not _LIGER_IMPORT_FAILED:
        try:
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction

            _LIGER_SILU_MUL = LigerSiLUMulFunction.apply
        except Exception:
            _LIGER_IMPORT_FAILED = True
    return _LIGER_SILU_MUL


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj: nn.Linear | LoRALinear = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj: nn.Linear | LoRALinear = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj: nn.Linear | LoRALinear = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.up_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.down_proj.weight, mean=0.0, std=0.02 / torch.math.sqrt(2 * config.num_hidden_layers))

    def _get_weights_helper(self):
        if isinstance(self.gate_proj, LoRALinear) and not self.gate_proj.is_merged_with_base_linear:
            gate_weight = self.gate_proj.get_weight_as_merged()
            up_weight = self.up_proj.get_weight_as_merged()
            down_weight = self.down_proj.get_weight_as_merged()
        else:
            gate_weight = self.gate_proj.weight
            up_weight = self.up_proj.weight
            down_weight = self.down_proj.weight

        return gate_weight, up_weight, down_weight

    @torch.compiler.disable
    def forward(self, x):
        if _capability()[0] >= 9:
            return self._kernel_forward(x)
        return self._chunked_fallback_forward(x)

    def _chunked_fallback_forward(self, x, chunk_size: int = 4096):
        # The fused kernel never materializes the (tokens, intermediate) gate/up
        # activations; the fallback path does, so chunk + checkpoint to bound memory.
        if x.shape[0] <= chunk_size:
            return checkpoint(self._fallback_forward, x, use_reentrant=False)
        return torch.cat(
            [checkpoint(self._fallback_forward, x[i : i + chunk_size], use_reentrant=False) for i in range(0, x.shape[0], chunk_size)],
            dim=0,
        )

    def _fallback_forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        silu_mul = _liger_silu_mul_fn()
        activated = silu_mul(gate, up) if silu_mul is not None else self.act_fn(gate) * up
        return self.down_proj(activated)

    def _kernel_forward(self, x):
        gate_weight, up_weight, down_weight = self._get_weights_helper()

        weight1 = torch.cat(
            (
                gate_weight,
                up_weight,
            ),
            dim=0,
        )

        return mlp_func(
            x,
            weight1.to(torch.bfloat16),
            down_weight.to(torch.bfloat16),
            activation="swiglu",
            fuse_grad_accum=False,
            tuned=False,
            recompute=True,  # False, So it doesn't pre-compute activations during backward (saves memory) about 4.7 gb for 128k.
            concat_layout=True,
        )
