import torch
import torch.nn as nn
from quack import rmsnorm


class RMSNormWrapper(nn.Module):
    def __init__(self, hidden_size, eps, device="cuda"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device))
        self.variance_epsilon = eps

    @torch.compiler.disable
    def forward(self, x):
        return rmsnorm(x, self.weight.to(torch.bfloat16), eps=self.variance_epsilon, out_dtype=x.dtype)

    def _inference_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Performs RMSNorm computation in FP32 for numerical stability,
        then casts back to the original input dtype.
        """
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        return (self.weight * hidden_states).to(input_dtype)
