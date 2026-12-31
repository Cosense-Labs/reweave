from dataclasses import dataclass

import torch


@dataclass
class LMOutput:
    logits: torch.Tensor | None = None
    loss: torch.Tensor | None = None
