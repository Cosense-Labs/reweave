import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(self, config, device=None, max_position_embeddings=512_000):
        super().__init__()

        inv_freq: torch.Tensor = self.compute_default_rope_parameters(config, device)
        max_pos = max_position_embeddings
        t = torch.arange(max_pos, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cache", freqs.cos().to(torch.bfloat16), persistent=False)
        self.register_buffer("sin_cache", freqs.sin().to(torch.bfloat16), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(
        config,
        device: torch.device | None = None,
    ) -> "torch.Tensor":
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config:
                To obtain the configuration for the RoPE implementation.
            device (`torch.device`):
                The device to use for initialization of the inverse frequencies.
        Returns:
            (`torch.Tensor`), containing the inverse frequencies for the RoPE embeddings.
        """
        base = config.rope_theta
        dim = config.head_dim

        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        return inv_freq

    @property
    def get_embedding_cache(self):
        """Returns the cached cos and sin values for the rotary embeddings."""
        return self.cos_cache, self.sin_cache
