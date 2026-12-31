import torch
import torch.nn as nn

# pyrefly: ignore[missing-import]
from flash_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache
from quack.rotary import apply_rotary_emb
from transformers.utils.generic import maybe_autocast

from .config import MemoryCrossDecoderConfig, MemoryEncoderConfig
from .kv_cache import DecoderKVCache, MemoryCrossAttnKVCache
from .norm import RMSNormWrapper


def _flash_attn_kvcache(
    query: torch.Tensor,  # (B, S, nheads_q, head_dim), S==1 during decode
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    scaling: float,
    seqlens_kv: torch.Tensor,
    rotary_cos: torch.Tensor,
    rotary_sin: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:

    output = flash_attn_with_kvcache(
        query,
        k_cache=key_cache,
        v_cache=value_cache,
        k=key,
        v=value,
        rotary_cos=rotary_cos,
        rotary_sin=rotary_sin,
        cache_seqlens=seqlens_kv,
        causal=causal,
        softmax_scale=scaling,
        rotary_interleaved=False,
    )

    return output


class DecoderAttention(nn.Module):
    def __init__(self, config, device="cuda"):
        super().__init__()

        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = nn.Linear(
            config.hidden_size,
            (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim,
            bias=False,
        )

        self.o_proj = nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNormWrapper(
            hidden_size=config.head_dim,
            eps=config.rms_norm_eps,
            device=device,
        )
        self.k_norm = RMSNormWrapper(
            hidden_size=config.head_dim,
            eps=config.rms_norm_eps,
            device=device,
        )
        self.config = config

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        q_key, k_key, v_key = prefix + "q_proj.weight", prefix + "k_proj.weight", prefix + "v_proj.weight"
        fused_key = prefix + "qkv_proj.weight"
        if q_key in state_dict:
            state_dict[fused_key] = torch.cat([state_dict.pop(q_key), state_dict.pop(k_key), state_dict.pop(v_key)], dim=0)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)  # loads qkv_proj, o_proj, q_norm, k_norm etc.

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        iterative_decode_batch: bool = False,
        decoder_unpad_args: dict | None = None,
    ) -> torch.Tensor:

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        qkv: torch.Tensor = self.qkv_proj(hidden_states)
        q, k, v = torch.unsafe_split_with_sizes(
            qkv,
            [
                self.config.num_attention_heads * self.config.head_dim,
                self.config.num_key_value_heads * self.config.head_dim,
                self.config.num_key_value_heads * self.config.head_dim,
            ],
            dim=-1,
        )

        query_states = self.q_norm(q.view(hidden_shape))  # [B, S, n_head, head_dim] if iterative_decode else [total_toks, n_head, head_dim]
        key_states = self.k_norm(k.view(hidden_shape))
        value_states = v.view(hidden_shape)

        cos, sin = position_embeddings

        if iterative_decode_batch:
            attn_output = _flash_attn_kvcache(
                query=query_states,
                key=key_states,
                value=value_states,
                key_cache=self.key_cache_view,
                value_cache=self.value_cache_view,
                scaling=self.scaling,
                seqlens_kv=self.seqlens_kv_view,
                rotary_cos=cos,
                rotary_sin=sin,
                causal=True,
            )  # (B, S, n_head, head_dim)

        else:
            attn_output = self.flash_varlen_attn(
                query_states,
                key_states,
                value_states,
                scaling=self.scaling,
                decoder_unpad_args=decoder_unpad_args,
                rotary_cos=cos,
                rotary_sin=sin,
            )  # (total_toks, n_head, head_dim)

        attn_output = attn_output.reshape(*input_shape, -1)
        attn_output = self.o_proj(attn_output)

        return attn_output

    @torch.compiler.disable
    def flash_varlen_attn(
        self,
        query: torch.Tensor,  # (total_toks, nheads_q, head_dim)
        key: torch.Tensor,  # (total_toks, nheads_kv, head_dim)
        value: torch.Tensor,
        scaling: float,
        decoder_unpad_args: dict,  # For pad and unpad purposes.
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
    ):

        query = apply_rotary_emb(
            query, rotary_cos, rotary_sin, cu_seqlens=decoder_unpad_args["cu_seqlens"], max_seqlen=decoder_unpad_args["max_seqlen"]
        )
        key = apply_rotary_emb(
            key, rotary_cos, rotary_sin, cu_seqlens=decoder_unpad_args["cu_seqlens"], max_seqlen=decoder_unpad_args["max_seqlen"]
        )

        max_seqlen = decoder_unpad_args["max_seqlen"]

        output = flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=decoder_unpad_args["cu_seqlens"],
            cu_seqlens_k=decoder_unpad_args["cu_seqlens"],
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=scaling,
            causal=True,
        )

        # Prefill the KV cache first if not training
        if not self.training:
            DecoderKVCache.prefill_update(
                key_states=key,
                value_states=value,
                decoder_batch_seqlens=decoder_unpad_args["batch_seqlens"],
                key_cache_view=self.key_cache_view,
                value_cache_view=self.value_cache_view,
                seqlens_kv_view=self.seqlens_kv_view,
                cu_seqlens_cpu=decoder_unpad_args["cu_seqlens_cpu"],
            )

        return output  # (total_toks, n_head, head_dim)


class MemoryEncoderAttention(nn.Module):
    def __init__(self, config: MemoryEncoderConfig, device="cuda"):
        super().__init__()

        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = nn.Linear(
            config.hidden_size,
            (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNormWrapper(
            hidden_size=config.head_dim,
            eps=config.rms_norm_eps,
            device=device,
        )
        self.k_norm = RMSNormWrapper(
            hidden_size=config.head_dim,
            eps=config.rms_norm_eps,
            device=device,
        )
        self.config = config

        nn.init.normal_(self.qkv_proj.weight[:, : config.num_attention_heads * config.head_dim], mean=0.0, std=0.02)
        nn.init.normal_(
            self.qkv_proj.weight[
                :,
                config.num_attention_heads * config.head_dim : config.num_attention_heads * config.head_dim
                + config.num_key_value_heads * config.head_dim,
            ],
            mean=0.0,
            std=0.02,
        )
        nn.init.normal_(
            self.qkv_proj.weight[:, config.num_attention_heads * config.head_dim + config.num_key_value_heads * config.head_dim :],
            mean=0.0,
            std=0.02,
        )
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / torch.math.sqrt(2 * config.num_hidden_layers))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        q_key, k_key, v_key = prefix + "q_proj.weight", prefix + "k_proj.weight", prefix + "v_proj.weight"
        fused_key = prefix + "qkv_proj.weight"
        if q_key in state_dict:
            state_dict[fused_key] = torch.cat([state_dict.pop(q_key), state_dict.pop(k_key), state_dict.pop(v_key)], dim=0)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)  # loads qkv_proj, o_proj, q_norm, k_norm — everything

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        encoder_unpad_args: dict | None = None,  # For pad and unpad purposes.
    ) -> torch.Tensor:

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        qkv: torch.Tensor = self.qkv_proj(hidden_states)
        q, k, v = torch.unsafe_split_with_sizes(
            qkv,
            [
                self.config.num_attention_heads * self.config.head_dim,
                self.config.num_key_value_heads * self.config.head_dim,
                self.config.num_key_value_heads * self.config.head_dim,
            ],
            dim=-1,
        )

        query_states = self.q_norm(q.view(hidden_shape))  # [B, S, n_head, head_dim]
        key_states = self.k_norm(k.view(hidden_shape))
        value_states = v.view(hidden_shape)

        cos, sin = position_embeddings

        attn_output = self.flash_varlen_attn(
            query_states,
            key_states,
            value_states,
            scaling=self.scaling,
            rotary_cos=cos,
            rotary_sin=sin,
            encoder_unpad_args=encoder_unpad_args,
        )  # (B, S, n_head, head_dim)

        attn_output = attn_output.reshape(*input_shape, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output

    @torch.compiler.disable
    def flash_varlen_attn(
        self,
        query: torch.Tensor,  # (total_toks, nheads_q, head_dim)
        key: torch.Tensor,  # (total_toks, nheads_kv, head_dim)
        value: torch.Tensor,
        scaling: float,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        encoder_unpad_args: dict | None = None,
    ):

        assert encoder_unpad_args is not None, "encoder_unpad_args cannot be None during prefill"

        query = apply_rotary_emb(
            query, rotary_cos, rotary_sin, cu_seqlens=encoder_unpad_args["cu_seqlens"], max_seqlen=encoder_unpad_args["max_seqlen"]
        )
        key = apply_rotary_emb(
            key, rotary_cos, rotary_sin, cu_seqlens=encoder_unpad_args["cu_seqlens"], max_seqlen=encoder_unpad_args["max_seqlen"]
        )
        max_seqlen = encoder_unpad_args["max_seqlen"]

        output = flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=encoder_unpad_args["cu_seqlens"],
            cu_seqlens_k=encoder_unpad_args["cu_seqlens"],
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=scaling,
            causal=True,
        )

        return output  # (total_toks, n_head, head_dim);


class MemoryCrossAttention(nn.Module):
    def __init__(self, config: MemoryCrossDecoderConfig, device="cuda"):
        super().__init__()

        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * config.head_dim, bias=False)
        self.kv_proj = nn.Linear(
            config.hidden_size,
            (2 * config.num_key_value_heads) * config.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNormWrapper(
            hidden_size=config.head_dim,
            eps=config.rms_norm_eps,
            device=device,
        )
        self.k_norm = RMSNormWrapper(
            hidden_size=config.head_dim,
            eps=config.rms_norm_eps,
            device=device,
        )

        self.config = config

        nn.init.normal_(self.q_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.kv_proj.weight[:, : config.num_key_value_heads * config.head_dim], mean=0.0, std=0.02)
        nn.init.normal_(self.kv_proj.weight[:, config.num_key_value_heads * config.head_dim :], mean=0.0, std=0.02)
        nn.init.normal_(
            self.o_proj.weight,
            mean=0.0,
            std=config.cross_attn_o_proj_init_scale * 0.02 / torch.math.sqrt(2 * config.total_base_lm_decoder_layers),
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        k_key, v_key = prefix + "k_proj.weight", prefix + "v_proj.weight"
        fused_key = prefix + "kv_proj.weight"
        if k_key in state_dict:
            state_dict[fused_key] = torch.cat([state_dict.pop(k_key), state_dict.pop(v_key)], dim=0)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)  # loads kv_proj, o_proj, q_norm, k_norm — everything

    def forward(
        self,
        query_hidden_states: torch.Tensor,  # (B, seqlen_q=1, dim) or (total_toks_q, dim)
        encoder_cross_states: torch.Tensor | None,  # (total_toks_k, dim)
        iterative_decode_batch: bool = False,
        encoder_unpad_args: dict | None = None,
        cross_repad_args: dict | None = None,
        cross_kv_cache_is_initialized: bool = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,  # (cos, sin) cache from RotaryEmbedding
        cross_q_positions: torch.Tensor | None = None,  # (B,) int32; per-sample position of the decode token (iterative path only)
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:

        input_shape = query_hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)

        with maybe_autocast(device_type=query_hidden_states.device.type, dtype=torch.bfloat16, enabled=True):
            query_states = self.q_proj(query_hidden_states).view(hidden_shape)

        query_states = self.q_norm(query_states)

        if encoder_cross_states is not None:
            cross_kv_input_shape = encoder_cross_states.shape[:-1]  # (total_toks_k,)
            cross_kv_hidden_shape = (*cross_kv_input_shape, -1, self.head_dim)

            with maybe_autocast(device_type=encoder_cross_states.device.type, dtype=torch.bfloat16, enabled=True):
                kv: torch.Tensor = self.kv_proj(encoder_cross_states)
            k, v = torch.unsafe_split_with_sizes(
                kv,
                [
                    self.config.num_key_value_heads * self.config.head_dim,
                    self.config.num_key_value_heads * self.config.head_dim,
                ],
                dim=-1,
            )

            key_states = self.k_norm(k.view(cross_kv_hidden_shape))  # (total_toks_k, nheads_kv, head_dim)
            value_states = v.view(cross_kv_hidden_shape)

        if not iterative_decode_batch:
            attn_output = self.flash_varlen_attn(
                query=query_states,
                key=key_states,
                value=value_states,
                scaling=self.scaling,
                encoder_unpad_args=encoder_unpad_args,
                cross_repad_args=cross_repad_args,
                cross_kv_cache_is_initialized=cross_kv_cache_is_initialized,
                rotary_cos=cos,
                rotary_sin=sin,
            )  # (total_toks_q, n_head, head_dim)

        else:
            if cos is not None:
                if cross_q_positions is None:
                    raise ValueError(
                        "cross_q_positions (per-sample position of the token being decoded) must be provided when in iterative_decode_batch mode."
                    )
                positions = cross_q_positions.to(device=query_states.device, dtype=torch.int32).contiguous()
                # Decode-step tokens belong to the post-assistant-turn group. Encoder K was already rotated at prefill
                # time and the rotated values are stored in the cross KV cache, so only the query needs rotating here.
                query_states = apply_rotary_emb(query_states, cos, sin, seqlen_offsets=positions)
            attn_output = _flash_attn_kvcache(
                query=query_states,
                key=None,
                value=None,
                key_cache=self.cross_key_cache_view[1:],
                value_cache=self.cross_value_cache_view[1:],
                scaling=self.scaling,
                seqlens_kv=self.cross_seqlens_kv_view[1:],
                rotary_cos=None,
                rotary_sin=None,
                causal=False,
            )  # (B, S=1, n_head, head_dim)

        attn_output = attn_output.reshape(*input_shape, -1)
        with maybe_autocast(device_type=attn_output.device.type, dtype=torch.bfloat16, enabled=True):
            attn_output = self.o_proj(attn_output)

        return attn_output

    @torch.compiler.disable
    def flash_varlen_attn(
        self,
        query: torch.Tensor,  # (total_toks_q, nheads_q, head_dim)
        key: torch.Tensor,  # (total_toks_k, nheads_kv, head_dim)
        value: torch.Tensor,
        scaling: float,
        encoder_unpad_args: dict,
        cross_repad_args: dict,
        cross_kv_cache_is_initialized: bool,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
    ):
        """
        Note:
            - RoPE scheme (when rotary_cos/sin are given):
                * Encoder K is rotated with positions 0..n-1, where n is the (per encoder sequence) context length.
                * Group 1 (tokens before the last assistant turn) Q is left unrotated.
                * Group 2 (tokens from the last assistant turn onwards) Q is rotated with positions
                  n_i .. n_i+num_generated, where n_i is the length of sample i's memory context
                  (encoder sequence i+1; sequence 0 is the shared empty context used by group 1).
        """

        q_reordered = MemoryCrossAttention.unpad_for_dual_context_varlen_packed(
            hidden_states=query,
            cross_repad_args=cross_repad_args,
        )

        q_reordered = self.apply_group2_q_rotary(q_reordered, rotary_cos, rotary_sin, encoder_unpad_args, cross_repad_args)
        key = self.apply_cross_k_rotary(key, rotary_cos, rotary_sin, encoder_unpad_args)

        max_seqlen_q = cross_repad_args["max_seqlen"]
        max_seqlen_k = encoder_unpad_args["max_seqlen"]

        out_reordered = flash_attn_varlen_func(
            q_reordered,
            key,
            value,
            cu_seqlens_q=cross_repad_args["cu_seqlens"],
            cu_seqlens_k=encoder_unpad_args["cu_seqlens"],
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=scaling,
            causal=False,
        )  # (N, H, D) — flash_attn_varlen output

        output = MemoryCrossAttention.repad_from_dual_context_varlen_packed(
            out_reordered,
            total_tokens=query.shape[0],
            cross_repad_args=cross_repad_args,
        )

        if not self.training and (not cross_kv_cache_is_initialized):  # set cache.
            MemoryCrossAttnKVCache.set_layer_cache(
                cross_key_states=key,
                cross_value_states=value,
                encoder_batch_seqlens=encoder_unpad_args["batch_seqlens"],
                cross_key_cache_view=self.cross_key_cache_view,
                cross_value_cache_view=self.cross_value_cache_view,
                cross_seqlens_kv_view=self.cross_seqlens_kv_view,
                encoder_cu_seqlens_cpu=encoder_unpad_args["cu_seqlens_cpu"],
            )

        return output  # (total_toks_q, n_head, head_dim);

    @staticmethod
    def apply_cross_k_rotary(
        key: torch.Tensor,  # (total_toks_k, nheads_kv, head_dim) — packed encoder sequences
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        encoder_unpad_args: dict,
    ) -> torch.Tensor:
        """
        Rotate encoder K with positions 0..n-1 (n = per encoder sequence length). Sequence 0 is the
        shared empty context (used by group 1); sequences 1..B are the per-sample memory contexts.
        """
        return apply_rotary_emb(
            key,
            rotary_cos,
            rotary_sin,
            cu_seqlens=encoder_unpad_args["cu_seqlens"],  # int32, (B+2,)
            max_seqlen=encoder_unpad_args["max_seqlen"],
        )

    @staticmethod
    def apply_group2_q_rotary(
        q_reordered: torch.Tensor,  # (total_toks_q, nheads_q, head_dim) — already reordered to [group1, group2]
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        encoder_unpad_args: dict,
        cross_repad_args: dict,
    ) -> torch.Tensor:
        """
        Rotate only the group 2 (assistant turn and onwards) rows of the reordered Q with positions
        n_i .. n_i+len_i, where n_i is the length of sample i's memory context (encoder sequence i+1).
        Group 1 rows (before the assistant turn) are left untouched.
        """
        n1 = cross_repad_args["group1_indices"].shape[0]
        if q_reordered.shape[0] == n1:
            return q_reordered  # no group 2 tokens in this batch

        enc_seqlens = encoder_unpad_args["batch_seqlens"]  # (B+1,) int32; idx 0 = empty context, idx i+1 = sample i's context
        offsets = enc_seqlens[1:].to(dtype=torch.int32).contiguous()  # (B,) — assistant turn of sample i starts at position n_i
        group2_cu_seqlens = cross_repad_args["group2_cu_seqlens"]
        group2_max_seqlen = cross_repad_args["group2_max_seqlen"]

        group2 = apply_rotary_emb(
            q_reordered[n1:],
            rotary_cos,
            rotary_sin,
            cu_seqlens=group2_cu_seqlens,
            max_seqlen=group2_max_seqlen,
            seqlen_offsets=offsets,
        )
        return torch.cat([q_reordered[:n1], group2], dim=0)

    @staticmethod
    def unpad_for_dual_context_varlen_packed(
        hidden_states: torch.Tensor,  # (N, H, D) — already packed
        cross_repad_args: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        group1 = hidden_states.index_select(0, cross_repad_args["group1_indices"])
        group2 = hidden_states.index_select(0, cross_repad_args["group2_indices"])
        return torch.cat([group1, group2], dim=0)

    @staticmethod
    def repad_from_dual_context_varlen_packed(
        output: torch.Tensor,  # (N, H, D) — flash_attn_varlen output
        total_tokens: int,  # N, same as query's original token count
        cross_repad_args: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        group1_indices = cross_repad_args["group1_indices"]
        group2_indices = cross_repad_args["group2_indices"]
        n1 = group1_indices.shape[0]

        # group1_indices ∪ group2_indices partitions [0, total_tokens) exactly — no padding
        # gaps this time — so new_empty is safe (every position gets written exactly once).
        flat_result = output.new_empty((total_tokens, *output.shape[1:]))
        flat_result.index_copy_(0, group1_indices, output[:n1])
        flat_result.index_copy_(0, group2_indices, output[n1:])
        return flat_result
