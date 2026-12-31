from collections.abc import Sequence
from typing import Any

import torch
from transformers import TokenizersBackend

from .kv_cache import DecoderKVCache, MemoryCrossAttnKVCache
from .modeling_qwen import Qwen3Model
from .modeling_reweave import ReweaveLM
from .outputs import LMOutput


def _apply_chat_template_batch(
    tokenizer: TokenizersBackend,
    conversations: Sequence[list[dict]],
    tools_batch: Sequence[list[dict] | None] | None = None,
    **template_kwargs: Any,
) -> list[Any]:
    """Keep normal batches vectorized and template samples separately when tools differ."""
    if tools_batch is not None and len(tools_batch) != len(conversations):
        raise ValueError(f"tools_batch must contain one entry per conversation ({len(conversations)}), got {len(tools_batch)}")

    if tools_batch is None or all(tools is None for tools in tools_batch):
        output: dict = tokenizer.apply_chat_template(conversations, **template_kwargs)
        if template_kwargs.get("return_dict", False):
            return [{"input_ids": input_ids} for input_ids in output["input_ids"]]
        return output if isinstance(output, list) else [output]

    outputs = []
    for i, conversation in enumerate(conversations):
        sample_kwargs = template_kwargs
        if tools_batch is not None and tools_batch[i] is not None:
            sample_kwargs = {**template_kwargs, "tools": tools_batch[i]}
        outputs.append(tokenizer.apply_chat_template(conversation, **sample_kwargs))
    return outputs


def get_last_assistant_turn_start_pos_packed_fast(
    token_ids: torch.Tensor,  # (total_tokens,)
    seq_lens: torch.Tensor,  # (B,)
    turn_start_token_id: int = 151644,
    assistant_token_id: int = 77091,
) -> torch.Tensor:
    """
    Returns the absolute index of the last <im_start> in the <im_start>assistant
    pattern for each sample in a packed 1D tensor.
    Assumes matches NEVER cross sample boundaries.
    """
    N = token_ids.shape[0]
    B = seq_lens.shape[0]
    device = token_ids.device

    last_pos = torch.full((B,), -1, device=device, dtype=torch.long)

    if N < 2 or B == 0:
        return last_pos

    # 1. Vectorized two-token pattern match
    pattern = (token_ids[:-1] == turn_start_token_id) & (token_ids[1:] == assistant_token_id)

    # 2. Get indices of all pattern matches
    match_indices = torch.nonzero(pattern, as_tuple=True)[0]

    if match_indices.numel() == 0:
        return last_pos

    # 3. Compute cumulative sequence lengths (optimized allocation)
    cu_seqlens = torch.empty(B + 1, device=device, dtype=seq_lens.dtype)
    cu_seqlens[0] = 0
    torch.cumsum(seq_lens, dim=0, out=cu_seqlens[1:])

    # 4. Map each match index to its sample ID (No boundary check needed!)
    match_samples = torch.searchsorted(cu_seqlens, match_indices, right=True) - 1

    # 5. Assign the last position per sample
    # Because match_indices are naturally sorted ascending (from nonzero),
    # later overwrites automatically keep the maximum (rightmost) index.
    last_pos[match_samples] = match_indices

    return last_pos


def _unpad_tokenizer_output_args(batch_size, tokenizer_output, device="cuda"):

    batch_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
    input_ids_tensor_list = [None] * batch_size

    for i, _output in enumerate(tokenizer_output["input_ids"]):
        batch_seqlens[i] = len(_output)
        input_ids_tensor_list[i] = torch.tensor(_output, dtype=torch.long, device=device)

    input_ids_tensor = torch.cat(input_ids_tensor_list, dim=0)
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seqlens[1:] = torch.cumsum(batch_seqlens, dim=0)
    unpad_args = {
        "batch_seqlens": batch_seqlens,
        "cu_seqlens": cu_seqlens,
        "max_seqlen": batch_seqlens.max().item(),
        "cu_seqlens_cpu": cu_seqlens.cpu(),
    }

    return input_ids_tensor, unpad_args


def _get_cross_repad_args_packed(
    seq_lens: torch.Tensor,  # (B,) length of each sample in the packed decoder sequence
    last_assistant_start_pos: torch.Tensor,  # (B,) GLOBAL packed-space position, from get_last_assistant_turn_start_pos_packed
    device,
):
    B = seq_lens.shape[0]
    total_tokens = int(seq_lens.sum())
    seq_lens = seq_lens.to(dtype=torch.long)

    positions = torch.arange(total_tokens, device=device)  # (N,) global positions
    start_pos_per_token = torch.repeat_interleave(last_assistant_start_pos, seq_lens)  # (N,)

    # No attention_mask needed anymore — every packed token is real.
    group1_mask = positions < start_pos_per_token  # (N,)
    group2_mask = ~group1_mask  # (N,)

    n1 = group1_mask.sum().unsqueeze(0).to(torch.int32)
    group2_seqlens = (torch.cumsum(seq_lens, dim=0) - last_assistant_start_pos).to(torch.int32)  # (B,)
    cross_seqlens = torch.cat([n1, group2_seqlens])  # (B+1,)

    cu_seqlens = torch.zeros(B + 2, dtype=torch.int32, device=device)
    cu_seqlens[1:] = torch.cumsum(cross_seqlens, dim=0)

    group2_cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=device)
    group2_cu_seqlens[1:] = torch.cumsum(group2_seqlens, dim=0)

    cross_repad_args = {
        "group1_indices": group1_mask.nonzero().flatten(),  # already flat (N,)-space, no B*S folding needed
        "group2_indices": group2_mask.nonzero().flatten(),
        "cu_seqlens": cu_seqlens,
        "max_seqlen": cross_seqlens.max().item(),
        "group2_cu_seqlens": group2_cu_seqlens,  # per-sample group2 (assistant-turn) boundaries, int32 (B+1,)
        "group2_max_seqlen": group2_seqlens.max().item(),  # python int; max group2 length across the batch
    }

    return cross_repad_args


def tokenize_encoder_context(tokenizer: TokenizersBackend, encoder_contexts: list[str | None]):
    """
    Tokenize the encoder context, an add an additional empty context at idx 0.
    """

    empty_context = "<|im_start|>memory_layer\n<|im_end|>"

    # Add empty context to the beginning of the list, as it will be
    # used for the batch for tokens before latest assistant turn across batch.
    encoder_contexts = [empty_context] + [f"<|im_start|>memory_layer\n{context or ''}<|im_end|>" for context in encoder_contexts]

    return tokenizer(encoder_contexts, add_special_tokens=False, padding=False)


def sample_top_k_top_p(
    logits: torch.Tensor,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """
    Sync-free temperature / top-k / top-p sampling.
    logits: [batch, vocab]. Returns token ids: [batch].
    When top_k > 0, top-p is applied only within the k candidates, so the
    full-vocab sort/cumsum/scatter is avoided.
    """
    # fp32 keeps softmax/cumsum accurate even if the model outputs bf16/fp16
    logits = logits.float() / temperature
    neg_inf = -float("inf")

    if top_k > 0:
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)  # sorted descending
        if top_p < 1.0:
            probs = vals.softmax(dim=-1)
            cum = probs.cumsum(dim=-1)
            # drop a token once the cumulative prob before it already exceeds top_p
            vals = vals.masked_fill((cum - probs) > top_p, neg_inf)
        choice = torch.multinomial(vals.softmax(dim=-1), num_samples=1)
        return idx.gather(-1, choice).squeeze(-1)

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = sorted_logits.softmax(dim=-1)
        cum = probs.cumsum(dim=-1)
        sorted_logits = sorted_logits.masked_fill((cum - probs) > top_p, neg_inf)
        choice = torch.multinomial(sorted_logits.softmax(dim=-1), num_samples=1)
        return sorted_idx.gather(-1, choice).squeeze(-1)

    # plain temperature sampling
    return torch.multinomial(logits.softmax(dim=-1), num_samples=1).squeeze(-1)


def _build_seen_mask(
    input_ids: torch.Tensor,  # (total_tokens,) packed ids
    batch_seqlens: torch.Tensor,  # (B,)
    vocab_size: int,
    device,
) -> torch.Tensor:
    """
    Boolean mask (B, vocab_size) of every token id seen so far in each sample.

    Used by the repetition penalty; covers both prompt tokens and (incrementally) generated tokens.
    """
    batch_size = batch_seqlens.shape[0]
    seen_mask = torch.zeros(batch_size, vocab_size, dtype=torch.bool, device=device)
    sample_idx = torch.repeat_interleave(torch.arange(batch_size, device=device), batch_seqlens.to(device=device, dtype=torch.long))
    seen_mask[sample_idx, input_ids] = True
    return seen_mask


def _apply_repetition_penalty(
    logits: torch.Tensor,  # (batch, vocab)
    seen_mask: torch.Tensor,  # (batch, vocab) bool — tokens seen so far
    repetition_penalty: float,
) -> torch.Tensor:
    """
    HuggingFace-style repetition penalty: tokens seen before are penalized.

    Positive logits are divided by the penalty, negative logits are multiplied by it
    (so their absolute magnitude always shrinks). neutral value is exactly 1.0.
    """
    scaled = torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty)
    return torch.where(seen_mask, scaled, logits)


def select_next_token(
    next_token_logits: torch.Tensor,
    output_token_ids: torch.Tensor,
    output_token_lens: torch.Tensor,
    next_token_ids_monitor: torch.Tensor | None = None,
    active_batch_indices: torch.Tensor | None = None,
    num_tokens_generated: int = 0,
    temperature: float = 0.7,
    top_k: int = 20,
    top_p: float = 0.8,
    repetition_penalty: float = 0.0,
    seen_mask: torch.Tensor | None = None,
):
    # 0.0 (off) and exactly 1.0 (neutral) both disable the penalty; anything else is the HF-style multiplier.
    penalty_active = repetition_penalty not in (0.0, 1.0) and seen_mask is not None
    if penalty_active:
        next_token_logits = _apply_repetition_penalty(next_token_logits, seen_mask, repetition_penalty)

    if temperature <= 0.0:
        # temperature == 0 -> greedy (OpenAI / vLLM convention)
        next_token_ids = torch.argmax(next_token_logits, dim=-1)
    else:
        next_token_ids = sample_top_k_top_p(next_token_logits, temperature, top_k=top_k, top_p=top_p)

    if active_batch_indices is None:
        next_token_ids_monitor = next_token_ids.clone()
    else:
        next_token_ids_monitor = torch.where(active_batch_indices, next_token_ids, next_token_ids_monitor)

    if penalty_active:
        # Mark the newly sampled tokens as seen so the penalty applies at the next step.
        seen_mask.scatter_(1, next_token_ids.unsqueeze(1), True)

    if active_batch_indices is None:
        output_token_ids[:, 0] = next_token_ids
        output_token_lens += 1
    else:
        output_token_ids[:, num_tokens_generated] = next_token_ids
        output_token_lens.add_(active_batch_indices)

    return next_token_ids_monitor, output_token_ids, output_token_lens


@torch.no_grad()
def qwen_generate(
    model: Qwen3Model,
    tokenizer: TokenizersBackend,
    prompt_batch: list[list[dict]],
    max_output_tokens: int = 4096,
    device: torch.device | str = "cuda",
    tools: list[list[dict] | None] | None = None,
    repetition_penalty: float = 0.0,
) -> list[str]:

    tokenized_prompts = _apply_chat_template_batch(
        tokenizer,
        prompt_batch,
        tools_batch=tools,
        add_generation_prompt=True,
        return_assistant_tokens_mask=False,
        return_dict=True,
        padding=False,
        tokenize=True,
    )
    inputs = {"input_ids": [output["input_ids"] for output in tokenized_prompts]}

    batch_size = len(prompt_batch)

    input_ids, decoder_unpad_args = _unpad_tokenizer_output_args(
        batch_size,
        inputs,
        device=device,
    )

    # Repetition penalty: mask of every token seen per sample (prompt + generated so far).
    penalty_enabled = repetition_penalty not in (0.0, 1.0)
    seen_mask = (
        _build_seen_mask(input_ids, decoder_unpad_args["batch_seqlens"], model.config.vocab_size, device) if penalty_enabled else None
    )

    output_token_ids = torch.empty([batch_size, max_output_tokens], dtype=torch.long, device=device)
    output_token_lens = torch.zeros([batch_size], dtype=torch.int32, device=device)
    model.eval()  # set to eval mode

    decoder_kv_cache = DecoderKVCache(
        batch_size,
        num_layers=model.config.num_hidden_layers,
        max_seq_len=decoder_unpad_args["max_seqlen"],
        max_output_tokens=max_output_tokens,
        num_key_value_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        device=device,
    )

    model.link_all_decoder_layers_to_kv_cache(decoder_kv_cache)

    # First forward pass
    model_output: LMOutput = model(
        input_ids,
        iterative_decode_batch=False,
        decoder_unpad_args=decoder_unpad_args,
    )

    # First token out.
    next_token_ids_monitor, output_token_ids, output_token_lens = select_next_token(
        next_token_logits=model_output.logits,
        output_token_ids=output_token_ids,
        output_token_lens=output_token_lens,
        next_token_ids_monitor=None,
        repetition_penalty=repetition_penalty,
        seen_mask=seen_mask,
    )

    for num_outputted in range(max_output_tokens - 1):
        active_batch_indices = next_token_ids_monitor.ne(model.config.eos_token_id)

        if not active_batch_indices.any():
            break

        next_token_ids_input = next_token_ids_monitor.unsqueeze(1)

        # Forward pass with next active tokens
        model_output = model(
            input_ids=next_token_ids_input,
            iterative_decode_batch=True,
        )

        next_token_ids_monitor, output_token_ids, output_token_lens = select_next_token(
            next_token_logits=model_output.logits,
            output_token_ids=output_token_ids,
            output_token_lens=output_token_lens,
            next_token_ids_monitor=next_token_ids_monitor,
            active_batch_indices=active_batch_indices,
            num_tokens_generated=num_outputted + 1,
            repetition_penalty=repetition_penalty,
            seen_mask=seen_mask,
        )

        decoder_kv_cache.iterative_pos_increment()

    model.unlink_all_decoder_layers_from_kv_cache()

    decoder_kv_cache.reset_kv_cache_pointers()  # Reset the decoder cache pointers for potential reuse [Unused yet].
    output_token_ids = output_token_ids.cpu().tolist()
    output_token_lens = output_token_lens.cpu().tolist()

    output_token_ids = [output_token_ids[i][: output_token_lens[i]] for i in range(batch_size)]

    output_strings = tokenizer.batch_decode(
        output_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return output_strings


@torch.no_grad()
def reweave_generate(
    model: ReweaveLM,
    tokenizer: TokenizersBackend,
    prompt_batch: list[list[dict]],
    encoder_context: list[str | None] | None = None,
    max_output_tokens: int = 4096,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 0.8,
    repetition_penalty: float = 1.01,
    device: torch.device | str = "cuda",
    tools: list[list[dict] | None] | None = None,
) -> list[str]:

    batch_size = len(prompt_batch)
    encoder_input_ids = None
    encoder_unpad_args = None

    if encoder_context is None:
        encoder_context = [None] * batch_size

    assert isinstance(encoder_context, list) and len(encoder_context) == batch_size, (
        "encoder_context must be either None or a list (of strings or None values) with the same length as prompt_batch"
    )

    encoder_input = tokenize_encoder_context(tokenizer, encoder_context)
    encoder_input_ids, encoder_unpad_args = _unpad_tokenizer_output_args(
        batch_size + 1,
        encoder_input,
        device=device,
    )

    tokenized_prompts = _apply_chat_template_batch(
        tokenizer,
        prompt_batch,
        tools_batch=tools,
        add_generation_prompt=True,
        return_assistant_tokens_mask=False,
        return_dict=True,
        padding=False,
        tokenize=True,
    )
    decoder_input = {"input_ids": [output["input_ids"] for output in tokenized_prompts]}

    decoder_input_ids, decoder_unpad_args = _unpad_tokenizer_output_args(
        batch_size,
        decoder_input,
        device=device,
    )

    # Repetition penalty: mask of every token seen per sample (prompt + generated so far).
    penalty_enabled = repetition_penalty not in (0.0, 1.0)
    seen_mask = (
        _build_seen_mask(decoder_input_ids, decoder_unpad_args["batch_seqlens"], model.config.vocab_size, device)
        if penalty_enabled
        else None
    )

    last_assistant_start_pos = get_last_assistant_turn_start_pos_packed_fast(
        token_ids=decoder_input_ids,
        seq_lens=decoder_unpad_args["batch_seqlens"],
    )  # Note: This is the pos in the packed inputs.

    output_token_ids = torch.empty([batch_size, max_output_tokens], dtype=torch.long, device=device)
    output_token_lens = torch.zeros([batch_size], dtype=torch.int32, device=device)
    model.eval()  # set to eval mode

    decoder_kv_cache = DecoderKVCache(
        batch_size,
        num_layers=model.config.cross_decoder_config.total_base_lm_decoder_layers,
        max_seq_len=decoder_unpad_args["max_seqlen"],
        max_output_tokens=max_output_tokens,
        num_key_value_heads=model.config.cross_decoder_config.num_key_value_heads,
        head_dim=model.config.cross_decoder_config.head_dim,
        device=device,
    )

    cross_kv_cache = MemoryCrossAttnKVCache(
        encoder_batch_size=batch_size + 1,  # The added empty context at index 0.
        num_layers=model.config.cross_decoder_config.num_hidden_layers,
        max_seq_len=encoder_unpad_args["max_seqlen"],
        num_key_value_heads=model.config.cross_decoder_config.num_key_value_heads,
        head_dim=model.config.cross_decoder_config.head_dim,
        device=device,
    )

    # For pad and unpad purposes.
    cross_repad_args = _get_cross_repad_args_packed(
        seq_lens=decoder_unpad_args["batch_seqlens"],
        last_assistant_start_pos=last_assistant_start_pos,
        device=device,
    )

    # Per-sample cross attention rotary position of the first token generated after the prefill.
    # Memory tokens occupy positions 0..n_i-1 (n_i = sample i's memory context length), so the token at
    # local decoder position p (>= last assistant turn start) sits at position n_i + (p - assistant_start_local).
    # Group 1 (pre-assistant) tokens attend to the shared empty context with unrotated queries and are not handled here.
    cross_enc_seqlens = encoder_unpad_args["batch_seqlens"][1:]  # (B,) — skip the shared empty context at idx 0
    decoder_cu_seqlens = decoder_unpad_args["cu_seqlens"]  # (B+1,) int32
    assistant_start_local = last_assistant_start_pos - decoder_cu_seqlens[:-1].to(last_assistant_start_pos.dtype)
    cross_q_positions = (
        cross_enc_seqlens.to(torch.long) + (decoder_unpad_args["batch_seqlens"].to(torch.long) - assistant_start_local)
    ).to(torch.int32)  # (B,)

    model.link_all_cross_layers_to_cross_cache(cross_kv_cache)
    model.link_all_decoder_layers_to_kv_cache(decoder_kv_cache)

    # First forward pass
    model_output: LMOutput = model(
        encoder_input_ids=encoder_input_ids,
        decoder_input_ids=decoder_input_ids,
        iterative_decode_batch=False,
        encoder_unpad_args=encoder_unpad_args,
        decoder_unpad_args=decoder_unpad_args,
        cross_repad_args=cross_repad_args,
        cross_kv_cache_is_initialized=cross_kv_cache.is_initialized,
    )

    cross_kv_cache.is_initialized = True
    # First token out.
    next_token_ids_monitor, output_token_ids, output_token_lens = select_next_token(
        next_token_logits=model_output.logits,
        output_token_ids=output_token_ids,
        output_token_lens=output_token_lens,
        next_token_ids_monitor=None,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seen_mask=seen_mask,
    )

    for num_outputted in range(max_output_tokens - 1):
        active_batch_indices = next_token_ids_monitor.ne(model.config.eos_token_id)

        if not active_batch_indices.any():
            break

        next_token_ids_input = next_token_ids_monitor.unsqueeze(1)

        # Forward pass with next active tokens
        model_output = model(
            encoder_input_ids=None,
            decoder_input_ids=next_token_ids_input,
            iterative_decode_batch=True,
            encoder_unpad_args=None,
            decoder_unpad_args=None,
            cross_repad_args=None,
            cross_kv_cache_is_initialized=cross_kv_cache.is_initialized,
            cross_q_positions=cross_q_positions,
        )
        cross_q_positions = cross_q_positions + 1  # advance one position for the next generated token

        next_token_ids_monitor, output_token_ids, output_token_lens = select_next_token(
            next_token_logits=model_output.logits,
            output_token_ids=output_token_ids,
            output_token_lens=output_token_lens,
            next_token_ids_monitor=next_token_ids_monitor,
            active_batch_indices=active_batch_indices,
            num_tokens_generated=num_outputted + 1,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seen_mask=seen_mask,
        )

        decoder_kv_cache.iterative_pos_increment()

    model.unlink_all_cross_layers_from_cross_cache()
    model.unlink_all_decoder_layers_from_kv_cache()

    cross_kv_cache.reset_kv_cache_pointers()  # Reset the cross cache pointers for potential reuse [Unused yet].
    decoder_kv_cache.reset_kv_cache_pointers()
    output_token_ids = output_token_ids.cpu().tolist()
    output_token_lens = output_token_lens.cpu().tolist()

    output_token_ids = [output_token_ids[i][: output_token_lens[i]] for i in range(batch_size)]

    output_strings = tokenizer.batch_decode(
        output_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return output_strings
