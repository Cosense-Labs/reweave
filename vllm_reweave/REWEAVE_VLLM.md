# vllm_reweave

A [vLLM](https://github.com/vllm-project/vllm) plugin that serves the
**Reweave** memory augmented language model. Reweave augments a Qwen3
decoder with a separate causal **memory encoder**: the memory text you supply
per request is encoded once, and cross decoder layers attend
to it while generating. This plugin implements the full serving path
(model definition, multimodal processor, memory encoder with an incremental
cross-request cache, HTTP endpoints, and checkpoint conversion). 
Model and endpoint registration use vLLM's plugin entry points; 
decoder-prefix-hit support also wraps a few vLLM scheduler and
cache functions at runtime (see [Prefix caching](#prefix-caching)). 
Those hooks are version-sensitive, which is why vLLM 0.34 is the supported target.

## Features

- Drop-in `vllm serve` support for converted Reweave checkpoints
  (`model_type="reweave"`).
- `memory_layer` multimodal modality: pass a memory string per request
  through vLLM's standard `multi_modal_data` prompt field.
- Custom HTTP API (`/v1/reweave/chat/completions`,
  `/v1/reweave/generate`) with OpenAI-compatible request/response shapes,
  SSE streaming, tool-call parsing, and thinking-block handling.
- Incremental memory-encoder cache shared across requests: identical
  memories short-circuit to cached encoder outputs; extended memories only
  encode the appended suffix; shared prefixes are stored once. Refcount-safe
  under eviction pressure; oversized memories degrade gracefully (computed
  but not cached).
- Decoder prefix caching that stays correct: a decoder cache hit still
  encodes or retrieves the memory and writes per-request cross-attention KV.
  The plugin strips `memory_layer` identifiers from decoder block hashes, so
  identical pre-assistant-turn prefixes are reused even when the memory
  changes (safe because only Group 1 KV, which is memory-independent by
  construction, is cacheable).
- KV-cache sharing for KV-tied cross-attention layer pairs (~40% less
  cross-attention KV memory).
- Checkpoint converter that merges training LoRA adapters and fully
  fine-tuned weights into a single HF-format model directory.

## Requirements

- Python ≥ 3.10, **vLLM 0.34** (developed and verified on 0.34; other
  versions may work but are untested).
- CUDA GPU with flash-attention support. Verified on NVIDIA RTX A6000, GH200 and
  A100-SXM4-40GB (smoke tests).
- `quack-kernels[cu13]==0.6.5` (installed automatically as a dependency).
- An HF-format model directory to serve. This is **not** the raw training
  checkpoint: either download a pre-converted Reweave model from Hugging
  Face (e.g. the research preview) or produce one with
  `convert_checkpoint.py` (see [Checkpoint conversion](#checkpoint-conversion)).
- To convert your own checkpoint: a Reweave training checkpoint (`.pt`).
  The converter always uses `cosense-labs/Qwen3-4B-Thinking-2507` as the
  base model. It looks for the weights in `./downloaded_models/Qwen3-4B-Thinking-2507`
  (the same directory `train_reweave.py` uses, so the base model is only
  downloaded once per checkout) and downloads them there if missing. Point `--local-base-dir` at a different local copy to skip that. The tokenizer always comes from `cosense-labs/Qwen3-4B-Thinking-2507` on HF (small, cached).

## Install

From a clone of this repo:

```bash
uv venv .venv-vllm --python 3.12
uv pip install --python .venv-vllm/bin/python "vllm==0.34.*"
uv pip install --python .venv-vllm/bin/python -e ./vllm_reweave
```

or with pip (quote the version glob — zsh treats an unquoted `*` as a
file pattern and fails with "no matches found"):

```bash
pip install "vllm==0.34.*"
pip install -e ./vllm_reweave
```

Or install straight from GitHub, no clone needed:

```bash
pip install "vllm==0.34.*"
pip install "vllm-reweave @ git+https://github.com/Cosense-Labs/reweave#subdirectory=vllm_reweave"
```

The package registers two entry points:

- `vllm.general_plugins` → model/config/processor registration (always
  loaded with the package).
- `vllm.endpoint_plugins` → the HTTP routes (opt-in, see below).

## Quickstart

### 1. Convert a checkpoint

```bash
python ./vllm_reweave/convert_checkpoint.py \
    --checkpoint /path/to/reweave_ckpt_latest_normal_1000.pt \
    --output ./reweave-vllm-4b
```

This produces a standard HF model directory (`config.json`,
`generation_config.json`, tokenizer files, sharded `model-*.safetensors`)
that vLLM serves like any other model.

### 2. Serve

```bash
VLLM_PLUGINS=vllm_reweave vllm serve ./reweave-vllm-4b \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 65536 \
    --gpu-memory-utilization 0.9 \
    --limit-mm-per-prompt '{"memory_layer": 1}' \
    --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

`VLLM_PLUGINS=vllm_reweave` is required: it allowlists both the model
plugin and the HTTP endpoint plugin. The command keeps CUDA graphs enabled.
vLLM 0.34 selects `FULL_DECODE_ONLY` for encoder-decoder models. `--enforce-eager` disables graphs; use it only for debugging.

### 3. Send a request

```bash
curl http://localhost:8000/v1/reweave/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "reweave",
    "messages": [
      {"role": "user", "content": "What is my project name?"}
    ],
    "memory_layer": "The user is working on the Reweave project.",
    "max_tokens": 2048
  }'
```

Reweave is a thinking model. Start with `max_tokens: 2048` for a complete
think-and-answer response; use 4096 or more for long reasoning tasks. Smaller
limits can stop during reasoning before the final answer is emitted.

Response:

```json
{
  "id": "reweave-...",
  "object": "chat.completion",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Reweave",
      "reasoning_content": "..."
    },
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168}
}
```

## Checkpoint conversion

`convert_checkpoint.py` turns a Reweave training checkpoint into a
vLLM-servable HF directory:

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | *(required)* | Training `.pt` file; reads the state dict (`reweave_model_subset` preferred, see below). |
| `--output` | *(required)* | Output HF model directory. |
| `--local-base-dir` | `./downloaded_models/Qwen3-4B-Thinking-2507` | Use a different local directory with the base model weights instead of the default (which is downloaded there if missing). The tokenizer always comes from the HF repo. |
| `--arch-config` | bundled `reweave_arch.json` | Architecture + LoRA hyperparameters (see below). |

### What the converter does

1. Loads the Qwen3 base weights and the Reweave checkpoint.
2. For every decoder layer and every encoder layer, starts from
   the matching Qwen layer's weights and merges the checkpoint's LoRA
   adapters: `W += B @ A * (alpha / r)`, computed in fp32 and written as
   bf16. Self-attention `qkv` LoRA uses a fused `[q;k;v]` layout identical
   to training.
3. Copies fully fine-tuned (non-LoRA) weights directly: cross-attention
   `q_proj`, `kv_proj`, `o_proj`, `q_norm`, `k_norm`, and
   `cross_attn_layernorm`, plus all trained norms.
4. For each KV-tied pair `(src, dst)` in `cross_decoder_kv_tied_pairs`,
   duplicates the source's `cross_attn.kv_proj.weight` and
   `cross_attn.k_norm.weight` under the destination's names (training ties
   those Parameters, so checkpoints omit the destination keys).
5. Emits `model.embed_tokens.weight` from the base model (embeddings are
   frozen in training), `model.norm.weight` and
   `model.encoder_block.norm.weight` from the checkpoint, plus
   `config.json` (`model_type="reweave"` + all architecture fields) and
   `generation_config.json` (sampling defaults).

### `reweave_arch.json`

This bundled file defines the serving-side architecture hyperparameters. 
Edit it when the architecture changes:

```json
{
  "num_encoder_layers": 12,
  "total_base_lm_decoder_layers": 36,
  "cross_decoder_layer_indices": [11, 12, 14, 17, 20, 23, 26, 29, 32, 35],
  "cross_decoder_kv_tied_pairs": [[11, 12], [14, 17], [20, 23], [26, 29]],
  "lora": {
    "encoder":         { "r": 64,  "alpha": 64 },
    "decoder":         { "r": 128, "alpha": 128 },
    "cross_decoder":   { "r": 128, "alpha": 128 }
  }
}
```

The converter validates `cross_decoder_layer_indices` and
`cross_decoder_kv_tied_pairs` through `ReweaveConfig`'s getters (sorted,
unique, in-range, distinct pairs) and fails fast on malformed values.

### Training your own checkpoint

The full pipeline is: train → save `.pt` → `convert_checkpoint.py` →
`pip install ./vllm_reweave` → `vllm serve`. The converter reads **only** the checkpoint file and `reweave_arch.json`; 
So your checkpoint just has to match the key layout below.

**Checkpoint file**: any `.pt` loadable by `torch.load`. The state dict is
taken from `ckpt["reweave_model_subset"]` if present, else
`ckpt["state_dict"]`, else the checkpoint itself. Keys may be prefixed
with `reweave.` or `model.` (stripped automatically); parameter names may
optionally end in `.weight`.

**Per decoder layer `i`** (`0 ≤ i < total_base_lm_decoder_layers`):

| Checkpoint key (prefix `reweave.layers.{i}.`) | Kind | Notes |
|---|---|---|
| `self_attn.qkv_proj.lora_A` + `self_attn.qkv_proj.lora_B.{q,k,v}` | LoRA | Fused `[q;k;v]` layout: `lora_A` is `[3r, in]` split into q/k/v row chunks; `lora_B` is stored per projection. Merged as `W += B @ A * alpha/r` in fp32. |
| `self_attn.o_proj.lora_A` / `.lora_B` | LoRA | Same merge. |
| `mlp.{gate_proj,up_proj,down_proj}.lora_A` / `.lora_B` | LoRA | Same merge; emitted fused as `gate_up_proj` rows `[gate; up]`. |
| `layers.{i}.{input_layernorm,post_attention_layernorm,self_attn.q_norm,self_attn.k_norm}.weight` | dense | Trained norms (key `layers.{i}.<name>.weight` after prefix stripping); missing keys fall back to base weights. |

**Cross-attention (only for `i` in `cross_decoder_layer_indices`)** (fully fine-tuned, no LoRA):

- `reweave.layers.{i}.cross_attn.{q_proj,o_proj,q_norm,k_norm}.weight`
- `reweave.layers.{i}.cross_attn.kv_proj.weight`, or split
  `k_proj.weight` + `v_proj.weight` (concatenated automatically)
- `reweave.layers.{i}.cross_attn_layernorm.weight`
- For each pair `(src, dst)` in `cross_decoder_kv_tied_pairs`, the
  **destination** omit `kv_proj.weight`/`k_norm.weight` (since training ties the parameters); the converter points to the source layer's weights.

**Encoder tower** (`0 ≤ i < num_encoder_layers`): same self-attn/mlp LoRA + norm layout as decoder layers, under the `encoder_block.{i}` prefix (same `reweave.`/`model.` stripping rules as decoder keys).

**Top-level**:

- `reweave.encoder_block.norm.weight`: encoder final norm
- `reweave.norm.weight` (or `model.norm.weight`): decoder final norm; falls back to the base model's weight if absent
- `reweave.embed_tokens.weight` (or `model.embed_tokens.weight`):
  embeddings; falls back to base. (Training freezes embeddings, but a
  trained value here is used if present.)

**Architecture**: copy `reweave_arch.json`, edit the layer indices, tied
pairs, layer counts, and per-group LoRA `r`/`alpha` to match your model,
and pass it via `--arch-config`. The base model's `config.json` supplies
hidden size, head count, vocabulary size, etc. Your Reweave dimensions
must be compatible with `cosense-labs/Qwen3-4B-Thinking-2507`, the only
supported base model.

## Serving

```bash
VLLM_PLUGINS=vllm_reweave vllm serve <model-dir> [flags]
```

Recommended flags:

| Flag | Why |
|---|---|
| `--limit-mm-per-prompt '{"memory_layer": 1}'` | Each request carries at most one memory string. |
| `--enable-prefix-caching` | Reuses decoder KV for matching pre-assistant-turn prefixes (see [Prefix caching](#prefix-caching)). |
| `--max-num-seqs` | Caps simultaneous requests. Tune it with representative memory lengths: the modality limit above caps the number of memories, not their token length, and encoder activations can still cause OOM errors under high concurrency. |
| `--max-model-len` | Decoder context budget (prompt + generation tokens only). Does not limit memory length: memories are bounded by GPU memory, latency, and `rope_cache_size` (default 524288 in `config.json`) instead. |
| `--gpu-memory-utilization` | Standard vLLM flag; leave headroom for the encoder cache (see below). When using `--kv-cache-memory-bytes`, remember the encoder cache, weights, and activations all share the same GPU. |
| `--kv-cache-memory-bytes` | Optional manual KV budget. vLLM requires it to cover `max_model_len` worth of tokens; on a 48 GB card a working split for the 5.5B preview checkpoint is roughly `max_model_len=65536`, KV ≈ 14 GiB, `encoder_cache_bytes` ≈ 4–6 GiB. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation-related OOMs on long memories. |
| `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` | Explicit graph mode for vLLM 0.34 encoder-decoder models. vLLM selects this mode automatically and overrides `PIECEWISE` if requested. `--enforce-eager` disables graphs; use it only for debugging. |

## API reference

The plugin adds two custom routes (the standard `/v1/chat/completions` is
**not** extended: it cannot carry custom modalities):

### `POST /v1/reweave/chat/completions`

OpenAI-style chat request plus Reweave fields.

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | string | — | Echoed in the response. |
| `messages` | array | — | OpenAI chat messages (`system`/`user`/`assistant`/`tool`). Rendered with the model's chat template. |
| `memory_layer` | string | `""` | The memory text. When omitted, an empty memory is used. |
| `prompt_token_ids` | int[] | — | Alternative to `messages`: pre-tokenized prompt. Provide exactly one of `messages`/`prompt_token_ids`. |
| `max_tokens` / `max_completion_tokens` | int | 256 | Generation length. |
| `temperature`, `top_p`, `top_k` | number | 0.9 / 0.8 / 50 | Sampling. |
| `repetition_penalty` | number | 1.01 | |
| `presence_penalty`, `frequency_penalty` | number | 0.0 | |
| `stop`, `stop_token_ids` | — | — | Stop conditions. |
| `seed` | int | — | Sampling seed. |
| `logprobs` | — | — | Token logprobs. |
| `stream` | bool | false | SSE streaming (`chat.completion.chunk` deltas + `data: [DONE]`). |
| `preserve_thinking` | bool | true | Keep `<think>` reasoning from **all** historical assistant messages; pass `false` for stock Qwen3 behavior (see [Thinking preservation](#thinking-preservation)). |
| `chat_template_kwargs` | object | — | Extra kwargs passed to `apply_chat_template` (e.g. `tools`, `chat_template`, `preserve_thinking`). |
| `tools` | array | — | OpenAI tool definitions passed to the chat template. |
| `add_generation_prompt` | bool | true | Whether the template appends the assistant generation prompt. Set `false` only to continue an existing assistant turn. |

**Response** (`stream: false`): a `chat.completion` object whose message
contains `content`, `reasoning_content` (the `<think>` block), and
`tool_calls` when the model emits `<tool_call>...</tool_call>` blocks
(parsed into OpenAI function-call shape; `finish_reason` becomes
`"tool_calls"`). Tool calls are returned to the client; the server does
not execute them.

**Streaming** (`stream: true`): SSE chunks with `delta.reasoning_content`,
`delta.content`, and `delta.tool_calls` fields, ending with
`data: [DONE]`.

### `POST /v1/reweave/generate`

Token-level variant of the same endpoint. Accepts the same body
(including `prompt_token_ids` instead of `messages`) and returns:

```json
{
  "text": "...",
  "token_ids": [1, 2, 3],
  "finish_reason": "stop",
  "prompt_token_ids": [4, 5, 6],
  "logprobs": [[{"token": -0.1}, ...]]
}
```

### OpenAI Python SDK

The chat route returns the same shape as `chat.completion`, so the
standard SDK works by pointing `base_url` at the plugin prefix and
passing Reweave fields via `extra_body` (verified with the `openai`
Python SDK 3.60):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1/reweave", api_key="none")

resp = client.chat.completions.create(
    model="reweave",
    messages=[{"role": "user", "content": "What is my project name?"}],
    max_tokens=1024,
    extra_body={"memory_layer": "The user is working on Reweave."},
)
msg = resp.choices[0].message
print(msg.content)            # assistant content
print(msg.reasoning_content)  # <think> block (extra field)
print(resp.usage)
```

Streaming works identically (`stream=True`); deltas carry
`reasoning_content`/`content`/`tool_calls`. `preserve_thinking` and
`chat_template_kwargs` also go in `extra_body`.

### Python `LLM` API (offline / custom serving)

For direct use of vLLM's `LLM` class (e.g. batch evaluation), pass
prompts as dicts with `multi_modal_data`:

```python
from vllm import LLM, SamplingParams

llm = LLM("./reweave-vllm-4b")
prompt = {
    "prompt_token_ids": tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    ),
    "multi_modal_data": {"memory_layer": "the full memory text"},
}
llm.generate([prompt], SamplingParams(temperature=0.9, top_k=50, top_p=0.8,
                                      repetition_penalty=1.01))
```

`memory_layer` must be a **single string** (or a one-element list). Send
`""` for no memory; this encodes the wrapper-only context, matching
training behavior for empty memories.

## Concepts

### `memory_layer`

The memory text is wrapped as
`<|im_start|>memory_layer\ntext here or empty<|im_end|>` and tokenized exactly like the
training pipeline (`reweave.generate.tokenize_encoder_context`). The
memory tokens never appear in the decoder prompt; they are encoded by the
memory encoder tower and consumed through cross-attention.

### Multi-turn semantics and the Group 1/Group 2 split

Every request is self-contained: history must be in `messages` (templated
into the prompt) and/or summarized into `memory_layer`.

Decoder queries are split by the **last `<|im_start|>assistant` marker**
in the prompt:

- **Group 1** (tokens before the marker: earlier conversation turns):
  attends a constant "empty memory" context, unrotated.
- **Group 2** (tokens at/after the marker: the current assistant turn):
  attends the request's real memory with rotary positions offset by the
  encoder length.

With `add_generation_prompt=true` (default), the marker is the generation
prompt itself, so only the *new* assistant turn sees the memory; all prior
turns are Group 1. A prompt with no assistant marker treats every token as
Group 2. A request with no `memory_layer` is treated exactly like training's
wrapped-empty memory (cross-attention falls back to the empty memory but the 
queries are still offset by the empty memory's encoder length and rotated unlike 
Group 1).

### Thinking preservation

The chat template emitted by `convert_checkpoint.py` natively supports a
`preserve_thinking` Jinja variable and defaults it to `true`: reasoning
from **all** historical assistant messages is kept. The flag gates
rendering per turn: a past assistant message still only emits a
`<think>` block when its `reasoning_content` is non-empty (or its
`content` embeds `<think>...</think>`).

Pass `preserve_thinking: false` (as a top-level request field or inside
`chat_template_kwargs`) for stock Qwen3-4B-Thinking-2507 behavior, which
keeps `reasoning_content` only for assistant messages after the latest
user message: reasoning survives tool-call turns but is dropped when
a new user turn arrives. No runtime template rewriting is involved.

### Tool calls

Pass OpenAI `tools` in the request; the template renders them and the
model may emit `<tool_call>{...}</tool_call>` blocks. The endpoint parses
these into OpenAI `tool_calls` message fields (non-streaming) or
tool-call deltas (streaming). The server does **not** execute tools;
run the normal client-side tool-call loop yourself.

## How it works (internals)

This section explains what the plugin does inside vLLM; you do not need it
to use the API.

### Model layout

`ReweaveForCausalLM` (`model_type="reweave"`) contains:

- `embed_tokens` (shared, tied `lm_head`).
- `encoder_block`: the causal memory encoder (full causal
  attention on every layer, fused qkv + per-head q/k RMSNorm, SiLU MLP,
  final norm, RoPE θ=5M).
- `layers`: a single interleaved 36-layer decoder stack mirroring
  training's `ReweaveLM.layers`. Positions in
  `cross_decoder_layer_indices` are cross-decoder layers (self-attn → cross-attn → MLP); 
  the rest are plain Qwen3-style decoder layers.

### The `memory_layer` modality

`ReweaveMultiModalDataParser` accepts `multi_modal_data={"memory_layer":
"..."}`. `ReweaveMultiModalProcessor` tokenizes the wrapped memory and
exposes flat `memory_input_ids`/`memory_seq_lens` to
`embed_multimodal`, which runs the encoder and returns per-request encoder
hidden states. Memory tokens never enter the decoder token stream; a dummy
encoder prompt is expanded into `len(ids)` placeholder positions so vLLM
gets the correct per-request encoder lengths.

### Encoder incremental cache

`ReweaveEncoder` keeps a persistent block-pooled KV cache
(`encoder_cache.py`, 64-token blocks, LRU) storing per-layer post-RoPE K/V
and final hidden states. Each memory is classified by token-prefix hash:

- **exact hit** → cached hidden states reused, zero encoder compute;
- **prefix hit** → only the appended suffix is encoded (batched varlen);
- **miss** → full encode.

Only full blocks are hashed/shared; suffix-encoded K/V is numerically
identical to a full re-encode (verified within bf16 tolerance). Limits:
`max_encoder_cache_states` (64 sequences) and `encoder_cache_bytes`
(the converter writes 6 GiB by default; override in `config.json`).
Buffers are allocated eagerly at init, before vLLM's profiling step, so
the encoder budget is subtracted from free GPU memory automatically.

`store_sequence` pre-reserves capacity and pins each new block while it is
being filled, so eviction can never free in-flight blocks; if a memory is
larger than the whole cache it returns `None`, and the request still gets
correct hidden states, just uncached.

### Encoder and cross-attention memory (OOM risk)

The cache limits above bound *stored* state only. They do **not** bound the
transient GPU memory of a single encode pass. This differs from decoder
self-attention: vLLM's scheduler accounts for decoder tokens and KV blocks
when batching and can preempt decoder requests when KV capacity is pressured.
The custom Reweave encoder does not report its memory-token cost to that
scheduler, so decoder-side scheduling does not protect against a large
encoder batch. Decoder scheduling does not prevent every possible GPU
OOM; it only budgets its own work.

Uncached memories are packed into **one** varlen forward pass, and the
layer loop retains every layer's K/V until `store_sequence` runs
(see `encoder.py`). Transient K/V alone is roughly
`total_encoder_tokens × num_layers × 2 × num_kv_heads × head_dim × 2`
bytes for BF16; for Qwen3-4B (~12 encoder layers, 8 KV heads × 128 dim)
that is ~48 KiB/token, or **~6 GiB per 128k tokens**. This estimate is for retained encoder K/V
alone: hidden states, layer workspaces, cache-write temporaries, decoder
KV, and other GPU allocations increase peak use. A single 128k memory can
already OOM depending on available headroom; batching several uncached
large memories can make the peak much larger.

The encoder cache is not an admission controller:

- A memory larger than `encoder_cache_bytes` can never be cached
  (`store_sequence` returns `None`), so it is re-encoded, paying the full
  transient cost, on **every** request that uses it. This is a cache miss,
  not by itself an error or rejection.
- With the default 6 GiB cache (~119k tokens of capacity at 64-token
  blocks for the stated model/dtype), a 128k-token memory cannot be cached.
- There is currently no Reweave encoder-token admission limit, queue, or
  rejection path. A request that exceeds available GPU memory can fail with
  OOM; it is not automatically held until enough memory is available.

Cross-attention adds GPU memory cost. On a request's first decoder step,
each cross-attention layer projects the encoder hidden states to K/V and
writes them into vLLM's paged cross-attention KV cache. That cache stays
allocated while the request needs it. The K/V projection and cache-write path
can also have temporary tensors live during the write, so peak memory is
higher than the persistent cache size alone. KV-tied layers share the source
layer's cache, but the untied cross-attention layers still need their K/V.
See `modeling_reweave.py`.

For preview deployments, use conservative per-memory token limits and
concurrency, measure peak GPU memory with representative requests, and leave
GPU headroom when sizing `encoder_cache_bytes` and vLLM's decoder KV
cache. Reducing the encoder cache frees GPU memory but reduces cache hits
and can increase re-encoding latency; it does not make arbitrarily large
inputs safe. A request-size check could reject an over-limit memory before encoding,
but it is **not implemented**. A total uncached-token budget with batching
or queueing would also be needed to control combined encoder peaks across
requests.

Possible implementation improvements, not currently implemented:

- **Encoder micro-batching by token budget** would bound the amount of
  uncached encoder work in flight without changing vLLM's scheduler. It can
  lower peak activation/K/V memory, at the cost of serializing parts of a
  batch and potentially increasing latency. It does not eliminate the
  per-request peak or the cross-attention KV requirement.
- **Writing encoder K/V to reserved cache blocks layer by layer** could
  avoid retaining all layers' K/V until the end. This is more invasive and
  needs careful handling of partial writes, cache eviction/pinning, and
  requests too large to cache. It does not bound hidden-state/workspace
  memory or cross-attention KV.
- **Scheduler-integrated admission/queueing** could account for encoder and
  cross-attention token costs across requests, but requires integration with
  vLLM's scheduling and cache lifetimes. For a preview, explicit input and
  concurrency limits are simpler; neither those limits nor the above
  optimizations can rule out OOMs under every GPU allocation pattern.

### Cross-attention and KV tying

Each cross layer projects encoder hidden states through `kv_proj` → K/V
split → `k_norm` on K → RoPE at positions `0..L-1`, and writes them into
vLLM's paged cross-attention KV on the request's first decoder step.
Group 2 queries are rotated at `encoder_len + position`; Group 1 queries
attend the constant empty-context K/V via a chunked pure-torch path.

For KV-tied pairs, training shares `kv_proj` **and** `k_norm` parameters 
(the converter duplicates both under destination names), 
making the pair's K/V identical. The plugin sets vLLM's
`kv_sharing_target_layer_name` on destination layers, so vLLM allocates
**no** KV cache for them and aliases the source layer's cache, saving
cross-attention KV memory.

### Prefix caching

Decoder and encoder caching are **independent**: either side can hit its
cache without affecting the other.

All self-attention layers use a custom `ReweavePrefixCacheSpec`; its
manager caps `cache_blocks` at the last `<|im_start|>assistant` marker in
each prompt, so only pre-marker decoder tokens are eligible for reuse.
The plugin also caps cache *reads* at the same marker: a longer request
caches blocks only up to its own (later) marker, and without a matching
read cap a shorter request sharing that prefix could reuse blocks
containing tokens that are Group 2 for it. However, stock vLLM 0.34 mixes
multimodal feature identifiers into block hashes: the memory's
`mm_position` (encoder-prompt coordinates) overlaps decoder block indices,
so `("mm", identifier, offset)` extra keys poison the first blocks and,
via parent-hash chaining, every later hash, defeating decoder prefix
reuse whenever the memory changes. The plugin
patches `_gen_mm_extra_hash_keys` to drop `memory_layer` keys, restoring
reuse across different memories. This is safe only because the cache spec
above caps cached blocks at the last assistant marker: Group 1 decoder KV
attends the constant empty memory and is memory-independent. Other
modalities' mm keys are preserved. Identical decoder text and identical
memory can still hit the decoder prefix cache. Cross-attention layers use
`ReweaveCrossAttentionSpec` (`prefix_cacheable=False`) whose manager never
caches: cross KV is per-request, written once on the first step, freed
with the request, even for identical memories (the encoder cache
deduplicates encoder compute, but each request still gets its own cross
KV).

Stock vLLM skips encoder scheduling whenever a request's first step
already has `num_computed_tokens > 0` (i.e. a decoder prefix-cache hit),
which leaves the request with **zero cross-attention KV blocks** and no
encoder outputs, silently producing incorrect output. The plugin works
around this with three patches (`__init__.py::load_plugin`):

1. `strip_covered_mm_data` is bypassed so `mm_features[].data` (the raw
   memory token ids) survives to the worker.
2. `_get_encoder_input_updates` is bypassed so the scheduler doesn't
   clear the memory payload after the first step.
3. `KVCacheManager.allocate_slots` is wrapped to inject the real
   `num_encoder_tokens` whenever the scheduler passes 0 for a request
   that has encoder inputs, so cross-attention KV blocks are allocated
   even on decoder prefix hits.

With those in place, `ReweaveModelState.prepare_mm_inputs` lazily encodes
the memory on the worker for prefix-hit requests (going through the same
encoder cache, so encoder-side hits still short-circuit), and
`ReweaveForCausalLM.embed_multimodal` splits encoder items into
backend-written vs. manually-written cross KV: for requests the scheduler
skipped, the plugin writes K/V into the paged cross-attention
cache itself using the request's cross-attention block table.

### Request state

`ReweaveModelState` extends vLLM's `EncoderDecoderModelState` and tracks
the last assistant-marker position per request (computed once at prefill,
held in a persistent buffer for CUDA-graph stability), plus
`has_prefill`/`encoder_outputs` state. Two cross-attention paths exist
per step: a tensor-only **fast path** for pure decode (CUDA-graph
capture) and a **plan path** for prefill/mixed steps.

## Configuration reference

`config.json` fields written by the converter:

| Field | Meaning |
|---|---|
| `model_type` | `"reweave"` |
| `num_encoder_layers` | Memory encoder depth (12) |
| `total_base_lm_decoder_layers` | Interleaved decoder stack size (36) |
| `cross_decoder_layer_indices` | Which stack positions are cross layers |
| `cross_decoder_kv_tied_pairs` | KV-sharing layer pairs |
| `empty_context_token_ids` | Token ids of the wrapped empty memory |
| `rope_cache_size` | RoPE cache size (524288) |
| `max_encoder_cache_states` | Encoder cache sequence cap (64) |
| `encoder_cache_bytes` | Encoder cache tensor budget (the converter writes 6 GiB by default) |

Debugging: set `REWEAVE_DEBUG=1` in the server environment for verbose
logging of the modality processor and cross-attention context.

## Sampling defaults

`generation_config.json` and the HTTP endpoints default to
`temperature=0.9`, `top_k=50`, `top_p=0.8`, `repetition_penalty=1.01`.
Override per request.

If you notice a decline in the model's reasoning and response, remove the repetition penalty by setting it to 1.

## Compatibility and known limitations

- **Validated on**: vLLM 0.34, Python 3.12, single GPU: NVIDIA RTX
  A6000, GH200, A100-SXM4-40GB was covered by targeted GPU smoke
  tests. Other vLLM versions, GPU families beyond these, and 
  tensor parallelism > 1 are untested.
- The custom HTTP routes are not the standard `/v1/chat/completions`;
  use `/v1/reweave/chat/completions`. Tool calls are returned but not
  executed server-side.
- Prefix caching requires `--enable-prefix-caching`; without it all
  decoder KV is recomputed per request (correct, just slower). Encoder
  and decoder cache hits are separate mechanisms: an identical memory can
  hit the encoder cache even when decoder text differs, while a decoder hit
  still needs that request's encoder output and cross-attention KV.
- vLLM 0.34 may log a generic encoder-decoder warning mentioning that
  prefix caching is disabled. With the Reweave plugin and
  `--enable-prefix-caching`, prefix caching remained enabled in testing;
  check the resolved engine config or nonzero cache-hit metrics to confirm
  it is active for your run.
- Cross-attention KV is never shared across requests, even for identical
  memories: encoder compute is cached, cross KV is not.
- A memory larger than the whole encoder cache (`encoder_cache_bytes`)
  is still served correctly but is re-encoded on every request; see
  "Encoder and cross-attention memory" above for the OOM implications.
- Encoder compute memory is transient and unbudgeted: a batch of large
  uncached memories in one scheduling step can OOM the engine. There is
  no request rejection or queueing for encoder load.
- CUDA graphs: prefill/mixed steps use dynamic grouping; vLLM 0.34 forces
  `FULL_DECODE_ONLY` for encoder-decoder models. Full-graph batches may
  include padded token rows. The plugin uses vLLM's padding mask to keep
  those rows out of request-metadata gathers and gives them a safe RoPE
  position without changing real-token positions or empty-memory handling.
- A prompt with no `<|im_start|>assistant` marker treats every token as
  Group 2 (all tokens attend the memory).
- Very long memories are bounded by GPU memory and `rope_cache_size`, not
  by a hard token limit, but see "Encoder and cross-attention memory": long
  *uncached* memories are the main OOM risk.

## Development

The plugin is a plain `src/`-layout package; install it editable
(`pip install -e ./vllm_reweave`) and serve a converted checkpoint to test
changes end to end.

## License

Apache-2.0
