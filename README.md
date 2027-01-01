# Reweave

Code and artifacts for **Reweave**, a memory-augmented language model:
a Qwen3-4B-style decoder with a separate causal **memory encoder** that
decoder layers cross-attend to. A `memory_layer` text supplied per request
is encoded once and attended during generation, giving the model a
persistent memory channel without growing the prompt.

Blog Post: ["A Memory-Augmented Large Language Model"](https://jonathan-okorie.cosenselabs.com/posts/a-memory-augmented-llm).

**Other Links:** [Reweave preview model on Hugging Face](https://huggingface.co/cosense-labs/Reweave-5.5B-Research-Preview) · [Reweave preview datasets on Hugging Face](https://huggingface.co/datasets/cosense-labs/Reweave-Preview-Datasets)

## Acknowledgements

This research was supported in part by [Lambda, Inc.](https://lambda.com).

## Repo layout

| Path | Contents |
|---|---|
| `reweave/` | Training implementation: model (`modeling_reweave.py`), encoder/decoder layers, LoRA, KV cache, RoPE, trainer |
| `train_reweave.py` | Training entry point (architecture config, LoRA ranks, LR schedule, dataset list) |
| `create_dataloaders.py` | Bucketed/parquet dataloaders over the SFT datasets |
| `vllm_reweave/` | vLLM serving plugin: model definition, encoder cache, HTTP endpoints, checkpoint converter. Docs in `vllm_reweave/REWEAVE_VLLM.md` |
| `mini_eval_results/` | Per-request eval outputs (JSONL) + `EVAL_SUMMARY.md` |

## Downloads required

Training needs two things downloaded up front; both commands use the `hf`
CLI (`pip install huggingface_hub`):

```bash
# Base model weights (Qwen3-4B-Thinking-2507, ~8 GB)
hf download cosense-labs/Qwen3-4B-Thinking-2507 \
    --local-dir ./downloaded_models/Qwen3-4B-Thinking-2507

# SFT datasets (parquet files under train-ready/)
hf download --repo-type dataset cosense-labs/Reweave-Preview-Datasets \
    --local-dir Reweave-Preview-Datasets
```

`train_reweave.py` fails fast with these commands in the error if either
is missing. The tokenizer (`cosense-labs/Reweave-5.5B-Research-Preview`)
downloads automatically into the default Hugging Face cache.

### Using your own dataset

You don't have to use the preview datasets. `train_reweave.py` reads
whatever parquet paths are listed in `REWEAVE_DATASETS` (and
`REWEAVE_VAL_CRITERIA` for validation holdouts), so you can point it at
your own files. Each parquet needs these columns:

| Column | Required | Contents |
|---|---|---|
| `conversations` | yes | Chat message list (`role`/`content`, optional `reasoning_content`, tool fields); must end with an assistant turn since loss is computed on the last assistant turn |
| `context` | yes | Memory layer text for that row (string or null) |
| `total_token_count` | yes | Total token count, used for length bucketing |
| `tools` | no | Tool definitions for that row; rows without it train without tools |

`conv_token_count`, `context_token_count`, and
`assistant_target_token_count` in the preview datasets are informational
metadata the training code never reads.

Two caveats for custom data:

- Rows are bucketed by `total_token_count` and only buckets enabled in
  `BUCKETS_IN_USE`/`BATCH_SIZE_PER_BUCKET` are used; anything above the
  largest enabled bucket (currently 16,384 tokens) is silently skipped.
- `load_bucketed_pools` validates that the required columns exist and
  raises a clear error listing what is missing.

`vllm_reweave/convert_checkpoint.py` reuses `./downloaded_models/Qwen3-4B-Thinking-2507`
automatically: if the safetensors are already there it uses them, otherwise
it downloads them into that same directory, so the base model is only
fetched once per checkout.

## Credentials (.env)

Training needs credentials, configured through a `.env` file in the repo
root. Copy the template and fill in your values:

```bash
cp .env.example .env
```

| Variable | Purpose | Where to get it |
|---|---|---|
| `WANDB_API_KEY` | API key for [Weights & Biases](https://wandb.ai) experiment logging. | <https://wandb.ai/authorize> |
| `WANDB_ENTITY` | Your W&B username or team name — the entity the runs are logged under. | Your W&B profile/settings |

Both `train_reweave.py` and `reweave/trainer.py` call `load_dotenv()`, so
the `.env` file is picked up automatically — no manual exports needed.
Alternatively, skip `.env` entirely and run `wandb login` once (stores
your key in `~/.netrc`); `WANDB_ENTITY` can still be exported or added
to `.env`.

The trainer logs metrics to two W&B runs (`reweave_train_run` for training
loss/LR and `reweave_val_run` for validation losses per criterion). W&B is
optional: to train without it, either set `WANDB_MODE=disabled` (makes
`wandb.init` a no-op) or delete the `wandb` calls in
`reweave/trainer.py`. Note that even with W&B disabled the trainer still
writes a JSONL metrics log and text logs under `reweave_checkpoints/`.

`.env` is gitignored, so your keys won't be committed.

## Quick start

**Run the preview model (HF):**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "cosense-labs/Reweave-5.5B-Research-Preview",
    trust_remote_code=True, dtype="auto",
).to("cuda").eval()
tok = AutoTokenizer.from_pretrained(
    "cosense-labs/Reweave-5.5B-Research-Preview"
)

messages = [{"role": "user", "content": "What is my project name?"}]
prompt = tok.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(
    **inputs,
    memory_layer="The user is working on the Reweave project.",
    reweave_tokenizer=tok,
    max_new_tokens=512,
)
```

Full HF usage and vLLM serving instructions live in
`Reweave-5.5B-Research-Preview/README.md` (in the HF repo) and
`vllm_reweave/REWEAVE_VLLM.md` (in this github repo).

**Train your own:**

```bash
uv sync
uv run python -u train_reweave.py 2>&1 | tee -a train.log     # see --help for checkpoint/resume flags
```

Training is memory-hungry: the default bucket config can exceed 48 GB when
a large bucket is sampled. On smaller GPUs, reduce `BUCKETS_IN_USE` /
`BATCH_SIZE_PER_BUCKET` in `train_reweave.py`, and consider running with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation.

`train_reweave.py` expects the parquet files under
`Reweave-Preview-Datasets/train-ready/` and initializes from
`cosense-labs/Qwen3-4B-Thinking-2507` weights. Architecture and LoRA
hyperparameters are defined inline in the script; vLLM serving-side equivalents
live in `vllm_reweave/reweave_arch.json`.

During startup the loader prints "Missing keys" for weights with no
counterpart in the base Qwen checkpoint. Reweave-specific entries
(`encoder_block.`, `cross_attn.`) are expected: they keep their
initialization and are overwritten once the Reweave training checkpoint
loads. A missing report for base-model weights (`layers.`, `embed_tokens`,
etc.) indicates a corrupt or mismatched base checkpoint.

**Serve a checkpoint on vLLM:** convert a `.pt` checkpoint with
`vllm_reweave/convert_checkpoint.py`, then install the plugin (see
`REWEAVE_VLLM.md` for the pip-from-GitHub command).

## Results snapshot

`mini_eval_results/EVAL_SUMMARY.md` has the full breakdown. Headlines:
AIME 56.7% and GPQA 50% raw (near baseline once truncation is accounted
for), 100% on memory QA and memory-layer tool use, but weak abstention
(5%) and source attribution (56.5%). The blog post covers the design,
training run, and sample generations in detail.

## License

Apache-2.0
