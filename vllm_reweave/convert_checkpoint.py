#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a Reweave training checkpoint + Qwen3-4B base weights into a
single HF-format model directory that vLLM can serve via the vllm_reweave
plugin.

Usage:
    python convert_checkpoint.py \
        --checkpoint /path/to/reweave_ckpt_latest_normal_1000.pt \
        --output ./reweave-vllm-4b

The base model is fixed to ``BASE_MODEL_ID`` below — the checkpoint is
trained against exactly that model. Its safetensors are expected at
``DEFAULT_BASE_DIR`` (shared with ``train_reweave.py``); if they are not
there the script downloads them into that directory (unless
``--local-base-dir`` points elsewhere). The tokenizer always comes
from ``BASE_MODEL_ID`` on HF. It merges LoRA adapters (W += (B @ A) * alpha/r) and copies the
fully trained weights, mirroring ``reweave/initialization.py``.

Memory-efficient: base weights are read lazily per tensor, the checkpoint
is memory-mapped, and output shards are flushed incrementally, so the peak
RAM stays around a few GiB regardless of model size.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# The only base model this converter supports: the Reweave checkpoint is
# trained against cosense-labs/Qwen3-4B-Thinking-2507, so weights and
# tokenizer always come from this HF repo (or --local-base-dir for weights).
BASE_MODEL_ID = "cosense-labs/Qwen3-4B-Thinking-2507"

# Local directory the base model is expected at / downloaded into. Shared
# with train_reweave.py so weights are only fetched once per checkout.
DEFAULT_BASE_DIR = "./downloaded_models/Qwen3-4B-Thinking-2507"

# Flush pending output tensors to a shard once this many bytes accumulate.
SHARD_TARGET_BYTES = 2 * 1024**3

# Stock Qwen3 thinking template condition; the converter rewrites it so the
# ``preserve_thinking`` chat-template kwarg keeps reasoning from all
# historical assistant turns. Default is true (preserve); pass
# ``preserve_thinking=false`` for stock Qwen3 drop-reasoning behavior.
_THINKING_COND = "{%- if loop.index0 > ns.last_query_index %}"
_THINKING_COND_PATCHED = (
    "{%- if (preserve_thinking | default(true)) or "
    "loop.index0 > ns.last_query_index %}"
)


def _transformers_version() -> str | None:
    try:
        import transformers
        return transformers.__version__
    except Exception:
        return None


def _patch_chat_template(out_dir: str) -> None:
    """Bake ``preserve_thinking`` support into the emitted chat template."""
    jinja_path = os.path.join(out_dir, "chat_template.jinja")
    if os.path.exists(jinja_path):
        with open(jinja_path) as f:
            text = f.read()
        if _THINKING_COND_PATCHED in text:
            return
        if text.count(_THINKING_COND) == 1:
            with open(jinja_path, "w") as f:
                f.write(text.replace(_THINKING_COND, _THINKING_COND_PATCHED, 1))
            print("  chat template patched for preserve_thinking")
            return
        print("  warning: chat template thinking condition not found; "
              "preserve_thinking will be unsupported")
        return
    # Fallback: template embedded in tokenizer_config.json.
    cfg_path = os.path.join(out_dir, "tokenizer_config.json")
    if not os.path.exists(cfg_path):
        return
    with open(cfg_path) as f:
        cfg = json.load(f)
    template = cfg.get("chat_template")
    if not isinstance(template, str):
        return
    if _THINKING_COND_PATCHED in template:
        return
    if template.count(_THINKING_COND) == 1:
        cfg["chat_template"] = template.replace(
            _THINKING_COND, _THINKING_COND_PATCHED, 1
        )
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
        print("  chat template patched for preserve_thinking")
    else:
        print("  warning: chat template thinking condition not found; "
              "preserve_thinking will be unsupported")


class LazyShardSet:
    """Random-access view over HF safetensors shards.

    Keeps shard handles open and loads tensors on demand, so the full base
    model never has to reside in RAM at once.
    """

    def __init__(self, model_dir: str):
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
        else:
            files = sorted(
                f
                for f in os.listdir(model_dir)
                if f.startswith("model") and f.endswith(".safetensors")
            )
        self._handles = []
        self._key_to_handle = {}
        for fn in files:
            h = safe_open(
                os.path.join(model_dir, fn), framework="pt", device="cpu"
            )
            self._handles.append(h)
            for key in h.keys():
                self._key_to_handle[key] = h

    def __len__(self) -> int:
        return len(self._key_to_handle)

    def __contains__(self, key: str) -> bool:
        return key in self._key_to_handle

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._key_to_handle[key].get_tensor(key)

    def get(self, key: str, default=None):
        h = self._key_to_handle.get(key)
        return h.get_tensor(key) if h is not None else default


def strip_prefix(key: str) -> str:
    for p in ("reweave.", "model."):
        if key.startswith(p):
            return key[len(p):]
    return key


def load_arch_config(path: str) -> dict:
    """Load reweave_arch.json — the architecture/LoRA hyperparameters the
    converter needs. This file is the single source of truth on the serving
    side; it is NOT read from training code."""
    with open(path) as f:
        arch = json.load(f)
    for required in (
        "num_encoder_layers",
        "total_base_lm_decoder_layers",
        "cross_decoder_layer_indices",
        "cross_decoder_kv_tied_pairs",
        "lora",
    ):
        if required not in arch:
            raise ValueError(f"{required} missing from {path}")
    return arch


def _lora_scale(lora_cfg: dict) -> float:
    return lora_cfg.get("alpha", 1) / lora_cfg.get("r", 1)


def convert(
    base_dir: str,
    ckpt_path: str,
    tokenizer_dir: str,
    out_dir: str,
    arch_config_path: str,
):
    print(f"Loading base weights from {base_dir} ...")
    qwen = LazyShardSet(base_dir)
    print(f"  {len(qwen)} tensors")
    with open(os.path.join(base_dir, "config.json")) as f:
        base_cfg = json.load(f)

    # Architecture + LoRA hyperparameters come from reweave_arch.json —
    # the serving-side source of truth, decoupled from training code.
    arch = load_arch_config(arch_config_path)
    num_enc = int(arch["num_encoder_layers"])
    total_dec = int(arch["total_base_lm_decoder_layers"])
    cross_indices = [int(i) for i in arch["cross_decoder_layer_indices"]]
    tied_pairs = [
        (int(s), int(d)) for s, d in arch["cross_decoder_kv_tied_pairs"]
    ]
    lora = arch["lora"]

    # Validate the architecture fields through ReweaveConfig's getters:
    # they enforce sorted/unique/in-range layer indices and tied-pair rules,
    # so a malformed reweave_arch.json fails here instead of producing a
    # silently wrong checkpoint.
    try:
        from vllm_reweave.config import ReweaveConfig
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
        from vllm_reweave.config import ReweaveConfig
    cfg = ReweaveConfig(
        num_encoder_layers=num_enc,
        total_base_lm_decoder_layers=total_dec,
        cross_decoder_layer_indices=cross_indices,
        cross_decoder_kv_tied_pairs=tied_pairs,
    )
    cross_indices = list(cfg.get_cross_decoder_layer_indices())
    cross_set = frozenset(cross_indices)
    tied_pairs = [tuple(p) for p in cfg.get_cross_decoder_kv_tied_pairs()]
    tied_dst = {s: d for s, d in tied_pairs}
    enc_lora_scale = _lora_scale(lora["encoder"])
    dec_lora_scale = _lora_scale(lora["decoder"])
    cross_lora_scale = _lora_scale(lora["cross_decoder"])

    print(f"Loading reweave checkpoint {ckpt_path} ...")
    try:
        # mmap=True keeps tensors file-backed: pages load on demand and stay
        # reclaimable, so the checkpoint never has to fit in RAM.
        ckpt = torch.load(
            ckpt_path, map_location="cpu", weights_only=False, mmap=True
        )
    except Exception as e:
        print(f"  mmap load unavailable ({e}); using regular load")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("reweave_model_subset", ckpt.get("state_dict", ckpt))
    print(f"  {len(sd)} entries")

    # Tied destinations normally omit kv_proj/k_norm (training ties the
    # Parameters), but an untied checkpoint may still carry them — in that
    # case the destination's own weights win and no duplication happens.
    tied_dst_has_own = set()
    for _s, _d in tied_pairs:
        for _name in ("kv_proj.weight", "k_norm.weight"):
            _n = f"reweave.layers.{_d}.cross_attn.{_name}"
            if _n in sd or _n + ".weight" in sd:
                tied_dst_has_own.add((_d, _name))

    # Index checkpoint entries.
    def get(*names):
        for n in names:
            if n in sd:
                return sd[n]
            if n + ".weight" in sd:
                return sd[n + ".weight"]
        return None

    os.makedirs(out_dir, exist_ok=True)

    # Streaming output: tensors accumulate in `pending` and flush to a
    # safetensors shard every SHARD_TARGET_BYTES. Shard files get temporary
    # names and are renamed to the final ``-of-N`` form once the total count
    # is known.
    pending: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    total_bytes = 0
    shard_idx = 0
    key_shard: dict[str, int] = {}

    def flush():
        nonlocal pending_bytes, shard_idx
        if not pending:
            return
        shard_idx += 1
        si = shard_idx
        tensors = {}
        seen = set()
        for k, t in pending.items():
            t = t.contiguous()
            # KV-tied pairs store the same tensor under two keys; safetensors
            # rejects shared storage, so clone duplicates within a shard.
            ptr = t.untyped_storage().data_ptr()
            if ptr in seen:
                t = t.clone()
            else:
                seen.add(ptr)
            tensors[k] = t
            key_shard[k] = si
        tmp = f"model-{si:05d}-of-tmp.safetensors"
        save_file(
            tensors, os.path.join(out_dir, tmp), metadata={"format": "pt"}
        )
        print(f"  wrote shard {si} ({len(tensors)} tensors)")
        pending.clear()
        pending_bytes = 0

    def put(key: str, tensor: torch.Tensor):
        nonlocal pending_bytes, total_bytes
        if key in pending:
            raise ValueError(f"duplicate output key {key}")
        pending[key] = tensor
        nbytes = tensor.numel() * tensor.element_size()
        pending_bytes += nbytes
        total_bytes += nbytes
        if pending_bytes >= SHARD_TARGET_BYTES:
            flush()

    def qwen_layer(i: int) -> dict[str, torch.Tensor]:
        """Return base weights for HF Qwen3 layer i (unprefixed keys)."""
        p = f"model.layers.{i}."
        res = {}
        for suf in (
            "self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.v_proj.weight", "self_attn.o_proj.weight",
            "self_attn.q_norm.weight", "self_attn.k_norm.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
            "input_layernorm.weight", "post_attention_layernorm.weight",
        ):
            for cand in (p + suf, suf):
                if cand in qwen:
                    res[suf] = qwen[cand]
                    break
                # unprefixed layers.N variant
                alt = f"layers.{i}." + suf
                if alt in qwen:
                    res[suf] = qwen[alt]
                    break
        return res

    def emit_layer_weights(
        out_prefix: str,
        base_idx: int,
        ckpt_prefix: str,
        lora_prefix: str,
        lora_scale: float = 1.0,
    ):
        """Emit self_attn/mlp/norm weights for one decoder layer."""
        base = qwen_layer(base_idx)
        ck = {strip_prefix(k): v for k, v in sd.items()
              if strip_prefix(k).startswith(ckpt_prefix)}

        # qkv fused: [q;k;v] rows
        qkv = torch.cat(
            [base["self_attn.q_proj.weight"],
             base["self_attn.k_proj.weight"],
             base["self_attn.v_proj.weight"]], dim=0
        ).float()
        # LoRA on qkv_proj: fused A [3r, in] -> q|k|v chunks of r rows each;
        # B is stored split as lora_B.{q,k,v}.weight.
        lqkv_a = get(f"{lora_prefix}.self_attn.qkv_proj.lora_A")
        lqkv_bq = get(f"{lora_prefix}.self_attn.qkv_proj.lora_B.q")
        lqkv_bk = get(f"{lora_prefix}.self_attn.qkv_proj.lora_B.k")
        lqkv_bv = get(f"{lora_prefix}.self_attn.qkv_proj.lora_B.v")
        if lqkv_a is not None:
            # q/k/v row boundaries come from the base weight shapes, not
            # hardcoded head counts.
            q_rows = base["self_attn.q_proj.weight"].shape[0]
            kv_rows = base["self_attn.k_proj.weight"].shape[0]
            aq, ak, av = lqkv_a.float().chunk(3, dim=0)
            qkv[:q_rows] += (lqkv_bq.float() @ aq) * lora_scale
            qkv[q_rows : q_rows + kv_rows] += (lqkv_bk.float() @ ak) * lora_scale
            qkv[q_rows + kv_rows :] += (lqkv_bv.float() @ av) * lora_scale
        put(f"{out_prefix}.self_attn.qkv_proj.weight", qkv.to(torch.bfloat16))

        def lora_linear(group, name, base_w):
            # group is "self_attn" or "mlp"; name is e.g. "o_proj"/"gate_proj".
            a = get(f"{lora_prefix}.{group}.{name}.lora_A")
            b = get(f"{lora_prefix}.{group}.{name}.lora_B")
            if a is None or b is None:
                return base_w.float()
            return (base_w.float() + (b.float() @ a.float()) * lora_scale)

        put(f"{out_prefix}.self_attn.o_proj.weight",
            lora_linear("self_attn", "o_proj",
                        base["self_attn.o_proj.weight"]).to(torch.bfloat16))
        # Fused SwiGLU layout matching the vLLM plugin's ReweaveMLP
        # (MergedColumnParallelLinear + SiluAndMul): rows [gate; up].
        gate_w = lora_linear("mlp", "gate_proj",
                             base["mlp.gate_proj.weight"])
        up_w = lora_linear("mlp", "up_proj",
                           base["mlp.up_proj.weight"])
        put(f"{out_prefix}.mlp.gate_up_proj.weight",
            torch.cat([gate_w, up_w], dim=0).to(torch.bfloat16))
        put(f"{out_prefix}.mlp.down_proj.weight",
            lora_linear("mlp", "down_proj",
                        base["mlp.down_proj.weight"]).to(torch.bfloat16))

        # Norms: prefer checkpoint (trained), fall back to base.
        for norm in ("input_layernorm", "post_attention_layernorm",
                     "self_attn.q_norm", "self_attn.k_norm"):
            key = f"{ckpt_prefix}.{norm}.weight"
            w = ck.get(key)
            if w is None:
                w = ck.get(f"{ckpt_prefix}.{norm}.weight")
            if w is None:
                # try direct checkpoint key forms
                w = get(f"{lora_prefix}.{norm}.weight")
            if w is None:
                base_key = norm + ".weight"
                w = base.get(base_key)
            if w is not None:
                put(f"{out_prefix}.{norm}.weight", w.to(torch.bfloat16))

    # ---- decoder: single interleaved stack, mirroring ReweaveLM.layers ----
    # Position i is a cross-decoder layer iff i is in the training config's
    # cross_decoder_layer_indices. Every layer starts from the matching Qwen
    # base layer's weights, then merges the checkpoint's LoRA.
    for i in range(total_dec):
        emit_layer_weights(
            f"model.layers.{i}", i,
            f"layers.{i}",
            f"reweave.layers.{i}",
            lora_scale=cross_lora_scale if i in cross_set else dec_lora_scale,
        )
        if i not in cross_set:
            continue

        # Cross-attention projections are fully fine-tuned (no LoRA).
        # Checkpoint may store fused ``kv_proj.weight`` or split
        # ``k_proj``/``v_proj`` (training fuses them at load time).
        cp = f"reweave.layers.{i}.cross_attn"
        cross_w = {}
        for name in ("q_proj.weight", "o_proj.weight", "q_norm.weight",
                     "k_norm.weight"):
            w = get(f"{cp}.{name}")
            if w is not None:
                cross_w[name] = w.to(torch.bfloat16)
        kv_w = get(f"{cp}.kv_proj.weight")
        if kv_w is None:
            kw = get(f"{cp}.k_proj.weight")
            vw = get(f"{cp}.v_proj.weight")
            if kw is not None and vw is not None:
                kv_w = torch.cat([kw, vw], dim=0)
        if kv_w is not None:
            cross_w["kv_proj.weight"] = kv_w.to(torch.bfloat16)
        w = get(f"reweave.layers.{i}.cross_attn_layernorm.weight")
        if w is not None:
            put(f"model.layers.{i}.cross_attn_layernorm.weight",
                w.to(torch.bfloat16))
        for name, w16 in cross_w.items():
            put(f"model.layers.{i}.cross_attn.{name}", w16)

        # KV-tied pairs: training ties the kv_proj and k_norm Parameters, so
        # the destination checkpoint omits them. Emit the source's weights
        # under the destination names as soon as the source layer is
        # processed (source always precedes destination in the stack).
        dst = tied_dst.get(i)
        if dst is not None:
            for name in ("kv_proj.weight", "k_norm.weight"):
                if name in cross_w and (dst, name) not in tied_dst_has_own:
                    put(f"model.layers.{dst}.cross_attn.{name}",
                        cross_w[name])

    # ---- encoder: shares the first num_encoder_layers decoder weights +
    # trained deltas (reweave/initialization.py duplicates them).
    for i in range(num_enc):
        emit_layer_weights(
            f"model.encoder_block.encoder_layers.{i}", i,
            f"encoder_block.{i}",
            f"reweave.encoder_block.{i}",
            lora_scale=enc_lora_scale,
        )
    w = get("reweave.encoder_block.norm.weight")
    if w is not None:
        put("model.encoder_block.norm.weight", w.to(torch.bfloat16))
    w = get("reweave.norm.weight")
    if w is None:
        w = get("model.norm.weight")
    base_norm = qwen.get("model.norm.weight", qwen.get("norm.weight"))
    put("model.norm.weight",
        (w if w is not None else base_norm).to(torch.bfloat16))

    # ---- embeddings (tied) ----
    emb = get("reweave.embed_tokens.weight", "model.embed_tokens.weight")
    if emb is None:
        emb = qwen.get("model.embed_tokens.weight",
                       qwen.get("embed_tokens.weight"))
    put("model.embed_tokens.weight", emb.to(torch.bfloat16))

    flush()

    # ---- shards + index ----
    n_shards = shard_idx
    weight_map = {
        k: f"model-{si:05d}-of-{n_shards:05d}.safetensors"
        for k, si in key_shard.items()
    }
    for si in range(1, n_shards + 1):
        os.replace(
            os.path.join(out_dir, f"model-{si:05d}-of-tmp.safetensors"),
            os.path.join(out_dir, f"model-{si:05d}-of-{n_shards:05d}.safetensors"),
        )
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total_bytes},
                   "weight_map": weight_map}, f)
    print(f"  wrote index ({len(weight_map)} tensors, {n_shards} shards)")

    # ---- config ----
    empty_ids = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        empty_ids = tok(
            "<|im_start|>memory_layer\n<|im_end|>",
            add_special_tokens=False,
            return_tensors=None,
        )["input_ids"]
    except Exception as e:
        print(f"  warning: could not tokenize empty context: {e}")

    num_heads = int(base_cfg["num_attention_heads"])
    hidden = int(base_cfg["hidden_size"])
    head_dim = int(base_cfg.get("head_dim") or hidden // num_heads)
    config = {
        "architectures": ["ReweaveForCausalLM"],
        "model_type": "reweave",
        "hidden_size": hidden,
        "intermediate_size": int(base_cfg["intermediate_size"]),
        "num_attention_heads": num_heads,
        "num_key_value_heads": int(base_cfg["num_key_value_heads"]),
        "num_hidden_layers": total_dec,
        "head_dim": head_dim,
        "rms_norm_eps": float(base_cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": int(base_cfg.get("rope_theta", 5000000)),
        "max_position_embeddings": int(
            base_cfg.get("max_position_embeddings", 262144)
        ),
        "vocab_size": int(base_cfg["vocab_size"]),
        "bos_token_id": base_cfg.get("bos_token_id"),
        "eos_token_id": base_cfg.get("eos_token_id"),
        # vLLM's encoder-decoder prompt path requires a decoder start token;
        # our processor skips prepending it, so any valid id works.
        "decoder_start_token_id": base_cfg.get("bos_token_id"),
        "tie_word_embeddings": bool(base_cfg.get("tie_word_embeddings", True)),
        # transformers' tokenizer loader uses this field to decide whether a
        # mistral-regex patch is needed; keep the base model's provenance.
        "transformers_version": (
            base_cfg.get("transformers_version")
            or _transformers_version()
        ),
        "torch_dtype": "bfloat16",
        "num_encoder_layers": num_enc,
        "total_base_lm_decoder_layers": total_dec,
        # Interleaved cross-decoder layout from the training config.
        "cross_decoder_layer_indices": cross_indices,
        "cross_decoder_kv_tied_pairs": [list(p) for p in tied_pairs],
        "empty_context_token_ids": empty_ids,
        "rope_cache_size": 524288,
        "max_encoder_cache_states": 64,
        "encoder_cache_bytes": 6 * 1024**3,
    }

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        tok.save_pretrained(out_dir)
        _patch_chat_template(out_dir)
    except Exception as e:
        print(f"  warning: tokenizer copy failed: {e}")

    # Generation defaults (recommended sampling).
    gen = {
        "temperature": 0.9,
        "top_k": 50,
        "top_p": 0.8,
        "repetition_penalty": 1.01,
        "do_sample": True,
    }
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump(gen, f, indent=2)

    print(f"Done -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--local-base-dir", default=None,
                    help="Use a local dir with the base model's safetensors "
                         f"instead of {DEFAULT_BASE_DIR} (tokenizer still "
                         f"comes from {BASE_MODEL_ID} on HF)")
    ap.add_argument(
        "--arch-config",
        default=str(Path(__file__).resolve().parent / "reweave_arch.json"),
        help="Path to reweave_arch.json (architecture + LoRA hyperparameters)",
    )
    args = ap.parse_args()

    base_dir = args.local_base_dir or DEFAULT_BASE_DIR
    has_weights = os.path.isdir(base_dir) and (
        os.path.exists(os.path.join(base_dir, "model.safetensors.index.json"))
        or any(f.endswith(".safetensors") for f in os.listdir(base_dir))
    )
    if not has_weights:
        print(f"Base model safetensors not found in {base_dir}; "
              f"downloading {BASE_MODEL_ID} ...")
        from huggingface_hub import snapshot_download
        snapshot_download(BASE_MODEL_ID, local_dir=base_dir)
    if not os.path.exists(os.path.join(base_dir, "config.json")):
        raise FileNotFoundError(
            f"Base model config.json not found in {base_dir}; expected a "
            f"full {BASE_MODEL_ID} snapshot there."
        )
    base_dir = os.path.abspath(base_dir)
    # Tokenizer always comes from the base model's HF repo (small, cached).
    convert(base_dir, args.checkpoint, BASE_MODEL_ID, args.output,
            args.arch_config)


if __name__ == "__main__":
    main()
