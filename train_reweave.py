import argparse

import torch
import torch._dynamo
from dotenv import load_dotenv
from transformers import AutoTokenizer

from create_dataloaders import build_dataloaders
from reweave.config import MemoryCrossDecoderConfig, MemoryEncoderConfig, ReweaveConfig
from reweave.initialization import load_reweave_from_qwen_4b_weights
from reweave.lora import LoRAConfig
from reweave.modeling_reweave import ReweaveLM
from reweave.trainer import Trainer

torch._dynamo.config.capture_scalar_outputs = True

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument(
    "--load_whole_checkpoint",
    type=str,
    default="",
    help="The filename (with extention) of the checkpoint in the checkpoint dir eg reweave_ckpt_best_val_loss.pt",
)
parser.add_argument(
    "--load_just_checkpoint_params",
    type=str,
    default="",
    help="The filename (with extention) of the checkpoint in the checkpoint dir eg reweave_ckpt_best_val_loss.pt",
)
parser.add_argument(
    "--load_scheduler_optimizer_and_weights",
    type=str,
    default="",
    help="The filename (with extention) of the checkpoint in the checkpoint dir eg reweave_ckpt_best_val_loss.pt",
)
parser.add_argument(
    "--load_optimizer_and_weights",
    type=str,
    default="",
    help="The filename (with extention) of the checkpoint in the checkpoint dir eg reweave_ckpt_best_val_loss.pt",
)

parser.add_argument("--checkpoint_dir", type=str, default="reweave_checkpoints")
parser.add_argument("--val_dataset_seed", type=int, default=45, help="validation dataset seed")
parser.add_argument("--max_steps", type=int, default=None, help="stop right after this many optimizer steps (for smoke tests)")
parser.add_argument("--log_every", type=int, default=10)
parser.add_argument("--cross_attn_qkv_peak_lr", type=float, default=6e-5, help="cross-attention Q/KV projection peak LR")
parser.add_argument("--norm_peak_lr", type=float, default=6e-5, help="norm parameter peak LR")
parser.add_argument("--cross_attn_o_peak_lr", type=float, default=3e-5, help="cross-attention O projection peak LR")
parser.add_argument("--encoder_lora_peak_lr", type=float, default=2e-4, help="encoder LoRA peak LR")
parser.add_argument("--decoder_lora_peak_lr", type=float, default=2e-4, help="decoder LoRA peak LR")
parser.add_argument(
    "--num_encoder_decoder_lora_freeze_steps",
    type=int,
    default=50,
    help="optimizer steps to keep encoder/decoder LoRA LR at zero before warmup",
)
parser.add_argument("--adamw_beta1", type=float, default=0.9, help="AdamW beta1 (default: 0.9)")
parser.add_argument("--adamw_beta2", type=float, default=0.97, help="AdamW beta2 (default: 0.97)")
parser.add_argument("--adamw_eps", type=float, default=1e-7, help="AdamW epsilon (default 1e-7)")
args = parser.parse_args()

BUCKETS_IN_USE = {
    4_096: (None, 4_096),
    8_192: (4_096, 8_192),
    16_384: (8_192, 16_384),
    # 32_768: (16_384, 32_768),
    # 49_152: (32_768, 49_152),
    # 65_536: (49_152, 65_536),
    # 81_920: (65_536, 81_920),
}

BATCH_SIZE_PER_BUCKET = {
    4096: 32,
    8192: 24,
    16_384: 10,
    # 32_768: 8,
    # 49_152: 5,
    # 65_536: 4,
    # 81_920: 2,
}

TRAIN_BUCKET_PROBS = {
    4096: 0.35,
    8192: 0.35,
    16_384: 0.3,
    # 32_768: 0.35,
    # 49_152: 0.05,
    # 65_536: 0.05,
    # 81_920: 0.05,
}

PARENT_DS_PATH = "Reweave-Preview-Datasets/train-ready"
# Dataset paths relative to the repo root, without ".parquet"
AGENT_TRACES_AND_TOOLS = "agent-traces-and-tool-call"
AUGMENTED = "augmentation"
PRE_NON_THINK_GEN = "pre-non-think-generated"
THINK = "think"

REWEAVE_DATASETS: list[str] = [
    f"{PARENT_DS_PATH}/{AGENT_TRACES_AND_TOOLS}/coding_traces_memory",
    f"{PARENT_DS_PATH}/{AGENT_TRACES_AND_TOOLS}/step_tools",
    f"{PARENT_DS_PATH}/{AGENT_TRACES_AND_TOOLS}/tool_abstention_memory",

    f"{PARENT_DS_PATH}/{AUGMENTED}/conv_and_memory_recall",
    f"{PARENT_DS_PATH}/{AUGMENTED}/conversation_recall",
    f"{PARENT_DS_PATH}/{AUGMENTED}/memory_recall",
    f"{PARENT_DS_PATH}/{AUGMENTED}/memory_unrelated",
    f"{PARENT_DS_PATH}/{AUGMENTED}/source_attribution",

    f"{PARENT_DS_PATH}/{PRE_NON_THINK_GEN}/chatqa_v1",
    f"{PARENT_DS_PATH}/{PRE_NON_THINK_GEN}/hotpot",
    f"{PARENT_DS_PATH}/{PRE_NON_THINK_GEN}/long_align",
    f"{PARENT_DS_PATH}/{PRE_NON_THINK_GEN}/long_cite",
    f"{PARENT_DS_PATH}/{PRE_NON_THINK_GEN}/synthetic",

    f"{PARENT_DS_PATH}/{THINK}/claude",
    f"{PARENT_DS_PATH}/{THINK}/constrain",
    f"{PARENT_DS_PATH}/{THINK}/deepseek",
    f"{PARENT_DS_PATH}/{THINK}/kimi",
    f"{PARENT_DS_PATH}/{THINK}/multi_turn_conv",
    f"{PARENT_DS_PATH}/{THINK}/step_conv"
]

# criterion -> [(dataset path, rows to hold out in total across buckets)]
REWEAVE_VAL_CRITERIA = {
    "conv_and_memory_recall": [
        (f"{PARENT_DS_PATH}/{AUGMENTED}/conversation_recall", 16),
        (f"{PARENT_DS_PATH}/{AUGMENTED}/memory_recall", 16),
    ],
    "just_memory_layer_context": [
        (f"{PARENT_DS_PATH}/{PRE_NON_THINK_GEN}/{n}", 16)
        for n in (
            "chatqa_v1",
            "hotpot",
            "long_align",
            "synthetic",
        )
    ],
    "just_think": [
        (f"{PARENT_DS_PATH}/{THINK}/{n}", 16)
        for n in (
            "claude",
            "deepseek",
            "kimi",
            "multi_turn_conv",
            "step_conv"
        )
    ],
    "source_attribution": [(f"{PARENT_DS_PATH}/{AUGMENTED}/source_attribution", 16)],
    "memory_unrelated": [(f"{PARENT_DS_PATH}/{AUGMENTED}/memory_unrelated", 8)],
    "tools_in_memory": [(f"{PARENT_DS_PATH}/{AGENT_TRACES_AND_TOOLS}/coding_traces_memory", 32)],
    "tool_memory_abstention": [(f"{PARENT_DS_PATH}/{AGENT_TRACES_AND_TOOLS}/tool_abstention_memory", 32)],
    "think_conv_with_tool_calls": [(f"{PARENT_DS_PATH}/{AGENT_TRACES_AND_TOOLS}/step_tools", 32)],
}


NUM_TRAIN_EPOCHS = 2
GRADIENT_ACCUM_STEPS = 2

# We use reweave tokenizer because it's chat template supports preserve_thinking of all historical assistant messages, 
# while Qwen3-4B-Thinking-2507 only keeps reasoning of assistant messages after the last user message.
try:
    tokenizer = AutoTokenizer.from_pretrained("cosense-labs/Reweave-5.5B-Research-Preview", trust_remote_code=True)
except Exception as e:
    raise RuntimeError(
        "Could not load the tokenizer from cosense-labs/Reweave-5.5B-Research-Preview. "
        "Check your network connection."
    ) from e

train_dataloader, val_dataloaders = build_dataloaders(
    tokenizer,
    buckets=BUCKETS_IN_USE,
    batch_size_per_bucket=BATCH_SIZE_PER_BUCKET,
    bucket_probs=TRAIN_BUCKET_PROBS,
    datasets=REWEAVE_DATASETS,
    val_criteria=REWEAVE_VAL_CRITERIA,
    val_seed=args.val_dataset_seed,
    prefetch_factor=4,
    device="cuda",
)

REWEAVE_4B_TO_6B_CONFIG = ReweaveConfig(
    base_llm_word_embeddings_tied=True,
    encoder_config=MemoryEncoderConfig(
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=12,
        num_attention_heads=32,
        num_key_value_heads=8,
        rope_theta=5_000_000,
    ),
    cross_decoder_config=MemoryCrossDecoderConfig(
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=10,
        rope_theta=5_000_000,
        total_base_lm_decoder_layers=36,
        cross_decoder_layer_indices=(11, 12, 14, 17, 20, 23, 26, 29, 32, 35),
        cross_decoder_attn_source_layer_indices=(11, 11, 14, 14, 20, 20, 26, 26, 32, 35),
        cross_decoder_kv_tied_pairs=((11, 12), (14, 17), (20, 23), (26, 29)),
        cross_attn_o_proj_init_scale=0.15,
    ),
)

ENCODER_LORA_CONFIG = LoRAConfig(r=64, alpha=64)
CROSS_DECODER_LORA_CONFIG = LoRAConfig(r=128, alpha=128)
DECODER_LORA_CONFIG = LoRAConfig(r=128, alpha=128)

# Build the model directly on the target device in bf16. This keeps
# it to a few GB. Default dtype is restored immediately so anything created
# afterwards (e.g. LoRA params in Trainer) keeps the fp32 default.
_MODEL_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_prev_dtype = torch.get_default_dtype()
torch.set_default_dtype(torch.bfloat16)
try:
    REWEAVE_MODEL = ReweaveLM(REWEAVE_4B_TO_6B_CONFIG, _MODEL_DEVICE)
finally:
    torch.set_default_dtype(_prev_dtype)
    
REWEAVE_MODEL = load_reweave_from_qwen_4b_weights(
    REWEAVE_MODEL,
    REWEAVE_4B_TO_6B_CONFIG,
    number_of_safetensors=3,
    path_to_safetensors="./downloaded_models/Qwen3-4B-Thinking-2507",
    device=_MODEL_DEVICE,
).to(device="cuda", dtype=torch.bfloat16)

trainer = Trainer(
    model=REWEAVE_MODEL,
    tokenizer=tokenizer,
    train_dataloader=train_dataloader,
    val_dataloaders=val_dataloaders,
    num_train_epochs=NUM_TRAIN_EPOCHS,
    gradient_accumulation_steps=GRADIENT_ACCUM_STEPS,
    encoder_lora_config=ENCODER_LORA_CONFIG,
    decoder_lora_config=DECODER_LORA_CONFIG,
    cross_dec_lora_config=CROSS_DECODER_LORA_CONFIG,
    save_latest_every_n_steps=100,
    val_every_n_steps=100,
    cross_attn_qkv_peak_lr=args.cross_attn_qkv_peak_lr,
    norm_peak_lr=args.norm_peak_lr,
    cross_attn_o_peak_lr=args.cross_attn_o_peak_lr,
    encoder_lora_peak_lr=args.encoder_lora_peak_lr,
    decoder_lora_peak_lr=args.decoder_lora_peak_lr,
    num_encoder_decoder_lora_freeze_steps=args.num_encoder_decoder_lora_freeze_steps,
    min_lr_ratio=0.2,
    warmup_ratio=0.1,
    log_every_n_steps=args.log_every,
    max_steps=args.max_steps,
    checkpoint_dir=args.checkpoint_dir,
    max_grad_norm=0.8,
    adamw_betas=(args.adamw_beta1, args.adamw_beta2),
    adamw_eps=args.adamw_eps,
    device=torch.device("cuda"),
)

if args.load_just_checkpoint_params:
    trainer.load_checkpoint_trainable_weights(args.load_just_checkpoint_params)
elif args.load_whole_checkpoint:
    trainer.load_full_checkpoint(args.load_whole_checkpoint)
elif args.load_scheduler_optimizer_and_weights:
    trainer.load_scheduler_optimizer_and_weights(args.load_scheduler_optimizer_and_weights)
elif args.load_optimizer_and_weights:
    trainer.load_optimizer_and_weights(args.load_optimizer_and_weights)

trainer.start_gpu_memory_monitor()
trainer.train()
