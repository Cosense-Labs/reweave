import gc
import json
import math
import os
import signal
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import torch
import wandb
from dotenv import load_dotenv
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from .dataloader import ThreadedDataLoader
from .logger_utils import get_file_logger
from .lora import LoRAConfig
from .memory_monitor import gpu_memory_monitor
from .modeling_reweave import ReweaveLM
from .outputs import LMOutput

load_dotenv()

logger = get_file_logger(
    tag="trainer",
    log_dir_path="reweave_checkpoints/trainer_logs",
    logger_name="trainer_monitor",
)


class Trainer:
    """
    A class to train the ReweaveLM model.
    """

    def __init__(
        self,
        model: ReweaveLM,
        tokenizer: TokenizersBackend,
        train_dataloader: ThreadedDataLoader,
        val_dataloaders: list[tuple[str, ThreadedDataLoader]],  # list[("validation criteria", val_dataloader)]
        num_train_epochs: int,
        gradient_accumulation_steps: int,
        encoder_lora_config: LoRAConfig,
        decoder_lora_config: LoRAConfig,
        cross_dec_lora_config: LoRAConfig,
        save_latest_every_n_steps: int = 100,
        val_every_n_steps: int = 100,
        log_every_n_steps: int = 10,
        free_hogged_memory_every_n_steps: int = 150,
        cross_attn_qkv_peak_lr: float = 6e-5,
        cross_attn_qkv_weight_decay: float = 0.01,
        norm_peak_lr: float = 6e-5,
        norm_weight_decay: float = 0.0,
        cross_attn_o_peak_lr: float = 3e-5,
        cross_attn_o_weight_decay: float = 0.01,
        encoder_lora_peak_lr: float = 2e-4,
        encoder_lora_weight_decay: float = 0.0,
        decoder_lora_peak_lr: float = 2e-4,
        decoder_lora_weight_decay: float = 0.0,
        num_encoder_decoder_lora_freeze_steps: int = 50,
        min_lr_ratio: float = 0.15,  # cosine decays to min_lr_ratio * peak_lr
        warmup_ratio: float = 0.10,
        max_grad_norm: float = 0.8,
        adamw_betas: tuple[float, float] = (0.9, 0.97),  # AdamW (beta1, beta2)
        adamw_eps: float = 1e-7,
        max_steps: int | None = None,  # if set, training loop stops right after this many optimizer steps
        checkpoint_dir: str = "reweave_checkpoints",
        device: torch.device = torch.device("cuda"),
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.val_dataloaders = val_dataloaders
        self.num_train_epochs = num_train_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.encoder_lora_config = encoder_lora_config
        self.decoder_lora_config = decoder_lora_config
        self.cross_dec_lora_config = cross_dec_lora_config
        self.save_latest_every_n_steps = save_latest_every_n_steps
        self.val_every_n_steps = val_every_n_steps
        self.log_every_n_steps = log_every_n_steps
        self.min_lr_ratio = min_lr_ratio
        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.adamw_betas = adamw_betas
        self.adamw_eps = adamw_eps
        self.max_steps = max_steps
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.free_hogged_memory_every_n_steps = free_hogged_memory_every_n_steps
        self.num_encoder_decoder_lora_freeze_steps = num_encoder_decoder_lora_freeze_steps
        self.peak_lrs = [
            cross_attn_qkv_peak_lr,
            norm_peak_lr,
            cross_attn_o_peak_lr,
            encoder_lora_peak_lr,
            decoder_lora_peak_lr,
        ]

        # Initialize training variables.
        self.global_step: int = 0
        self.current_epoch: int = 0
        self.best_val_loss = torch.inf
        self._stop_training: bool = False
        self.in_resumed_state: bool = False

        # Make checkpoint directory if it doesn't exist.
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.jsonl_log_path = Path(self.checkpoint_dir) / "training_logs.jsonl"

        # Catch Ctrl+C — first press saves and exits, second press force-kills
        signal.signal(signal.SIGINT, self._handle_signal)

        # First freeze every parameter in the model
        for _, param in self.model.named_parameters():
            param.requires_grad_(False)

        # Then initialize trainable params.
        self.model.initialize_trainable_params(encoder_lora_config, decoder_lora_config, cross_dec_lora_config, device)

        # manual mixed precision training
        param_groups, self.model_trainable_params = self._prepare_optimizer_param_groups()

        #  LEARNING RATE SCHEDULE
        WARMUP_RATIO = warmup_ratio
        MIN_LR_RATIO = min_lr_ratio
        self.min_lr_ratio = MIN_LR_RATIO

        self.num_update_steps_per_epoch = torch.math.floor(len(self.train_dataloader) / self.gradient_accumulation_steps)
        self.total_training_steps = self.num_train_epochs * self.num_update_steps_per_epoch
        self.warmup_steps = int(self.total_training_steps * WARMUP_RATIO)

        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": param_groups["cross_attn_qkv"],
                    "lr": cross_attn_qkv_peak_lr,
                    "weight_decay": cross_attn_qkv_weight_decay,
                },
                {
                    "params": param_groups["norm"],
                    "lr": norm_peak_lr,
                    "weight_decay": norm_weight_decay,
                },
                {
                    "params": param_groups["cross_attn_o"],
                    "lr": cross_attn_o_peak_lr,
                    "weight_decay": cross_attn_o_weight_decay,
                },
                {
                    "params": param_groups["encoder_lora"],
                    "lr": encoder_lora_peak_lr,
                    "weight_decay": encoder_lora_weight_decay,
                },
                {
                    "params": param_groups["decoder_lora"],
                    "lr": decoder_lora_peak_lr,
                    "weight_decay": decoder_lora_weight_decay,
                },
            ],
            betas=self.adamw_betas,
            eps=self.adamw_eps,
            fused=True,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=[
                self._cosine_lr_lambda,
                self._cosine_lr_lambda,
                self._cosine_lr_lambda,
                self._encoder_decoder_lora_lr_lambda,
                self._encoder_decoder_lora_lr_lambda,
            ],
        )

        # Start a new wandb run to track this script.
        self.wandb_train_run = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity=os.getenv("WANDB_ENTITY"),
            # Set the wandb project where this run will be logged.
            project="reweave_train_run",
            reinit="create_new",
            resume="allow",  # "must",
        )

        self.wandb_val_run = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity=os.getenv("WANDB_ENTITY"),
            # Set the wandb project where this run will be logged.
            project="reweave_val_run",
            reinit="create_new",
            resume="allow",
        )

        self._jsonl_f = open(self.jsonl_log_path, "a", buffering=1)  # line-buffered
        self.log_history = []

    def _prepare_optimizer_param_groups(self) -> tuple[dict[str, list[torch.Tensor]], list[torch.Tensor]]:
        param_groups = {
            "cross_attn_qkv": [],
            "norm": [],
            "cross_attn_o": [],
            "encoder_lora": [],
            "decoder_lora": [],
        }

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            # if the parameter requires grad set the parameter to float32
            param.data = param.data.to(torch.float32)
            lowered_name = name.lower()

            if "lora" in lowered_name:
                group_name = "encoder_lora" if name.startswith("encoder_block.") else "decoder_lora"
            elif ".cross_attn.q_proj.weight" in name or ".cross_attn.kv_proj.weight" in name:
                group_name = "cross_attn_qkv"
            elif ".cross_attn.o_proj.weight" in name:
                group_name = "cross_attn_o"
            elif "norm" in lowered_name:
                group_name = "norm"
            else:
                raise ValueError(f"Trainable parameter {name!r} does not belong to any optimizer param group")

            param_groups[group_name].append(param)

        trainable_params = [param for group_params in param_groups.values() for param in group_params]
        return param_groups, trainable_params

    def _log_jsonl(self, record: dict, log_type: str):
        """Append a single record to the jsonl log, tagged with its type."""
        record = {**record, "type": log_type, "timestamp": time.time()}
        self._jsonl_f.write(json.dumps(record) + "\n")

    def start_gpu_memory_monitor(self):
        monitor_thread = threading.Thread(target=gpu_memory_monitor, daemon=True)
        monitor_thread.start()

    def _run_after_stop_train_flag(self):
        self.flush_log_history()
        self.wandb_train_run.finish()
        self.wandb_val_run.finish()
        self._jsonl_f.close()

    @staticmethod
    def get_additional_cross_decoder_params(model: ReweaveLM):
        return model.get_additional_cross_decoder_params()

    @staticmethod
    def get_encoder_block_summary(model: ReweaveLM):
        rows = []
        total_params = 0
        trainable_params = 0

        for name, p in model.encoder_block.named_parameters():
            n_params = p.numel()
            rows.append(
                {
                    "Layer / Parameter": f"encoder.{name}",
                    "Shape": list(p.shape),
                    "Params": n_params,
                    "Trainable": p.requires_grad,
                }
            )
            total_params += n_params
            if p.requires_grad:
                trainable_params += n_params

        full_df = pl.DataFrame(rows)

        summary = pl.DataFrame(
            [
                {
                    "Layer / Parameter": "Trainable",
                    "Shape": "-",
                    "Params": trainable_params,
                    "Trainable": trainable_params,
                    "Percentage": f"{(trainable_params / total_params):.2%}",
                },
                {
                    "Layer / Parameter": "Frozen",
                    "Shape": "-",
                    "Params": total_params - trainable_params,
                    "Trainable": 0,
                    "Percentage": f"{1 - (trainable_params / total_params):.2%}",
                },
                {"Layer / Parameter": "Total", "Shape": "-", "Params": total_params, "Trainable": trainable_params, "Percentage": "100%"},
            ]
        )

        return full_df, summary

    @staticmethod
    def get_cross_decoder_block_summary(model: ReweaveLM):
        rows = []
        total_params = 0
        trainable_params = 0
        seen_param_ids = set()

        for layer_idx in model.cross_decoder_layer_indices:
            for name, p in model.layers[layer_idx].named_parameters():
                if id(p) in seen_param_ids:
                    continue  # kv_proj tied between cross decoder layers is counted once
                seen_param_ids.add(id(p))
                n_params = p.numel()
                rows.append(
                    {
                        "Layer / Parameter": f"cross_decoder.{layer_idx}.{name}",
                        "Shape": list(p.shape),
                        "Params": n_params,
                        "Trainable": p.requires_grad,
                    }
                )
                total_params += n_params
                if p.requires_grad:
                    trainable_params += n_params

        full_df = pl.DataFrame(rows)

        summary = pl.DataFrame(
            [
                {
                    "Layer / Parameter": "Trainable",
                    "Shape": "-",
                    "Params": trainable_params,
                    "Trainable": trainable_params,
                    "Percentage": f"{(trainable_params / total_params):.2%}",
                },
                {
                    "Layer / Parameter": "Frozen",
                    "Shape": "-",
                    "Params": total_params - trainable_params,
                    "Trainable": 0,
                    "Percentage": f"{1 - (trainable_params / total_params):.2%}",
                },
                {"Layer / Parameter": "Total", "Shape": "-", "Params": total_params, "Trainable": trainable_params, "Percentage": "100%"},
            ]
        )

        return full_df, summary

    @staticmethod
    def get_reweave_summary(model: ReweaveLM):
        rows = []
        total_params = 0
        trainable_params = 0

        for name, p in model.named_parameters():
            n_params = p.numel()
            rows.append(
                {
                    "Layer / Parameter": f"reweave.{name}",
                    "Shape": list(p.shape),
                    "Params": n_params,
                    "Trainable": p.requires_grad,
                }
            )
            total_params += n_params
            if p.requires_grad:
                trainable_params += n_params

        full_df = pl.DataFrame(rows)

        summary = pl.DataFrame(
            [
                {
                    "Layer / Parameter": "Trainable",
                    "Shape": "-",
                    "Params": trainable_params,
                    "Trainable": trainable_params,
                    "Percentage": f"{(trainable_params / total_params):.2%}",
                },
                {
                    "Layer / Parameter": "Frozen",
                    "Shape": "-",
                    "Params": total_params - trainable_params,
                    "Trainable": 0,
                    "Percentage": f"{1 - (trainable_params / total_params):.2%}",
                },
                {"Layer / Parameter": "Total", "Shape": "-", "Params": total_params, "Trainable": trainable_params, "Percentage": "100%"},
            ]
        )

        return full_df, summary

    def _handle_signal(self, sig, frame):
        logger.info("[Trainer] Interrupt received — saving checkpoint before exit...")
        # restore default behavior so a second Ctrl+C kills it immediately
        signal.signal(signal.SIGINT, signal.SIG_DFL)

        self._stop_training = True  # will break out of training loop cleanly
        self.save_checkpoint(tag=f"interrupted_step_{self.global_step}", delete_old_version=False)
        logger.info(
            f"[Trainer] Saved latest checkpoint at step {self.global_step}. And toggled self._stop_training to True. Training should stop any moment now."
        )

    def save_checkpoint(self, tag: str, delete_old_version: bool):
        path = os.path.join(self.checkpoint_dir, f"reweave_ckpt_{tag}.pt")
        if delete_old_version:
            if os.path.exists(path):
                os.remove(path)
                logger.info(f"[Trainer] Deleted old checkpoint with tag {tag} at path {path}")

        torch.save(
            {
                "tag": tag,
                "global_step": self.global_step,
                "current_epoch": self.current_epoch,
                "best_val_loss": self.best_val_loss,
                "reweave_model_subset": self.model.get_trainable_state_dict(),
                "train_sampler": self.train_dataloader.sampler.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
            },
            path,
        )
        logger.info(f"[Trainer] Saved checkpoint with tag {tag} at step {self.global_step} → {path}")

    def load_full_checkpoint(self, filename_with_ext: str, device: torch.device | str = "cpu"):
        path = os.path.join(self.checkpoint_dir, filename_with_ext)
        if not os.path.exists(path):
            raise Exception(f"[Trainer] No checkpoint found at {path}")
        state = torch.load(path, map_location=device, mmap=True)
        self.global_step = state["global_step"]
        self.current_epoch = state["current_epoch"]
        self.best_val_loss = state["best_val_loss"]
        self.model.load_trainable_from_state_dict(state["reweave_model_subset"])
        self.train_dataloader.sampler.load_state_dict(state["train_sampler"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.in_resumed_state = True
        logger.info(f"[Trainer] Loaded from checkpoint {path} at global step {self.global_step} and current epoch {self.current_epoch}")

    def load_scheduler_optimizer_and_weights(self, filename_with_ext: str, device: torch.device | str = "cpu"):
        path = os.path.join(self.checkpoint_dir, filename_with_ext)
        if not os.path.exists(path):
            raise Exception(f"[Trainer] No checkpoint found at {path}")
        state = torch.load(path, map_location=device, mmap=True)
        self.best_val_loss = state["best_val_loss"]
        self.model.load_trainable_from_state_dict(state["reweave_model_subset"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.optimizer.load_state_dict(state["optimizer"])
        logger.info(
            f"[Trainer] Loaded just scheduler, optimizer and weights from checkpoint {path} at global step {self.global_step} and current epoch {self.current_epoch}"
        )

    def load_optimizer_and_weights(self, filename_with_ext: str, device: torch.device | str = "cpu"):
        path = os.path.join(self.checkpoint_dir, filename_with_ext)
        if not os.path.exists(path):
            raise Exception(f"[Trainer] No checkpoint found at {path}")
        state = torch.load(path, map_location=device, mmap=True)
        self.best_val_loss = state["best_val_loss"]
        self.model.load_trainable_from_state_dict(state["reweave_model_subset"])
        self.optimizer.load_state_dict(state["optimizer"])
        for group, peak_lr in zip(self.optimizer.param_groups, self.peak_lrs):
            group["lr"] = peak_lr
            group["initial_lr"] = peak_lr
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=self._cosine_lr_lambda,  # No need for warmup of encoder and decoder, just continue training.
        )
        logger.info(
            f"[Trainer] Loaded optimizer and weights  (while lr scheduler was reset.) from checkpoint {path} at global step {self.global_step} and current epoch {self.current_epoch}"
        )

    def load_checkpoint_trainable_weights(self, filename_with_ext: str, device: torch.device | str = "cpu"):
        path = os.path.join(self.checkpoint_dir, filename_with_ext)
        if not os.path.exists(path):
            raise Exception(f"[Trainer] No checkpoint found at {path}")
        state = torch.load(path, map_location=device, mmap=True)
        self.model.load_trainable_from_state_dict(state["reweave_model_subset"])
        logger.info(f"[Trainer] Loaded just trainable weights from checkpoint {path}")

    def save_full_model(self, tag: str):
        self.save_checkpoint("before_full_model_save", False)
        self.model.save_full_model(tag, self.checkpoint_dir)
        logger.info(f"[Trainer] Saved full model to {self.checkpoint_dir}/reweave_full_model_{tag}.pt")

    def flush_log_history(self):
        torch.cuda.synchronize()  # so the tensors we sent to cpu would have arrived.
        last_train_loss, last_grad_norm = None, None
        for log_entry in self.log_history:
            # Turn the 0d tensors into scalars.
            log_entry["train/loss"] = log_entry["train/loss"].item()
            log_entry["train/grad_norm"] = log_entry["train/grad_norm"].item()
            log_entry["total_target_tokens"] = log_entry["total_target_tokens"].item()

            self.wandb_train_run.log(log_entry, step=log_entry["global_step"])
            logger.info(
                "Epoch %d | global_step %d | train_loss=%.4f | grad_norm=%.4f | lr_cross_attn_qkv=%.4e | lr_norm=%.4e | lr_cross_attn_o=%.4e | lr_encoder_lora=%.4e | lr_decoder_lora=%.4e | total_target_tokens=%d | best_val_loss=%.4f",
                log_entry["epoch"],
                log_entry["global_step"],
                log_entry["train/loss"],
                log_entry["train/grad_norm"],
                log_entry["train/lr_cross_attn_qkv"],
                log_entry["train/lr_norm"],
                log_entry["train/lr_cross_attn_o"],
                log_entry["train/lr_encoder_lora"],
                log_entry["train/lr_decoder_lora"],
                log_entry["total_target_tokens"],
                log_entry["best_val_loss"],
            )
            self._log_jsonl(log_entry, log_type="train_step")
            last_train_loss = log_entry["train/loss"]
            last_grad_norm = log_entry["train/grad_norm"]

        self.log_history.clear()
        return last_train_loss, last_grad_norm

    def forward(
        self,
        encoder_input_ids: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_targets: torch.Tensor,
        encoder_unpad_args: dict[str, torch.Tensor],
        decoder_unpad_args: dict[str, torch.Tensor],
        cross_repad_args: dict[str, torch.Tensor],
        loss_reduction: str = "sum",
    ) -> LMOutput:

        output: LMOutput = self.model(
            encoder_input_ids=encoder_input_ids,
            decoder_input_ids=decoder_input_ids,
            encoder_unpad_args=encoder_unpad_args,
            decoder_unpad_args=decoder_unpad_args,
            cross_repad_args=cross_repad_args,
            labels=decoder_targets,
            loss_reduction=loss_reduction,
        )

        return output

    def train(self):
        with logging_redirect_tqdm(loggers=[logger]):
            run_start_step = self.global_step
            epoch_pbar = tqdm(range(self.current_epoch, self.num_train_epochs), desc="Epoch", position=0, leave=True)
            running_loss = torch.zeros((), device=self.device)

            for epoch in epoch_pbar:
                self.current_epoch = epoch
                epoch_pbar.set_description(f"Epoch {self.current_epoch}")
                start_step = self.global_step % self.num_update_steps_per_epoch if self.in_resumed_state else 0

                dataloader_pbar = tqdm(
                    total=self.num_update_steps_per_epoch,
                    initial=start_step,
                    desc="Train step",
                    position=1,
                    leave=False,
                )

                if self.in_resumed_state:
                    self.in_resumed_state = False

                dataloader_iter = iter(self.train_dataloader)
                dataloader_exhausted = False
                self.optimizer.zero_grad(set_to_none=True)
                self.model.train(True)

                while not dataloader_exhausted:
                    if self._stop_training:
                        self._run_after_stop_train_flag()
                        return None
                    if self.max_steps and (self.global_step - run_start_step) >= self.max_steps:
                        self._stop_training = True
                        self._run_after_stop_train_flag()
                        return None

                    batches = self.select_num_batchs_from_iter(dataloader_iter, self.gradient_accumulation_steps)
                    if batches is None or len(batches) == 0:
                        dataloader_exhausted = True
                        break

                    total_target_tokens = torch.stack([(batch["decoder_targets"] != -100).sum() for batch in batches]).sum()

                    for batch in batches:
                        if self._stop_training:
                            self._run_after_stop_train_flag()
                            return None

                        output = self.forward(
                            encoder_input_ids=batch["encoder_input_ids"],
                            decoder_input_ids=batch["decoder_input_ids"],
                            decoder_targets=batch["decoder_targets"],
                            encoder_unpad_args=batch["encoder_unpad_args"],
                            decoder_unpad_args=batch["decoder_unpad_args"],
                            cross_repad_args=batch["cross_repad_args"],
                        )

                        if output.loss is None:
                            raise RuntimeError("ReweaveLM did not return a loss for the supplied decoder targets")

                        loss = output.loss

                        loss /= total_target_tokens

                        loss.backward()

                        running_loss += loss.detach()

                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model_trainable_params, self.max_grad_norm)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1

                    with torch.no_grad():
                        last_lrs = self.scheduler.get_last_lr()

                        log_dict = {
                            "epoch": epoch,
                            "global_step": self.global_step,
                            "train/loss": running_loss.detach().to("cpu", non_blocking=True),
                            "train/grad_norm": grad_norm.detach().to("cpu", non_blocking=True),
                            "train/lr_cross_attn_qkv": last_lrs[0],
                            "train/lr_norm": last_lrs[1],
                            "train/lr_cross_attn_o": last_lrs[2],
                            "train/lr_encoder_lora": last_lrs[3],
                            "train/lr_decoder_lora": last_lrs[4],
                            "total_target_tokens": total_target_tokens.to("cpu", non_blocking=True),
                            "best_val_loss": self.best_val_loss,
                        }

                        self.log_history.append(log_dict)

                        running_loss.zero_()  # zero the running loss.

                        if self.global_step and (self.global_step % self.log_every_n_steps == 0):
                            last_train_loss, last_grad_norm = self.flush_log_history()
                            dataloader_pbar.set_postfix_str(f"train_loss: {last_train_loss:.4f}, grad_norm: {last_grad_norm:.3f}")

                        if self.global_step and (self.global_step % self.val_every_n_steps == 0):
                            self.model.train(True)  # Set model train mode for validation just that torch no grad won't watch gradients.
                            val_results = self.validation()
                            if val_results is None:
                                return None  # in case we stop training during validation.

                            self.wandb_val_run.log(val_results, step=self.global_step)
                            self._log_jsonl(val_results, log_type="validation")
                            logger.info(val_results)

                            if val_results["overall"]["avg_loss"] <= self.best_val_loss:
                                self.best_val_loss = val_results["overall"]["avg_loss"]
                                self.save_checkpoint(tag="best_val_loss", delete_old_version=True)
                            else:
                                self.save_checkpoint(tag="latest_val_loss", delete_old_version=True)

                        if self.global_step and (self.global_step % self.save_latest_every_n_steps == 0):
                            self.save_checkpoint(tag=f"latest_normal_{self.global_step}", delete_old_version=True)

                        if self.global_step and (self.global_step % self.free_hogged_memory_every_n_steps == 0):
                            gc.collect()
                            torch.cuda.empty_cache()

                        if not self.model.training:
                            self.model.train(True)

                    dataloader_pbar.update(1)

                dataloader_pbar.close()

            train_end_timestamp = datetime.now(ZoneInfo("UTC")).strftime("%Y-%m-%d_%H-%M-%S")
            self.save_checkpoint(tag=f"train_end_{train_end_timestamp}", delete_old_version=False)
            self.save_full_model(tag=f"train_end_{train_end_timestamp}")

            # Finish the wandb run after training is complete.
            self._run_after_stop_train_flag()

            epoch_pbar.close()

    def select_num_batchs_from_iter(self, dataloader_iter, num_batchs: int) -> list[dict] | None:
        """
        Will select `num_batchs` batches from the dataloader. If the dataloader is exhausted, it will return the batches gathered so far or empty list if none gathered yet.
        """
        batches = []

        for _ in range(num_batchs):
            batch = next(dataloader_iter, None)
            if batch is None:
                return batches
            batches.append(batch)

        return batches

    def _cosine_lr_lambda(self, current_step: int) -> float:
        if self.warmup_steps > 0 and current_step < self.warmup_steps:
            return float(current_step + 1) / float(max(1, self.warmup_steps))

        decay_steps = max(1, self.total_training_steps - self.warmup_steps)
        decay_progress = min(max((current_step - self.warmup_steps) / decay_steps, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def _encoder_decoder_lora_lr_lambda(self, current_step: int) -> float:
        freeze_steps = self.num_encoder_decoder_lora_freeze_steps
        if current_step < freeze_steps:
            return 0.0

        warmup_start_step = freeze_steps
        warmup_end_step = warmup_start_step + self.warmup_steps
        if self.warmup_steps > 0 and current_step < warmup_end_step:
            return float(current_step - warmup_start_step + 1) / float(max(1, self.warmup_steps))

        decay_steps = max(1, self.total_training_steps - warmup_end_step)
        decay_progress = min(max((current_step - warmup_end_step) / decay_steps, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def _val_single(self, dataloader, desc: str):
        count = 0
        loss_sum = torch.tensor(0.0, device=self.device)

        for batch in tqdm(dataloader, desc=desc, leave=False, position=2):
            if self._stop_training:
                self._run_after_stop_train_flag()
                return None

            output = self.forward(
                encoder_input_ids=batch["encoder_input_ids"],
                decoder_input_ids=batch["decoder_input_ids"],
                decoder_targets=batch["decoder_targets"],
                encoder_unpad_args=batch["encoder_unpad_args"],
                decoder_unpad_args=batch["decoder_unpad_args"],
                cross_repad_args=batch["cross_repad_args"],
                loss_reduction="mean",
            )

            if output.loss is None:
                raise RuntimeError("ReweaveLM did not return a loss for the supplied decoder targets")

            loss = output.loss

            loss_sum += loss.detach()
            count += 1

        stats = {
            "count": count,
            "loss": loss_sum.item(),
            "avg_loss": loss_sum.item() / max(count, 1),
        }
        return stats

    @torch.no_grad()
    def validation(self):
        results = {}

        for criteria, dataloader in self.val_dataloaders:
            stats = self._val_single(
                dataloader,
                desc=f"Validation [{criteria}]",
            )
            if stats is None:  # training was stopped mid-validation
                return None
            results[criteria] = stats

        # overall, weighted by count (= total loss / total count)
        total_count = sum(s["count"] for s in results.values())
        total_loss = sum(s["loss"] for s in results.values())
        overall = {
            "count": total_count,
            "loss": total_loss,
            "avg_loss": total_loss / max(total_count, 1),
        }

        results["overall"] = overall
        return results
