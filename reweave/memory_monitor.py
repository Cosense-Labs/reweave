import time

import torch

from .logger_utils import get_file_logger

logger = get_file_logger(
    tag="memory",
    log_dir_path="reweave_checkpoints/memory_monitor",
    logger_name="gpu_memory_monitor",
)


def gpu_memory_monitor():
    while True:
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        max_reserved = torch.cuda.max_memory_reserved() / 1024**3

        logger.info(
            f"allocated={allocated:6.2f} GB | "
            f"reserved={reserved:6.2f} GB | "
            f"peak_allocated={max_allocated:6.2f} GB | "
            f"peak_reserved={max_reserved:6.2f} GB"
        )

        time.sleep(5)
