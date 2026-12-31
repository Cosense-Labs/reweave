import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

# -------------------------
# Timezone-aware formatter
# -------------------------


class TZFormatter(logging.Formatter):
    def __init__(self, fmt=None, datefmt=None, tz="UTC"):
        super().__init__(fmt=fmt, datefmt=datefmt)
        self.tz = ZoneInfo(tz)

    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created, tz=self.tz)
        return dt.strftime(datefmt) if datefmt else dt.isoformat()


def _get_path_for_log_file(tag: str, log_dir_path: str) -> Path:
    log_dir = Path(log_dir_path)
    log_dir.mkdir(parents=True, exist_ok=True)

    tz = ZoneInfo("UTC")
    time_now = datetime.now(tz)

    log_file = log_dir / f"{tag} | {time_now:%Y-%m-%d | %H-%M-%S}.log"

    return log_file


def get_file_logger(tag: str, log_dir_path: str, logger_name: str, logger_level=logging.INFO):
    log_file = _get_path_for_log_file(tag, log_dir_path)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logger_level)

    handler = logging.FileHandler(log_file)

    log_formatter = TZFormatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %I:%M:%S %p",
        tz="UTC",
    )

    handler.setFormatter(log_formatter)
    if not logger.hasHandlers():
        logger.addHandler(handler)
    return logger
