import csv
import logging
import os
from typing import Dict, Any, Optional

from torch.utils.tensorboard import SummaryWriter


def get_logger(name: str, log_file: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """Create a formatted logger writing to stdout and optionally to a file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class MetricTracker:
    """Tracks training/validation metrics to CSV and TensorBoard."""

    def __init__(self, log_dir: str, csv_name: str = "metrics.csv", use_tb: bool = True) -> None:
        os.makedirs(log_dir, exist_ok=True)
        self.csv_path = os.path.join(log_dir, csv_name)
        self._header_written = os.path.exists(self.csv_path) and os.path.getsize(self.csv_path) > 0
        self.writer = SummaryWriter(log_dir=log_dir) if use_tb else None

    def log(self, step: int, metrics: Dict[str, Any]) -> None:
        row = {"epoch": step, **metrics}
        with open(self.csv_path, mode="a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)

        if self.writer is not None:
            for key, val in metrics.items():
                if isinstance(val, (int, float)):
                    self.writer.add_scalar(key, val, step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
