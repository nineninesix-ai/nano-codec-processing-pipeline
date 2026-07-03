"""
Logging system for NanoCodec processing pipeline.
Provides process-safe logging with tqdm integration and file output.
"""

import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional
from tqdm.auto import tqdm
import multiprocessing as mp


def setup_main_logger(log_dir: str) -> logging.Logger:
    """
    Setup main logger with console and file handlers.

    Args:
        log_dir: Directory to store log files

    Returns:
        Configured logger instance
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"processing_{timestamp}.log"
    error_file = Path(log_dir) / f"errors_{timestamp}.log"

    # Main logger
    logger = logging.getLogger("nanocodec_pipeline")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # Console handler (INFO and above)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File handler (DEBUG and above)
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Error file handler (ERROR and above)
    error_handler = logging.FileHandler(error_file, mode='a', encoding='utf-8')
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(file_formatter)
    logger.addHandler(error_handler)

    logger.info(f"Logging initialized. Log file: {log_file}")
    logger.info(f"Error log file: {error_file}")

    return logger


def format_error(e: Exception) -> str:
    """
    Format exception with traceback.

    Args:
        e: Exception to format

    Returns:
        Formatted error string
    """
    return f"{type(e).__name__}: {str(e)}\n{''.join(traceback.format_tb(e.__traceback__))}"


class ProcessLogger:
    """
    Logger for worker processes with tqdm integration.
    Thread-safe and process-safe logging with progress bar updates.
    """

    def __init__(
        self,
        name: str,
        rank: int,
        log_dir: str,
        position: int,
        unit: str = "items"
    ):
        """
        Initialize process logger.

        Args:
            name: Logger name (e.g., "Reader-0", "GPU-0")
            rank: Process rank/ID
            log_dir: Directory to store log files
            position: Position for tqdm progress bar
            unit: Unit name for progress bar
        """
        self.name = name
        self.rank = rank
        self.log_dir = log_dir
        self.position = position
        self.unit = unit

        # Setup tqdm
        tqdm.set_lock(mp.RLock())
        self.pbar = tqdm(
            desc=f"{name}",
            position=position,
            leave=True,
            unit=unit,
            bar_format='{desc}: {n_fmt} {unit} | {rate_fmt} | {elapsed}',
            dynamic_ncols=True,
            mininterval=0.5
        )

        # Setup file logger
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = Path(log_dir) / f"{name.lower().replace(' ', '_')}_{timestamp}.log"

        self.file_logger = logging.getLogger(f"{name}-{rank}")
        self.file_logger.setLevel(logging.DEBUG)
        self.file_logger.handlers.clear()
        self.file_logger.propagate = False

        file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        self.file_logger.addHandler(file_handler)

        self.items_processed = 0

    def info(self, msg: str, update_tqdm: bool = True) -> None:
        """
        Log info message.

        Args:
            msg: Message to log
            update_tqdm: Whether to update tqdm description
        """
        self.file_logger.info(msg)
        if update_tqdm:
            self.pbar.set_description(f"{self.name} | {msg}")

    def debug(self, msg: str) -> None:
        """
        Log debug message (file only).

        Args:
            msg: Message to log
        """
        self.file_logger.debug(msg)

    def warning(self, msg: str) -> None:
        """
        Log warning message.

        Args:
            msg: Message to log
        """
        self.file_logger.warning(msg)
        self.pbar.set_description(f"{self.name} | ⚠️  {msg}")

    def error(self, msg: str, exc: Optional[Exception] = None) -> None:
        """
        Log error message with optional exception.

        Args:
            msg: Error message
            exc: Optional exception object
        """
        if exc:
            full_msg = f"{msg}\n{format_error(exc)}"
            self.file_logger.error(full_msg)
        else:
            self.file_logger.error(msg)

        # Update tqdm with error
        short_msg = msg[:40] + "..." if len(msg) > 40 else msg
        self.pbar.set_description(f"{self.name} | ❌ {short_msg}")

    def update_progress(self, n: int = 1) -> None:
        """
        Update progress bar.

        Args:
            n: Number of items to add
        """
        self.items_processed += n
        self.pbar.update(n)

        # Update description every 1000 items
        if self.items_processed % 1000 == 0:
            self.pbar.set_description(f"{self.name} ({self.items_processed:,} processed)")

    def set_postfix(self, **kwargs) -> None:
        """
        Set postfix for progress bar.

        Args:
            **kwargs: Key-value pairs for postfix
        """
        self.pbar.set_postfix(**kwargs)

    def set_postfix_str(self, s: str) -> None:
        """
        Set postfix string for progress bar.

        Args:
            s: Postfix string
        """
        self.pbar.set_postfix_str(s)

    def close(self, final_msg: Optional[str] = None) -> None:
        """
        Close logger and progress bar.

        Args:
            final_msg: Optional final message to display
        """
        if final_msg:
            self.pbar.set_description(f"{self.name} | {final_msg}")
            self.file_logger.info(final_msg)
        else:
            self.pbar.set_description(f"{self.name} DONE ({self.items_processed:,} items)")
            self.file_logger.info(f"Completed processing {self.items_processed} items")

        self.pbar.close()

        # Close file handlers
        for handler in self.file_logger.handlers[:]:
            handler.close()
            self.file_logger.removeHandler(handler)
