"""
Shard writer for NanoCodec processing pipeline.
Handles file rotation and writing compressed JSONL shards.
"""

import os
import io
import gzip
from pathlib import Path
from omegaconf import DictConfig
from typing import Optional, Any, Dict

try:
    import orjson
    USE_ORJSON = True
except ImportError:
    import json
    USE_ORJSON = False


class ShardWriter:
    """
    Handle writing records to compressed JSONL files with automatic rotation.
    Uses layered buffering for optimal write performance.
    """

    def __init__(self, rank: int, config: DictConfig, logger: Any):
        """
        Initialize shard writer.

        Args:
            rank: Worker rank/ID
            config: Full configuration object
            logger: ProcessLogger instance for this worker
        """
        self.rank = rank
        self.config = config
        self.cfg = config.process_settings
        self.logger = logger

        self.file_idx = 0
        self.lines_in_file = 0
        self.total_records = 0

        # File handles
        self.raw = None
        self.buf = None
        self.gz = None
        self.txt = None
        self.current_path = None

        # Open first file
        self._open_new_file()

        self.logger.debug(f"ShardWriter initialized (rank={rank}, using_orjson={USE_ORJSON})")

    def write_record(self, record: Dict[str, Any]) -> None:
        """
        Write a single record to current shard file.
        Handles automatic rotation when file reaches line limit.

        Args:
            record: Dictionary containing the record data
        """
        self._dump_line(record)
        self.lines_in_file += 1
        self.total_records += 1

        # Check if we need to rotate to a new file
        if self.lines_in_file >= self.cfg.lines_per_file:
            self._close_current_file()
            self.file_idx += 1
            self._open_new_file()
            self.lines_in_file = 0
            self.logger.set_postfix_str(f"file={self.file_idx:05d}")

    def _dump_line(self, obj: Dict[str, Any]) -> None:
        """
        Serialize and write a single line to the gzip file.

        Args:
            obj: Object to serialize
        """
        if USE_ORJSON:
            # Use orjson for fast serialization with numpy support
            data = orjson.dumps(obj, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS)
            self.gz.write(data)
            self.gz.write(b"\n")
        else:
            # Fallback to standard json
            # Convert numpy arrays to lists
            for k, v in obj.items():
                if hasattr(v, "tolist"):
                    obj[k] = v.tolist()
            self.txt.write(json.dumps(obj, ensure_ascii=False))
            self.txt.write("\n")

    def _open_new_file(self) -> None:
        """
        Open a new shard file with layered buffering.
        Format: {prefix}-worker{rank:02d}-{idx:05d}.jsonl.gz
        """
        out_dir = self.cfg.out_dir
        prefix = self.cfg.dataset_prefix
        filename = f"{prefix}-worker{self.rank:02d}-{self.file_idx:05d}.jsonl.gz"
        self.current_path = os.path.join(out_dir, filename)

        # Layered buffering for optimal performance:
        # raw (unbuffered) -> BufferedWriter -> GzipFile -> TextIOWrapper (if not using orjson)
        self.raw = open(self.current_path, "wb", buffering=0)
        self.buf = io.BufferedWriter(self.raw, buffer_size=self.cfg.buffer_size)
        self.gz = gzip.GzipFile(
            fileobj=self.buf,
            mode="wb",
            compresslevel=self.cfg.gzip_level,
            mtime=0
        )

        if not USE_ORJSON:
            self.txt = io.TextIOWrapper(self.gz, encoding="utf-8", newline="\n")

        self.logger.debug(f"Opened new shard file: {filename}")

    def _close_current_file(self) -> None:
        """
        Safely close current shard file and flush all buffers.
        """
        if USE_ORJSON:
            file_objects = [
                (self.gz, "gz"),
                (self.buf, "buf"),
                (self.raw, "raw")
            ]
        else:
            file_objects = [
                (self.txt, "txt"),
                (self.gz, "gz"),
                (self.buf, "buf"),
                (self.raw, "raw")
            ]

        for f, name in file_objects:
            try:
                if f:
                    if hasattr(f, 'flush'):
                        f.flush()
                    if hasattr(f, 'detach') and name == "txt":
                        f.detach()
                    elif hasattr(f, 'close'):
                        f.close()
            except Exception as e:
                self.logger.warning(f"Error closing {name}: {e}")

        if self.current_path:
            file_size = os.path.getsize(self.current_path) / (1024 * 1024)  # MB
            self.logger.debug(
                f"Closed shard file: {os.path.basename(self.current_path)} "
                f"({self.lines_in_file} lines, {file_size:.2f} MB)"
            )

    def close(self) -> int:
        """
        Close writer and return statistics.

        Returns:
            Total number of files created
        """
        self._close_current_file()

        # Calculate total files (if we wrote anything to the current file, count it)
        total_files = self.file_idx + (1 if self.lines_in_file > 0 else 0)

        self.logger.info(
            f"ShardWriter closed: {self.total_records} records written to {total_files} files"
        )

        return total_files
