"""
Worker processes for NanoCodec processing pipeline.
Includes ReaderWorker (data loading) and GPUWorker (audio encoding).
"""

import torch
import numpy as np
import multiprocessing as mp
import queue as thread_queue
import threading
import time
from datasets import Dataset
from omegaconf import DictConfig
from typing import Any, Dict, List

from utils.logger import ProcessLogger
from utils.nano_codec import NanoCoder
from utils.shard_writer import ShardWriter


class ReaderWorker:
    """Worker process that reads dataset shard and pushes items to queue."""

    @staticmethod
    def run(
        reader_id: int,
        num_readers: int,
        dataset: Dataset,
        queue: mp.Queue,
        config: DictConfig,
        log_dir: str
    ) -> None:
        """
        Reader worker process entry point.

        Args:
            reader_id: Reader process ID
            num_readers: Total number of reader processes
            dataset: Dataset shard for this reader
            queue: Multiprocessing queue to push items to
            config: Full configuration object
            log_dir: Directory for log files
        """
        # Initialize logger
        logger = ProcessLogger(
            name=f"📖 Reader-{reader_id}",
            rank=reader_id,
            log_dir=log_dir,
            position=reader_id
        )

        keep_columns = config.source_dataset.keep_columns

        try:
            logger.info("Starting")

            for i, example in enumerate(dataset):
                # Prepare item with keep_columns + audio
                item = {
                    "wave": example["audio"]["array"]
                }

                # Add all keep_columns
                for col in keep_columns:
                    if col in example:
                        item[col] = example[col]
                    else:
                        logger.warning(f"Column '{col}' not found in example {i}")

                queue.put(item)
                logger.update_progress(1)

        except Exception as e:
            logger.error(f"Failed during processing", exc=e)
        finally:
            logger.close(f"✓ DONE ({logger.items_processed:,} items)")


class GPUWorker:
    """Worker process that encodes audio batches on GPU and writes shards."""

    @staticmethod
    def run(
        rank: int,
        queue: mp.Queue,
        config: DictConfig,
        log_dir: str,
        sentinel: Any = None
    ) -> None:
        """
        GPU worker process entry point.

        Args:
            rank: GPU device rank
            queue: Multiprocessing queue to read items from
            config: Full configuration object
            log_dir: Directory for log files
            sentinel: Sentinel value to signal end of processing
        """
        # GPU emoji for visual identification
        gpu_emojis = ["🟢", "🔵", "🟣", "🟡", "🔴", "⚫", "⚪", "🟠"]
        gpu_emoji = gpu_emojis[rank % len(gpu_emojis)]

        num_readers = config.process_settings.num_readers

        # Initialize logger
        logger = ProcessLogger(
            name=f"{gpu_emoji} GPU-{rank}",
            rank=rank,
            log_dir=log_dir,
            position=num_readers + rank + 1
        )

        # Set torch to single thread (we're already using multiprocessing)
        torch.set_num_threads(1)

        try:
            # Load model
            logger.info("Loading model...")
            model = NanoCoder(rank, config)
            logger.info("Model loaded, ready to process")

            # Initialize shard writer
            writer = ShardWriter(rank, config, logger)
            logger.set_postfix_str(f"file={writer.file_idx:05d}")

            # Get configuration
            batch_size = config.process_settings.batch_size
            sort_buffer_size = config.process_settings.sort_buffer_size
            keep_columns = config.source_dataset.keep_columns
            num_codebooks = config.nanocodec.num_codebooks

            # Double buffering: background thread fills and sorts buffers
            # This reduces padding waste from ~32% to ~0.2%
            ready_queue = thread_queue.Queue(maxsize=2)

            def buffer_filler():
                """Background thread that fills and sorts buffers by audio length."""
                while True:
                    sort_buffer = []
                    while len(sort_buffer) < sort_buffer_size:
                        item = queue.get()
                        if item is sentinel:
                            if sort_buffer:
                                # Sort by audio length to minimize padding
                                sort_buffer.sort(key=lambda x: len(x["wave"]))
                                ready_queue.put(sort_buffer)
                            ready_queue.put(None)  # Signal end
                            return
                        sort_buffer.append(item)

                    # Sort buffer by audio length
                    sort_buffer.sort(key=lambda x: len(x["wave"]))
                    ready_queue.put(sort_buffer)

            # Start background filler thread
            filler = threading.Thread(target=buffer_filler, daemon=True)
            filler.start()

            # Process sorted buffers
            while True:
                sort_buffer = ready_queue.get()
                if sort_buffer is None:
                    break

                # Process buffer in batches
                for batch_start in range(0, len(sort_buffer), batch_size):
                    batch_items = sort_buffer[batch_start:batch_start + batch_size]

                    try:
                        # Extract audio waves
                        batch_waves = [item["wave"] for item in batch_items]

                        # Encode audio batch
                        codes_batch = model(batch_waves)

                        # Write each encoded item
                        for i, item in enumerate(batch_items):
                            codes = codes_batch[i]

                            # Build record with keep_columns + encoded layers
                            record = {}

                            # Add keep_columns
                            for col in keep_columns:
                                if col in item:
                                    record[col] = item[col]

                            # Add encoded audio layers (dynamic based on num_codebooks)
                            for layer_idx in range(1, num_codebooks + 1):
                                layer_key = f"nano_layer_{layer_idx}"
                                if layer_key in codes:
                                    record[layer_key] = GPUWorker._flatten(codes[layer_key])

                            # Add encoded length
                            record["encoded_len"] = codes["encoded_len"]

                            # Write to shard
                            writer.write_record(record)
                            logger.update_progress(1)

                    except Exception as e:
                        error_msg = str(e)[:40]
                        logger.error(f"Batch processing failed: {error_msg}", exc=e)
                        time.sleep(1)
                        logger.info("Resuming after error")
                        continue

            # Wait for filler thread to finish
            filler.join()

        except Exception as e:
            logger.error(f"Worker crashed", exc=e)
        finally:
            # Close writer and get stats
            if 'writer' in locals():
                total_files = writer.close()
                logger.close(
                    f"✓ DONE ({logger.items_processed:,} items, {total_files} files)"
                )
            else:
                logger.close("✗ CRASHED before writer initialization")

    @staticmethod
    def _flatten(arr):
        """
        Flatten numpy array to 1D.

        Args:
            arr: Numpy array or None

        Returns:
            Flattened 1D array
        """
        if arr is None:
            return np.array([])
        return arr.reshape(-1)
