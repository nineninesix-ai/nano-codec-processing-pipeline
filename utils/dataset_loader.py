"""
Source dataset loader for NanoCodec processing pipeline.
Handles loading datasets from HuggingFace Hub or local disk,
audio resampling, and column preparation.
"""

from datasets import load_dataset, load_from_disk, Dataset, Audio
from omegaconf import DictConfig
from typing import Optional
import logging


class SourceDatasetLoader:
    """Load and prepare source dataset for audio processing."""

    def __init__(self, config: DictConfig):
        """
        Initialize dataset loader.

        Args:
            config: Full configuration object
        """
        self.config = config
        self.cfg = config.source_dataset
        self.process_cfg = config.process_settings
        self.logger = logging.getLogger("nanocodec_pipeline")

    def load(self) -> Dataset:
        """
        Load dataset from HuggingFace Hub or local disk.

        Returns:
            Loaded dataset

        Raises:
            Exception: If dataset loading fails
        """
        if self.cfg.local:
            self.logger.info(f"Loading dataset from local disk: {self.cfg.repo_name}")
            dataset = load_from_disk(self.cfg.repo_name)
        else:
            self.logger.info(f"Loading dataset from HuggingFace Hub: {self.cfg.repo_name}")
            load_kwargs = {
                'path': self.cfg.repo_name,
                'split': self.cfg.split,
                'num_proc': self.cfg.num_proc
            }

            # Add subset if specified
            if self.cfg.subset is not None:
                load_kwargs['name'] = self.cfg.subset

            dataset = load_dataset(**load_kwargs)

        self.logger.info(f"Dataset loaded: {len(dataset)} samples")
        return dataset

    def prepare(self, dataset: Dataset) -> Dataset:
        """
        Prepare dataset: rename audio column, resample, and select columns.

        Args:
            dataset: Raw dataset

        Returns:
            Prepared dataset with normalized columns and resampled audio

        Raises:
            ValueError: If required columns are missing
        """
        self.logger.info("Preparing dataset...")

        # 1. Rename audio column to standard "audio" name
        original_audio_col = self.cfg.audio_column_name
        if original_audio_col not in dataset.column_names:
            raise ValueError(
                f"Audio column '{original_audio_col}' not found in dataset. "
                f"Available columns: {dataset.column_names}"
            )

        if original_audio_col != "audio":
            self.logger.info(f"Renaming audio column '{original_audio_col}' -> 'audio'")
            dataset = dataset.rename_column(original_audio_col, "audio")

        # 2. Resample audio to target sample rate
        target_sr = self.process_cfg.target_sr
        self.logger.info(f"Resampling audio to {target_sr} Hz")
        dataset = dataset.cast_column("audio", Audio(sampling_rate=target_sr))

        # 3. Validate keep_columns exist in dataset
        required_cols = set(self.cfg.keep_columns)
        available_cols = set(dataset.column_names)
        missing_cols = required_cols - available_cols

        if missing_cols:
            raise ValueError(
                f"Required columns not found in dataset: {missing_cols}. "
                f"Available columns: {available_cols}"
            )

        # 4. Select only needed columns (keep_columns + audio)
        final_columns = list(self.cfg.keep_columns) + ["audio"]
        self.logger.info(f"Selecting columns: {final_columns}")
        dataset = dataset.select_columns(final_columns)

        self.logger.info(f"Dataset prepared: {len(dataset)} samples, columns: {dataset.column_names}")
        return dataset

    def shard_for_reader(self, dataset: Dataset, reader_id: int, num_readers: int) -> Dataset:
        """
        Create a shard of the dataset for a specific reader.

        Args:
            dataset: Full dataset
            reader_id: Reader process ID (0-indexed)
            num_readers: Total number of reader processes

        Returns:
            Sharded dataset for this reader
        """
        shard = dataset.shard(num_shards=num_readers, index=reader_id)
        self.logger.debug(
            f"Created shard {reader_id}/{num_readers}: {len(shard)} samples"
        )
        return shard

    def load_and_prepare(self) -> Dataset:
        """
        Convenience method to load and prepare dataset in one call.

        Returns:
            Prepared dataset ready for processing
        """
        dataset = self.load()
        dataset = self.prepare(dataset)
        return dataset
