"""
Result dataset saver for NanoCodec processing pipeline.
Loads processed shards and saves to disk or HuggingFace Hub.
"""

import os
from datasets import load_dataset, Dataset, DatasetDict
from omegaconf import DictConfig
import logging
from typing import Optional


class ResultDatasetSaver:
    """Load processed shards and save final dataset."""

    def __init__(
        self,
        config: DictConfig,
        save_cfg: Optional[DictConfig] = None,
        out_dir: Optional[str] = None,
        suffix: str = ".jsonl.gz",
        builder: str = "json",
        num_proc: Optional[int] = None,
    ):
        """
        Initialize dataset saver.

        Defaults reproduce the encode pipeline (gzipped JSONL shards described by
        `result_dataset_save`). The targets pipeline reuses the same load/save
        logic by pointing it at its own section and parquet shards.

        Args:
            config: Full configuration object
            save_cfg: Section holding do_save / local / repo_name / private
            out_dir: Directory holding the shards
            suffix: Shard file suffix used for discovery
            builder: `datasets` builder matching the shard format
            num_proc: Worker count for shard loading
        """
        self.config = config
        self.cfg = save_cfg if save_cfg is not None else config.result_dataset_save
        self.out_dir = out_dir if out_dir is not None else config.process_settings.out_dir
        self.suffix = suffix
        self.builder = builder
        self.num_proc_ = num_proc if num_proc is not None else config.source_dataset.num_proc
        self.logger = logging.getLogger("nanocodec_pipeline")

    def load_shards(self) -> Dataset:
        """
        Load all processed shard files from output directory.

        Returns:
            Dataset containing all processed records

        Raises:
            FileNotFoundError: If no shard files found
            Exception: If loading fails
        """
        out_dir = self.out_dir
        pattern = f"*{self.suffix}"

        self.logger.info(f"Loading shards from: {out_dir}")

        # Check if directory exists and has files
        if not os.path.exists(out_dir):
            raise FileNotFoundError(f"Output directory not found: {out_dir}")

        shard_files = [f for f in os.listdir(out_dir) if f.endswith(self.suffix)]
        if not shard_files:
            raise FileNotFoundError(f"No shard files ({pattern}) found in {out_dir}")

        self.logger.info(f"Found {len(shard_files)} shard files")

        # Load dataset from shards
        dataset = load_dataset(
            self.builder,
            data_dir=out_dir,
            data_files=pattern,
            split="train",
            num_proc=self.num_proc_
        )

        self.logger.info(f"Loaded dataset: {len(dataset)} samples")

        # Log sample columns
        if len(dataset) > 0:
            self.logger.info(f"Dataset columns: {dataset.column_names}")

        return dataset

    def save(self, dataset: Dataset) -> None:
        """
        Save dataset to disk or push to HuggingFace Hub.

        Args:
            dataset: Dataset to save

        Raises:
            ValueError: If repo_name not specified
            Exception: If save/push fails
        """
        repo_name = self.cfg.repo_name

        if not repo_name:
            raise ValueError("repo_name not specified in config.result_dataset_save")

        if self.cfg.local:
            # Save to local disk
            self.logger.info(f"Saving dataset to local disk: {repo_name}")
            dataset.save_to_disk(repo_name)
            self.logger.info(f"Dataset saved successfully to {repo_name}")

            # Log saved location and size
            if os.path.exists(repo_name):
                total_size = self._get_directory_size(repo_name)
                self.logger.info(f"Total size: {total_size / (1024**3):.2f} GB")

        else:
            # Push to HuggingFace Hub
            private = self.cfg.get('private', True)
            self.logger.info(
                f"Pushing dataset to HuggingFace Hub: {repo_name} "
                f"(private={private})"
            )

            dataset.push_to_hub(
                repo_name,
                private=private
            )

            self.logger.info(f"Dataset pushed successfully to {repo_name}")

    def load_and_save(self) -> Dataset:
        """
        Convenience method to load shards and save in one call.
        Saves if "do_save" is True in config.

        Returns:
            Loaded dataset (before saving)
        """
        if self.cfg.do_save:
            dataset = self.load_shards()
            self.save(dataset)
            return dataset
        else:
            self.logger.info("!!! Dataset not saved !!!")

    def _get_directory_size(self, path: str) -> int:
        """
        Calculate total size of directory in bytes.

        Args:
            path: Directory path

        Returns:
            Total size in bytes
        """
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        return total_size

    def get_statistics(self, dataset: Dataset) -> dict:
        """
        Get statistics about the processed dataset.

        Args:
            dataset: Dataset to analyze

        Returns:
            Dictionary with statistics
        """
        stats = {
            "num_samples": len(dataset),
            "columns": dataset.column_names,
        }

        # Try to get some basic stats if dataset is not empty
        if len(dataset) > 0:
            first_sample = dataset[0]

            # Count codebook layers
            nano_layers = [col for col in dataset.column_names if col.startswith("nano_layer_")]
            stats["num_codebook_layers"] = len(nano_layers)

            # Get average encoded length if available
            if "encoded_len" in dataset.column_names:
                avg_encoded_len = sum(dataset["encoded_len"]) / len(dataset)
                stats["avg_encoded_len"] = avg_encoded_len

        return stats
