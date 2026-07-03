"""
Configuration loader and validator for NanoCodec processing pipeline.
Handles loading and validating YAML configuration using OmegaConf.
"""

import os
from pathlib import Path
from omegaconf import OmegaConf, DictConfig, ListConfig
from typing import Optional


class ConfigLoader:
    """Load and validate configuration from YAML file."""

    @staticmethod
    def load(config_path: str = "config.yaml") -> DictConfig:
        """
        Load configuration from YAML file.

        Args:
            config_path: Path to the configuration YAML file

        Returns:
            OmegaConf DictConfig object with configuration

        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is invalid
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        config = OmegaConf.load(config_path)
        return config

    @staticmethod
    def validate(cfg: DictConfig) -> None:
        """
        Validate configuration structure and values.

        Args:
            cfg: Configuration object to validate

        Raises:
            ValueError: If configuration is invalid
        """
        # Validate nanocodec section
        if not hasattr(cfg, 'nanocodec'):
            raise ValueError("Missing 'nanocodec' section in config")

        required_nanocodec = ['model_id', 'num_codebooks']
        for field in required_nanocodec:
            if not hasattr(cfg.nanocodec, field):
                raise ValueError(f"Missing 'nanocodec.{field}' in config")

        # Validate source_dataset section
        if not hasattr(cfg, 'source_dataset'):
            raise ValueError("Missing 'source_dataset' section in config")

        required_source = ['repo_name', 'local', 'audio_column_name', 'keep_columns', 'num_proc']
        for field in required_source:
            if not hasattr(cfg.source_dataset, field):
                raise ValueError(f"Missing 'source_dataset.{field}' in config")

        # Validate keep_columns is a list
        if not isinstance(cfg.source_dataset.keep_columns, (list, tuple, ListConfig)):
            raise ValueError("'source_dataset.keep_columns' must be a list")

        # Validate result_dataset_save section
        if not hasattr(cfg, 'result_dataset_save'):
            raise ValueError("Missing 'result_dataset_save' section in config")

        required_result = ['local', 'repo_name', 'do_save']
        for field in required_result:
            if not hasattr(cfg.result_dataset_save, field):
                raise ValueError(f"Missing 'result_dataset_save.{field}' in config")

        # Validate process_settings section
        if not hasattr(cfg, 'process_settings'):
            raise ValueError("Missing 'process_settings' section in config")

        required_process = [
            'num_readers', 'batch_size', 'target_sr', 'qsize', 'out_dir',
            'gzip_level', 'buffer_size', 'lines_per_file', 'dataset_prefix',
            'sort_buffer_size'
        ]
        for field in required_process:
            if not hasattr(cfg.process_settings, field):
                raise ValueError(f"Missing 'process_settings.{field}' in config")

        # Validate numeric values are positive
        numeric_fields = {
            'num_readers': cfg.process_settings.num_readers,
            'batch_size': cfg.process_settings.batch_size,
            'target_sr': cfg.process_settings.target_sr,
            'qsize': cfg.process_settings.qsize,
            'buffer_size': cfg.process_settings.buffer_size,
            'lines_per_file': cfg.process_settings.lines_per_file,
            'sort_buffer_size': cfg.process_settings.sort_buffer_size,
            'num_codebooks': cfg.nanocodec.num_codebooks,
        }

        for field_name, value in numeric_fields.items():
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"'{field_name}' must be a positive number, got: {value}")

        # Validate gzip_level is in valid range (0-9)
        if not (0 <= cfg.process_settings.gzip_level <= 9):
            raise ValueError(
                f"'gzip_level' must be between 0 and 9, got: {cfg.process_settings.gzip_level}"
            )

    @staticmethod
    def create_output_dir(cfg: DictConfig) -> None:
        """
        Create output directory if it doesn't exist.

        Args:
            cfg: Configuration object
        """
        out_dir = cfg.process_settings.out_dir
        Path(out_dir).mkdir(parents=True, exist_ok=True)
