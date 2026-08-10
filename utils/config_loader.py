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
    def load_merged(base_path: str, *overlay_paths: str) -> DictConfig:
        """
        Load a base config and merge overlays on top of it, left to right.

        Lets the targets pipeline add its own section without restating
        `nanocodec`, so both entry points are guaranteed to use one model.
        Several overlays can be stacked, which is the tidy way to keep a
        machine-local override (output paths, cache locations) out of the
        configuration that is committed.

        Args:
            base_path: path to the base configuration YAML
            *overlay_paths: overlays merged over it in order

        Returns:
            Merged configuration

        Raises:
            FileNotFoundError: If any file is missing
        """
        config = ConfigLoader.load(base_path)
        for path in overlay_paths:
            config = OmegaConf.merge(config, ConfigLoader.load(path))
        return config

    @staticmethod
    def validate_targets(cfg: DictConfig) -> None:
        """
        Validate the `targets` section used by make_targets.py.

        Args:
            cfg: Merged configuration object

        Raises:
            ValueError: If the targets configuration is invalid
        """
        if not hasattr(cfg, 'nanocodec'):
            raise ValueError("Missing 'nanocodec' section in config")
        if not hasattr(cfg, 'targets'):
            raise ValueError("Missing 'targets' section - is the overlay config loaded?")

        t = cfg.targets
        for section in ('source', 'ecapa', 'noise', 'augment', 'process', 'save'):
            if not hasattr(t, section):
                raise ValueError(f"Missing 'targets.{section}' in config")

        for field in ('repo_name', 'local', 'id_column', 'keep_columns', 'num_proc'):
            if not hasattr(t.source, field):
                raise ValueError(f"Missing 'targets.source.{field}' in config")

        if not isinstance(t.source.keep_columns, (list, tuple, ListConfig)):
            raise ValueError("'targets.source.keep_columns' must be a list")

        if t.source.id_column not in list(t.source.keep_columns):
            raise ValueError(
                f"'targets.source.id_column' ('{t.source.id_column}') must be listed "
                f"in 'targets.source.keep_columns'"
            )

        # keep_columns is metadata passthrough only. The codes, encoded_len and
        # everything this pipeline produces are added to the schema on their own;
        # naming one here would emit a duplicate column.
        reserved = {'encoded_len', 'ecapa', 'row_idx'}
        reserved |= {f"nano_layer_{i}" for i in range(1, cfg.nanocodec.num_codebooks + 1)}
        clash = sorted(set(t.source.keep_columns) & reserved)
        if clash:
            raise ValueError(
                f"'targets.source.keep_columns' must not list {clash} - the codes and "
                f"targets are written automatically. Keep only metadata there."
            )
        if any(str(c).startswith('aug_') for c in t.source.keep_columns):
            raise ValueError(
                "'targets.source.keep_columns' must not contain 'aug_*' columns - "
                "those are produced by this pipeline"
            )

        for field in ('out_dir', 'dataset_prefix', 'rows_per_chunk', 'rows_per_file'):
            if not hasattr(t, field):
                raise ValueError(f"Missing 'targets.{field}' in config")

        if not t.augment.variants:
            raise ValueError("'targets.augment.variants' is empty - nothing to augment with")

        names = [v.name for v in t.augment.variants]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate augmentation variant names: {names}")

        known_families = {"additive", "reverb", "bandlimit"}
        for variant in t.augment.variants:
            if not hasattr(variant, 'name') or not hasattr(variant, 'family'):
                raise ValueError("Every augmentation variant needs 'name' and 'family'")
            if variant.family not in known_families:
                raise ValueError(
                    f"Unknown augmentation family '{variant.family}' "
                    f"(known: {sorted(known_families)})"
                )
            if variant.family == "additive":
                if not variant.get('kinds'):
                    raise ValueError(f"Variant '{variant.name}' needs a non-empty 'kinds'")
                if len(variant.get('snr_db', [])) != 2:
                    raise ValueError(f"Variant '{variant.name}' needs 'snr_db: [lo, hi]'")

        numeric = {
            'process.num_readers': t.process.num_readers,
            'process.batch_size': t.process.batch_size,
            'process.sort_buffer_size': t.process.sort_buffer_size,
            'process.qsize': t.process.qsize,
            'rows_per_chunk': t.rows_per_chunk,
            'rows_per_file': t.rows_per_file,
            'ecapa.dim': t.ecapa.dim,
        }
        for name, value in numeric.items():
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"'targets.{name}' must be a positive number, got: {value}")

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
