"""
ECAPA targets + augmented references for a NanoCodec token dataset.

Reads a dataset that already holds `nano_layer_*` codes and adds, per row:

    ecapa                 L2-normalized speaker embedding of the clean decode
    aug_{v}_layer_1..N    codes of an augmented reference, one set per variant
    aug_{v}_kind/param    which perturbation fired and with what parameter

The clean decode feeds ECAPA and the augmented copies feed the re-encoder, never
the other way round - make_dataset_plan.md §3.2 turns on that asymmetry.

Usage:
    python make_targets.py
    python make_targets.py --limit 512            # smoke run
    python make_targets.py --targets-config other.yaml
"""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path
from typing import List, Set

import torch

from utils.config_loader import ConfigLoader
from utils.dataset_saver import ResultDatasetSaver
from utils.logger import setup_main_logger
from utils.parquet_writer import build_target_schema
from utils.target_workers import TargetGPUWorker, TargetReaderWorker


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build ECAPA targets and augmented references"
    )
    parser.add_argument("--config", default="config.yaml",
                        help="Base configuration YAML (default: config.yaml)")
    parser.add_argument("--targets-config", default="config_targets.yaml",
                        help="Overlay configuration YAML (default: config_targets.yaml)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Process only the first N rows; 0 means the whole split")
    parser.add_argument("--no-resume", action="store_true",
                        help="Reprocess rows even if they are already in out_dir")
    parser.add_argument("--no-save", action="store_true",
                        help="Write shards but skip building the final dataset")
    parser.add_argument("--cpu", action="store_true",
                        help="Single CPU worker (very slow, for smoke tests only)")
    return parser.parse_args()


def print_banner():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║        NanoCodec Targets: ECAPA + augmented references       ║
    ║          codes -> decode -> {embed, augment, encode}         ║
    ╚══════════════════════════════════════════════════════════════╝
    """)


def load_done_ids(out_dir: str, id_column: str, logger) -> Set[str]:
    """
    Collect ids already written to the shard directory.

    Only the id column is read, so a resume scan stays cheap even when the
    shards themselves are large.
    """
    import pyarrow.parquet as pq

    path = Path(out_dir)
    if not path.exists():
        return set()

    done: Set[str] = set()
    files = sorted(path.glob("*.parquet"))
    for f in files:
        try:
            table = pq.read_table(f, columns=[id_column])
            done.update(table.column(id_column).to_pylist())
        except Exception as e:
            logger.warning(f"Could not read {f.name} for resume: {e}")
    if files:
        logger.info(f"Resume: {len(done):,} ids already present in {len(files)} shard files")
    return done


def load_source_dataset(config, logger):
    """Load the token dataset, validate its schema and trim it to what we need."""
    from datasets import load_dataset, load_from_disk, Dataset

    cfg = config.targets.source
    num_codebooks = config.nanocodec.num_codebooks

    if cfg.local:
        logger.info(f"Loading token dataset from disk: {cfg.repo_name}")
        dataset = load_from_disk(cfg.repo_name)
        if not isinstance(dataset, Dataset):
            dataset = dataset[cfg.split]
    else:
        logger.info(f"Loading token dataset from the Hub: {cfg.repo_name}")
        kwargs = {"path": cfg.repo_name, "split": cfg.split, "num_proc": cfg.num_proc}
        if cfg.subset is not None:
            kwargs["name"] = cfg.subset
        dataset = load_dataset(**kwargs)

    logger.info(f"Loaded {len(dataset):,} rows, columns: {dataset.column_names}")

    layer_cols = [f"nano_layer_{i}" for i in range(1, num_codebooks + 1)]
    required = list(cfg.keep_columns) + layer_cols
    missing = [c for c in required if c not in dataset.column_names]
    if missing:
        raise ValueError(
            f"Columns missing from the source dataset: {missing}. "
            f"Available: {dataset.column_names}. Check 'nanocodec.num_codebooks' "
            f"({num_codebooks}) and 'targets.source.keep_columns'."
        )

    keep = list(dict.fromkeys(required))
    if "encoded_len" in dataset.column_names:
        keep.append("encoded_len")
    else:
        logger.warning("No 'encoded_len' column - full token layers will be decoded")
    return dataset.select_columns(keep)


def start_processes(dataset, queue, config, log_dir, schema_bytes, ranks, done_ids):
    """Spawn readers and GPU workers; returns both lists."""
    cfg = config.targets
    num_readers = cfg.process.num_readers

    readers = []
    for reader_id in range(num_readers):
        shard = dataset.shard(num_shards=num_readers, index=reader_id)
        process = mp.Process(
            target=TargetReaderWorker.run,
            args=(reader_id, shard, queue, config, log_dir, done_ids),
        )
        readers.append(process)
        process.start()

    workers = []
    for rank in ranks:
        process = mp.Process(
            target=TargetGPUWorker.run,
            args=(rank, queue, config, log_dir, schema_bytes, cfg.process.sentinel),
        )
        workers.append(process)
        process.start()

    return readers, workers


def main():
    print_banner()
    args = parse_args()

    try:
        print(f"\n📋 Config: {args.config} + {args.targets_config}")
        config = ConfigLoader.load_merged(args.config, args.targets_config)
        ConfigLoader.validate_targets(config)
        cfg = config.targets
        print("   ✓ Configuration valid")

        if args.cpu:
            ranks = [-1]
            print("   ⚠️  Running on CPU (--cpu)")
        else:
            num_gpus = torch.cuda.device_count()
            if num_gpus == 0:
                print("\n❌ No CUDA devices found. Use --cpu for a slow smoke test.")
                return 1
            ranks = list(range(num_gpus))

        Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
        log_dir = str(Path(cfg.out_dir) / "logs")
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        logger = setup_main_logger(log_dir)

        logger.info("=" * 60)
        logger.info("NanoCodec targets pipeline")
        logger.info("=" * 60)
        logger.info(f"  - Codec: {config.nanocodec.model_id} "
                    f"({config.nanocodec.num_codebooks} codebooks)")
        logger.info(f"  - ECAPA: {cfg.ecapa.model_id}")
        logger.info(f"  - Source: {cfg.source.repo_name} (split={cfg.source.split})")
        logger.info(f"  - Output: {cfg.out_dir}")
        logger.info(f"  - Readers: {cfg.process.num_readers} | "
                    f"GPU workers: {len(ranks)} | batch: {cfg.process.batch_size}")
        logger.info(f"  - Variants: "
                    f"{[f'{v.name}:{v.family}' for v in cfg.augment.variants]}")

        # The noise bank has to exist before any worker starts
        bank_meta = Path(cfg.noise.bank_dir) / "bank.json"
        if not bank_meta.exists():
            logger.error(f"Noise bank missing at {cfg.noise.bank_dir}")
            print(f"\n❌ Noise bank not found at {cfg.noise.bank_dir}")
            print("   Run 'make prep-noise' first.")
            return 1

        # Warm the ECAPA cache once here; concurrent from_hparams calls on a
        # shared savedir race against each other on first download.
        logger.info("Prefetching ECAPA checkpoint...")
        from speechbrain.inference.speaker import EncoderClassifier
        EncoderClassifier.from_hparams(
            source=cfg.ecapa.model_id, savedir=cfg.ecapa.savedir,
            run_opts={"device": "cpu"},
        )

        dataset = load_source_dataset(config, logger)
        dataset = dataset.add_column("row_idx", list(range(len(dataset))))

        if args.limit > 0:
            n = min(args.limit, len(dataset))
            logger.info(f"Limiting to the first {n:,} rows")
            dataset = dataset.select(range(n))

        schema = build_target_schema(
            source_schema=dataset.features.arrow_schema,
            keep_columns=list(cfg.source.keep_columns),
            id_column=cfg.source.id_column,
            num_codebooks=config.nanocodec.num_codebooks,
            variant_names=[v.name for v in cfg.augment.variants],
            ecapa_dim=int(cfg.ecapa.dim),
        )
        logger.info(f"Output schema: {len(schema)} columns")

        done_ids = set()
        if cfg.resume and not args.no_resume:
            done_ids = load_done_ids(cfg.out_dir, cfg.source.id_column, logger)

        schema_bytes = schema.serialize().to_pybytes()

        mp.set_start_method("spawn", force=True)
        queue = mp.Queue(maxsize=cfg.process.qsize)

        logger.info("=" * 60)
        logger.info("Processing... (progress bars below)")
        logger.info("=" * 60)
        readers, workers = start_processes(
            dataset, queue, config, log_dir, schema_bytes, ranks, done_ids
        )

        try:
            for reader in readers:
                reader.join()
            logger.info("Readers finished, sending sentinels...")
            for _ in ranks:
                queue.put(cfg.process.sentinel)
            for worker in workers:
                worker.join()
        except KeyboardInterrupt:
            logger.warning("Interrupted - terminating processes...")
            for p in readers + workers:
                p.terminate()
            for p in readers + workers:
                p.join(timeout=10)
            raise

        logger.info("All workers finished")

        if cfg.save.do_save and not args.no_save:
            logger.info("=" * 60)
            logger.info("Building the final dataset")
            logger.info("=" * 60)
            saver = ResultDatasetSaver(
                config, save_cfg=cfg.save, out_dir=cfg.out_dir,
                suffix=".parquet", builder="parquet", num_proc=cfg.source.num_proc,
            )
            result = saver.load_shards()
            if cfg.save.get("sort_by_row_idx", False):
                logger.info("Sorting by row_idx...")
                result = result.sort("row_idx")
            saver.save(result)
            stats = saver.get_statistics(result)
            logger.info(f"  - Rows: {stats['num_samples']:,}")
            logger.info(f"  - Columns: {len(stats['columns'])}")
        else:
            logger.info("Skipping final dataset build (--no-save or do_save: false)")

        print("\n" + "=" * 60)
        print("🎉 Targets pipeline finished!")
        print("=" * 60)
        return 0

    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        return 130
    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ ERROR: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
