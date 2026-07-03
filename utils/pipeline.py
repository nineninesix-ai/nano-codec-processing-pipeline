"""
Main orchestrator for NanoCodec audio processing pipeline.
Coordinates dataset loading, multiprocessing, and result saving.
"""

import os
import torch
import multiprocessing as mp
from omegaconf import DictConfig
from typing import List
import logging

from utils.dataset_loader import SourceDatasetLoader
from utils.dataset_saver import ResultDatasetSaver
from utils.workers import ReaderWorker, GPUWorker


class AudioProcessingPipeline:
    """
    Main orchestrator for the audio processing pipeline.
    Manages the full workflow from dataset loading to result saving.
    """

    def __init__(self, config: DictConfig):
        """
        Initialize pipeline.

        Args:
            config: Full configuration object
        """
        self.config = config
        self.logger = logging.getLogger("nanocodec_pipeline")

        # Get number of available GPUs
        self.num_gpus = torch.cuda.device_count()
        if self.num_gpus == 0:
            raise RuntimeError("No CUDA devices found! This pipeline requires GPUs.")

        self.logger.info(f"Detected {self.num_gpus} CUDA device(s)")

    def run(self) -> None:
        """
        Execute the full processing pipeline.

        Workflow:
            1. Load and prepare source dataset
            2. Create multiprocessing queue
            3. Start reader processes
            4. Start GPU worker processes
            5. Wait for completion
            6. Load and save result dataset
        """
        self.logger.info("=" * 60)
        self.logger.info("Starting NanoCodec Audio Processing Pipeline")
        self.logger.info("=" * 60)

        # Print configuration summary
        self._print_config_summary()

        try:
            # Step 1: Load source dataset
            self.logger.info("=" * 60)
            self.logger.info("Step 1: Loading source dataset")
            self.logger.info("=" * 60)
            dataset = self._load_dataset()

            # Step 2: Setup multiprocessing
            self.logger.info("=" * 60)
            self.logger.info("Step 2: Starting multiprocessing pipeline")
            self.logger.info("=" * 60)
            mp.set_start_method("spawn", force=True)

            queue = mp.Queue(maxsize=self.config.process_settings.qsize)
            log_dir = self.config.process_settings.out_dir

            # Step 3: Start reader processes
            self.logger.info("Starting reader processes...")
            readers = self._start_readers(dataset, queue, log_dir)

            # Step 4: Start GPU worker processes
            self.logger.info("Starting GPU worker processes...")
            workers = self._start_workers(queue, log_dir)

            # Step 5: Wait for completion
            self.logger.info("=" * 60)
            self.logger.info("Processing... (check progress bars below)")
            self.logger.info("=" * 60)
            self._wait_for_completion(readers, workers, queue)

            # Step 6: Load and save results
            self.logger.info("=" * 60)
            self.logger.info("Step 3: Loading and saving results")
            self.logger.info("=" * 60)
            self._save_results()

            # Success!
            self.logger.info("=" * 60)
            self.logger.info("🎉 Pipeline completed successfully!")
            self.logger.info("=" * 60)
            self._print_final_statistics()

        except KeyboardInterrupt:
            self.logger.warning("=" * 60)
            self.logger.warning("⚠️  Pipeline interrupted by user")
            self.logger.warning("=" * 60)

            # Terminate all processes
            if 'readers' in locals() and 'workers' in locals():
                self._handle_interrupt(readers, workers)

            raise

        except Exception as e:
            self.logger.error("=" * 60)
            self.logger.error(f"❌ Pipeline failed: {e}")
            self.logger.error("=" * 60)
            raise

    def _load_dataset(self):
        """Load and prepare source dataset."""
        loader = SourceDatasetLoader(self.config)
        dataset = loader.load_and_prepare()
        return dataset

    def _start_readers(self, dataset, queue: mp.Queue, log_dir: str) -> List[mp.Process]:
        """
        Start reader worker processes.

        Args:
            dataset: Source dataset
            queue: Multiprocessing queue
            log_dir: Directory for log files

        Returns:
            List of reader processes
        """
        num_readers = self.config.process_settings.num_readers
        loader = SourceDatasetLoader(self.config)

        readers = []
        for reader_id in range(num_readers):
            # Create shard for this reader
            shard = loader.shard_for_reader(dataset, reader_id, num_readers)

            # Create reader process
            process = mp.Process(
                target=ReaderWorker.run,
                args=(reader_id, num_readers, shard, queue, self.config, log_dir)
            )
            readers.append(process)
            process.start()

        self.logger.info(f"Started {num_readers} reader processes")
        return readers

    def _start_workers(self, queue: mp.Queue, log_dir: str) -> List[mp.Process]:
        """
        Start GPU worker processes.

        Args:
            queue: Multiprocessing queue
            log_dir: Directory for log files

        Returns:
            List of GPU worker processes
        """
        sentinel = self.config.process_settings.sentinel

        workers = []
        for rank in range(self.num_gpus):
            process = mp.Process(
                target=GPUWorker.run,
                args=(rank, queue, self.config, log_dir, sentinel)
            )
            workers.append(process)
            process.start()

        self.logger.info(f"Started {self.num_gpus} GPU worker processes")
        return workers

    def _wait_for_completion(
        self,
        readers: List[mp.Process],
        workers: List[mp.Process],
        queue: mp.Queue
    ) -> None:
        """
        Wait for all processes to complete.

        Args:
            readers: List of reader processes
            workers: List of GPU worker processes
            queue: Multiprocessing queue
        """
        sentinel = self.config.process_settings.sentinel

        # Wait for all readers to complete
        for reader in readers:
            reader.join()

        self.logger.info("All readers finished, sending sentinel signals...")

        # Send sentinel to all GPU workers
        for _ in range(self.num_gpus):
            queue.put(sentinel)

        # Wait for all GPU workers to complete
        for worker in workers:
            worker.join()

        self.logger.info("All GPU workers finished")

    def _handle_interrupt(
        self,
        readers: List[mp.Process],
        workers: List[mp.Process]
    ) -> None:
        """
        Handle keyboard interrupt - terminate all processes.

        Args:
            readers: List of reader processes
            workers: List of GPU worker processes
        """
        self.logger.warning("Terminating all processes...")

        # Terminate all processes
        for reader in readers:
            reader.terminate()
        for worker in workers:
            worker.terminate()

        # Wait for termination with timeout
        for reader in readers:
            reader.join(timeout=10)
        for worker in workers:
            worker.join(timeout=10)

        self.logger.warning("🛑 All processes terminated")

    def _save_results(self) -> None:
        """Load shards and save final dataset."""
        saver = ResultDatasetSaver(self.config)
        dataset = saver.load_and_save()

        # Print statistics
        stats = saver.get_statistics(dataset)
        self.logger.info(f"Final dataset statistics:")
        self.logger.info(f"  - Samples: {stats['num_samples']:,}")
        self.logger.info(f"  - Columns: {stats['columns']}")
        if 'num_codebook_layers' in stats:
            self.logger.info(f"  - Codebook layers: {stats['num_codebook_layers']}")
        if 'avg_encoded_len' in stats:
            self.logger.info(f"  - Avg encoded length: {stats['avg_encoded_len']:.1f}")

    def _print_config_summary(self) -> None:
        """Print configuration summary."""
        cfg = self.config
        self.logger.info("Configuration:")
        self.logger.info(f"  - Model: {cfg.nanocodec.model_id}")
        self.logger.info(f"  - Codebooks: {cfg.nanocodec.num_codebooks}")
        self.logger.info(f"  - Source: {cfg.source_dataset.repo_name}")
        self.logger.info(f"  - Output: {cfg.process_settings.out_dir}")
        self.logger.info(f"  - Readers: {cfg.process_settings.num_readers}")
        self.logger.info(f"  - GPU workers: {self.num_gpus}")
        self.logger.info(f"  - Batch size: {cfg.process_settings.batch_size}")
        self.logger.info(f"  - Target sample rate: {cfg.process_settings.target_sr} Hz")

    def _print_final_statistics(self) -> None:
        """Print final statistics about generated files."""
        out_dir = self.config.process_settings.out_dir

        if os.path.exists(out_dir):
            # Count shard files
            shard_files = [f for f in os.listdir(out_dir) if f.endswith(".jsonl.gz")]
            total_size = sum(
                os.path.getsize(os.path.join(out_dir, f))
                for f in shard_files
            )

            self.logger.info(f"Output statistics:")
            self.logger.info(f"  - Shard files: {len(shard_files)}")
            self.logger.info(f"  - Total size: {total_size / (1024**3):.2f} GB")
