"""
Worker processes for the ECAPA + augmented-reference targets pipeline.

Same shape as utils/workers.py - sharded readers feeding a queue, one GPU
process per device, length-sorted buffers - but the per-batch work is a DAG
rather than a single call:

    codes --decode--> wav --+-- resample --> ECAPA ------> ecapa[192]
                            +-- augment x3 --> encode ---> aug codes x3

The batch is sorted once, by token length. Decoded audio is exactly
frames * samples_per_frame samples long, so the ordering carries through to the
ECAPA call and to all three re-encodes with no resorting and almost no padding.
"""

import multiprocessing as mp
import queue as thread_queue
import threading
import time
from typing import Any, Dict, List, Set

import numpy as np
import torch
import torchaudio
from datasets import Dataset
from omegaconf import DictConfig

from utils.augment import GpuAugmenter, variant_seed
from utils.logger import ProcessLogger
from utils.nano_codec import NanoCodecIO
from utils.noise_bank import NoiseBank
from utils.parquet_writer import ParquetShardWriter, to_int16_tokens

ECAPA_SR = 16000


def build_resampler(orig_freq: int, new_freq: int, device: torch.device) -> torch.nn.Module:
    """
    High-quality resampler for the codec -> ECAPA rate change.

    §1.2 of make_dataset_plan.md is emphatic about this step, so the filter is
    torchaudio's kaiser_best preset rather than the light default: the default
    lands about 0.004 cosine away from a soxr-quality resample, which is the
    same order as the padding sensitivity we cannot remove. Both the pipeline
    and the acceptance checks import this so their embeddings stay comparable.
    """
    return torchaudio.transforms.Resample(
        orig_freq=orig_freq,
        new_freq=new_freq,
        lowpass_filter_width=64,
        rolloff=0.9475937167399596,
        resampling_method="sinc_interp_kaiser",
        beta=14.769656459379492,
    ).to(device)


class TargetReaderWorker:
    """Reads a dataset shard and pushes token items onto the queue."""

    @staticmethod
    def run(
        reader_id: int,
        dataset: Dataset,
        queue: mp.Queue,
        config: DictConfig,
        log_dir: str,
        done_ids: Set[str] = None,
    ) -> None:
        """
        Args:
            reader_id: reader process id, also its progress-bar position
            dataset: shard for this reader
            queue: multiprocessing queue shared with the GPU workers
            config: full merged configuration
            log_dir: directory for log files
            done_ids: ids already present in the output, skipped on a resume
        """
        logger = ProcessLogger(
            name=f"📖 Reader-{reader_id}", rank=reader_id, log_dir=log_dir, position=reader_id
        )

        cfg = config.targets
        num_codebooks = config.nanocodec.num_codebooks
        id_column = cfg.source.id_column
        keep_columns = list(cfg.source.keep_columns)
        done_ids = done_ids or set()
        skipped = 0

        try:
            logger.info("Starting")

            for i, example in enumerate(dataset):
                clip_id = example[id_column]
                if clip_id in done_ids:
                    skipped += 1
                    continue

                try:
                    tokens = TargetReaderWorker.build_tokens(example, num_codebooks)
                except Exception as e:
                    logger.error(f"Skipping row {i} ({clip_id}): {e}", exc=e)
                    continue

                if tokens.shape[1] == 0:
                    logger.warning(f"Row {clip_id} has no frames, skipping")
                    continue

                item = {"row_idx": int(example["row_idx"]), "id": clip_id, "tokens": tokens}
                for col in keep_columns:
                    item[col] = example[col]

                queue.put(item)
                logger.update_progress(1)

        except Exception as e:
            logger.error("Failed during processing", exc=e)
        finally:
            suffix = f", {skipped:,} already done" if skipped else ""
            logger.close(f"✓ DONE ({logger.items_processed:,} items{suffix})")

    @staticmethod
    def build_tokens(example: Dict[str, Any], num_codebooks: int) -> np.ndarray:
        """
        Stack `nano_layer_1..N` into one (num_codebooks, T) int64 array.

        Layers are trimmed to `encoded_len` where present, so padding added
        during encoding does not come back as audio.
        """
        layers = []
        for layer_idx in range(1, num_codebooks + 1):
            key = f"nano_layer_{layer_idx}"
            if key not in example:
                raise KeyError(f"Column '{key}' not found")
            layers.append(np.asarray(example[key], dtype=np.int64))

        lengths = {layer.shape[0] for layer in layers}
        if len(lengths) != 1:
            raise ValueError(f"Codebook layers differ in length: {sorted(lengths)}")

        tokens = np.stack(layers, axis=0)

        encoded_len = example.get("encoded_len")
        if encoded_len is not None:
            encoded_len = int(encoded_len)
            if encoded_len <= 0 or encoded_len > tokens.shape[1]:
                raise ValueError(
                    f"encoded_len={encoded_len} out of range for {tokens.shape[1]} frames"
                )
            tokens = tokens[:, :encoded_len]

        return np.ascontiguousarray(tokens)


class TargetGPUWorker:
    """Decodes, embeds, augments and re-encodes one batch at a time on a GPU."""

    @staticmethod
    def run(
        rank: int,
        queue: mp.Queue,
        config: DictConfig,
        log_dir: str,
        schema_bytes: bytes,
        sentinel: Any = None,
    ) -> None:
        """
        Args:
            rank: CUDA device index, negative for CPU
            queue: multiprocessing queue fed by the readers
            config: full merged configuration
            log_dir: directory for log files
            schema_bytes: serialized parquet schema shared by all workers
            sentinel: value that signals end of input
        """
        import pyarrow as pa

        gpu_emojis = ["🟢", "🔵", "🟣", "🟡", "🔴", "⚫", "⚪", "🟠"]
        cfg = config.targets

        logger = ProcessLogger(
            name=f"{gpu_emojis[rank % len(gpu_emojis)]} GPU-{rank}",
            rank=rank,
            log_dir=log_dir,
            position=cfg.process.num_readers + rank + 1,
        )

        torch.set_num_threads(1)
        writer = None

        # Must be set before the model is built. Off by default: cuDNN's fast
        # paths make the codec vary run to run, which moves a few percent of the
        # emitted tokens, but the audio is equivalent and determinism costs
        # roughly a third of the throughput. Turn it on when the dataset has to
        # be bit-reproducible.
        if bool(cfg.process.get("deterministic", False)):
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            logger.info("Deterministic cuDNN enabled (~35% slower)")

        try:
            logger.info("Loading codec...")
            codec = NanoCodecIO(rank, config)
            device = codec.device

            logger.info("Loading ECAPA...")
            from speechbrain.inference.speaker import EncoderClassifier

            ecapa = EncoderClassifier.from_hparams(
                source=cfg.ecapa.model_id,
                savedir=cfg.ecapa.savedir,
                run_opts={"device": str(device)},
            )
            resampler = build_resampler(codec.sample_rate, ECAPA_SR, device)

            logger.info("Opening noise bank...")
            bank = NoiseBank(cfg.noise.bank_dir)
            augmenter = GpuAugmenter(
                bank, device, codec.sample_rate,
                match_rms=bool(cfg.augment.match_rms),
                floor_db=float(cfg.augment.speech_floor_db),
            )
            variants = list(cfg.augment.variants)
            base_seed = int(cfg.augment.seed)

            schema = pa.ipc.read_schema(pa.BufferReader(schema_bytes))
            writer = ParquetShardWriter(rank, cfg, schema, logger)
            logger.set_postfix_str(f"file={writer.file_idx:05d}")
            logger.info("Ready")

            num_codebooks = config.nanocodec.num_codebooks
            keep_columns = list(cfg.source.keep_columns)
            id_column = cfg.source.id_column
            batch_size = int(cfg.process.batch_size)
            sort_buffer_size = int(cfg.process.sort_buffer_size)

            ready_queue = thread_queue.Queue(maxsize=2)

            def buffer_filler():
                """Fills and length-sorts buffers ahead of the GPU."""
                while True:
                    sort_buffer = []
                    while len(sort_buffer) < sort_buffer_size:
                        item = queue.get()
                        if item is sentinel:
                            if sort_buffer:
                                sort_buffer.sort(key=lambda x: x["tokens"].shape[1])
                                ready_queue.put(sort_buffer)
                            ready_queue.put(None)
                            return
                        sort_buffer.append(item)
                    sort_buffer.sort(key=lambda x: x["tokens"].shape[1])
                    ready_queue.put(sort_buffer)

            filler = threading.Thread(target=buffer_filler, daemon=True)
            filler.start()

            while True:
                sort_buffer = ready_queue.get()
                if sort_buffer is None:
                    break

                for start in range(0, len(sort_buffer), batch_size):
                    batch = sort_buffer[start:start + batch_size]
                    try:
                        records = TargetGPUWorker._process_batch(
                            batch, codec, ecapa, resampler, augmenter, variants,
                            base_seed, num_codebooks, keep_columns, id_column, device,
                        )
                        for record in records:
                            writer.write_record(record)
                            logger.update_progress(1)
                    except Exception as e:
                        logger.error(f"Batch failed: {str(e)[:60]}", exc=e)
                        time.sleep(1)
                        logger.info("Resuming after error")
                        continue

            filler.join()

        except Exception as e:
            logger.error("Worker crashed", exc=e)
        finally:
            if writer is not None:
                total_files = writer.close()
                logger.close(f"✓ DONE ({logger.items_processed:,} rows, {total_files} files)")
            else:
                logger.close("✗ CRASHED before writer initialization")

    @staticmethod
    def _process_batch(
        batch: List[Dict[str, Any]],
        codec: NanoCodecIO,
        ecapa,
        resampler,
        augmenter: GpuAugmenter,
        variants,
        base_seed: int,
        num_codebooks: int,
        keep_columns: List[str],
        id_column: str,
        device: torch.device,
    ) -> List[Dict[str, Any]]:
        """Run the full DAG for one batch and return one record per item."""
        tokens_padded, tokens_len = codec.pad_tokens([b["tokens"] for b in batch])
        wav, wav_len = codec.decode(tokens_padded, tokens_len)

        # --- clean ECAPA target, from the untouched decode -------------------
        with torch.inference_mode():
            wav16 = resampler(wav)
            len16 = torch.div(wav_len * ECAPA_SR, codec.sample_rate,
                              rounding_mode="floor").clamp(min=1)
            rel = (len16.float() / wav16.shape[1]).clamp(max=1.0)
            emb = ecapa.encode_batch(wav16, rel).squeeze(1)
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        ecapa_np = emb.float().cpu().numpy().astype(np.float16)

        # --- augmented references, one re-encode per variant -----------------
        frames = tokens_len.cpu().numpy()
        aug_out: Dict[str, Dict[str, Any]] = {}
        for spec in variants:
            seeds = [variant_seed(b["id"], spec.name, base_seed) for b in batch]
            wav_aug, kinds, params = augmenter.apply(spec, wav, wav_len, seeds)
            aug_tokens, aug_len = codec.encode(wav_aug, wav_len)

            aug_frames = aug_len.cpu().numpy()
            if not np.array_equal(aug_frames, frames):
                raise RuntimeError(
                    f"Variant '{spec.name}' changed the frame count "
                    f"({aug_frames.tolist()} vs {frames.tolist()})"
                )
            aug_out[spec.name] = {
                "tokens": aug_tokens.cpu().numpy(),
                "kinds": kinds,
                "params": params,
            }

        # --- assemble records -------------------------------------------------
        orig_tokens = tokens_padded.cpu().numpy()
        records = []
        for i, item in enumerate(batch):
            n = int(frames[i])
            record = {
                "row_idx": int(item["row_idx"]),
                id_column: item["id"],
                "encoded_len": n,
                "ecapa": ecapa_np[i],
            }
            for col in keep_columns:
                if col != id_column:
                    record[col] = item[col]
            for layer in range(num_codebooks):
                record[f"nano_layer_{layer + 1}"] = to_int16_tokens(orig_tokens[i, layer, :n])
            for name, data in aug_out.items():
                for layer in range(num_codebooks):
                    record[f"aug_{name}_layer_{layer + 1}"] = to_int16_tokens(
                        data["tokens"][i, layer, :n]
                    )
                record[f"aug_{name}_kind"] = data["kinds"][i]
                record[f"aug_{name}_param"] = float(data["params"][i])
            records.append(record)

        return records
