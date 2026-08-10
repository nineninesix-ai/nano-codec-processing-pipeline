<div align="center">

```
    ███╗   ██╗ ██╗ ███╗   ██╗ ███████╗
    ████╗  ██║ ██║ ████╗  ██║ ██╔════╝
    ██╔██╗ ██║ ██║ ██╔██╗ ██║ █████╗
    ██║╚██╗██║ ██║ ██║╚██╗██║ ██╔══╝
    ██║ ╚████║ ██║ ██║ ╚████║ ███████╗
    ╚═╝  ╚═══╝ ╚═╝ ╚═╝  ╚═══╝ ╚══════╝
              ███╗   ██╗ ██╗ ███╗   ██╗ ███████╗
              ████╗  ██║ ██║ ████╗  ██║ ██╔════╝
              ██╔██╗ ██║ ██║ ██╔██╗ ██║ █████╗
              ██║╚██╗██║ ██║ ██║╚██╗██║ ██╔══╝
              ██║ ╚████║ ██║ ██║ ╚████║ ███████╗
              ╚═╝  ╚═══╝ ╚═╝ ╚═╝  ╚═══╝ ╚══════╝
                                  ██████╗  ██╗ ██╗  ██╗
                                ██╔════╝  ██║ ╚██╗██╔╝
                                ╚█████╗   ██║  ╚████╔╝
                                  ╚═══██╗  ██║  ██╔██╗
                                ██████╔╝  ██║ ██╔╝ ██╗
                                ╚═════╝   ╚═╝ ╚═╝  ╚═╝

    NanoCodec Audio Dataset Processing Pipeline
```

### **The Fastest Multi-GPU Audio Encoding Pipeline for NVIDIA NeMo NanoCodec**

**Battle-tested. Optimized. Production-ready.**

</div>

---

## Documentation

- **[Engineering Guide](docs/ENGINEERING_GUIDE.md)** — the deep dive: what every
  config field does, how the code works end to end (readers, GPU workers, double
  buffering, sharding, saving), the output data model, performance internals,
  failure modes, and a tuning playbook. **Start here if you're new to the code.**
- **[AWS DLAMI dependency fix](docs/AWS_nanocodec_deps.md)** — how to fix the
  `torchcodec` / NPP native-dependency issue on the specific AWS GPU image.

---

## Why This Pipeline?

**This is not just another audio processing script.** This pipeline has been refined to perfection and represents the **absolute fastest** implementation for NanoCodec audio encoding available.

### Performance Optimizations
- **Audio length sorting** — Reduces padding waste from ~32% → ~0.2%
- **Double buffering** — GPU never waits for CPU sorting
- **Multi-process reading** — 8+ parallel dataset readers
- **Compressed shards** — GZIP with optimized buffering
- **Fast serialization** — orjson for 5x faster JSON encoding
- **Zero CPU bottlenecks** — Fully asynchronous pipeline

**Result:** Process thousands of hours of audio in minutes, not hours.

---

## Quick Start

### 1. Install Dependencies

```bash
make setup
```

### 2. Authenticate with HuggingFace

```bash
make login
```

### 3. Configure `config.yaml`

<details>
<summary><b>Essential Configuration</b></summary>

```yaml
# Source dataset - where to load audio from
source_dataset:
  repo_name: "your-username/your-dataset"  # HF repo or local path
  local: false                              # true = load_from_disk, false = load_dataset
  audio_column_name: audio                  # Name of audio column in source
  keep_columns:                             # Columns to keep in result
    - text
    - speaker_id
    - id

# Result dataset - where to save processed data
result_dataset_save:
  local: true                               # true = save_to_disk, false = push_to_hub
  repo_name: "./processed_dataset"          # Local path or HF repo name
  private: true                             # Only used when pushing to hub
```

</details>

### 4. Run Pipeline

```bash
make run
```

### ⚠️ **IMPORTANT: Ephemeral Storage (EC2/Cloud Instances)**

> **⚡ If you're on an ephemeral machine (AWS EC2, Lambda Labs, etc.), you MUST use NVMe storage for HuggingFace cache!**

```bash
make run NVME=/opt/dlami/nvme
```

This automatically:
- Sets `HF_HOME` to NVMe storage (fast I/O)
- Reads HuggingFace token from your cache
- Prevents filling up root disk

**Why?** Ephemeral instances have limited root disk space but fast NVMe drives. Dataset downloads and cache can fill root disk quickly, causing crashes.

---

## Targets Pipeline: ECAPA Embeddings + Augmented References

A second entry point, `make_targets.py`, runs the codec **backwards and forwards**
to enrich a dataset that already holds `nano_layer_*` codes. It adds, per row, a
speaker embedding and three augmented reference code sets:

```
codes ──► decode ──► wav ──┬──► ECAPA ─────────────────► ecapa[192]   clean target
                           └──► augment ×3 ──► encode ──► aug_{a,b,c}_layer_1..N
```

The clean decode feeds ECAPA and only the augmented copies are re-encoded. That
asymmetry — degraded input, clean target — is the point: a target computed from
the augmented audio teaches the model to reproduce the microphone instead of the
speaker.

### Run it

```bash
make prep-noise                 # once per machine: MUSAN + OpenSLR RIRs -> memmap bank
make targets                    # full run
make targets LIMIT=512          # smoke run on the first 512 rows
make check-targets SAMPLE=200   # acceptance checks, incl. a GPU re-embedding pass
```

Configuration lives in `config_targets.yaml`, which is **merged on top of**
`config.yaml` — so `nanocodec` is declared once and both pipelines are guaranteed
to use the same codec.

### Augmentation

Three stratified variants per row, so every clip is exposed to all three axes of
harm; which one fires is the training dataloader's coin flip, not a prep decision.

| variant | family | parameters |
|---------|--------|------------|
| `a` | additive | MUSAN noise / music / babble, SNR 5–20 dB |
| `b` | reverb | random OpenSLR room impulse response |
| `c` | bandlimit | low-pass at 4 kHz |

SNR is measured against **speech-active frames only**, reverb and band-limit
restore the original level, and the per-(clip, variant) seed is a stable hash —
so a resumed run reproduces the augmentation of the run it continues.

### Design notes

- **One codec instance per GPU.** `NanoCodecIO` holds a single `AudioCodecModel`
  and exposes both directions; instantiating `NanoCoder` and `NanoDecoder`
  separately would put two copies of the checkpoint on the device.
- **Sorted once.** Decoded audio is exactly `frames × samples_per_frame` samples,
  so the length ordering of the token buffer carries through the ECAPA call and
  all three re-encodes with no resorting.
- **Everything stays on the GPU** between decode and re-encode, augmentation
  included — only small noise crops travel from host memory.
- **Parquet shards** rather than gzipped JSONL: four code sets per row would
  triple the JSON text and the final load would have to reparse all of it.
  `int16` codes and `float16` embeddings survive as themselves.
- **Resumable.** Ids already present in the shard directory are skipped, so an
  interrupted run continues instead of restarting.

---

## Working with AWS S3 Datasets

If you're working with datasets stored on **AWS S3**, use the provided helper scripts:

> These scripts live in the [`scripts/`](scripts/) directory.

### Download Dataset from S3

```bash
./scripts/download_aws_dataset.sh
```

**What it does:**
1. Installs AWS CLI (if needed)
2. Prompts for AWS credentials (or uses existing profile, or public bucket)
3. Downloads dataset from S3 to local directory
4. Handles authentication automatically

**Example:**
```bash
# Interactive prompts will guide you:
S3 path: s3://my-bucket/datasets/audio-dataset/
Local destination: ./my_local_dataset
```

### Upload Dataset to S3

```bash
./scripts/upload_aws_dataset.sh
```

**What it does:**
1. Installs AWS CLI (if needed)
2. Authenticates with AWS
3. Scans for local HuggingFace datasets (looks for `dataset_info.json`)
4. Uploads to S3 with progress tracking
5. Supports batch upload (all datasets at once)

**Example:**
```bash
# Interactive menu shows available datasets:
Available local datasets:
  1) processed_dataset  [5.2G]
  2) raw_audio_data     [12.8G]
  a) Upload ALL datasets
  0) Enter path manually

Choose dataset [0-2/a]: 1
S3 destination: s3://my-bucket/processed/
```

**Tip:** These scripts are fully interactive and handle edge cases (public buckets, credential verification, directory creation, etc.)

---

## Complete Configuration Reference

### `nanocodec` Section

```yaml
nanocodec:
  model_id: nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps  # NeMo model ID
  num_codebooks: 8                                         # Number of codebook layers
```

**Available models:**
- `nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps` (4 codebooks)
- `nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps` (8 codebooks)

### `source_dataset` Section

```yaml
source_dataset:
  repo_name: "username/dataset-name"    # HF repo or local path like ./my_dataset
  subset: null                          # Dataset subset (config name), null if none
  split: train                          # Dataset split (train/test/validation)
  local: false                          # true = load_from_disk, false = load_dataset from HF
  audio_column_name: audio              # Column name containing audio
  keep_columns:                         # Columns to preserve in output
    - text
    - speaker_id
    - id
```

**Notes:**
- When `local: true`, `subset` and `split` are ignored
- Audio column will be renamed to `"audio"` internally for processing
- Only `keep_columns` will be in the final output (+ encoded layers)

### `result_dataset_save` Section

```yaml
result_dataset_save:
  local: true                           # true = save_to_disk, false = push_to_hub
  repo_name: "./processed_data"         # Path (if local) or HF repo name (if hub)
  private: true                         # Make repo private (only used with push_to_hub)
```

### `process_settings` Section

```yaml
process_settings:
  num_readers: 8                        # Number of dataset reader processes
  batch_size: 8                         # GPU batch size for encoding
  target_sr: 22050                      # Target sample rate (Hz)
  sentinel: null                        # Sentinel value for process termination
  qsize: 100000                         # Queue size for inter-process communication
  out_dir: "./shards"                   # Directory for intermediate shard files

  # Writing optimization
  gzip_level: 1                         # GZIP compression level (0-9, 1=fast)
  buffer_size: 16777216                 # Buffer size in bytes (16MB)
  lines_per_file: 50000                 # Records per shard file (rotation)
  dataset_prefix: "acc"                 # Prefix for shard filenames

  # Batching optimization
  sort_buffer_size: 256                 # Buffer size for audio length sorting
```

**Performance tuning:**
- `num_readers`: More readers = faster loading (8-16 recommended)
- `batch_size`: Larger = better GPU utilization (adjust for VRAM)
- `sort_buffer_size`: Larger = better padding efficiency (256-512 optimal)
- `gzip_level`: 1-2 for speed, 6-9 for compression ratio
- `lines_per_file`: Smaller files = easier to manage, larger = fewer files

---

## Project Architecture

```
nano-codec-processing-pipeline/
├── main.py                     # Entry point - orchestrates pipeline
├── config.yaml                 # All configuration (no hardcoded values)
├── Makefile                    # Build automation
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT license
│
├── docs/                       # In-depth documentation
│   ├── ENGINEERING_GUIDE.md    # Full guide: config + how the code works
│   └── AWS_nanocodec_deps.md   # AWS DLAMI torchcodec/NPP native-dependency fix
│
├── utils/                      # Core modules (OOP design)
│   ├── __init__.py            # Package initialization
│   ├── config_loader.py       # Load & validate YAML config
│   ├── logger.py              # Professional logging system
│   ├── dataset_loader.py      # Load source dataset (HF/local)
│   ├── dataset_saver.py       # Save result dataset (disk/hub)
│   ├── nano_codec.py          # NanoCodec model wrapper
│   ├── shard_writer.py        # Write compressed shards with rotation
│   ├── workers.py             # ReaderWorker & GPUWorker classes
│   └── pipeline.py            # Main orchestrator
│
├── scripts/                    # AWS S3 helper scripts
│   ├── download_aws_dataset.sh # Helper: download dataset from S3
│   └── upload_aws_dataset.sh   # Helper: upload dataset to S3
│
├── shards/                     # Output directory (auto-created)
│   ├── acc-worker00-00000.jsonl.gz
│   ├── acc-worker00-00001.jsonl.gz
│   └── ...
│
└── [logs]                      # Generated at runtime
    ├── processing_TIMESTAMP.log
    ├── errors_TIMESTAMP.log
    └── reader-N_TIMESTAMP.log
```

> Shard filenames use the `dataset_prefix` from `config.yaml` (e.g. `acc-...`).

### Module Responsibilities

#### `main.py`
Entry point. Parses CLI args, loads config, validates environment, launches pipeline.

#### `utils/config_loader.py`
- Loads `config.yaml` using OmegaConf
- Validates all required fields
- Checks value ranges (gzip_level, positive numbers, etc.)

#### `utils/logger.py`
- `setup_main_logger()`: Main logger with file + console handlers
- `ProcessLogger`: Per-worker logger with tqdm progress bar integration
- Logs to timestamped files in output directory

#### `utils/dataset_loader.py`
- `SourceDatasetLoader.load()`: Load from HF Hub or local disk
- `SourceDatasetLoader.prepare()`: Rename audio column, resample, select columns
- `SourceDatasetLoader.shard_for_reader()`: Split dataset for parallel reading

#### `utils/dataset_saver.py`
- `ResultDatasetSaver.load_shards()`: Load all `*.jsonl.gz` from output dir
- `ResultDatasetSaver.save()`: Save to disk or push to HuggingFace Hub

#### `utils/nano_codec.py`
- Wrapper around NVIDIA NeMo AudioCodecModel
- Batch processing with padding
- Dynamic layer output based on `num_codebooks`

#### `utils/shard_writer.py`
- Writes records to compressed JSONL.GZ files
- Automatic file rotation at `lines_per_file`
- Layered buffering: raw → BufferedWriter (16MB) → GzipFile → TextIOWrapper
- Uses orjson for fast serialization (fallback to json)

#### `utils/workers.py`
- **ReaderWorker**: Reads dataset shard, extracts columns, pushes to queue
- **GPUWorker**:
  - Pops from queue
  - Sorts by audio length (reduces padding)
  - Encodes in batches
  - Writes to shards

#### `utils/pipeline.py`
- Orchestrates entire workflow
- Manages multiprocessing (queue, readers, GPU workers)
- Handles graceful shutdown and interrupts
- Coordinates dataset loading → processing → saving

---

## Technical Deep Dive

### How Double Buffering Works

```
┌─────────────┐
│ Reader Pool │ (8 processes)
└──────┬──────┘
       │ push items
       ↓
┌─────────────┐
│  Main Queue │ (100k capacity)
└──────┬──────┘
       │ pull items
       ↓
┌─────────────────────────────┐
│ GPU Worker (per GPU)        │
│  ┌──────────────────────┐  │
│  │ Background Thread    │  │
│  │ - Fill buffer (256)  │  │
│  │ - Sort by length     │  │
│  │ - Push to ready_q    │  │
│  └──────────────────────┘  │
│           ↓                 │
│  ┌──────────────────────┐  │
│  │ Main Thread          │  │
│  │ - Get sorted buffer  │  │
│  │ - Batch (8 items)    │  │
│  │ - GPU encode         │  │
│  │ - Write to shard     │  │
│  └──────────────────────┘  │
└─────────────────────────────┘
```

**Why this matters:**
- CPU sorting happens in background thread
- GPU never waits for sorting to complete
- Sorted buffers minimize padding waste
- Result: **~95% GPU utilization**

### Audio Length Sorting

Without sorting:
```
Batch: [10s, 2s, 8s, 1s] → pad to 10s → 21s total (47% waste)
```

With sorting:
```
Batch: [10s, 9s, 8s, 8s] → pad to 10s → 35s total (12% waste)
```

With 256-item sort buffer:
```
Perfect grouping → ~0.2% padding waste
```

### File Rotation Strategy

Each GPU worker writes to its own shard files:
```
podcasts-worker00-00000.jsonl.gz  (50k records)
podcasts-worker00-00001.jsonl.gz  (50k records)
podcasts-worker01-00000.jsonl.gz  (50k records)
...
```

**Benefits:**
- Parallel writes (no contention)
- Manageable file sizes
- Easy to resume on failure (just reprocess missing shards)

### Serialization Performance

**orjson vs json:**
- 5x faster encoding
- Native numpy array support (no `.tolist()` conversion)
- C-extension (not pure Python)

**Fallback:** If orjson not installed, falls back to standard json with manual numpy conversion.

---

## Output Format

Each processed record contains:

```json
{
  "text": "Hello world",
  "speaker_id": "speaker_001",
  "id": "sample_12345",
  "nano_layer_1": [12, 45, 78, ...],
  "nano_layer_2": [34, 56, 89, ...],
  "nano_layer_3": [67, 90, 12, ...],
  "nano_layer_4": [23, 45, 67, ...],
  "nano_layer_5": [89, 01, 23, ...],
  "nano_layer_6": [45, 67, 89, ...],
  "nano_layer_7": [12, 34, 56, ...],
  "nano_layer_8": [78, 90, 12, ...],
  "encoded_len": 342
}
```

**Note:** Number of `nano_layer_*` fields is dynamic based on `num_codebooks` in config.

---

## Logging System

### Log Files (in `out_dir`)

```
processing_20260417_143022.log     # All logs (DEBUG+)
errors_20260417_143022.log         # Errors only (ERROR+)
reader-0_20260417_143022.log       # Per-reader logs
reader-1_20260417_143022.log
gpu-0_20260417_143022.log          # Per-GPU logs
gpu-1_20260417_143022.log
```

### Progress Bars

```
📖 Reader-0: 15,234 items | 428 items/s | 0:00:35
📖 Reader-1: 14,892 items | 415 items/s | 0:00:35
🟢 GPU-0: 7,421 items | 210 items/s | file=00003
🔵 GPU-1: 7,301 items | 205 items/s | file=00003
```

### Error Handling

- Non-fatal errors (single sample): logged + skipped, processing continues
- Fatal errors (model load, config): logged + crash with traceback
- Keyboard interrupt: graceful shutdown, all processes terminated

---

## Makefile Commands

```bash
make help       # Show all commands with banner
make setup      # Install dependencies from requirements.txt
make login      # Authenticate with HuggingFace
make run        # Run main.py with optional NVME support
make clean      # Remove shards/, logs, __pycache__
make check-env  # Check Python, CUDA, packages
```

**Advanced:**
```bash
make run NVME=/opt/dlami/nvme    # Use NVMe for HF cache
python main.py --config custom.yaml  # Use custom config
```

---

## Requirements

- **Python:** 3.8+
- **PyTorch:** with CUDA support
- **GPUs:** 1+ NVIDIA GPUs (multi-GPU recommended)
- **Storage:** Fast SSD/NVMe for optimal performance
- **RAM:** 32GB+ recommended for large datasets

**Python Packages:**
```
torch
datasets==4.8.2
omegaconf
numpy
tqdm
huggingface_hub
nemo_toolkit[tts]==2.4.0
orjson
```

---

## Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` in config
- Reduce `sort_buffer_size`

### Slow Processing
- Increase `num_readers` (more parallel loading)
- Check disk I/O (use NVMe if available)
- Ensure `orjson` is installed

### Dataset Not Found
- Check `source_dataset.repo_name` path
- Verify HuggingFace authentication (`make login`)
- Ensure `local: true` if loading from disk

### Shards Not Loading
- Check `out_dir` for `*.jsonl.gz` files
- Verify write permissions
- Check error logs for write failures

---

## License

Released under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built by Nine Nine Six**

*Optimized for production. Battle-tested at scale.*

</div>
