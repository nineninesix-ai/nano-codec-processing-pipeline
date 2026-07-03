# NanoCodec Pipeline — Engineering Guide

> A deep, practical walkthrough of how this pipeline works and how to configure it.
> Written for engineers who need to **operate, tune, debug, or extend** the code —
> not a formal API reference. Read it top to bottom once; after that use it as a map.

**Contents**

1. [What this pipeline does (mental model)](#1-what-this-pipeline-does-mental-model)
2. [The 30-second data flow](#2-the-30-second-data-flow)
3. [The configuration file, field by field](#3-the-configuration-file-field-by-field)
4. [End-to-end execution flow](#4-end-to-end-execution-flow)
5. [Component deep dives](#5-component-deep-dives)
6. [The output data model](#6-the-output-data-model)
7. [Performance engineering — why it's fast](#7-performance-engineering--why-its-fast)
8. [Concurrency, lifecycle & the sentinel protocol](#8-concurrency-lifecycle--the-sentinel-protocol)
9. [Failure modes & recovery](#9-failure-modes--recovery)
10. [Tuning playbook](#10-tuning-playbook)
11. [Extending the pipeline](#11-extending-the-pipeline)
12. [Glossary](#12-glossary)

---

## 1. What this pipeline does (mental model)

The job is simple to state and hard to do fast:

> Take an audio dataset (thousands of hours), run every clip through the
> **NVIDIA NeMo NanoCodec** neural audio codec, and save the resulting
> discrete tokens back out as a new dataset — while keeping metadata columns
> (`text`, `speaker_id`, …) attached to each clip.

NanoCodec turns a waveform into a small grid of integer tokens: `num_codebooks`
parallel streams (codebooks), each token stream running at a fixed frame rate.
Those tokens are what downstream models (e.g. TTS / speech LMs) train on.

The hard part is **throughput**. Naively encoding one clip at a time wastes the
GPU. This pipeline is built as a classic **producer/consumer** system:

```
   CPU producers                shared            GPU consumers
  (read + decode audio)         queue           (encode on GPU)
 ┌───────────────────┐                        ┌───────────────────┐
 │ ReaderWorker × N  │ ─────►  mp.Queue  ────► │ GPUWorker × #GPUs │ ─► shards on disk
 └───────────────────┘                        └───────────────────┘
```

- **Readers** (CPU, `num_readers` processes) stream the source dataset, decode +
  resample audio, and push plain dicts into a shared queue.
- **GPU workers** (one process per physical GPU) pull from the queue, batch
  clips, encode on the GPU, and write compressed shards.
- A final step reassembles all shards into one HuggingFace dataset and saves it.

Everything else in the codebase exists to make that pipeline **not stall**:
length-sorting to kill padding waste, double-buffering so the GPU never waits on
the CPU, layered gzip buffering, and `orjson` serialization.

---

## 2. The 30-second data flow

```
config.yaml
    │  (ConfigLoader: load → validate → mkdir out_dir)
    ▼
SourceDatasetLoader.load_and_prepare()
    │  load_from_disk / load_dataset
    │  rename audio col → "audio", resample to target_sr, select keep_columns + audio
    ▼
dataset.shard(num_shards=num_readers, index=i)   ← one slice per reader
    ▼
ReaderWorker.run()  × num_readers   ── push {"wave": np.ndarray, **keep_columns} ──►  mp.Queue
    ▼
GPUWorker.run()     × #GPUs
    │  background thread: fill buffer of sort_buffer_size, sort by len(wave)
    │  main thread: slice into batches of batch_size → NanoCoder(batch) → tokens
    ▼
ShardWriter.write_record()  ──►  {prefix}-worker{rank:02d}-{idx:05d}.jsonl.gz
    ▼
ResultDatasetSaver.load_and_save()
    │  load_dataset("json", "*.jsonl.gz") → save_to_disk / push_to_hub
    ▼
Final dataset  (keep_columns + nano_layer_1..N + encoded_len)
```

Keep this diagram open while reading the deep dives — every component below is one
box in it.

---

## 3. The configuration file, field by field

Everything is driven by [`config.yaml`](../config.yaml). There is **no hardcoded
behavior** — every knob lives here, loaded via OmegaConf and validated by
[`utils/config_loader.py`](../utils/config_loader.py) before anything runs.

The file has four sections: `nanocodec`, `source_dataset`, `result_dataset_save`,
`process_settings`.

### 3.1 `nanocodec` — the model

```yaml
nanocodec:
  model_id: nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps
  num_codebooks: 8
```

| Field | Meaning | Notes |
|---|---|---|
| `model_id` | HF/NeMo model to load via `AudioCodecModel.from_pretrained` | Downloaded from HF the first time; cached under `HF_HOME`. |
| `num_codebooks` | How many codebook streams the model emits | **Must match the model.** This is what decides how many `nano_layer_*` columns the output has. |

**Model ↔ codebook pairing (do not mismatch):**

| `model_id` | `num_codebooks` | Bitrate / frame rate |
|---|---|---|
| `nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps` | `4` | lower bitrate, fewer tokens |
| `nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps` | `8` | higher fidelity, more tokens |

> ⚠️ `num_codebooks` is not auto-derived from the model. If you set it larger than
> the model actually produces, per-layer slicing in `NanoCoder.get_layers_dict`
> will index a codebook axis that doesn't exist and raise. If you set it smaller,
> you silently drop codebooks. Keep the table above in sync with `model_id`.

Both listed models are **22 kHz**, which is why `process_settings.target_sr` is
`22050`. If you swap to a model with a different native rate, change `target_sr`
too (see §3.4).

### 3.2 `source_dataset` — where audio comes from

```yaml
source_dataset:
  repo_name: "/opt/dlami/nvme/scouse-accent-to-tokenize"  # HF repo id OR local path
  subset: null            # HF "config name"; null if none
  split: train            # only used when loading from the Hub
  local: true             # true → load_from_disk ; false → load_dataset (Hub)
  audio_column_name: audio # name of the audio column in the SOURCE
  num_proc: 20            # parallelism for load_dataset AND for the final json load
  keep_columns:           # metadata columns carried through to the output
    - text
    - speaker_id
```

| Field | Meaning | Gotchas |
|---|---|---|
| `repo_name` | HF repo id (`user/name`) **or** a local path | Interpretation depends entirely on `local`. |
| `subset` | HF dataset config name | Ignored when `local: true`. `null` = no subset. |
| `split` | Which split to pull from the Hub | Ignored when `local: true` (a `load_from_disk` dir is already one split). |
| `local` | Switches loader: `load_from_disk` vs `load_dataset` | See [`dataset_loader.py:38`](../utils/dataset_loader.py#L38). |
| `audio_column_name` | Column holding audio in the **source** | Renamed internally to `audio` so the rest of the code is column-name agnostic. If this column is missing, `prepare()` raises with the list of available columns. |
| `num_proc` | Processes for the initial Hub load **and** for reloading shards at the end | Reused in two places: `load()` and `ResultDatasetSaver.load_shards()`. |
| `keep_columns` | Metadata columns to propagate to every output record | Must be a list. Every name here must exist in the source or `prepare()` raises. **Do not** list `audio` here — audio is handled separately and is *not* kept in the output (only its tokens are). |

**What "prepare" does to this dataset** (once, in the main process):
1. Renames `audio_column_name` → `audio` (if needed).
2. `cast_column("audio", Audio(sampling_rate=target_sr))` — this is what makes the
   audio *resample lazily* to `target_sr` when each row is later read.
3. Validates all `keep_columns` exist.
4. `select_columns(keep_columns + ["audio"])` — everything else is dropped up front
   to keep queue items small.

### 3.3 `result_dataset_save` — where tokens go

```yaml
result_dataset_save:
  do_save: true                       # false → skip final assembly entirely
  local: true                         # true → save_to_disk ; false → push_to_hub
  repo_name: "/opt/dlami/nvme/en-scouse-accent-nano-codec-21-dataset"
  private: true                       # only used when pushing to the Hub
```

| Field | Meaning | Gotchas |
|---|---|---|
| `do_save` | Master switch for the final step | If `false`, the pipeline still produces the raw `*.jsonl.gz` shards but **does not** reassemble/save a dataset. Useful for a dry run or when you'll consume shards directly. |
| `local` | `save_to_disk` vs `push_to_hub` | — |
| `repo_name` | Output path (local) or Hub repo id | Empty/missing → `save()` raises. |
| `private` | Make the Hub repo private | Only meaningful when `local: false`. Requires `make login`. |

### 3.4 `process_settings` — the performance engine

```yaml
process_settings:
  num_readers: 8          # CPU reader processes
  batch_size: 8           # clips per GPU forward pass
  target_sr: 22050        # resample target (must match the codec's native rate)
  sentinel: null          # end-of-stream marker (None); leave as null
  qsize: 100000           # max items buffered in the shared queue (backpressure)
  out_dir: "/opt/dlami/nvme/shards"   # where shards + logs are written

  # Writing optimization
  gzip_level: 1           # 0–9 gzip level (1 = fast, low CPU)
  buffer_size: 16777216   # BufferedWriter size in bytes (16 MiB)
  lines_per_file: 50000   # records per shard before rotating to a new file
  dataset_prefix: acc     # filename prefix for shards

  # Batching optimization
  sort_buffer_size: 256   # clips gathered & length-sorted before batching
```

| Field | What it controls | How to think about it |
|---|---|---|
| `num_readers` | Number of CPU producer processes | More readers = faster audio decode/resample, until you saturate CPU or the queue. 8–16 is typical. |
| `batch_size` | Clips per GPU `encode()` call | Bigger = better GPU utilization but more VRAM. This is the #1 knob for CUDA OOM. |
| `target_sr` | Sample rate audio is resampled to before encoding | **Must equal the codec's native rate** (22050 for both bundled models). Wrong value = garbage tokens. |
| `sentinel` | The object used to signal "no more data" | Leave `null` (→ Python `None`). Workers compare with `is`. Only change if `None` could be a legitimate queue item, which it can't here. |
| `qsize` | Max items in-flight in the shared `mp.Queue` | This is **backpressure**: when full, readers block on `put()` so they can't outrun the GPU and blow up RAM. Big `qsize` × large clips = high RAM — see §10. |
| `out_dir` | Directory for shards **and** all log files | On ephemeral machines put this on NVMe. Created automatically. |
| `gzip_level` | gzip compression level (0–9) | 1 is the sweet spot for throughput; raise to 6–9 only if you're disk/network bound and have spare CPU. |
| `buffer_size` | `io.BufferedWriter` buffer feeding gzip | 16 MiB reduces syscalls; larger rarely helps. |
| `lines_per_file` | Records before a shard file rotates | Smaller = more, smaller files (easier partial reprocessing); larger = fewer files. |
| `dataset_prefix` | Prefix in shard filenames | Purely cosmetic/organizational: `acc-worker00-00000.jsonl.gz`. |
| `sort_buffer_size` | Clips collected and sorted by length before being cut into batches | The core anti-padding knob. Larger = tighter length grouping = less padding waste, at the cost of memory and a little latency. 256–512 is the usual range. |

> **Not in the config on purpose:** the number of GPU workers. It is always
> `torch.cuda.device_count()` — one process per physical GPU. You scale GPU
> throughput by adding GPUs, not by editing a number.

### 3.5 What the validator enforces

[`ConfigLoader.validate`](../utils/config_loader.py#L37) will refuse to start if:

- any section (`nanocodec`, `source_dataset`, `result_dataset_save`,
  `process_settings`) is missing;
- any required field is missing (see the lists in the code — e.g. `source_dataset`
  requires `num_proc`, `result_dataset_save` requires `do_save`);
- `keep_columns` isn't a list;
- any of the numeric fields (`num_readers`, `batch_size`, `target_sr`, `qsize`,
  `buffer_size`, `lines_per_file`, `sort_buffer_size`, `num_codebooks`) is ≤ 0;
- `gzip_level` isn't in `0..9`.

This runs **before** any dataset is touched, so config typos fail fast and cheap.

---

## 4. End-to-end execution flow

Entry point: [`main.py`](../main.py). Reading it top to bottom:

1. **Banner + env check** (`check_environment`): prints Python/PyTorch/CUDA and
   **hard-fails if no CUDA device is present** — this pipeline requires a GPU.
2. **Load config**: `ConfigLoader.load(args.config)` (default `config.yaml`).
3. **Validate**: `ConfigLoader.validate(config)` (§3.5).
4. **Create output dir**: `ConfigLoader.create_output_dir` — `mkdir -p out_dir`.
5. **Main logger**: `setup_main_logger(out_dir)` — console + two log files.
6. **Run**: `AudioProcessingPipeline(config).run()`.

`main()` wraps everything in a `try/except` that maps exceptions to clean exit
codes: `130` for Ctrl-C, `1` for `FileNotFoundError` / `ValueError` (config
problems) / anything else (with a full traceback).

Inside [`AudioProcessingPipeline.run`](../utils/pipeline.py#L41):

| Step | Code | What happens |
|---|---|---|
| Config summary | `_print_config_summary` | Logs model, source, readers, GPUs, batch size, sample rate. |
| **1. Load source** | `_load_dataset` → `SourceDatasetLoader.load_and_prepare` | One-time load + prepare in the main process. |
| **2. Spawn** | `mp.set_start_method("spawn", force=True)` | Required for CUDA safety (fork + CUDA = corruption). |
| Queue | `mp.Queue(maxsize=qsize)` | The shared producer→consumer channel. |
| **3. Start readers** | `_start_readers` | For each reader: `dataset.shard(...)` then `mp.Process(ReaderWorker.run, …)`. |
| **4. Start GPU workers** | `_start_workers` | One `mp.Process(GPUWorker.run, …)` per GPU. |
| **5. Wait** | `_wait_for_completion` | `join()` all readers → put `sentinel` once per GPU → `join()` all GPU workers. |
| **6. Save** | `_save_results` → `ResultDatasetSaver.load_and_save` | Reassemble shards, save, log stats. |

The **ordering in step 5 is the shutdown protocol** and is worth internalizing:
readers finish naturally when their shard is exhausted; only *after every reader
has joined* does the main process inject exactly `#GPUs` sentinels; each GPU worker
consumes exactly one sentinel and drains. See §8 for why this is race-free.

---

## 5. Component deep dives

### 5.1 `ConfigLoader` — [`utils/config_loader.py`](../utils/config_loader.py)

Three static methods: `load` (OmegaConf load + existence check), `validate` (§3.5),
`create_output_dir` (`mkdir -p`). Stateless and boring by design — config handling
should never surprise you.

### 5.2 `SourceDatasetLoader` — [`utils/dataset_loader.py`](../utils/dataset_loader.py)

Owns *everything* about the input dataset.

- **`load()`** — branches on `local`. Local → `load_from_disk(repo_name)`.
  Hub → `load_dataset(path, split, num_proc, [name=subset])`.
- **`prepare()`** — normalizes the dataset (rename audio col, resample via
  `cast_column`, validate + `select_columns`). See §3.2. The resample is *lazy*:
  `cast_column` only records the target rate; the actual resample happens when a
  row's audio is decoded — which is inside the **reader**, not here.
- **`shard_for_reader(dataset, i, n)`** — `dataset.shard(num_shards=n, index=i)`.
  Cheap, index-based slicing. Each reader gets a disjoint ~`1/n` of the data.
- **`load_and_prepare()`** — convenience: `load()` then `prepare()`.

> Note the two-instance pattern in `pipeline.py`: one loader instance does
> `load_and_prepare()`; `_start_readers` makes a *second* loader instance just to
> call the stateless `shard_for_reader`. Both are cheap wrappers over the same
> already-prepared `Dataset` object, so there's no double-loading.

### 5.3 `ReaderWorker` — [`utils/workers.py`](../utils/workers.py#L21)

A `@staticmethod run(...)` launched as a process. For each row of its shard it
builds a minimal dict:

```python
item = {"wave": example["audio"]["array"]}   # decoded, resampled float array
for col in keep_columns:
    item[col] = example[col]                 # missing col → warning, skipped
queue.put(item)
```

Key facts:
- Accessing `example["audio"]["array"]` is where **decode + resample actually
  happen** (lazily, per row). So reader CPU cost = I/O + decode + resample.
- Only `wave` + `keep_columns` cross the process boundary — deliberately small.
- A missing `keep_column` logs a warning per row but doesn't crash the reader.
- On any exception the reader logs and stops; `finally` closes the logger with a
  `✓ DONE (N items)` line.

### 5.4 The shared queue

`mp.Queue(maxsize=qsize)`. This is the only channel between CPU and GPU sides and
it doubles as the **backpressure mechanism**: once `qsize` items are buffered,
`queue.put()` in readers blocks until a GPU worker consumes something. That's what
keeps memory bounded no matter how much faster the readers are.

### 5.5 `GPUWorker` — [`utils/workers.py`](../utils/workers.py#L79)

The heart of the pipeline. One process per GPU. Steps in `run`:

1. Pick a colored emoji for its progress bar (purely cosmetic, aids log reading).
2. `torch.set_num_threads(1)` — we already parallelize via processes; letting each
   worker spin up many BLAS threads would cause CPU thrashing and *slow things
   down*. One thread per GPU process is intentional.
3. `NanoCoder(rank, config)` — load the codec onto `cuda:rank`.
4. `ShardWriter(rank, config, logger)` — open the first output shard.
5. **Double buffering** (the clever bit):

```python
ready_queue = thread_queue.Queue(maxsize=2)   # thread-local, tiny

def buffer_filler():                          # runs in a background thread
    while True:
        sort_buffer = []
        while len(sort_buffer) < sort_buffer_size:
            item = queue.get()                # pull from the SHARED mp.Queue
            if item is sentinel:
                if sort_buffer:
                    sort_buffer.sort(key=lambda x: len(x["wave"]))
                    ready_queue.put(sort_buffer)
                ready_queue.put(None)         # tell main thread we're done
                return
            sort_buffer.append(item)
        sort_buffer.sort(key=lambda x: len(x["wave"]))   # length-sort!
        ready_queue.put(sort_buffer)
```

The **background thread** does all the blocking `queue.get()` and the CPU-side
sort by audio length. The **main thread** only ever pulls a *ready, pre-sorted*
buffer from the small `ready_queue` and feeds the GPU. Because `ready_queue` holds
up to 2 buffers, the GPU can be encoding buffer *k* while the background thread is
already filling and sorting buffer *k+1*. The GPU never waits on Python sorting.

6. **Main loop** — for each sorted buffer, slice into `batch_size` chunks:

```python
for batch_start in range(0, len(sort_buffer), batch_size):
    batch_items = sort_buffer[batch_start:batch_start + batch_size]
    codes_batch = model([it["wave"] for it in batch_items])   # GPU encode
    for i, item in enumerate(batch_items):
        record = {col: item[col] for col in keep_columns if col in item}
        for layer_idx in range(1, num_codebooks + 1):
            record[f"nano_layer_{layer_idx}"] = _flatten(codes_batch[i][f"nano_layer_{layer_idx}"])
        record["encoded_len"] = codes_batch[i]["encoded_len"]
        writer.write_record(record)
```

Because the buffer was length-sorted, every batch contains clips of *similar
length*, so padding inside a batch is minimal (see §7).

7. **Error handling** is **per-batch**: a failing batch is logged, the worker
   sleeps 1s and `continue`s to the next batch. One bad batch costs up to
   `batch_size` clips, never the whole run.
8. On shutdown the `finally` closes the `ShardWriter` and reports total files.

`_flatten` is a defensive `reshape(-1)` — the per-layer arrays are already 1-D, so
it's effectively a no-op / safety net.

### 5.6 `NanoCoder` — [`utils/nano_codec.py`](../utils/nano_codec.py)

Thin wrapper around NeMo's `AudioCodecModel`. Called as `model(wave_batch)` where
`wave_batch` is a list of 1-D numpy arrays. Internally:

1. **`get_audio_len_batch`**: record each clip's true length, `pad_sequence` the
   batch to a single `[B, T_max]` float32 tensor. `T_max` is the longest clip in
   *this* batch — hence the value of length-sorting.
2. **`get_codes`**: move to `cuda:rank`, run `model.encode(audio, audio_len)` under
   `torch.inference_mode()`, move `encoded_tokens` + `encoded_len` back to CPU.
   `encoded_tokens` has shape `[B, num_codebooks, T_frames]`.
3. **`get_layers_dict`**: for each item, slice each codebook to its *true* encoded
   length and emit `{"nano_layer_1": ndarray, …, "nano_layer_{K}": ndarray,
   "encoded_len": int}`. **Padding tokens are trimmed here**, per item, using
   `encoded_len` — so the stored tokens are exactly as long as the real audio.
4. `__call__` returns a `list[dict]`, one dict per clip, aligned with the batch.

Passing `audio_len` to `encode` is important: it tells the codec how much of each
padded row is real, so padding doesn't leak into the tokens.

### 5.7 `ShardWriter` — [`utils/shard_writer.py`](../utils/shard_writer.py)

Writes records to rotating, compressed JSONL files. Two things matter here.

**Layered buffering** (built in `_open_new_file`):

```
open(path, "wb", buffering=0)          # raw, unbuffered fd
  → io.BufferedWriter(buffer_size)     # coalesce writes (default 16 MiB)
    → gzip.GzipFile(compresslevel, mtime=0)   # compress
      → io.TextIOWrapper(...)          # only in the json fallback path
```

Each layer has a job: `BufferedWriter` minimizes syscalls, `GzipFile` compresses,
`mtime=0` makes the gzip output **byte-reproducible** (no embedded timestamp).
`_close_current_file` flushes/closes the stack **top-down**, and `detach()`es the
`TextIOWrapper` so gzip isn't double-closed — order matters, don't reshuffle it.

**Serialization** (`_dump_line`):
- With **orjson** (preferred): `orjson.dumps(obj, OPT_SERIALIZE_NUMPY |
  OPT_NON_STR_KEYS)` writes numpy arrays directly to bytes — no `.tolist()`, ~5×
  faster. Bytes go straight to the `GzipFile`.
- Without orjson (fallback): numpy arrays are converted via `.tolist()` and
  written through the `TextIOWrapper` with standard `json`. Same output, slower.

**Rotation**: `write_record` counts lines and, at `lines_per_file`, closes the
current file, bumps `file_idx`, and opens
`{prefix}-worker{rank:02d}-{idx:05d}.jsonl.gz`. Each GPU worker writes its **own**
files (rank in the name), so writers never contend.

### 5.8 `ResultDatasetSaver` — [`utils/dataset_saver.py`](../utils/dataset_saver.py)

The reassembly step, run once at the end (only if `do_save`).

- **`load_shards`**: `load_dataset("json", data_dir=out_dir, data_files="*.jsonl.gz",
  split="train", num_proc=source_dataset.num_proc)`. HF's json loader
  transparently decompresses `.gz`. All workers' shards are merged into one
  `Dataset`.
- **`save`**: local → `save_to_disk(repo_name)` (+ logs on-disk size); Hub →
  `push_to_hub(repo_name, private=…)`.
- **`get_statistics`**: sample count, columns, number of `nano_layer_*` columns,
  and average `encoded_len`.

### 5.9 Logging — [`utils/logger.py`](../utils/logger.py)

Two layers:
- **Main logger** (`setup_main_logger`): console at INFO, a full `processing_*.log`
  at DEBUG, and an `errors_*.log` at ERROR — all timestamped, in `out_dir`.
- **`ProcessLogger`** (per worker): a `tqdm` progress bar plus its own per-worker
  log file. Bar `position` is assigned so readers occupy rows `0..num_readers-1`
  and GPU workers occupy `num_readers + rank + 1` (the `+1` leaves a blank line
  separating readers from GPUs in the terminal). `set_num_threads(1)` and the RLock
  make the bars behave under multiprocessing.

You get, per run, roughly:

```
processing_<ts>.log     # everything (DEBUG+)
errors_<ts>.log         # errors only
📖_reader-0_<ts>.log …  # one per reader
🟢_gpu-0_<ts>.log …     # one per GPU worker
```

---

## 6. The output data model

Each line of a shard (and each row of the final dataset) is:

```json
{
  "text": "hello world",
  "speaker_id": "spk_017",
  "nano_layer_1": [12, 45, 78, ...],
  "nano_layer_2": [34, 56, 89, ...],
  "...": "...",
  "nano_layer_8": [78, 90, 12, ...],
  "encoded_len": 342
}
```

- The metadata keys are exactly your `keep_columns`.
- There are `num_codebooks` arrays named `nano_layer_1 … nano_layer_{num_codebooks}`.
- All `nano_layer_*` arrays for a row have the **same length**, equal to
  `encoded_len` (the number of codec frames for that clip).
- `audio` is **not** in the output — it's been replaced by its tokens.

The number of `nano_layer_*` columns is therefore dynamic and always matches
`nanocodec.num_codebooks`.

---

## 7. Performance engineering — why it's fast

Four ideas do most of the work. Understand these and you understand the "secret
sauce."

**1. Length sorting kills padding waste.** A GPU batch is padded to its longest
clip. Mixing a 10 s and a 1 s clip means the short one is 90% padding — wasted
compute. By collecting `sort_buffer_size` clips and sorting them by length before
cutting into batches, every batch holds clips of near-identical length. Padding
waste drops from ~32% to ~0.2% in practice. Bigger `sort_buffer_size` → tighter
grouping → less waste (but more memory/latency).

**2. Double buffering hides CPU work behind the GPU.** The background
`buffer_filler` thread does all the blocking `queue.get()` and the sort while the
main thread keeps the GPU busy on the previous buffer. `ready_queue(maxsize=2)`
gives exactly one buffer of look-ahead. Net effect: the GPU almost never waits on
Python.

**3. Backpressure keeps memory bounded.** `mp.Queue(maxsize=qsize)` blocks readers
when the GPU falls behind, so fast readers can't fill RAM with decoded audio.

**4. Cheap serialization and I/O.** `orjson` serializes numpy directly (~5× vs
`json`), a 16 MiB `BufferedWriter` minimizes syscalls, and `gzip_level=1` keeps
compression off the critical path. `torch.set_num_threads(1)` prevents BLAS
thread storms across the per-GPU processes.

Combined, these keep the GPU near-saturated, which is the only thing that matters
for total throughput.

---

## 8. Concurrency, lifecycle & the sentinel protocol

**Process/thread topology:**

```
main process
 ├─ mp.Queue (shared)
 ├─ ReaderWorker process × num_readers        (producers)
 └─ GPUWorker  process × #GPUs                 (consumers)
        └─ buffer_filler thread (1 per GPU worker)   → ready_queue (thread-local)
```

- **Start method is `spawn`** (`force=True`). Fork + CUDA leads to corrupted CUDA
  state; spawn gives each worker a clean interpreter. This is non-negotiable on
  CUDA.
- **Shutdown / sentinel protocol** (`_wait_for_completion`):
  1. Every reader runs until its shard is exhausted, then exits.
  2. Main `join()`s **all** readers — so no more items will ever be produced.
  3. Main puts the `sentinel` (`None`) into the queue **exactly `#GPUs` times**.
  4. Each GPU worker's `buffer_filler` pulls items until it sees one sentinel,
     flushes its final partial buffer, signals its main thread with `None`, and
     returns. One sentinel consumed per worker ⇒ every worker drains exactly once.
  5. Main `join()`s all GPU workers.

  This is race-free precisely because the sentinels are injected **after** all
  producers are gone — no worker can grab a sentinel while real data is still
  behind it in the queue.
- **Ctrl-C**: `run()` catches `KeyboardInterrupt`, calls `_handle_interrupt` which
  `terminate()`s every child and `join(timeout=10)`s, then re-raises so `main()`
  can return exit code 130.

---

## 9. Failure modes & recovery

| Symptom | What actually happens | What to do |
|---|---|---|
| Bad single batch (e.g. a corrupt clip) | GPU worker logs the error, sleeps 1s, `continue`s. Up to `batch_size` clips lost; run keeps going. | Check `errors_*.log`; the rest of the dataset is fine. |
| A GPU worker crashes entirely | Its `finally` closes its writer; that GPU's *remaining* queue items are lost, other GPUs continue. Final assembly reads whatever shards exist. | Inspect the worker's log; consider rerunning. |
| Reader can't find a `keep_column` | Warning per row, column simply absent from those records. | Fix `keep_columns` or the source. |
| Missing audio column | `prepare()` raises before any processing, listing available columns. | Fix `audio_column_name`. |
| No CUDA device | `main.check_environment` hard-fails immediately. | Run on a GPU box. |
| Config typo / bad value | `ConfigLoader.validate` raises before load. | Read the message; fix `config.yaml`. |
| Re-running the pipeline | **No dedup / no resume.** Old shards in `out_dir` are re-loaded by the final step alongside new ones. | `make clean` (or clear `out_dir`) before a fresh run, unless you deliberately want to accumulate. |

> **There is no checkpoint/resume.** The unit of durability is the shard file.
> If a long run dies, you keep completed shards but there's no built-in "continue
> from where I stopped" — you'd re-run and regenerate. Plan `lines_per_file` and
> `out_dir` accordingly for very large jobs.

---

## 10. Tuning playbook

**CUDA out of memory**
- Lower `batch_size` first (biggest lever).
- Lower `sort_buffer_size` (less audio held on the GPU-side worker at once).
- Remember `T_max` per batch depends on your longest clips; very long audio needs
  a smaller `batch_size`.

**GPU underutilized / slow overall**
- Raise `num_readers` — the GPU is probably starved for decoded audio.
- Confirm `orjson` is installed (fallback json is much slower).
- Put `out_dir` and the HF cache on NVMe/SSD, not network/root disk.
- Raise `batch_size` if VRAM allows.

**Too much RAM used**
- Lower `qsize` (fewer decoded clips buffered in the queue) and/or
  `sort_buffer_size`. RAM ≈ (`qsize` + `num_readers`×in-flight + per-GPU
  `sort_buffer_size`×~2) × average decoded-clip size. Long audio makes each item
  large.

**Disk/network bound (shards too big)**
- Raise `gzip_level` toward 6–9 (trades CPU for smaller files).
- Lower `lines_per_file` if you want smaller, more granular shards.

**Padding waste still high (check logs)**
- Raise `sort_buffer_size` (256 → 512) for tighter length grouping.

---

## 11. Extending the pipeline

**Add a metadata column to the output**
Add its name to `source_dataset.keep_columns`. It flows through readers
(`workers.py`) and into each record automatically. It must exist in the source.

**Switch codec models**
Change `nanocodec.model_id` **and** `nanocodec.num_codebooks` together (see the
table in §3.1), and set `target_sr` to the model's native rate. The output's
`nano_layer_*` count follows `num_codebooks` with no other changes.

**Change output layout**
Adjust `dataset_prefix` / `lines_per_file` in config. To change the *record shape*,
edit the record-building block in `GPUWorker.run` and, if the fields change,
`NanoCoder.get_layers_dict`.

**Filter or transform clips before encoding**
Do it in `SourceDatasetLoader.prepare` (dataset-level `.filter`/`.map`) so it runs
once in the main process, or per-item in `ReaderWorker.run` for streaming logic.

**Add validation splits / multiple runs**
The pipeline processes one split per run (`source_dataset.split`). Run it once per
split with different `repo_name`/`out_dir`.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| **Codebook / layer** | One of `num_codebooks` parallel token streams the codec emits. Stored as `nano_layer_i`. |
| **`encoded_len`** | Number of codec frames for a clip = length of every `nano_layer_*` array for that row. |
| **Shard (input)** | A `1/num_readers` slice of the source dataset assigned to one reader. |
| **Shard (output)** | A rotating `*.jsonl.gz` file of encoded records written by one GPU worker. |
| **Sentinel** | The `None` marker put on the queue after all readers finish, telling each GPU worker to drain and stop. |
| **Sort buffer** | `sort_buffer_size` clips gathered and length-sorted before batching, to minimize padding. |
| **Double buffering** | Background thread fills/sorts the next buffer while the GPU encodes the current one. |
| **Backpressure** | The bounded `mp.Queue` blocking readers when the GPU falls behind, capping memory. |

---

*See also: [AWS DLAMI native-dependency fix](AWS_nanocodec_deps.md) for the
`torchcodec`/NPP setup issue on the specific AWS image, and the
[README](../README.md) for quick-start and config summaries.*
