"""
Memory-mapped bank of noise, music, babble and room impulse responses.

Augmentation runs inside every GPU worker, so the perturbation sources have to
be readable from many processes at once without loading MUSAN into each of them.
Building the bank flattens every source clip into one contiguous int16 file per
category with a side index; workers then memory-map those files, and the OS page
cache is shared across processes for free.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

CATEGORIES = ("noise", "music", "speech", "rir")
_INT16_SCALE = 32767.0


def _load_resampled(args) -> Optional[np.ndarray]:
    """Load one source file as mono int16 at the bank's sample rate."""
    path, sample_rate = args
    try:
        import librosa
        wave, _ = librosa.load(path, sr=sample_rate, mono=True)
    except Exception:
        return None
    if wave.size == 0:
        return None
    peak = float(np.abs(wave).max())
    if peak < 1e-6:
        return None
    return (np.clip(wave, -1.0, 1.0) * _INT16_SCALE).astype(np.int16)


class NoiseBank:
    """Read-only view over a prepared bank; one instance per worker process."""

    def __init__(self, bank_dir: str):
        self.bank_dir = Path(bank_dir)
        meta_path = self.bank_dir / "bank.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Noise bank not found at {bank_dir}. Run 'make prep-noise' first."
            )
        self.meta = json.loads(meta_path.read_text())
        self.sample_rate = int(self.meta["sample_rate"])
        self._data: Dict[str, np.memmap] = {}
        self._offsets: Dict[str, np.ndarray] = {}
        self._lengths: Dict[str, np.ndarray] = {}

    def categories(self) -> List[str]:
        return [c for c, d in self.meta["categories"].items() if d["count"] > 0]

    def count(self, category: str) -> int:
        return int(self.meta["categories"][category]["count"])

    def _ensure(self, category: str) -> None:
        """Memory-map a category on first use (keeps fork/spawn cheap)."""
        if category in self._data:
            return
        info = self.meta["categories"].get(category)
        if info is None or info["count"] == 0:
            raise KeyError(f"Category '{category}' is empty in this bank")
        self._data[category] = np.memmap(
            self.bank_dir / info["data"], dtype=np.int16, mode="r"
        )
        idx = np.load(self.bank_dir / info["index"])
        self._offsets[category] = idx["offsets"]
        self._lengths[category] = idx["lengths"]

    def item(self, category: str, i: int) -> np.ndarray:
        """Return source clip `i` of a category as float32 in [-1, 1]."""
        self._ensure(category)
        start = int(self._offsets[category][i])
        end = start + int(self._lengths[category][i])
        return self._data[category][start:end].astype(np.float32) / _INT16_SCALE

    def crop(self, category: str, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """
        Random crop of exactly `n_samples`, tiling if the source clip is shorter.
        """
        self._ensure(category)
        i = int(rng.integers(self.count(category)))
        clip = self.item(category, i)
        if clip.size >= n_samples:
            start = int(rng.integers(clip.size - n_samples + 1))
            return clip[start:start + n_samples]
        reps = int(np.ceil(n_samples / clip.size))
        return np.tile(clip, reps)[:n_samples]

    def babble(self, n_samples: int, rng: np.random.Generator,
               min_voices: int = 3, max_voices: int = 7) -> tuple[np.ndarray, int]:
        """Sum several speech crops into a babble track."""
        voices = int(rng.integers(min_voices, max_voices + 1))
        out = np.zeros(n_samples, dtype=np.float32)
        for _ in range(voices):
            out += self.crop("speech", n_samples, rng)
        return out, voices

    def rir(self, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        """Pick a random room impulse response."""
        i = int(rng.integers(self.count("rir")))
        return self.item("rir", i), i

    # ------------------------------------------------------------------ build
    @staticmethod
    def build(
        sources: Dict[str, Iterable[str]],
        out_dir: str,
        sample_rate: int,
        max_seconds: Optional[Dict[str, float]] = None,
        num_workers: int = 8,
        shuffle_seed: int = 0,
        log: Any = print,
    ) -> Dict[str, Any]:
        """
        Flatten source files into one int16 blob plus an index per category.

        Args:
            sources: category -> iterable of audio file paths
            out_dir: destination directory for the bank
            sample_rate: rate every source is resampled to (the codec's rate)
            max_seconds: optional per-category cap; 0 or missing means no cap
            num_workers: processes used for decode + resample
            shuffle_seed: seed for the deterministic shuffle applied before the cap
            log: callable used for progress output

        Returns:
            The bank metadata that was written to bank.json
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        max_seconds = max_seconds or {}

        meta: Dict[str, Any] = {"sample_rate": int(sample_rate), "categories": {},
                                "shuffle_seed": int(shuffle_seed)}

        for category, paths in sources.items():
            # Shuffle before capping. MUSAN groups music and speech into
            # subdirectories by genre and source, and its files run for minutes,
            # so taking them in sorted order until the cap fills the bank with
            # whichever group sorts first. Seeded, so the bank is reproducible.
            paths = list(paths)
            np.random.default_rng(shuffle_seed).shuffle(paths)
            cap = float(max_seconds.get(category, 0) or 0)
            cap_samples = int(cap * sample_rate) if cap > 0 else None

            data_name = f"{category}.i16"
            index_name = f"{category}_index.npz"
            offsets, lengths = [], []
            total = 0

            log(f"  [{category}] {len(paths)} source files"
                + (f", cap {cap / 3600:.1f} h" if cap_samples else ""))

            with open(out / data_name, "wb") as fh:
                with ProcessPoolExecutor(max_workers=num_workers) as pool:
                    tasks = ((p, sample_rate) for p in paths)
                    for k, arr in enumerate(pool.map(_load_resampled, tasks, chunksize=8)):
                        if arr is None:
                            continue
                        if cap_samples and total + arr.size > cap_samples:
                            room = cap_samples - total
                            if room < sample_rate:  # less than a second left
                                break
                            arr = arr[:room]
                        fh.write(arr.tobytes())
                        offsets.append(total)
                        lengths.append(arr.size)
                        total += arr.size
                        if len(offsets) % 200 == 0:
                            log(f"    {len(offsets)} clips, {total / sample_rate / 3600:.2f} h",
                                end="\r")
                        if cap_samples and total >= cap_samples:
                            break

            np.savez(out / index_name,
                     offsets=np.asarray(offsets, dtype=np.int64),
                     lengths=np.asarray(lengths, dtype=np.int64))
            meta["categories"][category] = {
                "data": data_name, "index": index_name,
                "count": len(offsets), "seconds": total / sample_rate,
            }
            log(f"    -> {len(offsets)} clips, {total / sample_rate / 3600:.2f} h, "
                f"{total * 2 / 1024 ** 3:.2f} GB")

        (out / "bank.json").write_text(json.dumps(meta, indent=2))
        return meta


def collect_musan(musan_dir: str) -> Dict[str, List[str]]:
    """Map MUSAN's noise/music/speech subtrees to lists of wav paths."""
    root = Path(musan_dir)
    if (root / "musan").is_dir():
        root = root / "musan"
    out = {}
    for category in ("noise", "music", "speech"):
        sub = root / category
        out[category] = sorted(str(p) for p in sub.rglob("*.wav")) if sub.is_dir() else []
    return out


def collect_rirs(rir_dir: str) -> List[str]:
    """Collect impulse responses from an extracted RIRS_NOISES tree."""
    root = Path(rir_dir)
    if (root / "RIRS_NOISES").is_dir():
        root = root / "RIRS_NOISES"
    paths = []
    for sub in ("simulated_rirs", "real_rirs_isotropic_noises"):
        d = root / sub
        if d.is_dir():
            paths.extend(str(p) for p in d.rglob("*.wav"))
    return sorted(paths)
