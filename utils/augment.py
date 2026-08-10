"""
Reference-side augmentation, applied on the GPU.

make_dataset_plan.md §3.2: the compressor sees a degraded reference while the
ECAPA target stays clean. This module produces the degraded waveform only - the
target is computed from the untouched decode in the worker.

Everything runs on the device the waveform already lives on. The decoded batch
comes straight out of the codec and goes straight back into it, so moving it to
host memory three times per batch would cost more than the perturbations do.
"""

import hashlib
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.signal import firwin

from utils.noise_bank import NoiseBank


def variant_seed(clip_id: str, variant: str, base_seed: int) -> int:
    """
    Stable per (clip, variant) seed.

    Python's builtin hash() is salted per process, so using it here would make a
    resumed run produce different augmentation than the run it continues.
    """
    key = f"{base_seed}:{clip_id}:{variant}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % (2 ** 63)


def _masked_rms(x: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """RMS over the valid region of each padded row."""
    idx = torch.arange(x.shape[1], device=x.device)
    mask = (idx[None, :] < lens[:, None]).to(x.dtype)
    denom = mask.sum(1).clamp(min=1.0)
    return ((x * mask).pow(2).sum(1) / denom).sqrt().clamp(min=1e-8)


def _active_rms(x: torch.Tensor, lens: torch.Tensor, sample_rate: int,
                floor_db: float = -30.0) -> torch.Tensor:
    """
    RMS over speech-active frames only.

    Measuring SNR against the whole signal would give clips with long pauses a
    much hotter noise floor than the configured SNR implies.
    """
    win = max(1, int(0.025 * sample_rate))
    hop = max(1, int(0.010 * sample_rate))
    if x.shape[1] < win:
        return _masked_rms(x, lens)

    frames = x.unfold(1, win, hop)                       # (B, F, win)
    energy = frames.pow(2).mean(-1)                      # (B, F)
    starts = torch.arange(energy.shape[1], device=x.device) * hop
    valid = starts[None, :] < lens[:, None]
    energy = energy.masked_fill(~valid, 0.0)

    peak = energy.max(dim=1, keepdim=True).values.clamp(min=1e-12)
    active = (energy > peak * (10.0 ** (floor_db / 10.0))) & valid
    active_f = active.to(x.dtype)
    num = (energy * active_f).sum(1)
    den = active_f.sum(1)
    out = torch.where(den > 0, (num / den.clamp(min=1.0)).sqrt(), _masked_rms(x, lens))
    return out.clamp(min=1e-8)


def _apply_length_mask(x: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Zero everything past each row's true length."""
    idx = torch.arange(x.shape[1], device=x.device)
    return x * (idx[None, :] < lens[:, None]).to(x.dtype)


class GpuAugmenter:
    """Applies one perturbation family to a decoded batch, on the device."""

    def __init__(self, bank: NoiseBank, device: torch.device, sample_rate: int,
                 match_rms: bool = True, floor_db: float = -30.0):
        """
        Args:
            bank: prepared noise / RIR bank at the codec's sample rate
            device: device the waveforms live on
            sample_rate: codec sample rate, must match the bank
            match_rms: restore the pre-perturbation level for reverb and
                band-limit, so a level shift cannot act as a trivial cue
            floor_db: speech-activity threshold below the loudest frame
        """
        if bank.sample_rate != sample_rate:
            raise ValueError(
                f"Noise bank is at {bank.sample_rate} Hz but the codec runs at "
                f"{sample_rate} Hz. Rebuild the bank with 'make prep-noise'."
            )
        self.bank = bank
        self.device = device
        self.sample_rate = sample_rate
        self.match_rms = match_rms
        self.floor_db = floor_db
        self._fir_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    # ------------------------------------------------------------------ public
    def apply(self, spec: Any, wav: torch.Tensor, lens: torch.Tensor,
              seeds: List[int]) -> Tuple[torch.Tensor, List[str], List[float]]:
        """
        Produce one augmented copy of a decoded batch.

        Args:
            spec: variant config with a `family` field
            wav: (B, T) decoded audio on the device
            lens: (B,) true sample counts
            seeds: per-item seeds, one per row

        Returns:
            The augmented batch plus per-item perturbation kind and parameter,
            both recorded in the output dataset for §6 logging.
        """
        family = spec.family
        if family == "additive":
            return self._additive(spec, wav, lens, seeds)
        if family == "reverb":
            return self._reverb(spec, wav, lens, seeds)
        if family == "bandlimit":
            return self._bandlimit(spec, wav, lens, seeds)
        raise ValueError(f"Unknown augmentation family: {family}")

    # ----------------------------------------------------------------- families
    def _additive(self, spec, wav, lens, seeds):
        """MUSAN noise, music or babble mixed at a sampled SNR."""
        kinds_pool = list(spec.kinds)
        snr_lo, snr_hi = float(spec.snr_db[0]), float(spec.snr_db[1])
        babble_range = (int(getattr(spec, "babble_voices", [3, 7])[0]),
                        int(getattr(spec, "babble_voices", [3, 7])[1]))

        b, t = wav.shape
        noise = np.zeros((b, t), dtype=np.float32)
        kinds, snrs = [], []
        lens_cpu = lens.tolist()

        for i, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            kind = kinds_pool[int(rng.integers(len(kinds_pool)))]
            n = int(lens_cpu[i])
            if kind == "babble":
                track, _ = self.bank.babble(n, rng, *babble_range)
            else:
                track = self.bank.crop(kind, n, rng)
            noise[i, :n] = track
            kinds.append(kind)
            snrs.append(float(rng.uniform(snr_lo, snr_hi)))

        noise_t = torch.from_numpy(noise).to(self.device, non_blocking=True)
        snr_t = torch.tensor(snrs, device=self.device, dtype=wav.dtype)

        speech_rms = _active_rms(wav, lens, self.sample_rate, self.floor_db)
        noise_rms = _masked_rms(noise_t, lens)
        scale = speech_rms / (noise_rms * torch.pow(10.0, snr_t / 20.0))

        out = wav + scale[:, None] * noise_t
        return self._finish(out, wav, lens, restore_rms=False), kinds, snrs

    def _reverb(self, spec, wav, lens, seeds):
        """Convolution with a random room impulse response."""
        rirs, ids = [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            rir, idx = self.bank.rir(rng)
            peak = float(np.abs(rir).max())
            rirs.append(rir / peak if peak > 0 else rir)
            ids.append(float(idx))

        b, t = wav.shape
        r_max = max(len(r) for r in rirs)
        rir_pad = np.zeros((b, r_max), dtype=np.float32)
        offsets = []
        for i, r in enumerate(rirs):
            rir_pad[i, :len(r)] = r
            offsets.append(int(np.argmax(np.abs(r))))
        rir_t = torch.from_numpy(rir_pad).to(self.device, non_blocking=True)

        n = 1 << int(np.ceil(np.log2(t + r_max)))
        conv = torch.fft.irfft(
            torch.fft.rfft(wav.float(), n=n) * torch.fft.rfft(rir_t.float(), n=n), n=n
        )

        # Keep the direct path aligned with the dry signal, then trim to length
        out = torch.zeros_like(wav)
        for i, off in enumerate(offsets):
            out[i] = conv[i, off:off + t].to(wav.dtype)

        return self._finish(out, wav, lens, restore_rms=self.match_rms), \
            ["reverb"] * b, ids

    def _bandlimit(self, spec, wav, lens, seeds):
        """Low-pass to a narrow band - the axis §3.3 flags as independently harmful."""
        cutoff = int(spec.cutoff_hz)
        taps = int(getattr(spec, "num_taps", 127))
        kernel = self._fir(cutoff, taps)
        pad = taps // 2
        out = torch.nn.functional.conv1d(
            wav[:, None, :].float(), kernel.view(1, 1, -1), padding=pad
        )[:, 0, :wav.shape[1]].to(wav.dtype)
        return self._finish(out, wav, lens, restore_rms=self.match_rms), \
            ["bandlimit"] * wav.shape[0], [float(cutoff)] * wav.shape[0]

    # ------------------------------------------------------------------ helpers
    def _fir(self, cutoff_hz: int, num_taps: int) -> torch.Tensor:
        """Cached windowed-sinc low-pass kernel."""
        key = (cutoff_hz, num_taps)
        if key not in self._fir_cache:
            taps = firwin(num_taps, cutoff_hz, fs=self.sample_rate).astype(np.float32)
            self._fir_cache[key] = torch.from_numpy(taps).to(self.device)
        return self._fir_cache[key]

    def _finish(self, out: torch.Tensor, ref: torch.Tensor, lens: torch.Tensor,
                restore_rms: bool) -> torch.Tensor:
        """Match level if asked, mask padding, and keep the signal in range."""
        if restore_rms:
            gain = _active_rms(ref, lens, self.sample_rate, self.floor_db) / \
                   _active_rms(out, lens, self.sample_rate, self.floor_db)
            out = out * gain[:, None]
        out = _apply_length_mask(out, lens)
        peak = out.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        return out / peak
