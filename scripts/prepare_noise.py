"""
Download MUSAN and OpenSLR RIRs and flatten them into a memory-mapped bank.

Run once per machine before make_targets.py:

    python scripts/prepare_noise.py
    python scripts/prepare_noise.py --skip-download   # sources already extracted

The bank is built at the codec's sample rate so the GPU workers never resample
a noise crop at runtime.
"""

import argparse
import os
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config_loader import ConfigLoader
from utils.noise_bank import NoiseBank, collect_musan, collect_rirs

MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
RIR_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"


def parse_args():
    parser = argparse.ArgumentParser(description="Build the noise / RIR bank")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--targets-config", default="config_targets.yaml")
    parser.add_argument("--skip-download", action="store_true",
                        help="Use already extracted MUSAN / RIR trees")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if a bank already exists")
    return parser.parse_args()


def download(url: str, dest: Path) -> Path:
    """Download `url` to `dest` unless it is already there."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already downloaded: {dest} ({dest.stat().st_size / 1024**3:.1f} GB)")
        return dest

    print(f"  downloading {url}", flush=True)
    last = [-1]

    def hook(block_num, block_size, total_size):
        # Only on whole percent: urlretrieve fires this per block, and at 10 GB
        # a line per block turns a redirected log into tens of megabytes.
        if total_size <= 0:
            return
        seen = block_num * block_size
        pct = int(min(100.0, seen * 100.0 / total_size))
        if pct != last[0]:
            last[0] = pct
            print(f"    {pct:3d}%  {seen / 1024**3:.2f} / {total_size / 1024**3:.2f} GB",
                  flush=True)

    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    tmp.rename(dest)
    print(f"\n  saved to {dest}")
    return dest


def extract(archive: Path, dest: Path) -> None:
    """
    Extract a tar.gz or zip archive once.

    Completion is recorded with a marker file rather than inferred from the
    destination being non-empty: the archive is downloaded into that same
    directory, so "not empty" is true before anything has been extracted.
    """
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / f".extracted-{archive.name}"
    if marker.exists():
        print(f"  already extracted: {dest}")
        return
    print(f"  extracting {archive.name} -> {dest}", flush=True)
    if archive.suffixes[-2:] == [".tar", ".gz"] or archive.suffix == ".tgz":
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest)
    else:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    # Written only after a clean extraction, so an interrupted one is redone
    marker.touch()
    print(f"  extracted {archive.name}", flush=True)


def main():
    args = parse_args()
    config = ConfigLoader.load_merged(args.config, args.targets_config)
    cfg = config.targets
    sample_rate = int(config.process_settings.target_sr)

    bank_dir = Path(cfg.noise.bank_dir)
    if (bank_dir / "bank.json").exists() and not args.force:
        print(f"✓ Noise bank already exists at {bank_dir} (use --force to rebuild)")
        return 0

    musan_dir = Path(cfg.noise.musan_dir)
    rir_dir = Path(cfg.noise.rir_dir)

    if not args.skip_download and cfg.noise.download:
        print("📥 MUSAN")
        extract(download(MUSAN_URL, musan_dir / "musan.tar.gz"), musan_dir)
        print("📥 RIRs")
        extract(download(RIR_URL, rir_dir / "rirs_noises.zip"), rir_dir)

    print("\n🔎 Collecting source files...")
    sources = collect_musan(str(musan_dir))
    sources["rir"] = collect_rirs(str(rir_dir))
    for category, paths in sources.items():
        print(f"  {category:<7} {len(paths):>7} files")
    missing = [c for c, p in sources.items() if not p]
    if missing:
        print(f"\n❌ No files found for: {missing}")
        print(f"   Checked MUSAN at {musan_dir} and RIRs at {rir_dir}")
        return 1

    max_hours = cfg.noise.max_hours
    max_seconds = {c: float(max_hours.get(c, 0) or 0) * 3600 for c in sources}

    print(f"\n🏗  Building bank at {sample_rate} Hz -> {bank_dir}")
    meta = NoiseBank.build(
        sources=sources,
        out_dir=str(bank_dir),
        sample_rate=sample_rate,
        max_seconds=max_seconds,
        num_workers=int(cfg.noise.build_workers),
    )

    total_gb = sum(
        (bank_dir / d["data"]).stat().st_size for d in meta["categories"].values()
    ) / 1024 ** 3
    print(f"\n✅ Bank ready: {total_gb:.2f} GB")
    for category, info in meta["categories"].items():
        print(f"   {category:<7} {info['count']:>7} clips  {info['seconds'] / 3600:6.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
