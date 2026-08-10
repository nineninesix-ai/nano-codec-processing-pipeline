"""
Acceptance checks for the targets dataset (make_dataset_plan.md §7).

    python scripts/check_targets.py                 # structural checks
    python scripts/check_targets.py --sample 200    # also re-embed on the GPU

The re-embedding pass is what catches the failure §7.6 names: an ECAPA target
that quietly followed the augmentation instead of staying clean.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config_loader import ConfigLoader

PASS, FAIL, WARN = "✓ PASS", "✗ FAIL", "! WARN"


def parse_args():
    parser = argparse.ArgumentParser(description="Verify the targets dataset")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--targets-config", default="config_targets.yaml")
    parser.add_argument("--path", default=None,
                        help="Dataset path (default: targets.save.repo_name)")
    parser.add_argument("--sample", type=int, default=0,
                        help="Rows to re-embed on the GPU for the asymmetry check")
    parser.add_argument("--min-frames", type=int, default=65,
                        help="Shortest clip used for the anchor check; 65 frames is "
                             "the 3 s floor of make_dataset_plan.md §3.4 at 21.5 fps")
    return parser.parse_args()


def main():
    args = parse_args()
    config = ConfigLoader.load_merged(args.config, args.targets_config)
    cfg = config.targets
    num_codebooks = config.nanocodec.num_codebooks
    variants = [v.name for v in cfg.augment.variants]
    id_col = cfg.source.id_column

    from datasets import load_from_disk

    path = args.path or cfg.save.repo_name
    print(f"Loading {path}")
    ds = load_from_disk(path)
    print(f"  {len(ds):,} rows, {len(ds.column_names)} columns\n")

    results = []

    def check(name, ok, detail=""):
        results.append((PASS if ok else FAIL, name, detail))
        print(f"{PASS if ok else FAIL}  {name}" + (f"  — {detail}" if detail else ""))

    def warn(name, detail):
        results.append((WARN, name, detail))
        print(f"{WARN}  {name}  — {detail}")

    # -- 7.7 schema -----------------------------------------------------------
    expected = {"row_idx", id_col, "ecapa", "encoded_len"}
    expected |= {f"nano_layer_{i}" for i in range(1, num_codebooks + 1)}
    for v in variants:
        expected |= {f"aug_{v}_layer_{i}" for i in range(1, num_codebooks + 1)}
        expected |= {f"aug_{v}_kind", f"aug_{v}_param"}
    missing = sorted(expected - set(ds.column_names))
    check("schema: all expected columns present", not missing, f"missing {missing}" if missing else "")

    # -- 7.3 / 7.4 embeddings -------------------------------------------------
    emb = np.asarray(ds["ecapa"], dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1)
    check("7.3 normalization: ‖ecapa‖ = 1 ± 1e-3",
          bool(np.all(np.abs(norms - 1.0) <= 1e-3)),
          f"min={norms.min():.5f} max={norms.max():.5f}")
    zero_rows = int((np.abs(emb).sum(1) == 0).sum())
    nan_rows = int(np.isnan(emb).any(1).sum())
    check("7.4 coverage: no zero or NaN embeddings", zero_rows == 0 and nan_rows == 0,
          f"{zero_rows} all-zero, {nan_rows} NaN")

    # -- frame consistency across variants ------------------------------------
    n_probe = min(2000, len(ds))
    probe = ds.select(range(n_probe))
    bad_len = 0
    for row in probe:
        n = int(row["encoded_len"])
        for v in variants:
            for i in range(1, num_codebooks + 1):
                if len(row[f"aug_{v}_layer_{i}"]) != n:
                    bad_len += 1
    check("frames: augmented layers match encoded_len", bad_len == 0,
          f"{bad_len} mismatches in {n_probe} rows")

    # -- §6 logging: what actually fired --------------------------------------
    print()
    for v in variants:
        kinds = Counter(probe[f"aug_{v}_kind"])
        params = np.asarray(probe[f"aug_{v}_param"], dtype=np.float32)
        share = ", ".join(f"{k}={c / n_probe:.2f}" for k, c in sorted(kinds.items()))
        print(f"   variant {v}: {share} | param mean={params.mean():.2f} "
              f"[{params.min():.1f}, {params.max():.1f}]")

    # -- 7.2 anchors ----------------------------------------------------------
    # Short clips legitimately collapse the anchors (§3.4: a 1 s reference moves
    # the prefix almost as far as a speaker change), so the check is restricted
    # to the 3 s floor the training config already enforces.
    speaker_col = next((c for c in ("speaker", "speaker_id") if c in ds.column_names), None)
    lengths = np.asarray(ds["encoded_len"])
    long_idx = np.nonzero(lengths >= args.min_frames)[0][:3000]

    if speaker_col is None:
        warn("7.2 anchors", "no speaker column, skipped")
    elif len(long_idx) < 50:
        warn("7.2 anchors",
             f"only {len(long_idx)} clips >= {args.min_frames} frames, too few to judge")
    else:
        sub = ds.select(long_idx.tolist())
        spk = np.array(sub[speaker_col])
        e = np.asarray(sub["ecapa"], dtype=np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True).clip(1e-8)
        S = e @ e.T
        same = spk[:, None] == spk[None, :]
        off = ~np.eye(len(long_idx), dtype=bool)
        intra, imp = S[same & off], S[~same]
        gap = float(intra.mean() - imp.mean())
        print(f"\n   {len(long_idx)} clips >= {args.min_frames} frames, "
              f"{len(set(spk.tolist()))} speakers")
        print(f"   intra={intra.mean():.4f}  impostor={imp.mean():.4f}  range={gap:.4f}")
        print("   measured on this corpus through the same path: "
              "intra≈0.76 impostor≈0.12 range≈0.64")
        check("7.2 anchors: intra clearly above impostor", gap > 0.3,
              f"working range {gap:.4f}")

    # -- 7.6 augmentation asymmetry (needs the codec + ECAPA) -----------------
    if args.sample > 0:
        print(f"\nRe-embedding {args.sample} rows to verify augmentation asymmetry...")
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from utils.nano_codec import NanoCodecIO
        from utils.target_workers import build_resampler

        codec = NanoCodecIO(0, config)
        enc = EncoderClassifier.from_hparams(
            source=cfg.ecapa.model_id, savedir=cfg.ecapa.savedir,
            run_opts={"device": str(codec.device)})
        resampler = build_resampler(codec.sample_rate, 16000, codec.device)

        rng = np.random.default_rng(0)
        rows = rng.choice(len(ds), size=min(args.sample, len(ds)), replace=False)
        # Batch by length exactly as the pipeline does. ECAPA is mildly
        # sensitive to how much padding shares its batch, so re-embedding with
        # a different batch composition would measure that, not reproducibility.
        sample = ds.select(sorted(rows.tolist())).sort("encoded_len")

        def embed(token_lists):
            padded, lens = codec.pad_tokens(token_lists)
            wav, wav_len = codec.decode(padded, lens)
            with torch.inference_mode():
                w16 = resampler(wav)
                l16 = torch.div(wav_len * 16000, codec.sample_rate,
                                rounding_mode="floor").clamp(min=1)
                out = enc.encode_batch(w16, (l16.float() / w16.shape[1]).clamp(max=1.0))
                out = out.squeeze(1)
                out = out / out.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            return out.float().cpu().numpy()

        stored, recomputed = [], {v: [] for v in variants}
        clean_again = []
        batch = 8
        for start in range(0, len(sample), batch):
            chunk = sample.select(range(start, min(start + batch, len(sample))))
            stored.append(np.asarray(chunk["ecapa"], dtype=np.float32))
            clean_again.append(embed([
                np.stack([np.asarray(r[f"nano_layer_{i}"], dtype=np.int64)
                          for i in range(1, num_codebooks + 1)]) for r in chunk]))
            for v in variants:
                recomputed[v].append(embed([
                    np.stack([np.asarray(r[f"aug_{v}_layer_{i}"], dtype=np.int64)
                              for i in range(1, num_codebooks + 1)]) for r in chunk]))

        stored = np.concatenate(stored)
        clean_again = np.concatenate(clean_again)
        repro = float((stored * clean_again).sum(1).mean())
        print()
        # 0.995 rather than 0.999: with length-sorted batches the residual is
        # padding sensitivity in ECAPA's convolutions, ~0.003 worst case and
        # smaller the longer the clip. A wrong or shifted target lands far below.
        check("7.1 reproducible: stored target matches a fresh clean embedding",
              repro > 0.995, f"cosine {repro:.5f}")

        for v in variants:
            got = np.concatenate(recomputed[v])
            cos = float((stored * got).sum(1).mean())
            print(f"   variant {v}: cosine(target, ecapa(augmented)) = {cos:.4f}")
            check(f"7.6 asymmetry: variant {v} target is not matched to the augmentation",
                  cos < 0.99, f"cosine {cos:.4f}")

    failed = [r for r in results if r[0] == FAIL]
    print("\n" + "=" * 70)
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        for _, name, detail in failed:
            print(f"  {FAIL} {name} — {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
