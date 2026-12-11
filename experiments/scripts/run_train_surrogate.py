"""Train the frozen HOIST v16 surrogate for every case in the unified manifest.

For each case under ``benchmarks/cases/<case>/``:
  1. draw ``train_spice`` Sobol samples in z-space (default per case: 1024 / 2048);
  2. evaluate them with real SPICE (parallel, bit-exact alterparam);
  3. write ``results/main/<case>/train.sdat`` and train ``results/main/<case>/v16.pth``.

Nothing is overwritten unless ``--force``. The 5-seed / baseline drivers reuse
these checkpoints, so training cost is paid once.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "universe_src_gpu"))

import bcdis  # noqa: E402
from cases import CASES, CASE_NAMES  # noqa: E402
from v16_surrogate.data import SdatStats, SdatWriter, SobolZSampler  # noqa: E402
from v16_surrogate.eval import flat_z_to_dense  # noqa: E402
from v16_surrogate.model import TrainConfig, V16Trainer  # noqa: E402

OUT = ROOT / "results/main"


def prep(case: str, sigma: float, seed: int, workers: int, force: bool) -> dict:
    c = CASES[case]
    case_dir = OUT / case
    case_dir.mkdir(parents=True, exist_ok=True)
    sdat_path = case_dir / "train.sdat"
    ckpt_path = case_dir / "v16.pth"

    if force or not sdat_path.exists():
        samples = SobolZSampler.sample(
            n_samples=c.train_spice, dim=c.dimension, sigma_range=sigma, seed=seed
        )
        with tempfile.TemporaryDirectory() as td:
            pool = bcdis.ParallelSpicePool(
                bcdis.OracleParser.parse(c.descriptor), Path(td),
                n_workers=workers, max_budget=c.train_spice + 16,
            )
            y_nom = float(pool.evaluate(np.zeros((1, c.dimension)), desc=f"{case} nominal")[0])
            y_all = pool.evaluate(samples, desc=f"{case} train{c.train_spice}")
        dev = y_all - y_nom
        dev_std = float(max(np.std(dev), 1e-12))
        labels = (dev / dev_std).astype(np.float32)
        dense = flat_z_to_dense(circuit_from(c), samples).astype(np.float32)
        stats = SdatStats(
            nom_measure=y_nom,
            dev_std=dev_std,
            multiplier=1.0,
            y_mean=float(np.mean(labels)),
            y_std=float(np.std(labels)),
            num_mos=c.n_devices,
            num_mos_types=2,
            max_n_params=3,
        )
        SdatWriter.write(sdat_path, circuit_from(c), dense, labels, stats)
        print(f"[prep] {case:14s} wrote {sdat_path.name}  nom={y_nom:.6g} dev_std={dev_std:.6g}",
              flush=True)
    else:
        print(f"[prep] {case:14s} reuse {sdat_path.name}", flush=True)

    if force or not ckpt_path.exists():
        cfg = TrainConfig(epochs=400, batch_size=128, seed=seed, device="cuda", objective=c.objective)
        V16Trainer(cfg).train(sdat_path, ckpt_path)
        print(f"[train] {case:14s} saved {ckpt_path.name}", flush=True)
    else:
        print(f"[train] {case:14s} reuse {ckpt_path.name}", flush=True)

    return dict(circuit=str(c.descriptor), train=str(sdat_path), ckpt=str(ckpt_path),
                train_spice=c.train_spice, threshold=c.threshold, direction=c.direction,
                max_modes=c.max_modes)


def circuit_from(c):
    from v16_surrogate.circuit import CircuitTxtParser
    return CircuitTxtParser.parse(c.descriptor)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=CASE_NAMES)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"cases": {}}
    mp = OUT / "manifest.json"
    for case in args.cases:
        print(f"\n==================== {case} ====================", flush=True)
        manifest["cases"][case] = prep(case, args.sigma, args.seed, args.workers, args.force)
        mp.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n[ok] {mp}")


if __name__ == "__main__":
    main()
