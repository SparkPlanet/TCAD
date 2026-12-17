"""Fairly hyperparameter-tuned re-runs for baselines that were NC under SRAM defaults.

Uses the exact legacy baseline implementations and bit-exact ParallelAlterparamSpiceOracle,
tuning ONLY each baseline's own built-in CLI hyperparameters for cross-domain circuits.
Saves outputs to ``results/baselines/tuned/<case>/`` without overwriting native runs.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/scripts"))
sys.path.insert(0, str(ROOT / "legacy/hoist"))
sys.path.insert(0, str(ROOT / "src"))

from run_baselines import NEW_CASES, ParallelAlterparamSpiceOracle, parse_kv_log  # noqa: E402

OUT_ROOT = ROOT / "results/baselines/tuned"


def build_tuned_argv(method: str, case_name: str, log_path: Path, seed: int, max_spice: int) -> List[str]:
    info = NEW_CASES[case_name]
    common = [
        "--circuit", str(info["circuit"]),
        "--threshold", str(info["threshold"]),
        "--objective", info["objective"],
        "--seed", str(seed),
        "--log", str(log_path),
    ]
    if method == "mnis":
        return [
            "mnis", *common,
            "--safety-max-spice", str(max_spice),
            "--initial-samples", "1024",
            "--initial-failures", "24",
            "--initial-batch", "256",
            "--initial-bound", "2.0",
            "--design-iterations", "25",
            "--design-candidates", "12",
            "--boundary-steps", "12",
            "--proposal-variance", "1.2",
            "--nominal-ratio", "0.001",
            "--is-batch", "512",
            "--fom-target", "0.1",
            "--min-rounds", "5",
            "--max-rounds", "200",
        ]
    if method == "hscs":
        return [
            "hscs", *common,
            "--safety-max-spice", str(max_spice),
            "--initial-samples", "2048",
            "--initial-failures", "32",
            "--pilot-batch", "256",
            "--initial-bound", "1.8",
            "--boundary-directions", "6",
            "--refine-steps", "16",
            "--proposal-scale", "1.25",
            "--nominal-ratio", "0.001",
            "--is-batch", "512",
            "--fom-target", "0.1",
            "--min-rounds", "5",
            "--max-rounds", "200",
        ]
    if method == "acs":
        return [
            "acs", *common,
            "--safety-max-spice", str(max_spice),
            "--initial-samples", "2048",
            "--initial-failures", "24",
            "--pilot-batch", "256",
            "--initial-bound", "1.6",
            "--proposal-scale", "1.25",
            "--max-centers", "64",
            "--nominal-ratio", "0.001",
            "--is-batch", "512",
            "--fom-target", "0.1",
            "--min-rounds", "5",
            "--max-rounds", "200",
        ]
    if method == "optimis":
        return [
            "optimis", *common,
            "--safety-max-spice", str(max_spice),
            "--onion-shells", "20",
            "--onion-samples-per-shell", "64",
            "--onion-min-radius-prob", "0.2",
            "--onion-radius-scale", "1.8",
            "--onion-boundary-steps", "12",
            "--onion-min-failures", "64",
            "--onion-max-samples", "2048",
            "--directional-samples-per-failure", "4",
            "--directional-max-samples", "512",
            "--flow-type", "spline",
            "--flow-backend", "nflows",
            "--flow-layers", "4",
            "--flow-hidden", "128",
            "--flow-net-blocks", "2",
            "--flow-epochs", "300",
            "--flow-batch-size", "64",
            "--flow-jitter", "0.50",
            "--flow-temperature", "1.15",
            "--flow-bins", "8",
            "--flow-tail-bound", "8.0",
            "--nominal-ratio", "0.001",
            "--center-ratio", "0.25",
            "--center-scale", "1.15",
            "--is-batch", "512",
            "--min-rounds", "5",
            "--max-rounds", "200",
            "--fom-target", "0.1",
            "--device", "cuda",
        ]
    raise ValueError(f"Unsupported tuned method: {method}")


def run_one(method: str, case_name: str, seed: int, max_spice: int, workers: int) -> Dict:
    ParallelAlterparamSpiceOracle.n_workers = workers
    import baselines.shared.oracle as oracle_mod

    oracle_mod.SpiceOracle = ParallelAlterparamSpiceOracle
    alg_mod = importlib.import_module(f"baselines.{method}.algorithm")
    run_mod = importlib.import_module(f"baselines.{method}.run")
    alg_mod.SpiceOracle = ParallelAlterparamSpiceOracle
    if not hasattr(run_mod, "np"):
        run_mod.np = np

    out_dir = OUT_ROOT / case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{method}_seed{seed}.log"
    argv = build_tuned_argv(method, case_name, log_path, seed, max_spice)

    t0 = time.perf_counter()
    old_argv = sys.argv[:]
    try:
        sys.argv = argv
        run_mod.main()
    finally:
        sys.argv = old_argv
    wall = time.perf_counter() - t0

    kv = parse_kv_log(log_path)
    pf = float(kv.get("failure_probability", "nan"))
    mc_pf = NEW_CASES[case_name]["mc_pf"]
    rel_err = (pf - mc_pf) / mc_pf if np.isfinite(pf) else float("nan")
    fom_raw = kv.get("final_fom", kv.get("fom", kv.get("relative_std", "nan")))
    try:
        fom = float(fom_raw)
    except ValueError:
        fom = float("nan")
    spice = int(float(kv.get("spice_calls", kv.get("total_spice_calls", "0"))))
    status = kv.get("status", "unknown")
    rec = dict(
        case=case_name, method=method, seed=seed, status=status,
        pf=float(pf) if np.isfinite(pf) else None, mc_pf=mc_pf,
        rel_err_pct=round(rel_err * 100.0, 2) if np.isfinite(rel_err) else None,
        fom=round(fom, 4) if np.isfinite(fom) else None,
        spice_calls=spice, wall_s=round(wall, 2),
    )
    (out_dir / f"{method}_seed{seed}_summary.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="case:method pairs, e.g. ota5_joint3m:optimis")
    ap.add_argument("--seed", type=int, default=46)
    ap.add_argument("--max-spice", type=int, default=25000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    for pair in args.pairs:
        c, m = pair.split(":")
        print(f"\n[tuned] case={c} method={m} seed={args.seed} max_spice={args.max_spice}", flush=True)
        rec = run_one(m, c, args.seed, args.max_spice, args.workers)
        print(
            f"[done] {c:13s} | {m:7s} | status={rec['status']:18s} | "
            f"spice={rec['spice_calls']:6d} | pf={rec['pf']:.3e} ({rec['rel_err_pct']}% vs MC) | "
            f"fom={rec['fom']} | wall={rec['wall_s']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
