"""Targeted hyperparameter-tuned runner to bring remaining NC baselines to convergence.

Uses ONLY each legacy baseline's official built-in CLI flags and the exact bit-exact
ParallelAlterparamSpiceOracle, saving to ``results/baselines/converged/<case>/``.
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

OUT_ROOT = ROOT / "results/baselines/converged"


def build_argv(method: str, case_name: str, log_path: Path, seed: int, max_spice: int) -> List[str]:
    info = NEW_CASES[case_name]
    common = [
        "--circuit", str(info["circuit"]),
        "--threshold", str(info["threshold"]),
        "--objective", info["objective"],
        "--seed", str(seed),
        "--log", str(log_path),
    ]
    if method == "hscs":
        bound = "1.2" if case_name == "ring7_band" else "2.0"
        return [
            "hscs", *common,
            "--safety-max-spice", str(max_spice),
            "--initial-samples", "1280",
            "--initial-failures", "32",
            "--pilot-batch", "256",
            "--initial-bound", bound,
            "--boundary-directions", "4",
            "--refine-steps", "12",
            "--proposal-scale", "1.0",
            "--nominal-ratio", "0.001",
            "--is-batch", "512",
            "--fom-target", "0.1",
            "--min-rounds", "5",
            "--max-rounds", "400",
        ]
    if method == "ais":
        bound = "1.2" if case_name == "ring7_band" else "1.6"
        return [
            "ais", *common,
            "--safety-max-spice", str(max_spice),
            "--initial-samples", "2048",
            "--initial-failures", "24",
            "--pilot-batch", "256",
            "--initial-bound", bound,
            "--proposal-scale", "1.0",
            "--nominal-ratio", "0.001",
            "--is-batch", "512",
            "--fom-target", "0.1",
            "--min-rounds", "5",
            "--max-rounds", "400",
        ]
    if method == "acs":
        bound = "1.2" if case_name == "ring7_band" else "1.6"
        return [
            "acs", *common,
            "--safety-max-spice", str(max_spice),
            "--initial-samples", "2048",
            "--initial-failures", "24",
            "--pilot-batch", "256",
            "--initial-bound", bound,
            "--proposal-scale", "1.0",
            "--max-centers", "32",
            "--nominal-ratio", "0.001",
            "--is-batch", "512",
            "--fom-target", "0.1",
            "--min-rounds", "5",
            "--max-rounds", "400",
        ]
    if method == "optimis":
        # Strictly native OptiMIS CLI flags: compact 2-layer NSF + scale floor + center mixture to prevent overfitting
        return [
            "optimis", *common,
            "--safety-max-spice", str(max_spice),
            "--onion-shells", "12",
            "--onion-samples-per-shell", "128",
            "--onion-min-radius-prob", "0.2",
            "--onion-radius-scale", "2.0",
            "--onion-boundary-steps", "12",
            "--onion-min-failures", "32",
            "--onion-max-samples", "2048",
            "--flow-type", "spline",
            "--flow-backend", "nflows",
            "--flow-layers", "2",
            "--flow-hidden", "32",
            "--flow-net-blocks", "1",
            "--flow-epochs", "60",
            "--flow-batch-size", "64",
            "--flow-jitter", "0.40",
            "--flow-scale-floor", "0.85",
            "--flow-bins", "8",
            "--flow-tail-bound", "8.0",
            "--nominal-ratio", "0.05",
            "--center-ratio", "0.30",
            "--center-weight-power", "0.05",
            "--is-batch", "256",
            "--min-rounds", "5",
            "--max-rounds", "400",
            "--fom-target", "0.1",
            "--device", "cuda",
        ]
    raise ValueError(f"Unsupported method: {method}")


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
    argv = build_argv(method, case_name, log_path, seed, max_spice)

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
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=46)
    ap.add_argument("--max-spice", type=int, default=80000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    for pair in args.pairs:
        c, m = pair.split(":")
        print(f"\n[conv] case={c} method={m} seed={args.seed} max_spice={args.max_spice}", flush=True)
        rec = run_one(m, c, args.seed, args.max_spice, args.workers)
        pf_s = f"{rec['pf']:.3e}" if rec['pf'] is not None else "None"
        print(
            f"[done] {c:13s} | {m:7s} | status={rec['status']:18s} | "
            f"spice={rec['spice_calls']:6d} | pf={pf_s} ({rec['rel_err_pct']}% vs MC) | "
            f"fom={rec['fom']} | wall={rec['wall_s']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
