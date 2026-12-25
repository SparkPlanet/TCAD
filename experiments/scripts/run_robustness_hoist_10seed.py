"""Run 10-seed (seeds 42..51) native HOIST tail-coverage robustness trials
across the three cross-domain circuits (ota5_joint3m, strongarm30, bgr24_band)
and merge the aggregated metrics into unified_10seed_robustness.json.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "benchmarks/cases/manifest.json"
OUT_ROOT = ROOT / "results/robustness_5seed/hoist_10seed"
UNIFIED = ROOT / "results/robustness_5seed/unified_10seed_robustness.json"
CLI_PY = ROOT / "legacy/hoist/v16_surrogate/cli.py"

CASES = ["ota5_joint3m", "bgr24_band", "strongarm30"]
SEEDS = list(range(42, 52))


def run_one(case_name: str, cfg: dict, seed: int) -> dict:
    out_dir = OUT_ROOT / case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"hoist_seed{seed}_summary.json"
    trace_tsv = out_dir / f"hoist_seed{seed}_trace.tsv"

    if out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
        if data.get("status") in ("converged", "max_top_k", "max_spice"):
            print(f"[skip] {case_name} seed={seed} status={data['status']} spice={data['spice_calls']}", flush=True)
            return data

    # Copy circuit folder into an isolated scratch dir so parallel ngspice workers never collide
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"hoist10_{case_name}_s{seed}_"))
    try:
        src_cdir = ROOT / cfg["circuit_dir"]
        dst_cdir = tmp_dir / case_name
        shutil.copytree(src_cdir, dst_cdir)
        circuit_txt = dst_cdir / "circuit.txt"
        train_sdat = ROOT / "results/main" / case_name / "train.sdat"
        ckpt_pth = ROOT / "results/main" / case_name / "v16.pth"
        obj = "max" if cfg["direction"] == "gt" else "min"

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "legacy/hoist")
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"

        cmd = [
            sys.executable,
            "-m", "v16_surrogate.cli",
            "tail-coverage",
            "--circuit", str(circuit_txt),
            "--train", str(train_sdat),
            "--ckpt", str(ckpt_pth),
            "--threshold", str(cfg["threshold"]),
            "--objective", obj,
            "--predict-n", "1000000",
            "--max-top-k", "5000",
            "--batch-size", "100",
            "--audit-strata", "3",
            "--audit-per-layer", "100",
            "--fom-target", "0.1",
            "--seed", str(seed),
            "--device", "cpu",
            "--output-json", str(out_json),
            "--trace-tsv", str(trace_tsv),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_json.exists():
            raise RuntimeError(
                f"HOIST failed for {case_name} seed={seed} rc={res.returncode}\n"
                f"STDERR:\n{res.stderr[-1500:]}"
            )
        data = json.loads(out_json.read_text(encoding="utf-8"))
        pf = float(data["result"]["failure_probability"])
        sp = int(data["spice_calls"])
        st = data["status"]
        print(f"[done] {case_name:14s} seed={seed} status={st:10s} pf={pf:.4e} spice={sp}", flush=True)
        return data
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]
    jobs = [(c, manifest[c], s) for c in CASES for s in SEEDS]

    results: dict[str, list[dict]] = {c: [] for c in CASES}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_one, c, cfg, s): (c, s) for c, cfg, s in jobs}
        for f in as_completed(futs):
            c, s = futs[f]
            results[c].append(f.result())

    summary = {}
    unified = json.loads(UNIFIED.read_text(encoding="utf-8"))
    for c in CASES:
        mc_pf = float(manifest[c]["mc_reference"]["pf"])
        rows = results[c]
        pfs = np.array([float(r["result"]["failure_probability"]) for r in rows], dtype=float)
        sps = np.array([float(r["spice_calls"]) for r in rows], dtype=float)
        foms = np.array([float(r["result"]["fom"]) for r in rows], dtype=float)
        convs = [bool(r.get("status") == "converged") for r in rows]
        rel_errs = (pfs - mc_pf) / mc_pf * 100.0
        abs_errs = np.abs(rel_errs)
        fail_gt50 = int(np.sum(abs_errs > 50.0))
        pf_mean = float(np.mean(pfs))
        pf_std = float(np.std(pfs, ddof=1))
        entry = {
            "n_runs": len(rows),
            "conv_n": int(sum(convs)),
            "conv_str": f"{int(sum(convs))}/{len(rows)}",
            "fail_gt50_n": fail_gt50,
            "pf_mean": pf_mean,
            "pf_std": pf_std,
            "pf_cv_pct": round(pf_std / max(pf_mean, 1e-30) * 100.0, 2),
            "rel_err_mean_pct": round(float(np.mean(rel_errs)), 2),
            "abs_err_mean_pct": round(float(np.mean(abs_errs)), 2),
            "abs_err_max_pct": round(float(np.max(abs_errs)), 2),
            "fom_mean": round(float(np.mean(foms)), 4),
            "spice_mean": round(float(np.mean(sps)), 1),
            "spice_std": round(float(np.std(sps, ddof=1)), 1),
        }
        summary[c] = entry
        unified[c]["hoist"] = entry
        print(f"[agg] {c:14s}: conv={entry['conv_str']} fail50={fail_gt50}/10 "
              f"abs_err={entry['abs_err_mean_pct']:.1f}% (max {entry['abs_err_max_pct']:.1f}%) "
              f"spice={entry['spice_mean']:.0f}", flush=True)

    (OUT_ROOT / "hoist_10seed_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    UNIFIED.write_text(json.dumps(unified, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] updated {UNIFIED}", flush=True)


if __name__ == "__main__":
    main()
