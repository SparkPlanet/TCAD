"""5-seed multi-method robustness driver for all 6 baselines on cross-domain AMS circuits.

Runs MNIS, HSCS, AIS, ACS, LRTA, and OPTIMIS across seeds {42, 43, 44, 45, 46}
on ``ota5_joint3m``, ``strongarm30``, and ``bgr24_band`` using each baseline's
exact Table II configuration (matching the published seed-46 setup).

Outputs are saved cleanly to ``results/robustness_5seed/baselines/<case>/``
without touching any upstream results or ``legacy/hoist/`` code.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "legacy/hoist"
for p in (str(ROOT / "experiments/scripts"), str(LEGACY), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cases import CASES  # noqa: E402
from run_baselines import (  # noqa: E402
    ParallelAlterparamSpiceOracle,
    build_baseline_argv,
    parse_kv_log,
)

OUT_ROOT = ROOT / "results/robustness_5seed/baselines"
DEFAULT_CASES = ["ota5_joint3m", "bgr24_band", "strongarm30"]
DEFAULT_METHODS = ["mnis", "hscs", "ais", "acs", "lrta", "optimis"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


class SafeParallelAlterparamSpiceOracle(ParallelAlterparamSpiceOracle):
    """Same bit-exact oracle as run_baselines.py, with stdin=DEVNULL for background safety."""

    def _run_one_fallback(self, wdir: Path, z_row: np.ndarray) -> float:
        lines = ["* Fallback single sample\n"]
        for (key, nom, scale), zv in zip(self.param_meta, z_row):
            lines.append(f".param {key} = {nom + scale * float(zv):.12e}\n")
        (wdir / "params.sp").write_text("".join(lines), encoding="utf-8")
        try:
            proc = subprocess.run(
                ["ngspice", "-b", self.circuit.active_sp],
                cwd=wdir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return float("nan")
        out = proc.stdout + "\n" + proc.stderr
        m = re.search(r"Final Measure\s*[:=]\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", out, re.I)
        return float(m.group(1)) if m else float("nan")

    def _eval_chunk(self, wdir: Path, z_chunk: np.ndarray) -> np.ndarray:
        n = len(z_chunk)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        if n == 1:
            return np.array([self._run_one_fallback(wdir, z_chunk[0])], dtype=np.float64)

        lines = [".control", "    set numdgt=15"]
        for k in range(n):
            zk = z_chunk[k]
            for j, (key, nom, scale) in enumerate(self.param_meta):
                lines.append(f"    alterparam {key}={nom + scale * float(zk[j]):.12e}")
            lines.append("    reset")
            for cmd in self.inner_cmds:
                lines.append(f"    {cmd}")
            lines.append("    destroy all")
        lines.extend(["    quit", ".endc", ".end"])
        (wdir / "batch.sp").write_text(self.header + "\n".join(lines) + "\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                ["ngspice", "-b", "batch.sp"],
                cwd=wdir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=max(self.timeout_s * 2, 120),
                check=False,
            )
            vals = []
            for ln in (proc.stdout + "\n" + proc.stderr).splitlines():
                if "Final Measure =" in ln:
                    vals.append(float(ln.split("=")[-1].strip()))
            if len(vals) == n:
                return np.asarray(vals, dtype=np.float64)
        except Exception:
            pass
        return np.array([self._run_one_fallback(wdir, z_chunk[k]) for k in range(n)], dtype=np.float64)


def build_table2_argv(case_name: str, method: str, log_path: Path, seed: int) -> List[str]:
    """Return the exact Table II CLI argv for (case_name, method, seed)."""
    c = CASES[case_name]
    common = [
        "--circuit", str(c.descriptor),
        "--threshold", f"{c.threshold:.16g}",
        "--objective", c.objective,
        "--seed", str(seed),
        "--log", str(log_path),
    ]

    # ---- ota5_joint3m ----
    if case_name == "ota5_joint3m":
        if method in ("mnis", "ais"):
            return build_baseline_argv(method, case_name, log_path, seed, max_spice=40000)
        if method == "lrta":
            return build_baseline_argv("lrta", case_name, log_path, seed, max_spice=6144)
        if method == "hscs":
            # Exact Table II ota_variants/variant config
            return [
                "hscs", *common,
                "--safety-max-spice", "100000",
                "--initial-samples", "1280",
                "--initial-failures", "32",
                "--pilot-batch", "256",
                "--initial-bound", "2.0",
                "--boundary-directions", "4",
                "--refine-steps", "12",
                "--proposal-scale", "1.0",
                "--nominal-ratio", "0.001",
                "--is-batch", "512",
                "--fom-target", "0.1",
                "--min-rounds", "5",
                "--max-rounds", "400",
                "--cluster-proposal",
            ]
        if method == "acs":
            # Exact Table II ota_variants/variant config
            return [
                "acs", *common,
                "--safety-max-spice", "40000",
                "--initial-method", "gaussian",
                "--initial-bound", "2.0",
                "--initial-failures", "24",
                "--pilot-batch", "256",
                "--initial-samples", "4096",
                "--proposal-scale", "1.0",
                "--nominal-ratio", "0.001",
                "--is-batch", "512",
                "--fom-target", "0.1",
                "--min-rounds", "5",
                "--max-rounds", "200",
                "--density-beta", "0.7",
                "--max-center-cosine", "0.95",
            ]
        if method == "optimis":
            # Exact Table III converged/ota5_joint3m config (native optimis with 100k cap, cuda)
            argv = build_baseline_argv("optimis", case_name, log_path, seed, max_spice=100000)
            if "--device" in argv:
                argv[argv.index("--device") + 1] = "cuda"
            return argv

    # ---- strongarm30 ----
    if case_name == "strongarm30":
        if method in ("mnis", "hscs", "ais"):
            return build_baseline_argv(method, case_name, log_path, seed, max_spice=40000)
        if method == "lrta":
            return build_baseline_argv("lrta", case_name, log_path, seed, max_spice=6144)
        if method == "acs":
            # Exact Table II tuned/strongarm30 config
            return [
                "acs", *common,
                "--safety-max-spice", "40000",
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
            # Exact Table III optimis_improved/strongarm30 config
            return [
                "optimis", *common,
                "--safety-max-spice", "40000",
                "--onion-shells", "20",
                "--onion-samples-per-shell", "64",
                "--onion-min-radius-prob", "0.2",
                "--onion-radius-scale", "1.8",
                "--onion-boundary-steps", "12",
                "--onion-min-failures", "48",
                "--onion-max-samples", "2048",
                "--flow-type", "spline",
                "--flow-backend", "nflows",
                "--flow-layers", "2",
                "--flow-hidden", "32",
                "--flow-net-blocks", "1",
                "--flow-epochs", "80",
                "--flow-batch-size", "64",
                "--flow-jitter", "0.35",
                "--flow-scale-floor", "0.85",
                "--flow-prior-beta", "0.5",
                "--flow-refit-every", "3",
                "--flow-bins", "8",
                "--flow-tail-bound", "8.0",
                "--nominal-ratio", "0.03",
                "--center-ratio", "0.55",
                "--center-scale", "0.95",
                "--center-weighting", "nominal",
                "--center-weight-power", "0.30",
                "--center-shrink", "0.52",
                "--is-batch", "512",
                "--min-rounds", "5",
                "--max-rounds", "200",
                "--fom-target", "0.1",
                "--device", "cuda",
            ]

    # ---- bgr24_band ----
    if case_name == "bgr24_band":
        if method == "mnis":
            # Exact Table II bgr_tuned config
            return [
                "mnis", *common,
                "--safety-max-spice", "40000",
                "--initial-method", "gaussian",
                "--initial-bound", "1.8",
                "--initial-failures", "96",
                "--initial-batch", "256",
                "--initial-samples", "3072",
                "--proposal-centers", "4",
                "--design-iterations", "16",
                "--proposal-variance", "1.0",
                "--nominal-ratio", "0.05",
                "--is-batch", "512",
                "--fom-target", "0.1",
                "--min-rounds", "5",
                "--max-rounds", "200",
                "--design-candidates", "16",
            ]
        if method == "hscs":
            # Exact Table II bgr_tuned config
            return [
                "hscs", *common,
                "--safety-max-spice", "40000",
                "--initial-method", "gaussian_direct",
                "--initial-bound", "2.3",
                "--initial-failures", "256",
                "--pilot-batch", "256",
                "--initial-samples", "3072",
                "--clusters", "2",
                "--boundary-directions", "8",
                "--proposal-scale", "1.0",
                "--nominal-ratio", "0.05",
                "--is-batch", "512",
                "--fom-target", "0.1",
                "--min-rounds", "5",
                "--max-rounds", "200",
                "--cluster-proposal",
            ]
        if method == "ais":
            # Exact Table II bgr_tuned/shrink config
            return [
                "ais", *common,
                "--safety-max-spice", "40000",
                "--initial-method", "gaussian_direct",
                "--initial-bound", "1.8",
                "--initial-failures", "128",
                "--pilot-batch", "256",
                "--initial-samples", "3072",
                "--retained-centers", "256",
                "--samples-per-center", "8",
                "--proposal-scale", "0.9",
                "--nominal-ratio", "0.03",
                "--is-batch", "512",
                "--fom-target", "0.1",
                "--min-rounds", "5",
                "--max-rounds", "200",
                "--anchor-ratio", "0.1",
                "--systematic-beta", "0.5",
                "--center-shrink", "0.48",
            ]
        if method == "acs":
            # Exact Table II bgr_tuned/shrink config
            return [
                "acs", *common,
                "--safety-max-spice", "40000",
                "--initial-method", "gaussian_direct",
                "--initial-bound", "1.8",
                "--initial-failures", "128",
                "--pilot-batch", "256",
                "--initial-samples", "3072",
                "--proposal-scale", "0.9",
                "--nominal-ratio", "0.03",
                "--is-batch", "512",
                "--fom-target", "0.1",
                "--min-rounds", "5",
                "--max-rounds", "200",
                "--center-ratio", "0.9",
                "--max-centers", "256",
                "--density-beta", "0.25",
                "--center-shrink", "0.48",
            ]
        if method == "lrta":
            return build_baseline_argv("lrta", case_name, log_path, seed, max_spice=6144)
        if method == "optimis":
            # Exact Table III optimis_improved/bgr24_band config
            return [
                "optimis", *common,
                "--safety-max-spice", "90000",
                "--onion-shells", "20",
                "--onion-samples-per-shell", "64",
                "--onion-min-radius-prob", "0.2",
                "--onion-radius-scale", "1.8",
                "--onion-boundary-steps", "12",
                "--onion-min-failures", "48",
                "--onion-max-samples", "2048",
                "--flow-type", "spline",
                "--flow-backend", "nflows",
                "--flow-layers", "2",
                "--flow-hidden", "32",
                "--flow-net-blocks", "1",
                "--flow-epochs", "80",
                "--flow-batch-size", "64",
                "--flow-jitter", "0.35",
                "--flow-scale-floor", "0.85",
                "--flow-prior-beta", "0.5",
                "--flow-refit-every", "3",
                "--flow-bins", "8",
                "--flow-tail-bound", "8.0",
                "--nominal-ratio", "0.03",
                "--center-ratio", "0.55",
                "--center-scale", "0.95",
                "--center-weighting", "nominal",
                "--center-weight-power", "0.30",
                "--center-shrink", "0.52",
                "--is-batch", "512",
                "--min-rounds", "5",
                "--max-rounds", "300",
                "--fom-target", "0.1",
                "--device", "cuda",
            ]

    raise ValueError(f"Unsupported pair: ({case_name}, {method})")


def run_one(
    case_name: str,
    method: str,
    seed: int,
    workers: int,
    out_root: Path,
    force: bool = False,
) -> Dict:
    out_dir = out_root / case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{method}_seed{seed}_summary.json"
    log_path = out_dir / f"{method}_seed{seed}.log"

    if not force and log_path.exists():
        if summary_path.exists():
            rec = json.loads(summary_path.read_text(encoding="utf-8"))
            if not str(rec.get("status", "")).startswith("ERROR"):
                return rec
        kv_existing = parse_kv_log(log_path)
        if "failure_probability" in kv_existing and "status" in kv_existing:
            pf = float(kv_existing.get("failure_probability", "nan"))
            mc_pf = CASES[case_name].mc_pf
            mc_calls = CASES[case_name].mc_n
            rel_err = (pf - mc_pf) / mc_pf if np.isfinite(pf) else float("nan")
            fom_raw = kv_existing.get("final_fom", kv_existing.get("fom", kv_existing.get("relative_std", "nan")))
            try:
                fom = float(fom_raw)
            except ValueError:
                fom = float("nan")
            spice = int(float(kv_existing.get("spice_calls", kv_existing.get("total_spice_calls", "0"))))
            status = kv_existing.get("status", "unknown")
            converged = bool(status == "converged" and np.isfinite(fom) and fom <= 0.1 + 1e-9)
            try:
                log_ref = str(log_path.relative_to(ROOT))
            except ValueError:
                log_ref = str(log_path)
            rec = dict(
                case=case_name,
                method=method,
                seed=seed,
                status=status,
                converged=converged,
                pf=float(pf) if np.isfinite(pf) else None,
                mc_pf=mc_pf,
                rel_err_pct=round(rel_err * 100.0, 2) if np.isfinite(rel_err) else None,
                abs_err_pct=round(abs(rel_err) * 100.0, 2) if np.isfinite(rel_err) else None,
                fom=round(fom, 4) if np.isfinite(fom) else None,
                spice_calls=spice,
                speedup=round(mc_calls / spice, 2) if spice > 0 else None,
                wall_s=round(float(kv_existing.get("elapsed_seconds", "0")), 2),
                log_path=log_ref,
            )
            summary_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            return rec

    SafeParallelAlterparamSpiceOracle.n_workers = workers
    import baselines.shared.oracle as oracle_mod

    oracle_mod.SpiceOracle = SafeParallelAlterparamSpiceOracle
    alg_mod = importlib.import_module(f"baselines.{method}.algorithm")
    run_mod = importlib.import_module(f"baselines.{method}.run")
    alg_mod.SpiceOracle = SafeParallelAlterparamSpiceOracle
    if not hasattr(run_mod, "np"):
        run_mod.np = np

    argv = build_table2_argv(case_name, method, log_path, seed)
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
    mc_pf = CASES[case_name].mc_pf
    mc_calls = CASES[case_name].mc_n
    rel_err = (pf - mc_pf) / mc_pf if np.isfinite(pf) else float("nan")
    fom_raw = kv.get("final_fom", kv.get("fom", kv.get("relative_std", "nan")))
    try:
        fom = float(fom_raw)
    except ValueError:
        fom = float("nan")
    spice = int(float(kv.get("spice_calls", kv.get("total_spice_calls", "0"))))
    status = kv.get("status", "unknown")
    converged = bool(status == "converged" and np.isfinite(fom) and fom <= 0.1 + 1e-9)

    try:
        log_ref = str(log_path.relative_to(ROOT))
    except ValueError:
        log_ref = str(log_path)

    rec = dict(
        case=case_name,
        method=method,
        seed=seed,
        status=status,
        converged=converged,
        pf=float(pf) if np.isfinite(pf) else None,
        mc_pf=mc_pf,
        rel_err_pct=round(rel_err * 100.0, 2) if np.isfinite(rel_err) else None,
        abs_err_pct=round(abs(rel_err) * 100.0, 2) if np.isfinite(rel_err) else None,
        fom=round(fom, 4) if np.isfinite(fom) else None,
        spice_calls=spice,
        speedup=round(mc_calls / spice, 2) if spice > 0 else None,
        wall_s=round(wall, 2),
        log_path=log_ref,
    )
    summary_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def aggregate_all(out_root: Path, cases: List[str], methods: List[str], seeds: List[int]) -> Dict:
    all_rows: List[Dict] = []
    agg: Dict[str, Dict[str, Dict]] = {}

    for c in cases:
        agg[c] = {}
        mc_pf = CASES[c].mc_pf
        mc_calls = CASES[c].mc_n
        for m in methods:
            rows = []
            for s in seeds:
                p = out_root / c / f"{m}_seed{s}_summary.json"
                if p.exists():
                    r = json.loads(p.read_text(encoding="utf-8"))
                    rows.append(r)
                    all_rows.append(r)
            if not rows:
                continue
            pfs = [r["pf"] for r in rows if r.get("pf") is not None]
            errs = [r["rel_err_pct"] for r in rows if r.get("rel_err_pct") is not None]
            abs_errs = [abs(e) for e in errs]
            foms = [r["fom"] for r in rows if r.get("fom") is not None]
            spices = [r["spice_calls"] for r in rows if r.get("spice_calls") is not None]
            conv_n = sum(1 for r in rows if r.get("converged"))
            fail_gt50 = sum(1 for r in rows if r.get("pf") is None or abs((r["pf"] - mc_pf) / mc_pf) > 0.5)
            severe_under = sum(1 for r in rows if r.get("pf") is not None and (r["pf"] - mc_pf) / mc_pf < -0.3)

            agg[c][m] = dict(
                n_runs=len(rows),
                conv_n=conv_n,
                conv_str=f"{conv_n}/{len(rows)}",
                fail_gt50_n=fail_gt50,
                severe_under_n=severe_under,
                pf_mean=float(np.mean(pfs)) if pfs else None,
                pf_std=float(np.std(pfs, ddof=0)) if pfs else None,
                pf_min=float(np.min(pfs)) if pfs else None,
                pf_max=float(np.max(pfs)) if pfs else None,
                pf_cv_pct=round(float(np.std(pfs, ddof=0) / np.mean(pfs) * 100.0), 2) if pfs and np.mean(pfs) > 0 else None,
                rel_err_mean_pct=round(float(np.mean(errs)), 2) if errs else None,
                abs_err_mean_pct=round(float(np.mean(abs_errs)), 2) if abs_errs else None,
                abs_err_max_pct=round(float(np.max(abs_errs)), 2) if abs_errs else None,
                fom_mean=round(float(np.mean(foms)), 4) if foms else None,
                fom_max=round(float(np.max(foms)), 4) if foms else None,
                spice_mean=round(float(np.mean(spices)), 1) if spices else None,
                spice_std=round(float(np.std(spices, ddof=0)), 1) if spices else None,
                speedup_mean=round(mc_calls / float(np.mean(spices)), 1) if spices and np.mean(spices) > 0 else None,
            )

    (out_root / "baseline_10seed_rows.json").write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
    (out_root / "baseline_10seed_summary.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return agg


def main() -> None:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NGSPICE_NUM_THREADS", "1")

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    total = len(args.cases) * len(args.methods) * len(args.seeds)
    done = 0

    for c in args.cases:
        for m in args.methods:
            for s in args.seeds:
                done += 1
                print(f"\n[{done}/{total}] case={c} method={m} seed={s}", flush=True)
                try:
                    rec = run_one(c, m, s, args.workers, args.out_dir, force=args.force)
                    pf_s = f"{rec['pf']:.3e}" if rec.get("pf") is not None else "None"
                    print(
                        f"  -> status={rec['status']:18s} | spice={rec['spice_calls']:6d} | "
                        f"pf={pf_s} ({rec['rel_err_pct']}% vs MC) | fom={rec['fom']} | wall={rec['wall_s']}s",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [ERR] {c} {m} seed={s}: {exc}", flush=True)
                    err_rec = dict(case=c, method=m, seed=s, status=f"ERROR: {exc}", converged=False)
                    (args.out_dir / c / f"{m}_seed{s}_summary.json").write_text(
                        json.dumps(err_rec, indent=2) + "\n", encoding="utf-8"
                    )
            aggregate_all(args.out_dir, DEFAULT_CASES, DEFAULT_METHODS, DEFAULT_SEEDS)

    agg = aggregate_all(args.out_dir, DEFAULT_CASES, DEFAULT_METHODS, DEFAULT_SEEDS)
    print(f"\n=== Completed {done} runs in {time.perf_counter() - t_all:.1f}s ===", flush=True)
    for c, mdict in agg.items():
        if not mdict:
            continue
        print(f"\n--- {c} (MC={CASES[c].mc_pf:.3e}) ---")
        for m, st in mdict.items():
            pf_m = f"{st['pf_mean']:.3e}" if st["pf_mean"] is not None else "None"
            pf_s = f"{st['pf_std']:.2e}" if st["pf_std"] is not None else "None"
            print(
                f"  {m:8s} | conv={st['conv_str']} | fail>50%={st['fail_gt50_n']}/{st['n_runs']} | "
                f"pf={pf_m}±{pf_s} | mean_err={st['rel_err_mean_pct']}% | "
                f"abs_err={st['abs_err_mean_pct']}% (max {st['abs_err_max_pct']}%) | "
                f"fom={st['fom_mean']} | spice={st['spice_mean']} ({st['speedup_mean']}x)"
            )


if __name__ == "__main__":
    main()
