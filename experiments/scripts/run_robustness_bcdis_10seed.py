"""10-seed (42..51) robustness driver for HOIST-BCDIS on 3 cross-domain AMS + sram1203.

Reuses existing seeds 42..46 from ``results/main_5seed/<case>/full_seed<k>/summary.json``
(exact same frozen surrogates in ``results/main/<case>/{train.sdat,v16.pth}``) and runs
seeds 47..51 cleanly into ``results/robustness_5seed/bcdis_10seed/<case>/full_seed<k>/``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import bcdis  # noqa: E402
from cases import CASES  # noqa: E402

OUT_ROOT = ROOT / "results/robustness_5seed/bcdis_10seed"
EXISTING_5SEED = ROOT / "results/main_5seed"
DEFAULT_CASES = ["sram18", "sram243", "sram1203", "ota5_joint3m", "strongarm30", "bgr24_band"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


def write_manifest(out_root: Path) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)

    def repo(p: Path) -> str:
        return "repo:" + str(p.relative_to(ROOT))

    cases = {}
    for name, c in CASES.items():
        case_dir = ROOT / "results/main" / name
        cases[name] = dict(
            circuit=repo(c.descriptor),
            train=repo(case_dir / "train.sdat"),
            train_spice=c.train_spice,
            ckpt=repo(case_dir / "v16.pth"),
            threshold=c.threshold,
            direction=c.direction,
        )
    mp = out_root / "manifest.json"
    mp.write_text(json.dumps({"cases": cases}, indent=2) + "\n", encoding="utf-8")
    return mp


def main() -> None:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NGSPICE_NUM_THREADS", "1")

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-batches", type=int, default=32)
    ap.add_argument("--target-fom", type=float, default=0.1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--force-cases", nargs="*", default=[])
    ap.add_argument("--retry-unconverged", action="store_true")
    args = ap.parse_args()

    mpath = write_manifest(OUT_ROOT)
    rows: List[Dict] = []
    t_all = time.perf_counter()

    for case_name in args.cases:
        c = CASES[case_name]
        print(f"\n================ HOIST-BCDIS 10-SEED: {case_name} (d={c.dimension}) ================", flush=True)
        for seed in args.seeds:
            new_dir = OUT_ROOT / case_name / f"full_seed{seed}"
            new_summ = new_dir / "summary.json"
            old_summ = EXISTING_5SEED / case_name / f"full_seed{seed}" / "summary.json"

            force_this = args.force or (case_name in args.force_cases)
            res = None
            src = ""
            if not force_this and new_summ.exists():
                res = json.loads(new_summ.read_text(encoding="utf-8"))
                src = "cache"
            elif not force_this and old_summ.exists():
                res = json.loads(old_summ.read_text(encoding="utf-8"))
                src = "main_5seed"

            if res is not None and args.retry_unconverged and res.get("status") != "fom_reached":
                res = None

            if res is None:
                t0 = time.perf_counter()
                res = bcdis.run_bcdis(
                    case_name=case_name,
                    out_dir=new_dir,
                    seed=seed,
                    max_batches=args.max_batches,
                    max_modes=c.max_modes,
                    target_fom=args.target_fom,
                    workers=args.workers,
                    device="auto",
                    threshold_override=c.threshold,
                    direction=c.direction,
                    manifest_path=mpath,
                )
                src = f"{time.perf_counter() - t0:.1f}s"

            pf = res.get("pf")
            fom = res.get("fom")
            new_sp = res.get("new_spice_calls")
            tot_sp = (c.train_spice + int(new_sp)) if new_sp is not None else res.get("total_spice_calls")
            status = res.get("status")
            rel_err = (pf - c.mc_pf) / c.mc_pf * 100.0 if pf is not None else float("nan")
            print(
                f"  seed={seed} [{src:10s}] | status={status:12s} | M={res.get('initial_num_modes')}->{res.get('num_modes')} | "
                f"pf={pf:.4e} ({rel_err:+6.2f}%) | fom={fom:.4f} | spice={tot_sp:5d} (new {new_sp:4d})",
                flush=True,
            )
            rows.append(
                dict(
                    case=case_name,
                    seed=seed,
                    status=status,
                    converged=bool(status == "fom_reached" and fom is not None and fom <= 0.1 + 1e-9),
                    pf=float(pf) if pf is not None else None,
                    mc_pf=c.mc_pf,
                    rel_err_pct=round(rel_err, 2) if np.isfinite(rel_err) else None,
                    abs_err_pct=round(abs(rel_err), 2) if np.isfinite(rel_err) else None,
                    fom=round(float(fom), 4) if fom is not None else None,
                    new_spice=int(new_sp) if new_sp is not None else None,
                    total_spice=int(tot_sp) if tot_sp is not None else None,
                    speedup=round(c.mc_n / int(tot_sp), 1) if tot_sp else None,
                    m_init=res.get("initial_num_modes"),
                    m_final=res.get("num_modes"),
                )
            )

    (OUT_ROOT / "bcdis_10seed_rows.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    summary: Dict[str, Dict] = {}
    print(f"\n=== Completed HOIST-BCDIS 10-seed in {time.perf_counter() - t_all:.1f}s ===")
    for case_name in args.cases:
        c = CASES[case_name]
        sel = [r for r in rows if r["case"] == case_name and r["pf"] is not None]
        pfs = [r["pf"] for r in sel]
        errs = [r["rel_err_pct"] for r in sel]
        abs_errs = [r["abs_err_pct"] for r in sel]
        foms = [r["fom"] for r in sel if r["fom"] is not None]
        tot_sp = [r["total_spice"] for r in sel if r["total_spice"] is not None]
        new_sp = [r["new_spice"] for r in sel if r["new_spice"] is not None]
        conv_n = sum(1 for r in sel if r["converged"])
        fail_gt50 = sum(1 for r in sel if abs(r["rel_err_pct"]) > 50.0)
        pf_m = float(np.mean(pfs))
        pf_s = float(np.std(pfs, ddof=0))
        st = dict(
            n_runs=len(sel),
            conv_n=conv_n,
            conv_str=f"{conv_n}/{len(sel)}",
            fail_gt50_n=fail_gt50,
            pf_mean=pf_m,
            pf_std=pf_s,
            pf_cv_pct=round(pf_s / pf_m * 100.0, 2),
            mc_pf=c.mc_pf,
            rel_err_mean_pct=round(float(np.mean(errs)), 2),
            abs_err_mean_pct=round(float(np.mean(abs_errs)), 2),
            abs_err_max_pct=round(float(np.max(abs_errs)), 2),
            fom_mean=round(float(np.mean(foms)), 4),
            fom_max=round(float(np.max(foms)), 4),
            new_spice_mean=round(float(np.mean(new_sp)), 1),
            spice_mean=round(float(np.mean(tot_sp)), 1),
            spice_std=round(float(np.std(tot_sp, ddof=0)), 1),
            speedup_mean=round(c.mc_n / float(np.mean(tot_sp)), 1),
        )
        summary[case_name] = st
        print(
            f"  {case_name:13s} | conv={st['conv_str']:5s} | fail>50%={st['fail_gt50_n']}/{st['n_runs']} | "
            f"pf={pf_m:.3e}±{pf_s:.2e} (CV {st['pf_cv_pct']}%) | mean_err={st['rel_err_mean_pct']:+.2f}% | "
            f"abs_err={st['abs_err_mean_pct']:.2f}% (max {st['abs_err_max_pct']:.2f}%) | "
            f"fom={st['fom_mean']:.4f} | spice={st['spice_mean']:.0f} ({st['speedup_mean']}x)"
        )

    (OUT_ROOT / "bcdis_10seed_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
