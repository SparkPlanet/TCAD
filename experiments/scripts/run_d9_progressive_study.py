"""Official 5-seed D-9 Progressive Study: Classical Line Sampling -> Full DORAX.

Evaluates the single-variable progressive ladder (seeds 42..46, CRN-paired):
  L0 : Classical LS   = Coordinate FD-HL-RF axis + per-line iterative root finding (single-mode)
  L1 : + 4-Probe Res. = Coordinate FD-HL-RF axis + DORAX 4-probe 1D MIS residual (w/o outer CV)
  L2 : + Surr. Axis   = Frozen-surrogate Top-K + diag + r=12 rand. iHL-RF + 4-probe res (no comp.)
  L3 : + Comp.+Voronoi= Full DORAX
  R1 : Full DORAX w/o Stage-2 iHL-RF calibration
  R2 : Full DORAX w/o 1D MIS residual (2-probe secant plug-in)

Circuits:
  - ota5_joint3m (d=15, 3 modes)  : L0..L3, R1, R2
  - strongarm30  (d=30, curved)   : L0..L3, R1, R2
  - bgr24_band   (d=24, 2-sided)  : L0..L3, R1, R2
  - sram1203     (d=1203, 1 mode) : L0..L2 (single-mode => L3 == L2)

Reference directions (zero circularity):
  - On ota5_joint3m, strongarm30, bgr24_band: clustered directly from the
    archived golden MC physical failures (results/mc_golden/<case>/mc_failures.npz).
  - On sram1203: reports physical reliability index c0 and parallel-line dispersion std(c(u)).

Outputs:
  results/d9_progressive/d9_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "legacy/hoist"
for p in (str(LEGACY), str(ROOT / "src"), str(ROOT / "experiments/scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import bcdis  # noqa: E402
from cases import CASES  # noqa: E402
from baselines.shared.circuit import CircuitTxtParser as OracleParser  # noqa: E402
from run_axis_ls_pilot import (  # noqa: E402
    angle_deg,
    measure_parallel_dispersion,
    min_angle_to_refs,
    run_classical_ls_same_axes,
    run_physical_1d_integrator,
)
from check_d9_sram243_checkpoint import run_textbook_origin_fd_ihlrf  # noqa: E402

OUT_DIR = ROOT / "results/d9_progressive"
DEFAULT_CASES = ["ota5_joint3m", "strongarm30", "bgr24_band", "sram1203"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
EXPECTED_MODES = {
    "ota5_joint3m": 3,
    "strongarm30": 1,
    "bgr24_band": 2,
    "sram1203": 1,
}


class PoolAdapter:
    """Thin adapter exposing .calls and .evaluate() over bcdis.ParallelSpicePool."""

    def __init__(self, pool: bcdis.ParallelSpicePool):
        self.pool = pool

    @property
    def calls(self) -> int:
        return self.pool.total_calls

    def evaluate(self, X: np.ndarray, desc: str = "") -> np.ndarray:
        return self.pool.evaluate(X, desc=desc)


def cluster_mc_failure_axes(fail_x: np.ndarray, k: int, seed: int = 0) -> Tuple[np.ndarray, List[int]]:
    """Spherical k-means clustering on golden MC failure samples (100% method-independent)."""
    X = np.asarray(fail_x, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    U = X / np.maximum(norms, 1e-12)
    if k == 1:
        c = np.mean(U, axis=0)
        c /= max(float(np.linalg.norm(c)), 1e-12)
        return c[None, :], [int(len(U))]

    rng = np.random.default_rng(seed)
    best_obj = -1e18
    best_centers = None
    best_counts = None
    for _ in range(20):
        # Farthest-point deterministic-like init with random first seed
        idx0 = int(rng.integers(0, len(U)))
        centers = [U[idx0].copy()]
        for _m in range(1, k):
            sims = np.max(np.abs(U @ np.asarray(centers).T), axis=1)
            # Pick least-aligned vector (smallest signed max dot product for opposing/orthogonal modes)
            signed_max = np.max(U @ np.asarray(centers).T, axis=1)
            idx_next = int(np.argmin(signed_max))
            centers.append(U[idx_next].copy())
        C = np.asarray(centers, dtype=np.float64)
        for _it in range(40):
            assign = np.argmax(U @ C.T, axis=1)
            new_C = C.copy()
            for j in range(k):
                mask = assign == j
                if np.any(mask):
                    v = np.mean(U[mask], axis=0)
                    nv = float(np.linalg.norm(v))
                    if nv > 1e-12:
                        new_C[j] = v / nv
            if np.max(np.linalg.norm(new_C - C, axis=1)) < 1e-7:
                C = new_C
                break
            C = new_C
        assign = np.argmax(U @ C.T, axis=1)
        obj = float(np.sum(np.max(U @ C.T, axis=1)))
        counts = [int(np.sum(assign == j)) for j in range(k)]
        if min(counts) > 0 and obj > best_obj:
            best_obj = obj
            best_centers = C.copy()
            best_counts = counts
    return best_centers, best_counts


def agg_rows(rows: List[Dict], keys: List[str], mc_pf: float) -> Dict:
    out: Dict = dict(n=len(rows), conv=int(sum(1 for r in rows if r.get("conv"))))
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        if vals:
            out[f"{k}_mean"] = round(float(np.mean(vals)), 3)
            out[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3)
    errs = [float(r["rel_err_pct"]) for r in rows if r.get("rel_err_pct") is not None]
    if len(errs) >= 2:
        t_stat, p_val = stats.ttest_1samp(errs, 0.0)
        out["ttest_p"] = round(float(p_val), 4) if math.isfinite(p_val) else None
    else:
        out["ttest_p"] = None
    return out


def eval_archived_variant(
    cname: str,
    variant: str,
    seeds: List[int],
    mc_pf: float,
    train_spice: int,
    ref_mc_axes: Optional[np.ndarray],
    m_true: int,
    cpl: float,
) -> Tuple[List[Dict], Dict]:
    """Load exact CRN archived runs for L2/L3/R1/R2 on cross-domain circuits."""
    ablation_dir = ROOT / "results/ablation_full_5seed" / cname
    rows: List[Dict] = []
    for seed in seeds:
        sdir = ablation_dir / f"{variant}_seed{seed}"
        sd = json.loads((sdir / "summary.json").read_text())
        npz = np.load(sdir / "records.npz")
        axes = np.atleast_2d(npz["axes"])
        pf = float(sd["pf"])
        err = (pf - mc_pf) / mc_pf * 100.0
        integ_sp = int(sum(len(b.get("modes", [])) * 16 * int(cpl) for b in sd.get("batches", [])))
        axis_sp = max(int(sd["new_spice_calls"]) - integ_sp, 0)
        row = dict(
            seed=seed,
            train_spice=int(train_spice),
            axis_spice=axis_sp,
            integ_spice=integ_sp,
            total_spice=int(sd["total_spice_calls"]),
            calls_per_line=float(cpl),
            root_fail_rate=0.0,
            pf=pf,
            rel_err_pct=round(err, 2),
            abs_err_pct=round(abs(err), 2),
            fom=round(float(sd["fom"]), 4),
            conv=(sd["status"] == "fom_reached"),
            m_found=int(len(axes)),
        )
        if ref_mc_axes is not None:
            angs = [min_angle_to_refs(a, ref_mc_axes)[0] for a in axes]
            matched = len({min_angle_to_refs(a, ref_mc_axes)[1] for a in axes if min_angle_to_refs(a, ref_mc_axes)[0] < 35.0})
            row["theta_mc_deg"] = round(float(np.mean(angs)), 2)
            row["mode_recall"] = round(matched / m_true, 3)
        rows.append(row)
    keys = ["train_spice", "axis_spice", "integ_spice", "total_spice", "calls_per_line", "root_fail_rate", "rel_err_pct", "abs_err_pct", "fom"]
    if ref_mc_axes is not None:
        keys.extend(["theta_mc_deg", "mode_recall"])
    return rows, agg_rows(rows, keys, mc_pf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "d9_summary.json"
    summary_all: Dict[str, Dict] = json.loads(out_path.read_text()) if out_path.exists() else {}
    t_global = time.perf_counter()

    for cname in args.cases:
        c = CASES[cname]
        m_true = EXPECTED_MODES[cname]
        spec = bcdis.FailureSpec(threshold=c.threshold, direction=c.direction)
        circuit_spec = OracleParser.parse(c.descriptor)
        print(f"\n================ D-9: {cname} (d={c.dimension}, M_true={m_true}, mc_pf={c.mc_pf:.3e}) ================", flush=True)

        # 1) Method-independent MC reference directions (when mc_failures.npz exists)
        mc_npz_path = ROOT / f"results/mc_golden/{cname}/mc_failures.npz"
        ref_mc_axes = None
        mc_ref_info = None
        if mc_npz_path.exists():
            fail_x = np.load(mc_npz_path)["fail_x"]
            ref_mc_axes, counts = cluster_mc_failure_axes(fail_x, k=m_true)
            mc_ref_info = dict(n_mc_failures=int(len(fail_x)), cluster_counts=counts, axes=ref_mc_axes.tolist())
            print(f"  [MC Ref] clustered {len(fail_x)} golden MC failures into M={m_true} modes, counts={counts}", flush=True)

        scratch = Path(tempfile.mkdtemp(prefix=f"d9_{cname}_"))
        try:
            max_b = 40000 if cname == "sram1203" else 30000
            raw_pool = bcdis.ParallelSpicePool(circuit_spec, scratch, args.workers, max_b)
            bridge = PoolAdapter(raw_pool)

            # 2) Deterministic Origin-Initialized Forward-FD Damped iHL-RF (shared by L0 & L1)
            # On sram1203, cap max_iters=6 (already >7k calls if not converged); on d<=30, max_iters=10.
            max_fd_it = 6 if cname == "sram1203" else 10
            fd = run_textbook_origin_fd_ihlrf(bridge, c.dimension, spec, max_iters=max_fd_it, eps_fd=0.15, ang_tol_deg=1.5)
            fd_ax = fd["axis"][None, :]
            fd_off = np.array([fd["c0"]], dtype=np.float64)
            fd_disp = measure_parallel_dispersion(bridge, fd["axis"], float(fd["c0"]), spec, n_lines=20, seed=999)
            fd_theta = round(min_angle_to_refs(fd["axis"], ref_mc_axes)[0], 2) if ref_mc_axes is not None else None
            print(
                f"  [FD-HL-RF] axis_spice={fd['axis_spice']}, c0={fd['c0']:.4f}, "
                f"std_c={fd_disp['std_c']}, theta_mc={fd_theta}",
                flush=True,
            )

            # 3) Run L0 (Classical LS) & L1 (FD-HL-RF + DORAX 4-probe 1D MIS, no outer CV) across seeds
            rows_l0: List[Dict] = []
            rows_l1: List[Dict] = []
            for seed in args.seeds:
                l0 = run_classical_ls_same_axes(bridge, fd_ax, fd_off, spec, seed=seed, tol=1e-2)
                err0 = (l0["pf"] - c.mc_pf) / c.mc_pf * 100.0
                r0 = dict(
                    seed=seed,
                    train_spice=0,
                    axis_spice=fd["axis_spice"],
                    integ_spice=l0["stage4_spice"],
                    total_spice=fd["axis_spice"] + l0["stage4_spice"],
                    calls_per_line=l0["calls_per_line"],
                    root_fail_rate=l0["root_fail_rate"],
                    pf=l0["pf"],
                    rel_err_pct=round(err0, 2),
                    abs_err_pct=round(abs(err0), 2),
                    fom=l0["fom"],
                    conv=(l0["status"] == "fom_reached"),
                    m_found=1,
                    theta_mc_deg=fd_theta,
                    mode_recall=round(1.0 / m_true, 3),
                )
                rows_l0.append(r0)

                l1 = run_physical_1d_integrator(bridge, fd_ax, fd_off, spec, seed=seed)
                err1 = (l1["pf"] - c.mc_pf) / c.mc_pf * 100.0
                r1 = dict(
                    seed=seed,
                    train_spice=0,
                    axis_spice=fd["axis_spice"],
                    integ_spice=l1["integ_spice"],
                    total_spice=fd["axis_spice"] + l1["integ_spice"],
                    calls_per_line=4.0,
                    root_fail_rate=0.0,
                    pf=l1["pf"],
                    rel_err_pct=round(err1, 2),
                    abs_err_pct=round(abs(err1), 2),
                    fom=l1["fom"],
                    conv=(l1["status"] == "fom_reached"),
                    m_found=1,
                    theta_mc_deg=fd_theta,
                    mode_recall=round(1.0 / m_true, 3),
                )
                rows_l1.append(r1)
                print(
                    f"  seed={seed} | L0: tot={r0['total_spice']:5d} (int={r0['integ_spice']:4d}, cpl={r0['calls_per_line']:5.2f}, rfail={r0['root_fail_rate']*100:4.1f}%) err={r0['rel_err_pct']:+6.1f}% "
                    f"| L1: tot={r1['total_spice']:5d} (int={r1['integ_spice']:4d}) err={r1['rel_err_pct']:+6.1f}%",
                    flush=True,
                )

            keys_l01 = ["train_spice", "axis_spice", "integ_spice", "total_spice", "calls_per_line", "root_fail_rate", "rel_err_pct", "abs_err_pct", "fom", "mode_recall"]
            if ref_mc_axes is not None:
                keys_l01.append("theta_mc_deg")

            entry: Dict = dict(
                dim=c.dimension,
                mc_pf=c.mc_pf,
                m_true=m_true,
                mc_ref=mc_ref_info,
                fd_hlrf=dict(
                    c0=round(fd["c0"], 4),
                    axis_spice=fd["axis_spice"],
                    std_c=fd_disp["std_c"],
                    theta_mc_deg=fd_theta,
                    history=fd["history"],
                ),
                rows=dict(
                    L0_ClassicLS=dict(agg=agg_rows(rows_l0, keys_l01, c.mc_pf), runs=rows_l0),
                    L1_FD_Residual=dict(agg=agg_rows(rows_l1, keys_l01, c.mc_pf), runs=rows_l1),
                ),
            )

            # 4) Load exact CRN archived L2, L3, R1, R2
            if cname != "sram1203":
                for label, var, cpl in [
                    ("L2_SurrAxis_NoComp", "no_comp", 4.0),
                    ("L3_Full_DORAX", "full", 4.0),
                    ("R1_wo_iHLRF", "no_hlrf", 4.0),
                    ("R2_wo_Residual", "no_mis", 2.0),
                ]:
                    rlist, ragg = eval_archived_variant(
                        cname, var, args.seeds, c.mc_pf, c.train_spice, ref_mc_axes, m_true, cpl
                    )
                    entry["rows"][label] = dict(agg=ragg, runs=rlist)
            else:
                # Single-mode sram1203: L2 == L3 (load archived seeds 42..46 from bcdis_10seed_rows.json)
                all_10 = json.loads((ROOT / "results/robustness_5seed/bcdis_10seed/bcdis_10seed_rows.json").read_text())
                s_rows = []
                for seed in args.seeds:
                    rec = next(r for r in all_10 if r["case"] == "sram1203" and r["seed"] == seed)
                    # Estimate axis vs integ split: seed42 summary has exact batches if available
                    s_rows.append(dict(
                        seed=seed,
                        train_spice=c.train_spice,
                        post_spice=int(rec["new_spice"]),
                        total_spice=int(rec["total_spice"]),
                        calls_per_line=4.0,
                        root_fail_rate=0.0,
                        pf=float(rec["pf"]),
                        rel_err_pct=round(float(rec["rel_err_pct"]), 2),
                        abs_err_pct=round(float(rec["abs_err_pct"]), 2),
                        fom=round(float(rec["fom"]), 4),
                        conv=bool(rec["converged"]),
                        m_found=1,
                        mode_recall=1.0,
                    ))
                # Measure parallel-line std(c) & c0 on archived seed42 DORAX axis (zero bias!)
                s42_npz = np.load(ROOT / "results/robustness_5seed/bcdis_10seed/sram1203/full_seed42/records.npz")
                d_ax = np.atleast_2d(s42_npz["axes"])[0]
                d_c0 = float(np.asarray(s42_npz["offsets"]).reshape(-1)[0])
                d_disp = measure_parallel_dispersion(bridge, d_ax, d_c0, spec, n_lines=20, seed=999)
                ang_l0_l2 = round(angle_deg(fd["axis"], d_ax), 2)
                entry["dorax_sram1203_geom"] = dict(
                    c0=round(d_c0, 4),
                    std_c=d_disp["std_c"],
                    angle_to_fd_deg=ang_l0_l2,
                )
                entry["rows"]["L2_eq_L3_DORAX"] = dict(
                    agg=agg_rows(s_rows, ["train_spice", "post_spice", "total_spice", "calls_per_line", "root_fail_rate", "rel_err_pct", "abs_err_pct", "fom", "mode_recall"], c.mc_pf),
                    runs=s_rows,
                )

            summary_all[cname] = entry
            out_path.write_text(json.dumps(summary_all, indent=2) + "\n")
            print(f"  Saved {cname} to {out_path}", flush=True)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    # Pretty summary
    print(f"\n=== D-9 Complete in {time.perf_counter() - t_global:.1f}s ===", flush=True)
    for cname, data in summary_all.items():
        print(f"\n--- {cname} (d={data['dim']}, M_true={data['m_true']}) ---")
        for rname, rdata in data["rows"].items():
            a = rdata["agg"]
            th = f"{a['theta_mc_deg_mean']:5.1f}°" if "theta_mc_deg_mean" in a else "  n/a "
            print(
                f"  {rname:20s} | conv={a['conv']}/{a['n']} "
                f"| tot={a['total_spice_mean']:6.0f}±{a['total_spice_std']:4.0f} "
                f"| cpl={a['calls_per_line_mean']:4.2f} "
                f"| rfail={a['root_fail_rate_mean']*100:4.1f}% "
                f"| th={th} "
                f"| err={a['rel_err_pct_mean']:+6.1f}±{a['rel_err_pct_std']:4.1f}% "
                f"| p={a['ttest_p']} | fom={a['fom_mean']:.3f}"
            )


if __name__ == "__main__":
    main()
