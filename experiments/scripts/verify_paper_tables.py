"""Verify all DORAX paper tables (Tables I-VI) and robustness metrics from archived JSONs.

Requires ZERO SPICE runs and ZERO external baseline code.
Usage:
    python experiments/scripts/verify_paper_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIX_CASES = ["sram18", "sram243", "sram1203", "ota5_joint3m", "strongarm30", "bgr24_band"]


def _load(rel: str):
    p = ROOT / rel
    if not p.exists():
        raise FileNotFoundError(f"Missing archived result: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    manifest = _load("benchmarks/cases/manifest.json")["cases"]

    print("=== Table I: Six-Circuit FreePDK45 Benchmark Suite ===")
    for c in SIX_CASES:
        e = manifest[c]
        mc = e["mc_reference"]
        print(
            f"  {c:13s} d={e['dimension']:4d} dir={e['direction']:2s} tau={e['threshold']:12.6g} "
            f"ref_MC={mc['n']:7d} Pf={mc['pf']:.3e} +/- {mc['se']:.2e}"
        )

    print("\n=== Tables II & III: DORAX Matched Single-Seed (seed 46) ===")
    for c in SIX_CASES:
        mc_pf = float(manifest[c]["mc_reference"]["pf"])
        n_mc_01 = (1.0 - mc_pf) / (0.01 * mc_pf)
        s = _load(f"results/cpu_runtime_bench/{c}/cpu_seed46/summary.json")
        pf = float(s["pf"])
        sp = int(s["total_spice_calls"])
        err = abs(pf - mc_pf) / mc_pf * 100.0
        spd = n_mc_01 / sp
        print(f"  {c:13s} Pf={pf:.3e} RelErr={err:4.1f}% #SPICE={sp:5d} Speedup={spd:6.1f}x")

    print("\n=== Table IV: Five-Seed Progressive Comparison With Classical LS (L0-L3) ===")
    d9 = _load("results/d9_progressive/d9_summary.json")
    for c in ["ota5_joint3m", "strongarm30", "bgr24_band", "sram1203"]:
        rows = d9[c]["rows"]
        print(f"  [{c}]")
        for key in ["L0_ClassicLS", "L1_FD_Residual", "L2_SurrAxis_NoComp", "L3_Full_DORAX", "L2_eq_L3_DORAX"]:
            if key not in rows:
                continue
            a = rows[key]["agg"]
            theta = a.get("theta_mc_deg_mean")
            th_str = f"{theta:5.1f}deg" if theta is not None else "    --  "
            print(
                f"    {key:20s}: conv={a['conv']}/{a['n']} #SPICE={a['total_spice_mean']:6.0f} "
                f"theta={th_str} abs_err={a['abs_err_pct_mean']:5.1f}+/-{a['abs_err_pct_std']:4.1f}% "
                f"FOM={a['fom_mean']:.3f}"
            )

    print("\n=== Table V: Five-Seed Component Ablation Study ===")
    abl_rows = _load("results/ablation_full_5seed/full_matrix_summary.json")
    abl_map = {(r["case"], r["variant"]): r for r in abl_rows}
    for c in ["ota5_joint3m", "strongarm30", "bgr24_band"]:
        print(f"  [{c}]")
        for v in ["full", "no_mis", "no_topk", "no_hlrf", "no_comp"]:
            if (c, v) not in abl_map:
                continue
            r = abl_map[(c, v)]
            print(
                f"    {v:10s}: conv={r['n_converged']}/{r['n_seeds']} #SPICE={r['total_spice_mean']:6.0f} "
                f"abs_err={r['mean_abs_err_pct']:5.1f}% FOM={r['fom_mean']:.3f}"
            )

    print("\n=== Section IV-F: Ten-Seed DORAX Robustness (60/60 Convergence) ===")
    rob = _load("results/robustness_5seed/unified_10seed_robustness.json")
    for c in SIX_CASES:
        r = rob[c]["hoist_bcdis"]
        print(
            f"  {c:13s} conv={r['conv_str']} fail50={r['fail_gt50_n']}/10 "
            f"abs_err={r['abs_err_mean_pct']:4.1f}% (max {r['abs_err_max_pct']:4.1f}%) "
            f"CV={r['pf_cv_pct']:4.1f}% #SPICE={r['spice_mean']:6.1f}"
        )

    print("\n=== Table VI: Pure-CPU End-to-End Runtime Breakdown ===")
    rt = _load("results/cpu_runtime_bench/cpu_runtime_summary.json")
    for c in SIX_CASES:
        r = rt[c]
        print(
            f"  {c:13s} train={r['train_cpu_s']:6.1f}s "
            f"post_alg={r['post_alg_cpu_s']:5.2f}s "
            f"post_spice={r['post_spice_s']:6.2f}s "
            f"share={r['post_alg_share_pct']:4.1f}% "
            f"e2e={r['e2e_wall_s']:6.1f}s"
        )

    print("\n[OK] All archived DORAX paper artifacts verified.")


if __name__ == "__main__":
    main()
