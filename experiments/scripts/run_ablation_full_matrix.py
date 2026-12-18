"""Full-matrix 5-seed CRN-paired real-circuit ablation driver.

Runs the full 3 x 7 x 5-seed orthogonal component ablation matrix:
  Circuits : ota5_joint3m (15D), strongarm30 (30D), bgr24_band (24D)
  Variants : full, no_mis, no_topk, no_hlrf, no_comp, no_voronoi, no_res_cv
  Seeds    : 42, 43, 44, 45, 46  (Common Random Numbers per circuit/seed)

Reuses frozen surrogates under ``results/main/<case>/{train.sdat,v16.pth}``.
Writes per-run artifacts to ``results/ablation_full_5seed/<case>/<variant>_seed<k>/``
and continuously updates ``full_matrix_rows.json`` and ``full_matrix_summary.json``.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import bcdis  # noqa: E402
from cases import CASES  # noqa: E402

OUT = ROOT / "results/ablation_full_5seed"

DEFAULT_CASES = ["ota5_joint3m", "strongarm30", "bgr24_band"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]

VARIANTS: List[tuple[str, Dict]] = [
    ("full",       {}),
    ("no_mis",     dict(use_mis_correction=False)),
    ("no_topk",    dict(blind_init_axis=True)),
    ("no_hlrf",    dict(refresh_axis=False)),
    ("no_comp",    dict(enable_mode_discovery=False)),
    ("no_voronoi", dict(use_voronoi=False)),
    ("no_res_cv",  dict(disable_residual_head=True, use_outer_cv=False)),
]
VARIANT_MAP = dict(VARIANTS)


def write_manifest() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)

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
    path = OUT / "manifest.json"
    path.write_text(json.dumps({"cases": cases}, indent=2) + "\n")
    return path


def extract_row(case: str, variant: str, seed: int, res: Dict, mc_pf: float) -> Dict:
    pf = float(res["pf"])
    rel_err_pct = (pf - mc_pf) / mc_pf * 100.0
    anc = res.get("anchor_modes") or []
    rot_deg = float(sum(a.get("mpp_rot_deg", 0.0) for a in anc))
    mpp_iters = int(sum(a.get("mpp_iters", 0) for a in anc))
    batches = res.get("batches") or []
    brks = [m.get("bracket_rate", 0.0) for b in batches for m in b.get("modes", [])]
    miss = [m.get("mis_mismatch_rate", 0.0) for b in batches for m in b.get("modes", [])]
    wall_s = float((res.get("timing") or {}).get("total_wall_s", 0.0))
    return dict(
        case=case,
        variant=variant,
        seed=seed,
        status=res.get("status"),
        m_init=res.get("initial_num_modes"),
        m_final=res.get("num_modes"),
        new_spice=res.get("new_spice_calls"),
        total_spice=res.get("total_spice_calls"),
        pf=pf,
        mc_pf=mc_pf,
        rel_err_pct=rel_err_pct,
        abs_err_pct=abs(rel_err_pct),
        fom=res.get("fom"),
        rot_deg=round(rot_deg, 2),
        mpp_iters=mpp_iters,
        brk_rate=round(sum(brks) / max(len(brks), 1), 4),
        mis_rate=round(sum(miss) / max(len(miss), 1), 4),
        wall_s=round(wall_s, 2),
    )


def summarize(rows: List[Dict], cases: List[str], variants: List[str]) -> List[Dict]:
    summary: List[Dict] = []
    for case in cases:
        mc_pf = CASES[case].mc_pf
        for variant in variants:
            sel = [r for r in rows if r["case"] == case and r["variant"] == variant]
            if not sel:
                continue
            pfs = [r["pf"] for r in sel]
            rels = [r["rel_err_pct"] for r in sel]
            abss = [r["abs_err_pct"] for r in sel]
            foms = [r["fom"] for r in sel]
            new_sp = [r["new_spice"] for r in sel]
            tot_sp = [r["total_spice"] for r in sel]
            m_init = [r["m_init"] for r in sel]
            m_fin = [r["m_final"] for r in sel]
            brks = [r["brk_rate"] for r in sel]
            rots = [r["rot_deg"] for r in sel]
            walls = [r["wall_s"] for r in sel]

            pf_mean = statistics.mean(pfs)
            pf_std = statistics.stdev(pfs) if len(pfs) > 1 else 0.0
            summary.append(dict(
                case=case,
                variant=variant,
                n_seeds=len(sel),
                n_converged=sum(1 for r in sel if r["status"] == "fom_reached"),
                n_fail_50pct=sum(1 for r in sel if r["abs_err_pct"] > 50.0),
                m_init_mean=round(statistics.mean(m_init), 2),
                m_final_mean=round(statistics.mean(m_fin), 2),
                pf_mean=pf_mean,
                pf_std=pf_std,
                mc_pf=mc_pf,
                mean_pf_rel_err_pct=round((pf_mean - mc_pf) / mc_pf * 100.0, 2),
                mean_rel_err_pct=round(statistics.mean(rels), 2),
                mean_abs_err_pct=round(statistics.mean(abss), 2),
                abs_err_std=round(statistics.stdev(abss) if len(abss) > 1 else 0.0, 2),
                fom_mean=round(statistics.mean(foms), 4),
                fom_std=round(statistics.stdev(foms) if len(foms) > 1 else 0.0, 4),
                new_spice_mean=round(statistics.mean(new_sp), 1),
                total_spice_mean=round(statistics.mean(tot_sp), 1),
                brk_mean=round(statistics.mean(brks), 4),
                rot_deg_mean=round(statistics.mean(rots), 1),
                wall_s_mean=round(statistics.mean(walls), 2),
            ))
    return summary


def print_summary(summary: List[Dict]) -> None:
    print("\n\n################ FULL-MATRIX 5-SEED ABLATION SUMMARY ################")
    print(
        f"{'case':13s} {'variant':11s} {'M':>9s} {'conv':>5s} {'totSPICE':>8s} "
        f"{'pf_mean':>10s} {'relErr':>7s} {'absErr':>11s} {'FOM':>12s} {'brk':>5s} {'rot':>6s}"
    )
    prev_case = None
    for s in summary:
        if prev_case is not None and s["case"] != prev_case:
            print("-" * 108)
        prev_case = s["case"]
        m_str = f"{s['m_init_mean']:.1f}->{s['m_final_mean']:.1f}"
        conv_str = f"{s['n_converged']}/{s['n_seeds']}"
        abs_str = f"{s['mean_abs_err_pct']:5.1f}+-{s['abs_err_std']:4.1f}"
        fom_str = f"{s['fom_mean']:.3f}+-{s['fom_std']:.3f}"
        print(
            f"{s['case']:13s} {s['variant']:11s} {m_str:>9s} {conv_str:>5s} "
            f"{s['total_spice_mean']:8.0f} {s['pf_mean']:10.3e} "
            f"{s['mean_pf_rel_err_pct']:+6.1f}% {abs_str:>11s} {fom_str:>12s} "
            f"{s['brk_mean']:5.2f} {s['rot_deg_mean']:5.1f}d"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    ap.add_argument("--variants", nargs="+", default=[v for v, _ in VARIANTS])
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--max-batches", type=int, default=16)
    ap.add_argument("--target-fom", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for v in args.variants:
        if v not in VARIANT_MAP:
            raise ValueError(f"Unknown variant '{v}'; choices: {list(VARIANT_MAP)}")

    mpath = write_manifest()
    rows: List[Dict] = []
    t_all = time.perf_counter()

    for case in args.cases:
        c = CASES[case]
        print(f"\n==================== {case} (d={c.dimension}, MC={c.mc_pf:.3e}) ====================", flush=True)
        for variant in args.variants:
            kw = VARIANT_MAP[variant]
            for seed in args.seeds:
                out_dir = OUT / case / f"{variant}_seed{seed}"
                summ = out_dir / "summary.json"
                if summ.exists() and not args.force:
                    res = json.loads(summ.read_text())
                    print(f"[skip] {case:13s} {variant:10s} seed{seed} (exists)", flush=True)
                else:
                    t0 = time.perf_counter()
                    res = bcdis.run_bcdis(
                        case_name=case,
                        out_dir=out_dir,
                        seed=seed,
                        max_batches=args.max_batches,
                        max_modes=c.max_modes,
                        target_fom=args.target_fom,
                        workers=args.workers,
                        device=args.device,
                        threshold_override=c.threshold,
                        direction=c.direction,
                        manifest_path=mpath,
                        **kw,
                    )
                    err_pct = (res["pf"] - c.mc_pf) / c.mc_pf * 100.0
                    print(
                        f"[done] {case:13s} {variant:10s} seed{seed} "
                        f"status={res['status']:16s} M={res['initial_num_modes']}->{res['num_modes']} "
                        f"spice={res['new_spice_calls']:4d}/{res['total_spice_calls']:5d} "
                        f"pf={res['pf']:.3e} ({err_pct:+6.1f}%) fom={res['fom']:.4f} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
                rows.append(extract_row(case, variant, seed, res, c.mc_pf))
                # Persist incremental progress after every run
                (OUT / "full_matrix_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
                summary = summarize(rows, args.cases, args.variants)
                (OUT / "full_matrix_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    summary = summarize(rows, args.cases, args.variants)
    print_summary(summary)
    print(f"\nTotal wall-clock: {time.perf_counter() - t_all:.1f}s ({len(rows)} runs)", flush=True)


if __name__ == "__main__":
    main()
