"""Formal multi-seed driver (default seeds 42..46) over the unified benchmark tree.

For every case in ``benchmarks/cases/manifest.json``:

    results/main_5seed/<case>/full_seed<k>/     HOIST-BCDIS (full pipeline)
    results/main_5seed/<case>/static_seed<k>/   Static Top-K -> IS (ablation baseline)

Reuses ``results/main/<case>/v16.pth`` (frozen surrogate) so the historical
training budget stays identical across every run; no retraining, no extra SPICE.

Writes ``five_seed_rows.json`` and ``five_seed_summary.json`` next to the runs.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import bcdis  # noqa: E402
from cases import CASES, CASE_NAMES  # noqa: E402

OUT = ROOT / "results/main_5seed"

STATIC_KW = dict(
    disable_residual_head=True,
    use_outer_cv=False,
    refresh_axis=False,
    enable_mode_discovery=False,
)


def write_manifest() -> Path:
    """Manifest consumed by bcdis.run_bcdis (surrogate + threshold per case).

    Paths are written as ``repo:<relative>`` so the manifest inside a published
    results directory carries no machine-specific absolute path.
    """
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--cases", nargs="+", default=CASE_NAMES)
    ap.add_argument("--variants", nargs="+", default=["full", "static"])
    ap.add_argument("--max-batches", type=int, default=16)
    ap.add_argument("--target-fom", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    mpath = write_manifest()
    rows = []
    for name in args.cases:
        c = CASES[name]
        print(f"\n==================== {name}  (d={c.dimension}) ====================", flush=True)
        for seed in args.seeds:
            for variant in args.variants:
                out_dir = OUT / name / f"{variant}_seed{seed}"
                summ = out_dir / "summary.json"
                if summ.exists() and not args.force:
                    res = json.loads(summ.read_text())
                    print(f"[skip] {name} {variant} seed{seed} (exists)", flush=True)
                else:
                    t0 = time.perf_counter()
                    kw = STATIC_KW if variant == "static" else {}
                    res = bcdis.run_bcdis(
                        case_name=name,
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
                    print(
                        f"[done] {name:14s} {variant:6s} seed{seed} "
                        f"status={res['status']:12s} M={res['initial_num_modes']}->{res['num_modes']} "
                        f"spice={res['new_spice_calls']:5d}/{res['total_spice_calls']:6d} "
                        f"pf={res['pf']:.4e} fom={res['fom']:.4f} "
                        f"({time.perf_counter() - t0:.0f}s)",
                        flush=True,
                    )
                rows.append(dict(
                    case=name, variant=variant, seed=seed,
                    status=res.get("status"),
                    m_init=res.get("initial_num_modes"), m_final=res.get("num_modes"),
                    new_spice=res.get("new_spice_calls"), total_spice=res.get("total_spice_calls"),
                    pf=res.get("pf"), per_mode_pf=res.get("per_mode_pf"), fom=res.get("fom"),
                ))

    (OUT / "five_seed_rows.json").write_text(json.dumps(rows, indent=2) + "\n")

    print("\n\n################ MULTI-SEED SUMMARY ################")
    print(f"{'case':14s} {'variant':7s} {'pf mean':>11s} {'pf std':>10s} {'rel err':>9s} "
          f"{'fom mean':>9s} {'spice':>7s} {'conv':>6s}")
    summary = []
    for name in args.cases:
        c = CASES[name]
        for variant in args.variants:
            sel = [r for r in rows if r["case"] == name and r["variant"] == variant and r["pf"]]
            if not sel:
                continue
            pfs = [r["pf"] for r in sel]
            foms = [r["fom"] for r in sel if r["fom"] is not None]
            spices = [r["new_spice"] for r in sel if r["new_spice"]]
            nconv = sum(1 for r in sel if r["status"] == "fom_reached")
            m = statistics.mean(pfs)
            sd = statistics.stdev(pfs) if len(pfs) > 1 else 0.0
            print(f"{name:14s} {variant:7s} {m:11.4e} {sd:10.2e} "
                  f"{(m - c.mc_pf) / c.mc_pf * 100:+8.1f}% "
                  f"{statistics.mean(foms):9.4f} {statistics.mean(spices):7.0f} "
                  f"{nconv}/{len(sel):<4d}")
            summary.append(dict(
                case=name, variant=variant, n_seeds=len(sel),
                pf_mean=m, pf_std=sd,
                rel_err_pct=(m - c.mc_pf) / c.mc_pf * 100.0,
                fom_mean=statistics.mean(foms) if foms else None,
                spice_mean=statistics.mean(spices) if spices else None,
                n_converged=nconv, mc_pf=c.mc_pf, mc_n=c.mc_n,
            ))
    (OUT / "five_seed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
