"""CRN-paired real-circuit component ablation driver (Table III in TCAD paper).

Reuses the exact frozen surrogate ``results/main/<case>/v16.pth`` and runs
identical CRN random streams (seed 46) while disabling one module at a time:
  - ota5_joint3m : full, no_comp, no_res_cv, static
  - strongarm30  : full, no_hlrf, no_res_cv
  - ring7_band   : full, no_res_cv, no_topk
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import bcdis  # noqa: E402
from cases import CASES  # noqa: E402

OUT = ROOT / "results/ablation_real"

ABLATION_MATRIX = {
    "ota5_joint3m": [
        ("full",      {}),
        ("no_comp",   dict(enable_mode_discovery=False)),
        ("no_res_cv", dict(disable_residual_head=True, use_outer_cv=False)),
        ("static",    dict(disable_residual_head=True, use_outer_cv=False,
                           refresh_axis=False, enable_mode_discovery=False)),
    ],
    "strongarm30": [
        ("full",      {}),
        ("no_hlrf",   dict(refresh_axis=False)),
        ("no_res_cv", dict(disable_residual_head=True, use_outer_cv=False)),
    ],
    "ring7_band": [
        ("full",      {}),
        ("no_res_cv", dict(disable_residual_head=True, use_outer_cv=False)),
        ("no_topk",   dict(blind_init_axis=True)),
    ],
}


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(ABLATION_MATRIX.keys()))
    ap.add_argument("--seed", type=int, default=46)
    ap.add_argument("--max-batches", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    mpath = write_manifest()
    rows = []
    for name in args.cases:
        c = CASES[name]
        print(f"\n==================== ABLATION: {name} (d={c.dimension}) ====================", flush=True)
        for variant, kw in ABLATION_MATRIX[name]:
            out_dir = OUT / name / f"{variant}_seed{args.seed}"
            summ = out_dir / "summary.json"
            if summ.exists() and not args.force:
                res = json.loads(summ.read_text())
                print(f"[skip] {name:13s} {variant:10s} (exists)", flush=True)
            else:
                t0 = time.perf_counter()
                res = bcdis.run_bcdis(
                    case_name=name,
                    out_dir=out_dir,
                    seed=args.seed,
                    max_batches=args.max_batches,
                    max_modes=c.max_modes,
                    target_fom=0.1,
                    workers=args.workers,
                    device=args.device,
                    threshold_override=c.threshold,
                    direction=c.direction,
                    manifest_path=mpath,
                    **kw,
                )
                print(
                    f"[done] {name:13s} {variant:10s} status={res['status']:12s} "
                    f"M={res['initial_num_modes']}->{res['num_modes']} "
                    f"spice={res['new_spice_calls']:5d}/{res['total_spice_calls']:6d} "
                    f"pf={res['pf']:.4e} err={(res['pf']-c.mc_pf)/c.mc_pf*100:+6.1f}% "
                    f"fom={res['fom']:.4f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
            rows.append(dict(
                case=name,
                variant=variant,
                seed=args.seed,
                status=res.get("status"),
                m_init=res.get("initial_num_modes"),
                m_final=res.get("num_modes"),
                new_spice=res.get("new_spice_calls"),
                total_spice=res.get("total_spice_calls"),
                pf=res.get("pf"),
                mc_pf=c.mc_pf,
                rel_err_pct=(res["pf"] - c.mc_pf) / c.mc_pf * 100.0 if res.get("pf") else None,
                fom=res.get("fom"),
            ))

    (OUT / "ablation_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("\n\n################ REAL-CIRCUIT ABLATION SUMMARY ################")
    for r in rows:
        print(
            f"{r['case']:13s} {r['variant']:10s} M={r['m_init']}->{r['m_final']} "
            f"total_spice={r['total_spice']:5d} pf={r['pf']:.3e} "
            f"err={r['rel_err_pct']:+6.1f}% fom={r['fom']:.4f} [{r['status']}]"
        )


if __name__ == "__main__":
    main()
