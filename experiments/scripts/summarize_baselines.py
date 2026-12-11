"""Rebuild ``results/baselines/native/summary_seed<k>.json`` from the shipped logs.

The per-method ``.log`` files are the primary evidence: each one ends with the
native algorithm's own key/value block (``failure_probability``, ``fom``,
``spice_calls``, ``status``, ...).  The summary table is only a convenience view,
so it is *derived* from those logs rather than trusted as an independent source.

Deriving it here also lets an old run be re-published after the directory layout
changed: the recorded ``log_path`` and the missing ``wall_s`` are repaired from
what is actually on disk (wall time is kept only when a previous summary of the
same run recorded it, since it cannot be recovered from the log).

Run:
    python experiments/scripts/summarize_baselines.py            # seed 46, all cases
    python experiments/scripts/summarize_baselines.py --seed 46 --cases ota5_joint3m
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cases import CASES, CASE_NAMES  # noqa: E402

NATIVE = ROOT / "results/baselines/native"
METHODS = ["mnis", "hscs", "ais", "acs", "lrta", "optimis"]


def parse_kv_log(path: Path) -> Dict[str, str]:
    """Same reader the driver uses: last ``key: value`` block wins."""
    out: Dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def find_log(case_dir: Path, method: str, seed: int) -> Optional[Path]:
    """Prefer the seed-suffixed log; fall back to the pre-unification name."""
    for name in (f"{method}_seed{seed}.log", f"{method}.log"):
        p = case_dir / name
        if p.exists():
            return p
    return None


def build_row(case: str, method: str, seed: int) -> Optional[Dict]:
    case_dir = NATIVE / case
    log_path = find_log(case_dir, method, seed)
    if log_path is None:
        return None
    kv = parse_kv_log(log_path)

    pf = float(kv.get("failure_probability", "nan"))
    mc_pf = CASES[case].mc_pf
    rel = (pf - mc_pf) / mc_pf if pf == pf else float("nan")  # NaN-safe
    fom_raw = kv.get("final_fom", kv.get("fom", kv.get("relative_std", "nan")))
    spice_raw = kv.get("spice_calls", kv.get("total_spice_calls", "0"))

    prev = case_dir / f"{method}_seed{seed}_summary.json"
    wall: Optional[float] = None
    if prev.exists():
        try:
            wall = json.loads(prev.read_text(encoding="utf-8")).get("wall_s")
        except json.JSONDecodeError:
            wall = None

    return dict(
        case=case,
        method=method,
        seed=seed,
        status=kv.get("status", "unknown"),
        pf=pf if pf == pf else None,
        mc_pf=mc_pf,
        rel_err_pct=round(rel * 100.0, 2) if rel == rel else None,
        fom=float(fom_raw) if fom_raw not in ("nan", "") else None,
        spice_calls=int(float(spice_raw)),
        wall_s=wall,
        log_path=str(log_path.relative_to(ROOT)),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=46)
    ap.add_argument("--cases", nargs="+", default=CASE_NAMES)
    args = ap.parse_args()

    rows: List[Dict] = []
    for case in args.cases:
        if not (NATIVE / case).is_dir():
            print(f"[skip] {case}: no results")
            continue
        for method in METHODS:
            row = build_row(case, method, args.seed)
            if row is None:
                print(f"[skip] {case}/{method}: no log")
                continue
            (NATIVE / case / f"{method}_seed{args.seed}_summary.json").write_text(
                json.dumps(row, indent=2) + "\n", encoding="utf-8"
            )
            rows.append(row)
            pf_s = "nan" if row["pf"] is None else f"{row['pf']:.3e}"
            fom_s = "-" if row["fom"] is None else f"{row['fom']:.4f}"
            print(f"[row] {case:13s} {method:8s} {row['status']:18s} "
                  f"spice={row['spice_calls']:6d} pf={pf_s} fom={fom_s}")

    order = {c: i for i, c in enumerate(CASE_NAMES)}
    rows.sort(key=lambda r: (order.get(r["case"], 99), METHODS.index(r["method"])))
    out = NATIVE / f"summary_seed{args.seed}.json"
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ok] {out.relative_to(ROOT)}: {len(rows)} rows")


if __name__ == "__main__":
    main()
