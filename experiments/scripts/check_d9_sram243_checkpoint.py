"""Fast 1-seed D-9 checkpoint on sram243 (d=243):
Tests textbook origin-initialized forward-FD damped iHL-RF (d+1=244 calls/iter)
paired with:
  - L0: Classical LS (hybrid secant/bisection root finding, tol=1e-2)
  - L1: DORAX 4-probe 1D MIS residual integrator (no surrogate outer CV)
and compares directly against L2 (= L3 = Full DORAX on single-mode sram243: 1,240 calls).
"""
from __future__ import annotations

import json
import math
import sys
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr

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
    run_classical_ls_same_axes,
    run_physical_1d_integrator,
)


def run_textbook_origin_fd_ihlrf(
    bridge,
    dim: int,
    spec: bcdis.FailureSpec,
    max_iters: int = 8,
    eps_fd: float = 0.15,
    ang_tol_deg: float = 1.5,
):
    """Standard textbook forward-FD damped iHL-RF starting directly from origin x=0.

    Iteration 0: evaluate origin + d coordinate perturbations (d+1 calls) -> initial gradient a_0,
    then bracket ray crossing c0 along a_0.
    Subsequent iterations: forward FD at active boundary point x_k = c0_k * a_k (d+1 calls)
    + ray bracket along updated direction with half-step damping fallback.
    """
    c_start = bridge.calls
    eye = np.eye(dim, dtype=np.float64)
    hist = []

    # Iter 0: gradient at origin x = 0 (d+1 calls)
    pts0 = np.vstack([np.zeros((1, dim), dtype=np.float64), eps_fd * eye])
    y0 = bridge.evaluate(pts0, desc="FD_origin")
    r0 = spec.margin(y0)
    g0 = (r0[1:] - r0[0]) / eps_fd
    gn0 = float(np.linalg.norm(g0))
    if gn0 <= 1e-12:
        raise RuntimeError("Zero gradient at origin!")
    a_cur = g0 / gn0
    c0_cur, _, _ = bcdis.ray_bracket_physical_boundary(a_cur, 3.0, spec, bridge)
    c0_cur = float(c0_cur)
    hist.append(dict(iter=0, c0=round(c0_cur, 4), rot_deg=None, calls_cum=bridge.calls - c_start))
    print(f"  [FD-iHL-RF] iter 0 (origin grad): c0={c0_cur:.4f}, cum_calls={bridge.calls - c_start}", flush=True)

    for it in range(1, max_iters + 1):
        x0 = c0_cur * a_cur
        pts = np.vstack([x0[None, :], x0[None, :] + eps_fd * eye])
        y = bridge.evaluate(pts, desc=f"FD_it{it}")
        r = spec.margin(y)
        grad = (r[1:] - r[0]) / eps_fd
        gn = float(np.linalg.norm(grad))
        if gn <= 1e-12:
            break
        a_try = grad / gn
        ang = angle_deg(a_cur, a_try)
        c0_try, _, _ = bcdis.ray_bracket_physical_boundary(a_try, max(1.0, c0_cur - 1.5), spec, bridge)
        c0_try = float(c0_try)
        if c0_try < c0_cur - 0.01:
            a_cur = a_try
            c0_cur = c0_try
            step_rot = ang
        else:
            # Half-step damping fallback
            a_half = a_cur + a_try
            a_half /= max(float(np.linalg.norm(a_half)), 1e-12)
            c0_half, _, _ = bcdis.ray_bracket_physical_boundary(a_half, max(1.0, c0_cur - 1.5), spec, bridge)
            c0_half = float(c0_half)
            if c0_half < c0_cur - 0.01:
                step_rot = angle_deg(a_cur, a_half)
                a_cur = a_half
                c0_cur = c0_half
            else:
                hist.append(dict(iter=it, c0=round(c0_cur, 4), rot_deg=round(ang, 3), accepted=False, calls_cum=bridge.calls - c_start))
                print(f"  [FD-iHL-RF] iter {it}: rot={ang:.2f}°, no decrease (c0_try={c0_try:.4f}), stop. cum_calls={bridge.calls - c_start}", flush=True)
                break
        hist.append(dict(iter=it, c0=round(c0_cur, 4), rot_deg=round(step_rot, 3), accepted=True, calls_cum=bridge.calls - c_start))
        print(f"  [FD-iHL-RF] iter {it}: rot={step_rot:.2f}°, c0={c0_cur:.4f}, cum_calls={bridge.calls - c_start}", flush=True)
        if step_rot < ang_tol_deg:
            break

    return dict(
        axis=a_cur,
        c0=c0_cur,
        axis_spice=int(bridge.calls - c_start),
        history=hist,
    )


def main():
    t0 = time.perf_counter()
    c = CASES["sram243"]
    spec = bcdis.FailureSpec(threshold=c.threshold, direction=c.direction)
    circuit_spec = OracleParser.parse(c.descriptor)
    scratch = Path(tempfile.mkdtemp(prefix="d9_chk_243_"))
    raw_pool = bcdis.ParallelSpicePool(circuit_spec, scratch, 8, 20000)

    class _PoolAdapter:
        @property
        def calls(self) -> int:
            return raw_pool.total_calls
        def evaluate(self, X, desc=""):
            return raw_pool.evaluate(X, desc=desc)

    bridge = _PoolAdapter()
    print(f"=== D-9 Checkpoint on sram243 (d={c.dimension}, mc_pf={c.mc_pf:.3e}, seed=42) ===", flush=True)

    try:
        fd = run_textbook_origin_fd_ihlrf(bridge, c.dimension, spec)
        ax = fd["axis"][None, :]
        off = np.array([fd["c0"]], dtype=np.float64)

        print("  Running L0 (Classical LS on FD-HL-RF axis)...", flush=True)
        l0 = run_classical_ls_same_axes(bridge, ax, off, spec, seed=42, tol=1e-2)
        err0 = (l0["pf"] - c.mc_pf) / c.mc_pf * 100.0
        print(f"  [L0 Classical LS] axis={fd['axis_spice']} + integ={l0['stage4_spice']} = TOTAL {fd['axis_spice'] + l0['stage4_spice']} | cpl={l0['calls_per_line']} | err={err0:+.2f}% | fom={l0['fom']}", flush=True)

        print("  Running L1 (DORAX 4-probe 1D MIS on FD-HL-RF axis)...", flush=True)
        l1 = run_physical_1d_integrator(bridge, ax, off, spec, seed=42)
        err1 = (l1["pf"] - c.mc_pf) / c.mc_pf * 100.0
        print(f"  [L1 FD+Residual ] axis={fd['axis_spice']} + integ={l1['integ_spice']} = TOTAL {fd['axis_spice'] + l1['integ_spice']} | err={err1:+.2f}% | fom={l1['fom']}", flush=True)

        print(f"  [L2=L3 Full DORAX] train=1024 + post=216 = TOTAL 1240 | 5-seed err=-2.5%", flush=True)
        out = dict(
            case="sram243",
            dim=c.dimension,
            mc_pf=c.mc_pf,
            fd_hlrf=dict(c0=fd["c0"], axis_spice=fd["axis_spice"], history=fd["history"]),
            L0=dict(total_spice=fd["axis_spice"] + l0["stage4_spice"], integ_spice=l0["stage4_spice"], calls_per_line=l0["calls_per_line"], root_fail_rate=l0["root_fail_rate"], pf=l0["pf"], rel_err_pct=round(err0, 2), fom=l0["fom"]),
            L1=dict(total_spice=fd["axis_spice"] + l1["integ_spice"], integ_spice=l1["integ_spice"], pf=l1["pf"], rel_err_pct=round(err1, 2), fom=l1["fom"]),
            L2_DORAX_ref=dict(total_spice=1240, train_spice=1024, post_spice=216, rel_err_pct=-2.5),
            wall_s=round(time.perf_counter() - t0, 1),
        )
        out_path = ROOT / "results/axis_ls_pilot/d9_sram243_checkpoint.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"Saved {out_path} in {out['wall_s']}s.", flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
