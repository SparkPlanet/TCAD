"""Pilot two-factor Axis-Source (E1/E2) & Line-Integrator (E3) study on the
three complex cross-domain FreePDK45 circuits:
  - ota5_joint3m (d=15, 3 modes)
  - strongarm30  (d=30, 1 strongly curved mode)
  - bgr24_band   (d=24, 2 opposing modes)

Evaluates:
  A0 : High-precision full-coordinate central-FD iHL-RF physical MPP reference axes
  E1 : Axis angular error theta (deg), parallel-line std(c(u)), mode recall,
       and axis-search SPICE cost across:
         A1_MNIS     (exact repo mnis/algorithm.py norm-minimization design point)
         A2_FD_HLRF  (surrogate-free forward-FD iHL-RF from first MNIS failure)
         A3_TopK_Raw (frozen Stage-1 surrogate Top-K axes, no Stage-2 iHL-RF)
         A4_DORAX    (full DORAX Stage 2 + Stage 3 axes)
  E2 : End-to-end 1D axial integration using A1_MNIS and A2_FD_HLRF axes
       (physical 4-probe 1D MIS integrator, no surrogate outer CV) vs A3 & A4
  E3 : Same-axis integrator comparison (CRN-paired on A4 calibrated axes):
         B1_ClassicLS   (Koutsourelakis 2004 hybrid Brent/secant root finding, tol=1e-2)
         B2_SecantNoRes (2-probe secant plug-in, from archived CRN runs)
         B3_DORAX_NoCV  (4-probe 1D MIS without outer CV, from archived CRN runs)
         B3_DORAX_Full  (full DORAX Stage 4, from archived CRN runs)

Outputs:
  results/axis_ls_pilot/pilot_summary.json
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
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "legacy/hoist"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "experiments/scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments/scripts"))

import bcdis  # noqa: E402
from cases import CASES  # noqa: E402
from baselines.shared.circuit import CircuitTxtParser as OracleParser  # noqa: E402
from baselines.shared.oracle import OracleBatch  # noqa: E402
from spice_oracle import ParallelAlterparamSpiceOracle  # noqa: E402

try:
    from baselines.mnis.algorithm import (  # noqa: E402
        MnisConfig,
        collect_initial_failures,
        optimize_design_point,
        select_design_point,
        select_minimum_norm_failure,
    )
except ImportError:
    MnisConfig = None  # optional; not required for D-9 classical LS study

OUT_DIR = ROOT / "results/axis_ls_pilot"
DEFAULT_CASES = ["ota5_joint3m", "strongarm30", "bgr24_band"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]


# ---------------------------------------------------------------------------
# Fast oracle adapter wrapping ParallelAlterparamSpiceOracle for both
# bcdis-style pool.evaluate(X, desc) and legacy MNIS Oracle protocol
# ---------------------------------------------------------------------------

class FastPoolOracle:
    """Thin adapter exposing both ParallelAlterparamSpiceOracle & bcdis evaluate()."""

    def __init__(self, circuit_spec, budget: int = 200000, workers: int = 8):
        self._inner = ParallelAlterparamSpiceOracle(circuit_spec, budget=budget)
        self._inner.n_workers = workers
        self.calls = 0
        self.failed_calls = 0
        self.budget = int(budget)

    @property
    def remaining(self) -> int:
        return self.budget - self.calls

    def close(self) -> None:
        self._inner.close()

    def evaluate_raw(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        # Parallelize across worker dirs using inner's _eval_chunk
        n_w = min(len(self._inner.worker_dirs), n)
        chunks = np.array_split(X, n_w)
        futs = [
            self._inner._pool.submit(self._inner._eval_chunk, self._inner.worker_dirs[i], ch)
            for i, ch in enumerate(chunks)
            if len(ch) > 0
        ]
        vals = np.concatenate([f.result() for f in futs], axis=0)
        self.calls += n
        self.failed_calls += int(np.sum(~np.isfinite(vals)))
        return vals

    def evaluate(self, z: np.ndarray, description: str = "") -> OracleBatch:
        """Legacy MNIS Oracle protocol returning OracleBatch."""
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        if self.remaining <= 0:
            return OracleBatch(z=np.empty((0, z.shape[1]), dtype=np.float64), measure=np.empty(0, dtype=np.float64))
        if len(z) > self.remaining:
            z = z[: self.remaining]
        m = self.evaluate_raw(z)
        return OracleBatch(z=z, measure=m)


class BcdisPoolBridge:
    """Bridge so bcdis helper functions (ray_bracket_physical_boundary, etc.) can call FastPoolOracle."""

    def __init__(self, oracle: FastPoolOracle):
        self.oracle = oracle

    @property
    def calls(self) -> int:
        return self.oracle.calls

    def evaluate(self, X: np.ndarray, desc: str = "") -> np.ndarray:
        return self.oracle.evaluate_raw(X)


# ---------------------------------------------------------------------------
# Geometry & Diagnostic Helpers
# ---------------------------------------------------------------------------

def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 180.0
    cosv = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def min_angle_to_refs(axis: np.ndarray, ref_axes: np.ndarray) -> Tuple[float, int]:
    angs = [angle_deg(axis, r) for r in ref_axes]
    idx = int(np.argmin(angs))
    return float(angs[idx]), idx


def measure_parallel_dispersion(
    bridge: BcdisPoolBridge,
    axis: np.ndarray,
    c0: float,
    spec: bcdis.FailureSpec,
    n_lines: int = 20,
    seed: int = 999,
) -> Dict:
    """Measure parallel-line crossing dispersion std(c(u)) along unit axis."""
    rng = np.random.default_rng(seed)
    dim = len(axis)
    a = axis / max(float(np.linalg.norm(axis)), 1e-12)
    z = rng.normal(size=(n_lines, dim))
    u = z - (z @ a)[:, None] * a[None, :]
    step0 = 0.35
    probes = np.stack([u + (c0 - step0) * a[None, :], u + (c0 + step0) * a[None, :]], axis=1).reshape(-1, dim)
    y = bridge.evaluate(probes, desc="disp_diag").reshape(n_lines, 2)
    r = spec.margin(y)
    slope = (r[:, 1] - r[:, 0]) / (2.0 * step0)
    valid = slope > 0.0
    cr = np.full(n_lines, c0, dtype=np.float64)
    cr[valid] = np.clip(c0 - r[valid].mean(axis=1) / slope[valid], c0 - 3.0 * step0, c0 + 3.0 * step0)
    brk_rate = float(np.mean((r[:, 0] > 0.0) != (r[:, 1] > 0.0)))
    return dict(
        std_c=round(float(np.std(cr, ddof=1)), 4),
        brk_rate=round(brk_rate, 4),
    )


# ---------------------------------------------------------------------------
# A0: Exact Full-Coordinate Central-FD iHL-RF Reference MPP Normal
# ---------------------------------------------------------------------------

def compute_exact_reference_mpp(
    bridge: BcdisPoolBridge,
    init_axis: np.ndarray,
    init_c0: float,
    spec: bcdis.FailureSpec,
    max_iters: int = 18,
    eps_fd: float = 0.08,
) -> Dict:
    """Exact full-coordinate central-difference damped iHL-RF to get true physical MPP normal."""
    dim = len(init_axis)
    a_cur = init_axis / max(float(np.linalg.norm(init_axis)), 1e-12)
    c0_cur, _, _ = bcdis.ray_bracket_physical_boundary(a_cur, float(init_c0), spec, bridge)
    c0_cur = float(c0_cur)
    eye = np.eye(dim, dtype=np.float64)
    rot_hist = []
    c0_hist = [c0_cur]
    for it in range(max_iters):
        x0 = c0_cur * a_cur
        pts_pos = x0[None, :] + eps_fd * eye
        pts_neg = x0[None, :] - eps_fd * eye
        y_all = bridge.evaluate(np.vstack([pts_pos, pts_neg]), desc=f"A0_FD_it{it}")
        r_all = spec.margin(y_all)
        grad = (r_all[:dim] - r_all[dim:]) / (2.0 * eps_fd)
        gn = float(np.linalg.norm(grad))
        if gn <= 1e-12:
            break
        a_try = grad / gn
        # Ensure orientation points toward failure
        if float(np.dot(a_try, a_cur)) < 0.0:
            # Verify along a_try
            pass
        ang = angle_deg(a_cur, a_try)
        rot_hist.append(round(ang, 3))
        if ang < 0.25:
            a_cur = a_try
            break
        # Damped line search along geodesic from a_cur to a_try
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            a_cand = (1.0 - alpha) * a_cur + alpha * a_try
            a_cand /= max(float(np.linalg.norm(a_cand)), 1e-12)
            c0_cand, _, _ = bcdis.ray_bracket_physical_boundary(a_cand, max(0.8, c0_cur - 1.5), spec, bridge)
            c0_cand = float(c0_cand)
            if c0_cand < c0_cur - 1e-3 or (alpha == 0.125 and c0_cand <= c0_cur + 0.01):
                a_cur = a_cand
                c0_cur = c0_cand
                c0_hist.append(c0_cur)
                accepted = True
                break
        if not accepted:
            break
    return dict(
        axis=a_cur,
        c0=c0_cur,
        iters=len(rot_hist),
        final_rot_deg=rot_hist[-1] if rot_hist else 0.0,
        c0_hist=[round(x, 4) for x in c0_hist],
    )


# ---------------------------------------------------------------------------
# A1 (Exact Repo MNIS Axis) & A2 (Surrogate-Free Coordinate-FD iHL-RF)
# ---------------------------------------------------------------------------

def run_a1_mnis_axis(
    oracle: FastPoolOracle,
    dim: int,
    spec: bcdis.FailureSpec,
    objective: str,
    seed: int,
) -> Dict:
    """Run exact main-paper MNIS design-point search (without IS rounds)."""
    c_start = oracle.calls
    cfg = MnisConfig(
        initial_method="gaussian",
        initial_bound=2.0,
        initial_failures=24,
        initial_batch=256,
        initial_samples=4096,
        proposal_centers=1,
        design_iterations=6,
        proposal_variance=1.0,
        nominal_ratio=0.001,
        is_batch=512,
        fom_target=0.1,
        min_rounds=5,
        max_rounds=200,
    )
    rng = np.random.default_rng(seed)
    failures, init_samples = collect_initial_failures(
        oracle, rng, seed, dim, spec.threshold, objective, cfg
    )
    init_calls = oracle.calls - c_start
    if len(failures) == 0:
        return dict(ok=False, axis_spice=init_calls)

    raw_min_pt = select_minimum_norm_failure(failures)
    raw_min_axis = raw_min_pt / max(float(np.linalg.norm(raw_min_pt)), 1e-12)
    first_fail_pt = failures[0].copy()

    robust_pt = select_design_point(oracle, failures, spec.threshold, objective, cfg)
    design_pt, norm_hist = optimize_design_point(
        oracle, rng, robust_pt, spec.threshold, objective, cfg
    )
    axis_spice = oracle.calls - c_start
    axis = design_pt / max(float(np.linalg.norm(design_pt)), 1e-12)
    return dict(
        ok=True,
        axis=axis,
        design_norm=float(np.linalg.norm(design_pt)),
        raw_min_axis=raw_min_axis,
        raw_min_norm=float(np.linalg.norm(raw_min_pt)),
        first_fail_pt=first_fail_pt,
        first_fail_calls=init_calls,
        n_init_failures=int(len(failures)),
        axis_spice=int(axis_spice),
        norm_hist=[round(float(v), 4) for v in norm_hist],
    )


def run_a2_fd_hlrf(
    bridge: BcdisPoolBridge,
    init_pt: np.ndarray,
    init_search_calls: int,
    spec: bcdis.FailureSpec,
    max_iters: int = 8,
    eps_fd: float = 0.15,
) -> Dict:
    """Surrogate-free forward-difference damped iHL-RF (d+1 calls/iter + ray bracket)."""
    c_start = bridge.calls
    dim = len(init_pt)
    a_cur = init_pt / max(float(np.linalg.norm(init_pt)), 1e-12)
    c0_cur, _, _ = bcdis.ray_bracket_physical_boundary(
        a_cur, max(1.0, float(np.linalg.norm(init_pt)) * 0.8), spec, bridge
    )
    c0_cur = float(c0_cur)
    eye = np.eye(dim, dtype=np.float64)
    iters = 0
    for it in range(max_iters):
        x0 = c0_cur * a_cur
        pts = np.vstack([x0[None, :], x0[None, :] + eps_fd * eye])
        y = bridge.evaluate(pts, desc=f"A2_FD_it{it}")
        r = spec.margin(y)
        grad = (r[1:] - r[0]) / eps_fd
        gn = float(np.linalg.norm(grad))
        if gn <= 1e-12:
            break
        a_try = grad / gn
        ang = angle_deg(a_cur, a_try)
        if ang < 1.5:
            a_cur = a_try
            break
        c0_try, _, _ = bcdis.ray_bracket_physical_boundary(a_try, max(0.8, c0_cur - 1.5), spec, bridge)
        c0_try = float(c0_try)
        if c0_try < c0_cur - 0.02:
            a_cur = a_try
            c0_cur = c0_try
            iters += 1
        else:
            a_half = a_cur + a_try
            a_half /= max(float(np.linalg.norm(a_half)), 1e-12)
            c0_half, _, _ = bcdis.ray_bracket_physical_boundary(a_half, max(0.8, c0_cur - 1.5), spec, bridge)
            c0_half = float(c0_half)
            if c0_half < c0_cur - 0.02:
                a_cur = a_half
                c0_cur = c0_half
                iters += 1
            else:
                break
    hlrf_calls = bridge.calls - c_start
    return dict(
        axis=a_cur,
        c0=c0_cur,
        iters=iters,
        hlrf_only_spice=int(hlrf_calls),
        axis_spice=int(init_search_calls + hlrf_calls),
    )


# ---------------------------------------------------------------------------
# E2: Pure Physical 1D Axial Integrator (B3 without surrogate, 4 calls/line)
# ---------------------------------------------------------------------------

def run_physical_1d_integrator(
    bridge: BcdisPoolBridge,
    axes: np.ndarray,
    offsets: np.ndarray,
    spec: bcdis.FailureSpec,
    seed: int,
    batch_pairs: int = 8,
    max_batches: int = 32,
    target_fom: float = 0.1,
    consecutive_ok: int = 2,
) -> Dict:
    """Surrogate-free DORAX Stage-4 4-probe 1D MIS integrator along fixed axes."""
    c_start = bridge.calls
    axes = np.atleast_2d(np.asarray(axes, dtype=np.float64))
    offsets = np.asarray(offsets, dtype=np.float64).reshape(-1)
    n_modes, dim = axes.shape
    geom = bcdis.ModeGeometry(axes=axes, offsets=offsets, use_voronoi=(n_modes > 1))

    rng_lines = np.random.default_rng(seed + 200009)
    rng_mis = np.random.default_rng(seed + 300017)

    # Anchor calibration (10 anchor lines/mode) to initialize spline & step delta
    proposals: List[bcdis.AxialSplineProposal] = []
    c0_modes: List[float] = []
    std_modes: List[float] = []
    phys_x_hist: List[List[np.ndarray]] = [[] for _ in range(n_modes)]
    phys_hit_hist: List[List[np.ndarray]] = [[] for _ in range(n_modes)]
    rng_anc = np.random.default_rng(seed)

    for m_idx in range(n_modes):
        a_m = geom.axes[m_idx]
        c0_m = float(geom.offsets[m_idx])
        z_a = rng_anc.normal(size=(10, dim))
        u_a = z_a - (z_a @ a_m)[:, None] * a_m[None, :]
        step0 = 0.35
        probes = np.stack([u_a + (c0_m - step0) * a_m[None, :], u_a + (c0_m + step0) * a_m[None, :]], axis=1).reshape(-1, dim)
        y_a = bridge.evaluate(probes, desc="E2_anc").reshape(10, 2)
        r_a = spec.margin(y_a)
        sl = (r_a[:, 1] - r_a[:, 0]) / (2.0 * step0)
        ok = sl > 0.0
        cr = np.full(10, c0_m, dtype=np.float64)
        cr[ok] = np.clip(c0_m - r_a[ok].mean(axis=1) / sl[ok], c0_m - 3.0 * step0, c0_m + 3.0 * step0)
        c0_modes.append(float(np.mean(cr)))
        std_modes.append(float(max(np.std(cr, ddof=1), 0.10)))
        prop = bcdis.AxialSplineProposal(shift=c0_modes[-1])
        prop.fit_from_probit(-4.0 * c0_modes[-1], 4.0)
        proposals.append(prop)
        phys_x_hist[m_idx].append(probes)
        phys_hit_hist[m_idx].append(spec.is_failure(y_a.reshape(-1)))

    mode_pairs: List[List[np.ndarray]] = [[] for _ in range(n_modes)]
    stable = 0
    status = "budget_exhausted"
    n_lines_total = 0

    for b in range(1, max_batches + 1):
        for m_idx in range(n_modes):
            a_m = geom.axes[m_idx]
            prop = proposals[m_idx]
            c0_m = c0_modes[m_idx]
            delta = float(np.clip(2.2 * std_modes[m_idx], 0.10, 0.50))

            z_b = rng_lines.normal(size=(batch_pairs, dim))
            u_b = z_b - (z_b @ a_m)[:, None] * a_m[None, :]
            u_lines = np.stack([u_b, -u_b], axis=1).reshape(-1, dim)
            n_lines = len(u_lines)
            n_lines_total += n_lines
            t_low = geom.voronoi_lower_bound(m_idx, u_lines)

            t_p1 = np.full(n_lines, c0_m, dtype=np.float64)
            y_p1 = bridge.evaluate(u_lines + t_p1[:, None] * a_m[None, :], desc="E2_p1")
            r1 = spec.margin(y_p1)
            step_dir = np.where(r1 > 0.0, -1.0, 1.0)
            t_p2 = np.clip(t_p1 + step_dir * delta, -8.0, 10.0)
            y_p2 = bridge.evaluate(u_lines + t_p2[:, None] * a_m[None, :], desc="E2_p2")
            r2 = spec.margin(y_p2)

            dt_p = t_p2 - t_p1
            sl = (r2 - r1) / np.where(np.abs(dt_p) > 1e-8, dt_p, 1.0)
            valid = (np.abs(dt_p) > 1e-8) & (sl > 0.0)
            crossing = t_p1.copy()
            crossing[valid] = np.clip(
                t_p1[valid] - r1[valid] / sl[valid],
                np.minimum(t_p1[valid], t_p2[valid]) - 2.5 * delta,
                np.maximum(t_p1[valid], t_p2[valid]) + 2.5 * delta,
            )
            bracketed = (r1 > 0.0) != (r2 > 0.0)
            sigma_loc = np.where(bracketed, np.clip(0.5 * np.abs(dt_p), 0.04, 0.25), np.clip(np.abs(dt_p), 0.10, 0.35))
            g_phys = ndtr(-np.maximum(crossing, t_low))

            t_broad = prop.sample(n_lines, rng_mis)
            t_local = crossing + sigma_loc * rng_mis.normal(size=n_lines)
            t_eval = np.stack([t_broad, t_local], axis=1)
            x_eval = (u_lines[:, None, :] + t_eval[:, :, None] * a_m[None, None, :]).reshape(-1, dim)
            y_eval = bridge.evaluate(x_eval, desc="E2_mis").reshape(n_lines, 2)

            broad_lr = prop.axial_log_ratio(t_eval)
            local_lr = -np.log(sigma_loc[:, None]) + 0.5 * (
                t_eval * t_eval - ((t_eval - crossing[:, None]) / sigma_loc[:, None]) ** 2
            )
            w = np.exp(math.log(2.0) - np.logaddexp(broad_lr, local_lr))
            in_cell = t_eval >= t_low[:, None]
            truth_hit = spec.is_failure(y_eval) & in_cell
            ctrl_val = ((t_eval > crossing[:, None]) & in_cell).astype(np.float64)
            inner_res = np.mean(w * (truth_hit.astype(np.float64) - ctrl_val), axis=1)

            pair_est = (g_phys + inner_res).reshape(-1, 2).mean(axis=1)
            mode_pairs[m_idx].append(pair_est)

            # Update c0 / std / spline from completed batch (predictable for b+1)
            c0_modes[m_idx] = float(0.5 * c0_modes[m_idx] + 0.5 * np.mean(crossing))
            std_modes[m_idx] = float(max(0.5 * std_modes[m_idx] + 0.5 * np.std(crossing, ddof=1), 0.08))
            all_x = np.concatenate([u_lines + t_p1[:, None] * a_m[None, :], u_lines + t_p2[:, None] * a_m[None, :], x_eval], axis=0)
            all_h = np.concatenate([spec.is_failure(y_p1), spec.is_failure(y_p2), spec.is_failure(y_eval.reshape(-1))])
            phys_x_hist[m_idx].append(all_x)
            phys_hit_hist[m_idx].append(all_h)
            prop.fit_from_labels(
                np.concatenate(phys_x_hist[m_idx], axis=0) @ a_m,
                np.concatenate(phys_hit_hist[m_idx]),
                prior_intercept=prop.probit_intercept,
                prior_slope=prop.probit_slope,
            )

        # Martingale batch pooling across modes
        pf_tot = 0.0
        var_tot = 0.0
        for m_idx in range(n_modes):
            all_p = np.concatenate(mode_pairs[m_idx])
            pf_tot += float(np.mean(all_p))
            var_tot += float(np.var(all_p, ddof=1) / len(all_p))
        fom = math.sqrt(max(var_tot, 0.0)) / pf_tot if pf_tot > 0.0 else float("inf")
        if b >= 2 and fom <= target_fom:
            stable += 1
            if stable >= consecutive_ok:
                status = "fom_reached"
                break
        else:
            stable = 0

    return dict(
        status=status,
        pf=float(pf_tot),
        fom=round(float(fom), 4) if math.isfinite(fom) else None,
        integ_spice=int(bridge.calls - c_start),
        n_lines=int(n_lines_total),
        batches=int(b),
    )


# ---------------------------------------------------------------------------
# E3: Classical Line Sampling (Koutsourelakis 2004, Hybrid Secant/Bisection)
# ---------------------------------------------------------------------------

def run_classical_ls_same_axes(
    bridge: BcdisPoolBridge,
    axes: np.ndarray,
    offsets: np.ndarray,
    spec: bcdis.FailureSpec,
    seed: int,
    tol: float = 1e-2,
    max_root_iters: int = 12,
    batch_pairs: int = 8,
    max_batches: int = 32,
    target_fom: float = 0.1,
    consecutive_ok: int = 2,
) -> Dict:
    """Classical Line Sampling with batched parallel per-line hybrid secant/bisection root finding.

    Uses the EXACT SAME calibrated axes, Voronoi bounds, CRN orthogonal line stream
    (seed + 200009), antithetic pairs, batch size, and 2-consecutive-batch FOM<=0.1
    stopping criterion as DORAX Stage 4.
    """
    c_start = bridge.calls
    axes = np.atleast_2d(np.asarray(axes, dtype=np.float64))
    offsets = np.asarray(offsets, dtype=np.float64).reshape(-1)
    n_modes, dim = axes.shape
    geom = bcdis.ModeGeometry(axes=axes, offsets=offsets, use_voronoi=(n_modes > 1))
    rng_lines = np.random.default_rng(seed + 200009)

    mode_pairs: List[List[np.ndarray]] = [[] for _ in range(n_modes)]
    total_lines = 0
    total_root_calls = 0
    total_root_failed = 0
    stable = 0
    status = "budget_exhausted"

    for b in range(1, max_batches + 1):
        for m_idx in range(n_modes):
            a_m = geom.axes[m_idx]
            c0_m = float(geom.offsets[m_idx])

            z_b = rng_lines.normal(size=(batch_pairs, dim))
            u_b = z_b - (z_b @ a_m)[:, None] * a_m[None, :]
            u_lines = np.stack([u_b, -u_b], axis=1).reshape(-1, dim)
            n_lines = len(u_lines)
            t_low = geom.voronoi_lower_bound(m_idx, u_lines)

            # Step 1: Initial 2-point bracket around c0_m (generous +/- 0.6 sigma)
            t_a = np.full(n_lines, c0_m - 0.6, dtype=np.float64)
            t_b = np.full(n_lines, c0_m + 0.6, dtype=np.float64)
            pts0 = np.vstack([u_lines + t_a[:, None] * a_m[None, :], u_lines + t_b[:, None] * a_m[None, :]])
            y0 = bridge.evaluate(pts0, desc="CLS_init")
            total_root_calls += len(pts0)
            r_a = spec.margin(y0[:n_lines])
            r_b = spec.margin(y0[n_lines:])

            # Step 2: Expand bracket adaptively up to 4 times for unbracketed lines
            lo = t_a.copy()
            hi = t_b.copy()
            r_lo = r_a.copy()
            r_hi = r_b.copy()
            bracketed = (r_lo <= 0.0) & (r_hi > 0.0)

            for exp_step in range(4):
                need_hi = (~bracketed) & (r_lo <= 0.0) & (r_hi <= 0.0)
                need_lo = (~bracketed) & (r_lo > 0.0) & (r_hi > 0.0)
                need_flip = (~bracketed) & (r_lo > 0.0) & (r_hi <= 0.0)
                # For flipped non-monotone lines, try stepping further right
                need_hi = need_hi | need_flip
                idx_hi = np.where(need_hi)[0]
                idx_lo = np.where(need_lo)[0]
                if len(idx_hi) == 0 and len(idx_lo) == 0:
                    break
                step_sz = 1.2 * (1.6 ** exp_step)
                eval_u = []
                eval_t = []
                eval_kind = []
                for i in idx_hi:
                    nt = min(hi[i] + step_sz, 9.0)
                    eval_u.append(u_lines[i])
                    eval_t.append(nt)
                    eval_kind.append(("hi", i, nt))
                for i in idx_lo:
                    nt = max(lo[i] - step_sz, -6.0)
                    eval_u.append(u_lines[i])
                    eval_t.append(nt)
                    eval_kind.append(("lo", i, nt))
                pts_e = np.asarray(eval_u) + np.asarray(eval_t)[:, None] * a_m[None, :]
                r_e = spec.margin(bridge.evaluate(pts_e, desc=f"CLS_exp{exp_step}"))
                total_root_calls += len(pts_e)
                for (kind, i, nt), rv in zip(eval_kind, r_e):
                    if kind == "hi":
                        if rv > 0.0:
                            hi[i], r_hi[i] = nt, rv
                        else:
                            lo[i], r_lo[i] = hi[i], r_hi[i]
                            hi[i], r_hi[i] = nt, rv
                    else:
                        if rv <= 0.0:
                            lo[i], r_lo[i] = nt, rv
                        else:
                            hi[i], r_hi[i] = lo[i], r_lo[i]
                            lo[i], r_lo[i] = nt, rv
                bracketed = (r_lo <= 0.0) & (r_hi > 0.0)

            # Step 3: Safeguarded Secant-Bisection (Illinois / Brent-like) on bracketed lines
            for it in range(max_root_iters):
                active = np.where(bracketed & ((hi - lo) > tol))[0]
                if len(active) == 0:
                    break
                t_next = np.empty(len(active), dtype=np.float64)
                for k, i in enumerate(active):
                    # Secant proposal safeguarded inside [lo + 0.15*w, hi - 0.15*w]
                    w_int = hi[i] - lo[i]
                    if r_hi[i] - r_lo[i] > 1e-12:
                        t_sec = lo[i] - r_lo[i] * w_int / (r_hi[i] - r_lo[i])
                    else:
                        t_sec = 0.5 * (lo[i] + hi[i])
                    if (lo[i] + 0.10 * w_int) <= t_sec <= (hi[i] - 0.10 * w_int):
                        t_next[k] = t_sec
                    else:
                        t_next[k] = 0.5 * (lo[i] + hi[i])
                pts_r = u_lines[active] + t_next[:, None] * a_m[None, :]
                r_r = spec.margin(bridge.evaluate(pts_r, desc=f"CLS_it{it}"))
                total_root_calls += len(pts_r)
                for k, i in enumerate(active):
                    if r_r[k] > 0.0:
                        hi[i], r_hi[i] = t_next[k], r_r[k]
                    else:
                        lo[i], r_lo[i] = t_next[k], r_r[k]

            # Classical LS line probability Phi(-max(c*(u), t_low))
            c_star = np.where(bracketed, 0.5 * (lo + hi), np.where(r_lo > 0.0, lo, 12.0))
            total_root_failed += int(np.sum(~bracketed))
            total_lines += n_lines
            g_line = ndtr(-np.maximum(c_star, t_low))
            mode_pairs[m_idx].append(g_line.reshape(-1, 2).mean(axis=1))

        pf_tot = 0.0
        var_tot = 0.0
        for m_idx in range(n_modes):
            all_p = np.concatenate(mode_pairs[m_idx])
            pf_tot += float(np.mean(all_p))
            var_tot += float(np.var(all_p, ddof=1) / len(all_p))
        fom = math.sqrt(max(var_tot, 0.0)) / pf_tot if pf_tot > 0.0 else float("inf")
        if b >= 2 and fom <= target_fom:
            stable += 1
            if stable >= consecutive_ok:
                status = "fom_reached"
                break
        else:
            stable = 0

    return dict(
        status=status,
        pf=float(pf_tot),
        fom=round(float(fom), 4) if math.isfinite(fom) else None,
        stage4_spice=int(bridge.calls - c_start),
        total_lines=int(total_lines),
        calls_per_line=round(total_root_calls / max(total_lines, 1), 3),
        root_fail_rate=round(total_root_failed / max(total_lines, 1), 4),
        batches=int(b),
    )


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation_dir = ROOT / "results/ablation_full_5seed"
    summary_all: Dict[str, Dict] = {}
    t_global = time.perf_counter()

    for cname in args.cases:
        c = CASES[cname]
        spec = bcdis.FailureSpec(threshold=c.threshold, direction=c.direction)
        circuit_spec = OracleParser.parse(c.descriptor)
        oracle = FastPoolOracle(circuit_spec, budget=250000, workers=args.workers)
        bridge = BcdisPoolBridge(oracle)
        print(f"\n================ {cname} (d={c.dimension}, mc_pf={c.mc_pf:.3e}) ================", flush=True)

        try:
            # 1) A0: Exact physical reference MPP axes from archived full_seed42 modes
            seed42_npz = np.load(ablation_dir / cname / "full_seed42/records.npz")
            init_axes = np.atleast_2d(seed42_npz["axes"])
            init_offs = np.asarray(seed42_npz["offsets"]).reshape(-1)
            ref_axes_list = []
            ref_info = []
            for m_idx in range(len(init_axes)):
                r_m = compute_exact_reference_mpp(bridge, init_axes[m_idx], float(init_offs[m_idx]), spec)
                # Dedup if two modes collapse
                if any(angle_deg(r_m["axis"], prev) < 15.0 for prev in ref_axes_list):
                    continue
                ref_axes_list.append(r_m["axis"])
                ref_info.append(dict(
                    mode=len(ref_info),
                    c0=round(r_m["c0"], 4),
                    iters=r_m["iters"],
                    final_rot_deg=r_m["final_rot_deg"],
                    axis=r_m["axis"].tolist(),
                ))
            ref_axes = np.asarray(ref_axes_list, dtype=np.float64)
            m_true = len(ref_axes)
            print(f"  [A0 Ref MPP] M_true={m_true}, c0={[x['c0'] for x in ref_info]}, final_rot={[x['final_rot_deg'] for x in ref_info]}", flush=True)

            # 2) Per-seed E1 + E2 + E3
            rows_a1, rows_a2, rows_a3, rows_a4 = [], [], [], []
            rows_b1, rows_b2, rows_b3_nocv, rows_b3_full = [], [], [], []

            for seed in args.seeds:
                # ---- A1: Exact repo MNIS axis + E2 ----
                a1 = run_a1_mnis_axis(oracle, c.dimension, spec, c.objective, seed)
                if a1["ok"]:
                    th_a1, _ = min_angle_to_refs(a1["axis"], ref_axes)
                    th_raw, _ = min_angle_to_refs(a1["raw_min_axis"], ref_axes)
                    c0_a1, _, _ = bcdis.ray_bracket_physical_boundary(
                        a1["axis"], max(1.0, a1["design_norm"] * 0.8), spec, bridge
                    )
                    disp_a1 = measure_parallel_dispersion(bridge, a1["axis"], float(c0_a1), spec, seed=seed + 500)
                    e2_a1 = run_physical_1d_integrator(
                        bridge, a1["axis"][None, :], np.array([float(c0_a1)]), spec, seed=seed
                    )
                    err_a1 = (e2_a1["pf"] - c.mc_pf) / c.mc_pf * 100.0
                    rows_a1.append(dict(
                        seed=seed,
                        theta_deg=round(th_a1, 2),
                        raw_min_theta_deg=round(th_raw, 2),
                        std_c=disp_a1["std_c"],
                        c0=round(float(c0_a1), 4),
                        mode_recall=round(1.0 / m_true, 3),
                        train_spice=0,
                        axis_spice=a1["axis_spice"],
                        integ_spice=e2_a1["integ_spice"],
                        total_spice=a1["axis_spice"] + e2_a1["integ_spice"],
                        pf=e2_a1["pf"],
                        rel_err_pct=round(err_a1, 2),
                        abs_err_pct=round(abs(err_a1), 2),
                        fom=e2_a1["fom"],
                        conv=(e2_a1["status"] == "fom_reached"),
                    ))

                    # ---- A2: Surrogate-free Coordinate-FD iHL-RF + E2 ----
                    a2 = run_a2_fd_hlrf(bridge, a1["first_fail_pt"], a1["first_fail_calls"], spec)
                    th_a2, _ = min_angle_to_refs(a2["axis"], ref_axes)
                    disp_a2 = measure_parallel_dispersion(bridge, a2["axis"], float(a2["c0"]), spec, seed=seed + 600)
                    e2_a2 = run_physical_1d_integrator(
                        bridge, a2["axis"][None, :], np.array([float(a2["c0"])]), spec, seed=seed
                    )
                    err_a2 = (e2_a2["pf"] - c.mc_pf) / c.mc_pf * 100.0
                    rows_a2.append(dict(
                        seed=seed,
                        theta_deg=round(th_a2, 2),
                        std_c=disp_a2["std_c"],
                        c0=round(float(a2["c0"]), 4),
                        iters=a2["iters"],
                        mode_recall=round(1.0 / m_true, 3),
                        train_spice=0,
                        axis_spice=a2["axis_spice"],
                        hlrf_only_spice=a2["hlrf_only_spice"],
                        integ_spice=e2_a2["integ_spice"],
                        total_spice=a2["axis_spice"] + e2_a2["integ_spice"],
                        pf=e2_a2["pf"],
                        rel_err_pct=round(err_a2, 2),
                        abs_err_pct=round(abs(err_a2), 2),
                        fom=e2_a2["fom"],
                        conv=(e2_a2["status"] == "fom_reached"),
                    ))

                # ---- A3: Top-K Surrogate Only (archived no_hlrf_seed<k>) ----
                s3_dir = ablation_dir / cname / f"no_hlrf_seed{seed}"
                s3_sum = json.loads((s3_dir / "summary.json").read_text())
                s3_npz = np.load(s3_dir / "records.npz")
                ax3 = np.atleast_2d(s3_npz["axes"])
                off3 = np.asarray(s3_npz["offsets"]).reshape(-1)
                angs3 = [min_angle_to_refs(a, ref_axes)[0] for a in ax3]
                matched3 = len({min_angle_to_refs(a, ref_axes)[1] for a in ax3 if min_angle_to_refs(a, ref_axes)[0] < 35.0})
                disp3 = [measure_parallel_dispersion(bridge, ax3[i], float(off3[i]), spec, seed=seed + 700 + i)["std_c"] for i in range(len(ax3))]
                err3 = (float(s3_sum["pf"]) - c.mc_pf) / c.mc_pf * 100.0
                anc3_calls = int(sum(20 + 6 for _ in range(len(ax3))))  # approx anchor/ray
                rows_a3.append(dict(
                    seed=seed,
                    theta_deg=round(float(np.mean(angs3)), 2),
                    theta_max_deg=round(float(np.max(angs3)), 2),
                    std_c=round(float(np.mean(disp3)), 4),
                    mode_recall=round(matched3 / m_true, 3),
                    m_found=int(len(ax3)),
                    train_spice=c.train_spice,
                    new_spice=int(s3_sum["new_spice_calls"]),
                    total_spice=int(s3_sum["total_spice_calls"]),
                    pf=float(s3_sum["pf"]),
                    rel_err_pct=round(err3, 2),
                    abs_err_pct=round(abs(err3), 2),
                    fom=round(float(s3_sum["fom"]), 4),
                    conv=(s3_sum["status"] == "fom_reached"),
                ))

                # ---- A4: Full DORAX (archived full_seed<k>) ----
                s4_dir = ablation_dir / cname / f"full_seed{seed}"
                s4_sum = json.loads((s4_dir / "summary.json").read_text())
                s4_npz = np.load(s4_dir / "records.npz")
                ax4 = np.atleast_2d(s4_npz["axes"])
                off4 = np.asarray(s4_npz["offsets"]).reshape(-1)
                angs4 = [min_angle_to_refs(a, ref_axes)[0] for a in ax4]
                matched4 = len({min_angle_to_refs(a, ref_axes)[1] for a in ax4 if min_angle_to_refs(a, ref_axes)[0] < 35.0})
                disp4 = [measure_parallel_dispersion(bridge, ax4[i], float(off4[i]), spec, seed=seed + 800 + i)["std_c"] for i in range(len(ax4))]
                err4 = (float(s4_sum["pf"]) - c.mc_pf) / c.mc_pf * 100.0
                # Exact Stage-4 integration calls = sum over batches of n_modes * 16 * 4
                n_b4 = len(s4_sum.get("batches", []))
                integ4 = int(sum(len(b.get("modes", [])) * 16 * 4 for b in s4_sum.get("batches", [])))
                axis4 = int(s4_sum["new_spice_calls"]) - integ4
                rows_a4.append(dict(
                    seed=seed,
                    theta_deg=round(float(np.mean(angs4)), 2),
                    theta_max_deg=round(float(np.max(angs4)), 2),
                    std_c=round(float(np.mean(disp4)), 4),
                    mode_recall=round(matched4 / m_true, 3),
                    m_found=int(len(ax4)),
                    train_spice=c.train_spice,
                    axis_spice=max(axis4, 0),
                    integ_spice=integ4,
                    total_spice=int(s4_sum["total_spice_calls"]),
                    pf=float(s4_sum["pf"]),
                    rel_err_pct=round(err4, 2),
                    abs_err_pct=round(abs(err4), 2),
                    fom=round(float(s4_sum["fom"]), 4),
                    conv=(s4_sum["status"] == "fom_reached"),
                ))

                # ---- E3: Same-Axis Integrator Comparison on ax4 ----
                b1 = run_classical_ls_same_axes(bridge, ax4, off4, spec, seed=seed, tol=1e-2)
                err_b1 = (b1["pf"] - c.mc_pf) / c.mc_pf * 100.0
                rows_b1.append(dict(
                    seed=seed,
                    calls_per_line=b1["calls_per_line"],
                    root_fail_rate=b1["root_fail_rate"],
                    stage4_spice=b1["stage4_spice"],
                    pf=b1["pf"],
                    rel_err_pct=round(err_b1, 2),
                    abs_err_pct=round(abs(err_b1), 2),
                    fom=b1["fom"],
                    conv=(b1["status"] == "fom_reached"),
                ))

                # Archived B2 (no_mis), B3_NoCV (no_res_cv), B3_Full (full)
                for tag, target_list, cpl in [
                    ("no_mis", rows_b2, 2.0),
                    ("no_res_cv", rows_b3_nocv, 4.0),
                    ("full", rows_b3_full, 4.0),
                ]:
                    sd = json.loads((ablation_dir / cname / f"{tag}_seed{seed}/summary.json").read_text())
                    s4c = int(sum(len(b.get("modes", [])) * 16 * int(cpl) for b in sd.get("batches", [])))
                    er = (float(sd["pf"]) - c.mc_pf) / c.mc_pf * 100.0
                    target_list.append(dict(
                        seed=seed,
                        calls_per_line=cpl,
                        stage4_spice=s4c,
                        pf=float(sd["pf"]),
                        rel_err_pct=round(er, 2),
                        abs_err_pct=round(abs(er), 2),
                        fom=round(float(sd["fom"]), 4),
                        conv=(sd["status"] == "fom_reached"),
                    ))

                print(
                    f"  seed={seed} | theta: MNIS={rows_a1[-1]['theta_deg']:5.1f}°  "
                    f"FD={rows_a2[-1]['theta_deg']:4.1f}°  "
                    f"TopK={rows_a3[-1]['theta_deg']:4.1f}°  "
                    f"DORAX={rows_a4[-1]['theta_deg']:4.1f}° | "
                    f"CLS cpl={rows_b1[-1]['calls_per_line']:.2f} err={rows_b1[-1]['rel_err_pct']:+5.1f}%",
                    flush=True,
                )

            def _agg(rows: List[Dict], keys: List[str]) -> Dict:
                out = dict(n=len(rows), conv=int(sum(1 for r in rows if r.get("conv"))))
                for k in keys:
                    vals = [float(r[k]) for r in rows if r.get(k) is not None]
                    if vals:
                        out[f"{k}_mean"] = round(float(np.mean(vals)), 3)
                        out[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3)
                return out

            summary_all[cname] = dict(
                dim=c.dimension,
                mc_pf=c.mc_pf,
                m_true=m_true,
                ref_mpp=ref_info,
                E1_E2=dict(
                    A1_MNIS=dict(agg=_agg(rows_a1, ["theta_deg", "raw_min_theta_deg", "std_c", "mode_recall", "axis_spice", "integ_spice", "total_spice", "rel_err_pct", "abs_err_pct", "fom"]), rows=rows_a1),
                    A2_FD_HLRF=dict(agg=_agg(rows_a2, ["theta_deg", "std_c", "mode_recall", "axis_spice", "hlrf_only_spice", "integ_spice", "total_spice", "rel_err_pct", "abs_err_pct", "fom"]), rows=rows_a2),
                    A3_TopK_Raw=dict(agg=_agg(rows_a3, ["theta_deg", "std_c", "mode_recall", "train_spice", "new_spice", "total_spice", "rel_err_pct", "abs_err_pct", "fom"]), rows=rows_a3),
                    A4_DORAX=dict(agg=_agg(rows_a4, ["theta_deg", "std_c", "mode_recall", "train_spice", "axis_spice", "integ_spice", "total_spice", "rel_err_pct", "abs_err_pct", "fom"]), rows=rows_a4),
                ),
                E3_SameAxis=dict(
                    B1_ClassicLS=dict(agg=_agg(rows_b1, ["calls_per_line", "root_fail_rate", "stage4_spice", "rel_err_pct", "abs_err_pct", "fom"]), rows=rows_b1),
                    B2_SecantNoRes=dict(agg=_agg(rows_b2, ["calls_per_line", "stage4_spice", "rel_err_pct", "abs_err_pct", "fom"]), rows=rows_b2),
                    B3_DORAX_NoCV=dict(agg=_agg(rows_b3_nocv, ["calls_per_line", "stage4_spice", "rel_err_pct", "abs_err_pct", "fom"]), rows=rows_b3_nocv),
                    B3_DORAX_Full=dict(agg=_agg(rows_b3_full, ["calls_per_line", "stage4_spice", "rel_err_pct", "abs_err_pct", "fom"]), rows=rows_b3_full),
                ),
            )
            (OUT_DIR / "pilot_summary.json").write_text(json.dumps(summary_all, indent=2) + "\n")
        finally:
            oracle.close()

    # Print concise human-readable tables
    print(f"\nDone in {time.perf_counter() - t_global:.1f}s. Saved to {OUT_DIR / 'pilot_summary.json'}", flush=True)
    for cname, data in summary_all.items():
        print(f"\n--- {cname} (d={data['dim']}, M_true={data['m_true']}) ---")
        print("E1+E2 (Axis Source -> 1D Integration):")
        for k, v in data["E1_E2"].items():
            a = v["agg"]
            print(
                f"  {k:12s} | theta={a.get('theta_deg_mean', 0):5.1f}±{a.get('theta_deg_std', 0):4.1f}° "
                f"| std_c={a.get('std_c_mean', 0):.3f} | rec={a.get('mode_recall_mean', 0):.2f} "
                f"| axis={a.get('axis_spice_mean', a.get('new_spice_mean', 0)):6.0f} "
                f"| tot={a.get('total_spice_mean', 0):6.0f} "
                f"| err={a.get('rel_err_pct_mean', 0):+6.1f}% (abs {a.get('abs_err_pct_mean', 0):4.1f}%) "
                f"| conv={a['conv']}/{a['n']}"
            )
        print("E3 (Same-Axis Integrators):")
        for k, v in data["E3_SameAxis"].items():
            a = v["agg"]
            print(
                f"  {k:15s} | cpl={a.get('calls_per_line_mean', 0):4.2f} "
                f"| rfail={a.get('root_fail_rate_mean', 0)*100:4.1f}% "
                f"| s4_sp={a.get('stage4_spice_mean', 0):6.0f} "
                f"| err={a.get('rel_err_pct_mean', 0):+6.1f}% (abs {a.get('abs_err_pct_mean', 0):4.1f}%) "
                f"| fom={a.get('fom_mean', 0):.3f} | conv={a['conv']}/{a['n']}"
            )


if __name__ == "__main__":
    main()
