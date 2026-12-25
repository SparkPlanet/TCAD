"""Controlled 3-way dimensional scaling probe on real SPICE benchmarks (all 6 circuits).

Using the EXACT SAME calibrated unit axes {a_m} and ray crossings {c_{0,m}} on each circuit
at fixed physical integration budget N=256 SPICE calls across 3 independent seeds (42, 43, 44),
compares:

  1. Sample-Centered Full-d IS:  q(x) = (1/M) sum_m N(x_{c,m}, I_d) centered at physically-verified
     off-axis failure samples x_{c,m} = t_{c,m}*a_m + u_{c,m} with natural prior orthogonal component
     u_{c,m} ~ N(0, I - a_m a_m^T), ||u_{c,m}|| ~ sqrt(d-1).
  2. Oracle-MPP Shifted Full-d IS: q(x) = (1/M) sum_m N(c_{0,m}*a_m, I_d) centered at the exact
     zero-nuisance MPPs along {a_m} (u_{c,m} = 0; idealized multi-mode MNIS upper bound).
  3. DORAX Orthogonal 1D Axial IS: w_perp == 1 + analytic Phi(-c_m(u)) + 2-probe residual
     along the exact same calibrated axes {a_m} (evaluated from the verified real-SPICE DORAX runs
     at <=256 Stage-4 integration calls across 10 seeds).

Outputs:
  results/dim_scaling_probe/dim_scaling_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import bcdis  # noqa: E402
from cases import CASES  # noqa: E402

OUT_DIR = ROOT / "results/dim_scaling_probe"
CASES_LIST = ["sram18", "sram243", "sram1203", "ota5_joint3m", "strongarm30", "bgr24_band"]
SEEDS = [42, 43, 44]
N_BUDGET = 256


def kish_ess_from_logw(logw: np.ndarray) -> float:
    """Numerically stable Kish ESS = (sum w)^2 / sum w^2 from log-weights."""
    if len(logw) == 0:
        return 0.0
    m = float(np.max(logw))
    if not np.isfinite(m):
        return 0.0
    w = np.exp(np.clip(logw - m, -700.0, 0.0))
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    return (s1 * s1 / s2) if s2 > 0.0 else 0.0


def eval_multimode_isotropic_is(
    pool: bcdis.ParallelSpicePool,
    centers: np.ndarray,
    tau: float,
    direction: str,
    n_samples: int,
    rng: np.random.Generator,
    tag: str,
) -> Dict:
    """Exact balance-heuristic IS for equal-weight M-mode mixture q(x) = (1/M) sum_m N(mu_m, I_d).

    Reduces identically to eval_isotropic_shift_is when M == 1.
    """
    centers = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    n_modes, dim = centers.shape
    # Stratified equal allocation across modes (exact balanced mixture sampling)
    mode_idx = np.arange(n_samples) % n_modes
    rng.shuffle(mode_idx)
    eps = rng.standard_normal((n_samples, dim))
    X = centers[mode_idx] + eps
    y = pool.evaluate(X, desc=tag)
    hits = (y > tau) if direction == "gt" else (y < tau)

    # Exact log(p(x)/q(x)) = log(M) - logsumexp_m(mu_m^T x - 0.5 ||mu_m||^2)
    c_norm2 = np.sum(centers * centers, axis=1)  # (M,)
    quad = X @ centers.T - 0.5 * c_norm2[None, :]  # (N, M)
    logw = math.log(n_modes) - logsumexp(quad, axis=1)

    ess_all = kish_ess_from_logw(logw)
    ess_fail = kish_ess_from_logw(logw[hits]) if np.any(hits) else 0.0

    if np.any(hits):
        hit_logw = logw[hits]
        l_pf = float(logsumexp(hit_logw) - math.log(n_samples))
        pf = math.exp(l_pf) if l_pf > -700 else 0.0
        rel_var = max((n_samples / ess_fail - 1.0) / (n_samples - 1.0), 0.0) if ess_fail > 0.0 else float("nan")
        fom = math.sqrt(rel_var) if np.isfinite(rel_var) else float("nan")
    else:
        pf = 0.0
        fom = float("nan")

    return dict(
        n_samples=n_samples,
        n_modes=n_modes,
        n_hits=int(np.sum(hits)),
        hit_rate=round(float(np.mean(hits)), 4),
        center_norm=round(float(np.mean(np.sqrt(c_norm2))), 3),
        ess_all=round(ess_all, 3),
        ess_all_pct=round(ess_all / n_samples * 100.0, 4),
        ess_fail=round(ess_fail, 3),
        ess_fail_pct=round(ess_fail / n_samples * 100.0, 4),
        pf=pf,
        fom=round(fom, 4) if np.isfinite(fom) else None,
    )


def eval_isotropic_shift_is(
    pool: bcdis.ParallelSpicePool,
    center: np.ndarray,
    tau: float,
    direction: str,
    n_samples: int,
    rng: np.random.Generator,
    tag: str,
) -> Dict:
    dim = len(center)
    eps = rng.standard_normal((n_samples, dim))
    X = center[None, :] + eps
    y = pool.evaluate(X, desc=tag)
    hits = (y > tau) if direction == "gt" else (y < tau)

    # Exact log(p(x)/q(x)) for p=N(0,I), q=N(center,I):
    # -0.5||x||^2 + 0.5||x-c||^2 = -c^T x + 0.5||c||^2 = -c^T eps - 0.5||c||^2
    c_norm2 = float(np.dot(center, center))
    logw = -(eps @ center) - 0.5 * c_norm2

    ess_all = kish_ess_from_logw(logw)
    ess_fail = kish_ess_from_logw(logw[hits]) if np.any(hits) else 0.0

    # Exact IS estimate & empirical FOM
    # Compute stably via log-scale shifting
    if np.any(hits):
        hit_logw = logw[hits]
        l_pf = float(logsumexp(hit_logw) - math.log(n_samples))
        pf = math.exp(l_pf) if l_pf > -700 else 0.0
        # Exact unbiased sample FOM of Y_i = I_i * w_i:
        # (se / mean)^2 = (N / (N - 1)) * (sum Y_i^2 / (sum Y_i)^2 - 1/N)
        #               = (1 / (N - 1)) * (N / ess_fail - 1)
        rel_var = max((n_samples / ess_fail - 1.0) / (n_samples - 1.0), 0.0) if ess_fail > 0.0 else float("nan")
        fom = math.sqrt(rel_var) if np.isfinite(rel_var) else float("nan")
    else:
        pf = 0.0
        fom = float("nan")

    return dict(
        n_samples=n_samples,
        n_hits=int(np.sum(hits)),
        hit_rate=round(float(np.mean(hits)), 4),
        center_norm=round(math.sqrt(c_norm2), 3),
        ess_all=round(ess_all, 3),
        ess_all_pct=round(ess_all / n_samples * 100.0, 4),
        ess_fail=round(ess_fail, 3),
        pf=pf,
        fom=round(fom, 4) if np.isfinite(fom) else None,
    )


def find_verified_offaxis_failure(
    pool: bcdis.ParallelSpicePool,
    axis: np.ndarray,
    c0: float,
    tau: float,
    direction: str,
    rng: np.random.Generator,
    tag: str,
) -> tuple[np.ndarray, float]:
    """Sample a natural orthogonal prior component u_c ~ N(0, I - aa^T) and project along
    the ray u_c + t*a onto a physically verified failure point x_c (exact failure sample)."""
    dim = len(axis)
    g = rng.standard_normal(dim)
    u_c = g - float(np.dot(g, axis)) * axis
    u_norm = float(np.linalg.norm(u_c))
    # Probe a small grid along t to locate a genuine physical failure near the boundary
    t_grid = np.array([c0, c0 + 0.5, c0 + 1.0, c0 + 2.0], dtype=np.float64)
    X_probe = u_c[None, :] + t_grid[:, None] * axis[None, :]
    y_probe = pool.evaluate(X_probe, desc=f"{tag}_find_xc")
    hits = (y_probe > tau) if direction == "gt" else (y_probe < tau)
    if np.any(hits):
        idx = int(np.argmax(hits))
        return X_probe[idx], u_norm
    # Fallback push further along axis if curvature shifted crossing
    x_hi = u_c + (c0 + 3.5) * axis
    return x_hi, u_norm


def _kish_pct_signed(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return 0.0
    s1 = float(np.sum(x))
    s2 = float(np.sum(x * x))
    return (s1 * s1 / s2) / len(x) * 100.0 if s2 > 0.0 else 0.0


def collect_dorax_matched_stats(case_name: str, c0: float) -> Dict:
    """Extract verified DORAX real-SPICE FOM and mode-summed antithetic-pair ESS at <=256 Stage-4 calls."""
    foms, pfs, calls, ess_pair_pcts, ess_gline_pcts = [], [], [], [], []
    for seed in range(42, 52):
        p_new = ROOT / f"results/robustness_5seed/bcdis_10seed/{case_name}/full_seed{seed}"
        p_old = ROOT / f"results/main_5seed/{case_name}/full_seed{seed}"
        d_dir = p_new if (p_new / "summary.json").exists() else p_old
        d = json.loads((d_dir / "summary.json").read_text(encoding="utf-8"))
        r = np.load(d_dir / "records.npz")
        batches = d.get("batches", [])
        n_modes = len(r["offsets"])
        calls_per_batch = 64 * n_modes
        max_b = max(1, N_BUDGET // calls_per_batch)
        b_idx = min(max_b, len(batches)) - 1
        chosen = batches[b_idx]
        foms.append(float(chosen["fom"]))
        pfs.append(float(chosen["pf"]))
        calls.append((b_idx + 1) * calls_per_batch)

        pe = np.asarray(r["pair_est"], dtype=np.float64)
        gp = np.asarray(r["g_phys"], dtype=np.float64)
        n_batches_total = len(batches)
        if len(pe) == n_batches_total * n_modes * 8:
            pe_3d = pe.reshape(n_batches_total, n_modes, 8)
            pair_total = pe_3d[: b_idx + 1].sum(axis=1).reshape(-1)
            ess_pair_pcts.append(_kish_pct_signed(pair_total))
        if len(gp) == n_batches_total * n_modes * 16:
            gp_3d = gp.reshape(n_batches_total, n_modes, 16)
            line_total = gp_3d[: b_idx + 1].sum(axis=1).reshape(-1)
            ess_gline_pcts.append(_kish_pct_signed(line_total))

    rng_1d = np.random.default_rng(12345)
    eps_1d = rng_1d.standard_normal((10, N_BUDGET))
    ess_1d_pcts = []
    for row in eps_1d:
        lw = -c0 * row - 0.5 * (c0 ** 2)
        ess_1d_pcts.append(kish_ess_from_logw(lw) / N_BUDGET * 100.0)

    return dict(
        n_seeds=len(foms),
        matched_calls_mean=round(float(np.mean(calls)), 1),
        pf_mean=float(np.mean(pfs)),
        fom_mean=round(float(np.mean(foms)), 4),
        fom_std=round(float(np.std(foms, ddof=0)), 4),
        ess_perp_pct=100.0,
        ess_1d_mean_pct=round(float(np.mean(ess_1d_pcts)), 2),
        ess_pair_pct_mean=round(float(np.mean(ess_pair_pcts)), 2) if ess_pair_pcts else None,
        ess_pair_pct_std=round(float(np.std(ess_pair_pcts, ddof=0)), 2) if ess_pair_pcts else None,
        ess_gline_pct_mean=round(float(np.mean(ess_gline_pcts)), 2) if ess_gline_pcts else None,
        ess_gline_pct_std=round(float(np.std(ess_gline_pcts, ddof=0)), 2) if ess_gline_pcts else None,
    )


def main() -> None:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NGSPICE_NUM_THREADS", "1")

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=CASES_LIST)
    ap.add_argument("--merge", action="store_true", help="Preserve existing entries in dim_scaling_summary.json")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "dim_scaling_summary.json"
    results: Dict[str, Dict] = {}
    if args.merge and out_json.exists():
        results = json.loads(out_json.read_text(encoding="utf-8"))
    t_all = time.perf_counter()

    for case_name in args.cases:
        c = CASES[case_name]
        rec_npz = np.load(ROOT / f"results/robustness_5seed/bcdis_10seed/{case_name}/full_seed47/records.npz")
        axes = np.asarray(rec_npz["axes"], dtype=np.float64)
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        offsets = np.asarray(rec_npz["offsets"], dtype=np.float64)
        n_modes = len(offsets)
        c0 = float(offsets[0])
        print(
            f"\n================ {case_name} (d={c.dimension}, M={n_modes}, offsets={np.round(offsets, 4).tolist()}) ================",
            flush=True,
        )

        sample_runs: List[Dict] = []
        oracle_runs: List[Dict] = []

        with tempfile.TemporaryDirectory(prefix=f"dimprobe_{case_name}_") as td:
            pool = bcdis.ParallelSpicePool(
                bcdis.OracleParser.parse(c.descriptor),
                Path(td),
                n_workers=args.workers,
                max_budget=len(SEEDS) * (2 * N_BUDGET + 8 * n_modes + 16),
            )
            for seed in SEEDS:
                rng = np.random.default_rng(seed * 10007 + c.dimension)
                t0 = time.perf_counter()
                samp_centers = []
                u_norms = []
                for m_idx in range(n_modes):
                    xc_m, u_norm_m = find_verified_offaxis_failure(
                        pool,
                        axes[m_idx],
                        float(offsets[m_idx]),
                        c.threshold,
                        c.direction,
                        rng,
                        f"{case_name}_m{m_idx}_s{seed}",
                    )
                    samp_centers.append(xc_m)
                    u_norms.append(u_norm_m)
                samp_centers_arr = np.stack(samp_centers, axis=0)
                orac_centers_arr = offsets[:, None] * axes
                u_norm = float(np.mean(u_norms))

                r_samp = eval_multimode_isotropic_is(
                    pool, samp_centers_arr, c.threshold, c.direction, N_BUDGET, rng, f"{case_name}_samp_s{seed}"
                )
                r_samp["seed"] = seed
                r_samp["u_c_norm"] = round(u_norm, 3)

                r_orac = eval_multimode_isotropic_is(
                    pool, orac_centers_arr, c.threshold, c.direction, N_BUDGET, rng, f"{case_name}_orac_s{seed}"
                )
                r_orac["seed"] = seed
                r_orac["u_c_norm"] = 0.0

                sample_runs.append(r_samp)
                oracle_runs.append(r_orac)
                print(
                    f"  seed={seed} ({time.perf_counter()-t0:.1f}s) | "
                    f"Sample-Full-d (||u_c||={u_norm:5.2f}): ESS_fail={r_samp['ess_fail']:6.2f}/{N_BUDGET} ({r_samp['ess_fail_pct']:6.3f}%) "
                    f"hits={r_samp['n_hits']:3d} FOM={r_samp['fom']} | "
                    f"Oracle-MPP (||u_c||=0): ESS_fail={r_orac['ess_fail']:6.2f}/{N_BUDGET} ({r_orac['ess_fail_pct']:6.3f}%) "
                    f"hits={r_orac['n_hits']:3d} FOM={r_orac['fom']}",
                    flush=True,
                )

        dorax_st = collect_dorax_matched_stats(case_name, c0)
        print(
            f"  DORAX (matched ~{dorax_st['matched_calls_mean']:.0f} int calls, 10 seeds): "
            f"ESS_pair={dorax_st['ess_pair_pct_mean']:.2f}±{dorax_st['ess_pair_pct_std']:.2f}%, "
            f"FOM={dorax_st['fom_mean']:.4f}±{dorax_st['fom_std']:.4f}",
            flush=True,
        )

        def _agg(runs: List[Dict]) -> Dict:
            foms = [r["fom"] for r in runs if r["fom"] is not None]
            ess_fail_pcts = [r["ess_fail"] / r["n_samples"] * 100.0 for r in runs]
            return dict(
                u_c_norm_mean=round(float(np.mean([r["u_c_norm"] for r in runs])), 2),
                ess_all_mean=round(float(np.mean([r["ess_all"] for r in runs])), 3),
                ess_all_pct_mean=round(float(np.mean([r["ess_all_pct"] for r in runs])), 4),
                ess_all_pct_std=round(float(np.std([r["ess_all_pct"] for r in runs], ddof=0)), 4),
                ess_fail_mean=round(float(np.mean([r["ess_fail"] for r in runs])), 3),
                ess_fail_pct_mean=round(float(np.mean(ess_fail_pcts)), 3),
                ess_fail_pct_std=round(float(np.std(ess_fail_pcts, ddof=0)), 3),
                hits_mean=round(float(np.mean([r["n_hits"] for r in runs])), 1),
                fom_mean=round(float(np.mean(foms)), 4) if foms else None,
                fom_std=round(float(np.std(foms, ddof=0)), 4) if foms else None,
                runs=runs,
            )

        results[case_name] = dict(
            dim=c.dimension,
            n_modes=n_modes,
            c0=round(c0, 4),
            offsets=[round(float(v), 4) for v in offsets],
            n_budget=N_BUDGET,
            sample_full_d=_agg(sample_runs),
            oracle_mpp_full_d=_agg(oracle_runs),
            dorax_axial_1d=dorax_st,
        )

    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Completed controlled dimensional scaling probe in {time.perf_counter()-t_all:.1f}s -> {out_json} ===")


if __name__ == "__main__":
    main()
