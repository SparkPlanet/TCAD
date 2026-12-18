"""HOIST-BCDIS: Top-K-Anchored Bi-Level Control-Variate Multi-Directional IS.

Unified TCAD architecture extending ASP-DAC HOIST with ONE single residual/boundary head:
  1. Dual-Heap Large Top-K Discovery (0 SPICE):
     Uses frozen differentiable HOIST surrogate on a candidate pool (supporting
     variance scaling for extreme sigma) to extract extreme-tail and
     boundary-near Top-K points, and clusters unit input gradients into M >= 1
     failure-mode axes with exact closed-form Voronoi partitioning.
  2. Top-K Ray-Bracket & Anchor Calibration (~24 SPICE/mode):
     Performs a short 4-point ray bracket from the Top-K center along each mode
     axis to locate the physical boundary c_0^(0) (works seamlessly from 3σ to
     7σ+ even when raw HOIST output saturates below threshold), then probes
     diverse Top-K anchor lines to initialize:
       - UnifiedBoundaryResidualHead (closed-form LOO-CV Bayesian Dual-Ridge
         on [h_H(u + c_0 a), u] outputting BOTH predicted boundary t_hat(u) and
         per-line posterior uncertainty sigma_t(u))
       - Float64 8-segment rational-quadratic axial spline q_global^(0)(t).
  3. Batch-Sequential Closed-Loop Bi-Level CV Directional MIS (martingale
     pooling with fine-grained automatic FOM stopping):
     Each batch freezes F_{b-1} (UnifiedBoundaryResidualHead, mode axes,
     float64 axial spline, outer CV weight beta, and cheap surrogate mean
     mu_surr), then evaluates antithetic orthogonal line pairs (U, -U):
       - Outer CV: single-pass HOIST-feature UnifiedBoundaryResidualHead
         G_surr(U) attacks between-line variance (52%-88% of total variance).
       - Inner CV-MIS: per-line uncertainty-scaled adaptive 2-point bracketing
         probes + exact sharp-step analytic integral G_phys(U) + bounded-weight
         balance-heuristic MIS correction (strict conditional unbiasedness).
     After each batch, all observed physical boundary points & SPICE labels
     update UnifiedBoundaryResidualHead, refresh Top-K via optimistic boundary
     risk (t_proj - (t_hat(u) - kappa * sigma_t(u))) to promote false negatives
     and smoothly refine mode axes, refit the float64 axial spline, and update
     beta for batch b+1.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr, ndtri
import torch
from nflows.transforms.splines.rational_quadratic import (
    DEFAULT_MIN_BIN_HEIGHT,
    DEFAULT_MIN_BIN_WIDTH,
    DEFAULT_MIN_DERIVATIVE,
    unconstrained_rational_quadratic_spline,
)

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy/hoist"


def _resolve_manifest_entry(entry: str) -> Path:
    """Resolve a manifest path without baking the checkout location into it.

    Manifests are published data, so they must not contain absolute paths.  An
    entry is either ``repo:<path relative to the repository root>`` (the unified
    tree: benchmarks, frozen surrogates) or plain ``LEGACY``-relative (the
    archived three-case layout, unchanged).
    """
    if entry.startswith("repo:"):
        return ROOT / entry[len("repo:"):]
    return LEGACY / entry


if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

from baselines.shared.circuit import CircuitTxtParser as OracleParser
from baselines.shared.oracle import SpiceOracle
from v16_surrogate.circuit import CircuitTxtParser
from v16_surrogate.cli import make_model_from_sdat
from v16_surrogate.eval import flat_z_to_dense
from v16_surrogate.model import resolve_device


# ---------------------------------------------------------------------------
# 1. Failure Specification & Timing Tracker
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FailureSpec:
    """Unified failure specification supporting upper ('gt') and lower ('lt') tails."""
    threshold: float
    direction: str = "gt"

    @property
    def sign(self) -> float:
        if self.direction == "gt":
            return 1.0
        if self.direction == "lt":
            return -1.0
        raise ValueError(f"Unsupported direction: {self.direction}")

    def margin(self, measure: np.ndarray) -> np.ndarray:
        return self.sign * (np.asarray(measure, dtype=np.float64) - self.threshold)

    def is_failure(self, measure: np.ndarray) -> np.ndarray:
        return self.margin(measure) > 0.0


class TimingTracker:
    """Fine-grained wall-clock breakdown for reproducible TCAD CPU timing."""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self.buckets: Dict[str, float] = {
            "model_load_s": 0.0,
            "topk_discovery_s": 0.0,
            "surrogate_nav_cv_s": 0.0,
            "feedback_update_s": 0.0,
            "spice_anchor_s": 0.0,
            "spice_line_probe_s": 0.0,
            "spice_line_mis_s": 0.0,
        }

    def add(self, name: str, dt: float) -> None:
        self.buckets[name] = self.buckets.get(name, 0.0) + float(dt)

    def summary(self) -> Dict[str, float]:
        out = {k: round(v, 4) for k, v in self.buckets.items()}
        out["total_spice_s"] = round(
            self.buckets["spice_anchor_s"]
            + self.buckets["spice_line_probe_s"]
            + self.buckets["spice_line_mis_s"],
            4,
        )
        out["total_surrogate_s"] = round(
            self.buckets["topk_discovery_s"]
            + self.buckets["surrogate_nav_cv_s"]
            + self.buckets["feedback_update_s"],
            4,
        )
        out["total_wall_s"] = round(time.perf_counter() - self._t0, 4)
        return out


# ---------------------------------------------------------------------------
# 2. Float64 Axial Spline Proposal & Multi-Mode Voronoi Geometry
# ---------------------------------------------------------------------------

class AxialSplineProposal:
    """Float64 8-segment rational-quadratic spline with 10% defensive standard normal."""

    def __init__(
        self,
        shift: float = 3.5,
        tail_bound: float = 8.0,
        defensive_weight: float = 0.10,
        num_bins: int = 8,
    ) -> None:
        self.num_bins = int(num_bins)
        self.defensive_weight = float(defensive_weight)
        self.tail_bound = float(tail_bound)
        self.shift = float(shift)
        self.width = torch.zeros(self.num_bins, dtype=torch.float64)
        self.height = torch.zeros(self.num_bins, dtype=torch.float64)
        self.slope = torch.full(
            (self.num_bins - 1,),
            math.log(math.expm1(0.999)),
            dtype=torch.float64,
        )
        self.probit_intercept = -float(shift) * 4.0
        self.probit_slope = 4.0

    def spline(self, x: torch.Tensor, inverse: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        x64 = x.to(dtype=torch.float64)
        n = x64.numel()
        w = self.width.expand(n, -1)
        h = self.height.expand(n, -1)
        s = self.slope.expand(n, -1)
        return unconstrained_rational_quadratic_spline(
            x64, w, h, s, inverse=inverse, tail_bound=self.tail_bound
        )

    def axial_log_ratio(self, t: np.ndarray) -> np.ndarray:
        """Exact log(q_global(t) / phi(t)) in float64."""
        t_tensor = torch.as_tensor(np.asarray(t, dtype=np.float64).reshape(-1), dtype=torch.float64)
        z, logdet = self.spline(t_tensor - self.shift, inverse=True)
        rel = 0.5 * (t_tensor.square() - z.square()) + logdet
        w_def = self.defensive_weight
        log_q_over_p = torch.logaddexp(
            rel + math.log(1.0 - w_def),
            torch.full_like(rel, math.log(w_def)),
        )
        return log_q_over_p.numpy().reshape(np.asarray(t).shape)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        z = torch.from_numpy(rng.normal(size=n).astype(np.float64))
        tilted = rng.random(size=n) >= self.defensive_weight
        mapped, _ = self.spline(z, inverse=False)
        return np.where(tilted, mapped.numpy() + self.shift, z.numpy())

    def fit_from_probit(self, intercept: float, slope: float) -> bool:
        """Fit float64 spline knots to approximate optimal axial density phi(t)*sqrt(Phi(a + b*t))."""
        if not (math.isfinite(intercept) and math.isfinite(slope) and abs(slope) > 1e-6):
            return False
        center_est = -intercept / slope
        lo = min(-14.0, center_est - 10.0)
        hi = max(14.0, center_est + 10.0)
        grid = np.linspace(lo, hi, 20001)
        log_target = -0.5 * grid * grid + 0.5 * log_ndtr(intercept + slope * grid)
        log_target -= np.max(log_target)
        density = np.exp(log_target)
        area = np.cumsum(0.5 * (density[:-1] + density[1:]) * (grid[1] - grid[0]))
        if not np.isfinite(area[-1]) or area[-1] <= 0.0:
            return False
        cdf = np.r_[0.0, area] / area[-1]
        density /= area[-1]

        knots = np.linspace(-3.0, 3.0, self.num_bins - 1)
        quantiles = np.interp(ndtr(knots), cdf, grid)
        shift = float(quantiles[len(knots) // 2])
        tail_bound = float(max(8.0, float(np.max(np.abs(quantiles - shift))) + 2.0))

        width = np.diff(np.r_[-tail_bound, knots, tail_bound]) / (2.0 * tail_bound) - DEFAULT_MIN_BIN_WIDTH
        height = np.diff(np.r_[-tail_bound, quantiles - shift, tail_bound]) / (2.0 * tail_bound) - DEFAULT_MIN_BIN_HEIGHT
        phi_knots = np.exp(-0.5 * knots * knots) / math.sqrt(2.0 * math.pi)
        q_knots = np.interp(quantiles, grid, density)
        deriv = (phi_knots / np.maximum(q_knots, 1e-300)) - DEFAULT_MIN_DERIVATIVE
        for arr in (width, height, deriv):
            if not np.isfinite(arr).all() or np.any(arr <= 1e-12):
                return False

        self.shift = shift
        self.tail_bound = tail_bound
        self.width = torch.from_numpy(np.log(width)).to(torch.float64)
        self.height = torch.from_numpy(np.log(height)).to(torch.float64)
        self.slope = torch.from_numpy(deriv + np.log(-np.expm1(-deriv))).to(torch.float64)
        self.probit_intercept = float(intercept)
        self.probit_slope = float(slope)
        return True

    def fit_from_labels(
        self,
        t_samples: np.ndarray,
        hits: np.ndarray,
        prior_intercept: Optional[float] = None,
        prior_slope: Optional[float] = None,
        prior_weight: float = 0.02,
    ) -> Dict[str, float]:
        """Fit smooth probit r(t) = Phi(a + b*t) to physical SPICE labels, then match spline."""
        t = np.asarray(t_samples, dtype=np.float64)
        ev = np.asarray(hits, dtype=bool)
        n_pos = int(ev.sum())
        n_neg = int((~ev).sum())
        if min(n_pos, n_neg) < 4 or np.std(t) < 1e-8:
            return dict(fitted=False, n_pos=n_pos, n_neg=n_neg)

        center = float(np.mean(t))
        spread = float(np.std(t))
        u = (t - center) / spread
        sign = np.where(ev, 1.0, -1.0)

        p_c0, p_c1 = 0.0, 1.0
        if prior_intercept is not None and prior_slope is not None:
            p_c1 = float(prior_slope * spread)
            p_c0 = float(prior_intercept + prior_slope * center)

        def loss(coeff: np.ndarray) -> float:
            nll = -float(log_ndtr(sign * (coeff[0] + coeff[1] * u)).sum())
            reg = 1e-3 * float(coeff @ coeff)
            if prior_intercept is not None and prior_slope is not None:
                reg += prior_weight * ((coeff[0] - p_c0) ** 2 + (coeff[1] - p_c1) ** 2)
            return nll + reg

        init = np.array([p_c0, max(p_c1, 0.5)], dtype=np.float64)
        res = minimize(loss, init, method="L-BFGS-B")
        if not res.success:
            return dict(fitted=False, n_pos=n_pos, n_neg=n_neg)
        c0, c1 = float(res.x[0]), float(res.x[1])
        slope = c1 / spread
        intercept = c0 - slope * center
        if slope <= 1e-4:
            return dict(fitted=False, n_pos=n_pos, n_neg=n_neg)
        ok = self.fit_from_probit(intercept, slope)
        return dict(
            fitted=bool(ok),
            n_pos=n_pos,
            n_neg=n_neg,
            probit_intercept=float(self.probit_intercept),
            probit_slope=float(self.probit_slope),
            proposal_median=float(self.shift),
        )

    def check_invertibility(self) -> float:
        probe = torch.linspace(-5.0, 5.0, 101, dtype=torch.float64)
        mapped, jac = self.spline(probe, inverse=False)
        back, invjac = self.spline(mapped, inverse=True)
        return max(float((probe - back).abs().max().item()), float((jac + invjac).abs().max().item()))


@dataclass
class ModeGeometry:
    """Multi-mode unit axes {a_m} with exact closed-form Voronoi partition."""
    axes: np.ndarray     # shape (M, d)
    offsets: np.ndarray  # shape (M,)
    use_voronoi: bool = True

    @property
    def num_modes(self) -> int:
        return int(self.axes.shape[0])

    def voronoi_lower_bound(self, mode_idx: int, u_perp: np.ndarray) -> np.ndarray:
        n = u_perp.shape[0]
        if (not self.use_voronoi) or self.num_modes == 1:
            return np.full(n, -np.inf, dtype=np.float64)
        a_m = self.axes[mode_idx]
        c_m = self.offsets[mode_idx]
        t_low = np.full(n, -np.inf, dtype=np.float64)
        for j in range(self.num_modes):
            if j == mode_idx:
                continue
            a_j = self.axes[j]
            denom = 1.0 - float(np.dot(a_j, a_m))
            if denom <= 1e-12:
                continue
            rhs = u_perp @ a_j + (c_m - self.offsets[j])
            t_low = np.maximum(t_low, rhs / denom)
        return t_low

    def add_mode(self, axis: np.ndarray, offset: float) -> int:
        """Append a newly discovered unit failure mode axis and offset."""
        a = np.asarray(axis, dtype=np.float64).reshape(-1)
        a = a / max(float(np.linalg.norm(a)), 1e-12)
        self.axes = np.vstack([self.axes, a[None, :]])
        self.offsets = np.append(self.offsets, float(offset))
        return self.num_modes - 1


# ---------------------------------------------------------------------------
# 3. Frozen HOIST Surrogate & Unified Boundary Residual/Uncertainty Head
# ---------------------------------------------------------------------------

class HoistSurrogate:
    """Frozen HOIST v16 device-structured surrogate (features + input gradients)."""

    def __init__(self, case_info: Dict, spec: FailureSpec, device: str = "cpu") -> None:
        self.device = resolve_device(device)
        self.spec = spec
        self.circuit = CircuitTxtParser.parse(_resolve_manifest_entry(case_info["circuit"]))
        self.model, self.ds = make_model_from_sdat(
            _resolve_manifest_entry(case_info["train"]), _resolve_manifest_entry(case_info["ckpt"]), device
        )
        self.model.eval().requires_grad_(False)
        self.nom = float(self.ds.stats["nom_measure"])
        self.scale = float(self.ds.stats["dev_std"])
        self.threshold_norm = (spec.threshold - self.nom) / self.scale
        self.mask = (
            torch.arange(self.ds.max_n_params)[None, :] < self.ds.mos_n_params[:, None]
        ).to(self.device)
        self.mask_float = self.mask.float()
        self.type_ids = self.ds.type_ids.long().to(self.device)
        self.dim = int(self.mask.sum().item())

    @torch.no_grad()
    def encode_raw(self, x_np: np.ndarray, batch_size: int = 1024) -> Tuple[torch.Tensor, torch.Tensor]:
        x_np = np.asarray(x_np, dtype=np.float32)
        feats, preds = [], []
        for start in range(0, len(x_np), batch_size):
            part = x_np[start : start + batch_size]
            dense = torch.from_numpy(flat_z_to_dense(self.circuit, part)).to(self.device)
            bs = len(part)
            h = self.model.encode_pooled(
                dense,
                self.mask_float.expand(bs, -1, -1),
                self.type_ids.expand(bs, -1),
            )
            y = self.model.regressor(h).flatten()
            feats.append(h.cpu())
            preds.append(y.cpu())
        return torch.cat(feats, dim=0), torch.cat(preds, dim=0)

    def failure_gradients(self, x_np: np.ndarray, batch_size: int = 64) -> np.ndarray:
        x_np = np.asarray(x_np, dtype=np.float32)
        grads = []
        for start in range(0, len(x_np), batch_size):
            part = x_np[start : start + batch_size]
            with torch.enable_grad():
                dense = torch.from_numpy(flat_z_to_dense(self.circuit, part)).to(self.device)
                dense.requires_grad_(True)
                bs = len(part)
                vals = self.model.forward_dense(
                    dense,
                    self.mask_float.expand(bs, -1, -1),
                    self.type_ids.expand(bs, -1),
                )
                signed_vals = self.spec.sign * vals
                (dense_grad,) = torch.autograd.grad(signed_vals.sum(), dense)
            flat_g = dense_grad[:, self.mask].detach().cpu().double().numpy()
            norms = np.linalg.norm(flat_g, axis=1, keepdims=True)
            flat_g = np.where(norms > 1e-12, flat_g / np.maximum(norms, 1e-12), 0.0)
            grads.append(flat_g)
        return np.concatenate(grads, axis=0)


class UnifiedBoundaryResidualHead:
    """Single closed-form LOO-CV Bayesian Dual-Ridge boundary residual & uncertainty head.

    Operates directly in standardized boundary space t*(u) (immune to deep-tail
    surrogate response saturation at 4σ-7σ) on joint features [h_H(u + c_0 a), u].
    Provides THREE unified outputs from ONE model:
      1. t_hat(u): predicted boundary crossing (drives outer CV & probe center)
      2. sigma_t(u): exact per-line Bayesian posterior predictive std (drives
         per-line adaptive probe step delta(u) = clip(2.2*sigma_t(u), 0.10, 0.50))
      3. optimistic boundary risk: t_proj - (t_hat(u) - kappa * sigma_t(u))
         (refreshes Top-K on candidate pool to promote potential false negatives).
    """

    def __init__(self, c0: float, crossing_std: float = 0.25) -> None:
        self.c0 = float(c0)
        self.crossing_std = float(max(crossing_std, 0.08))
        self.noise_var = self.crossing_std ** 2
        self.prior_var = 0.0
        self.loo_r2 = 0.0
        self.best_lambda = 10.0
        self.h_mean: Optional[np.ndarray] = None
        self.h_std: Optional[np.ndarray] = None
        self.u_scale = 1.0
        self.F_train: Optional[np.ndarray] = None  # (n, H + d)
        self.M_inv: Optional[np.ndarray] = None    # (n, n) = (K + lam I)^{-1}
        self.weights: Optional[np.ndarray] = None  # (H + d,)
        self.last_loo_pred: Optional[np.ndarray] = None  # exact closed-form LOO t_hat(u_i)

    def _build_features(
        self,
        surrogate: HoistSurrogate,
        u_perp: np.ndarray,
        axis: np.ndarray,
        fit_stats: bool = False,
    ) -> np.ndarray:
        x_ref = u_perp + self.c0 * axis[None, :]
        raw_h, _ = surrogate.encode_raw(x_ref, batch_size=1024)
        h_np = raw_h.double().numpy()
        if fit_stats or self.h_mean is None or self.h_std is None:
            self.h_mean = h_np.mean(axis=0)
            self.h_std = np.maximum(h_np.std(axis=0), 1e-3)
        h_norm = (h_np - self.h_mean) / self.h_std
        self.u_scale = math.sqrt(h_norm.shape[1] / max(1.0, float(u_perp.shape[1])))
        return np.hstack([h_norm, u_perp * self.u_scale])

    def fit(
        self,
        surrogate: HoistSurrogate,
        u_all: np.ndarray,
        crossings: np.ndarray,
        axis: np.ndarray,
        lambdas: Tuple[float, ...] = (1.0, 5.0, 20.0, 80.0, 300.0),
    ) -> Dict[str, float]:
        n = len(crossings)
        self.c0 = float(np.mean(crossings))
        self.crossing_std = float(max(np.std(crossings, ddof=1) if n > 1 else 0.20, 0.05))
        if n < 12:
            self.weights = None
            self.F_train = None
            self.M_inv = None
            self.last_loo_pred = None
            self.loo_r2 = 0.0
            self.noise_var = self.crossing_std ** 2
            self.prior_var = 0.0
            return dict(
                n=n, c0=round(self.c0, 4), crossing_std=round(self.crossing_std, 4),
                residual_std=round(self.crossing_std, 4), loo_r2=0.0, active=False,
            )

        F_mat = self._build_features(surrogate, u_all, axis, fit_stats=True)
        y = crossings - self.c0
        K = F_mat @ F_mat.T
        eye = np.eye(n, dtype=np.float64)

        best_mse = float("inf")
        best_lam = lambdas[-1]
        best_alpha = None
        best_M_inv = None
        best_loo_err = None
        for lam in lambdas:
            try:
                M_inv = np.linalg.inv(K + lam * eye)
            except np.linalg.LinAlgError:
                continue
            alpha = M_inv @ y
            loo_err = alpha / np.maximum(np.diag(M_inv), 1e-12)
            mse = float(np.mean(loo_err * loo_err))
            if mse < best_mse:
                best_mse = mse
                best_lam = lam
                best_alpha = alpha
                best_M_inv = M_inv
                best_loo_err = loo_err

        var_y = float(np.var(y))
        loo_r2 = 1.0 - best_mse / var_y if var_y > 1e-12 else 0.0
        self.loo_r2 = float(loo_r2)
        self.best_lambda = float(best_lam)
        if best_alpha is not None and best_M_inv is not None and best_loo_err is not None and loo_r2 > 0.05:
            self.weights = F_mat.T @ best_alpha
            self.F_train = F_mat
            self.M_inv = best_M_inv
            self.noise_var = max(best_mse, 0.03 ** 2)
            self.prior_var = self.noise_var / best_lam
            span = max(0.5, 4.0 * self.crossing_std)
            self.last_loo_pred = np.clip(crossings - best_loo_err, self.c0 - span, self.c0 + span)
        else:
            self.weights = None
            self.F_train = None
            self.M_inv = None
            self.last_loo_pred = None
            self.noise_var = self.crossing_std ** 2
            self.prior_var = 0.0

        return dict(
            n=n,
            c0=round(self.c0, 4),
            crossing_std=round(self.crossing_std, 4),
            residual_std=round(math.sqrt(self.noise_var), 4),
            loo_r2=round(self.loo_r2, 4),
            best_lambda=self.best_lambda,
            active=self.weights is not None,
        )

    def predict(
        self,
        surrogate: HoistSurrogate,
        u_perp: np.ndarray,
        axis: np.ndarray,
        return_std: bool = False,
    ):
        """Return t_hat(u), or (t_hat(u), sigma_t(u)) using exact Bayesian Dual-Ridge variance."""
        n = len(u_perp)
        if self.weights is None or self.F_train is None or self.M_inv is None:
            mean = np.full(n, self.c0, dtype=np.float64)
            if not return_std:
                return mean
            return mean, np.full(n, self.crossing_std, dtype=np.float64)

        F_mat = self._build_features(surrogate, u_perp, axis, fit_stats=False)
        span = max(0.5, 4.0 * self.crossing_std)
        mean = np.clip(self.c0 + F_mat @ self.weights, self.c0 - span, self.c0 + span)
        if not return_std:
            return mean

        # Exact Bayesian posterior predictive variance:
        #   var(u*) = noise_var + prior_var * (||f*||^2 - k*^T M^{-1} k*)
        # Computed in chunks to keep memory O(chunk * n)
        epistemic = np.empty(n, dtype=np.float64)
        chunk = 1024
        for start in range(0, n, chunk):
            Fc = F_mat[start : start + chunk]
            k_star = Fc @ self.F_train.T  # (c, n_train)
            quad = np.einsum("ij,jk,ik->i", k_star, self.M_inv, k_star)
            self_dot = np.sum(Fc * Fc, axis=1)
            epistemic[start : start + chunk] = np.maximum(self_dot - quad, 0.0)
        total_var = self.noise_var + self.prior_var * epistemic
        std = np.clip(np.sqrt(total_var), 0.03, max(0.5, 2.0 * self.crossing_std))
        return mean, std


# ---------------------------------------------------------------------------
# 4. Stage 1 & Stage 2: Top-K Discovery, Clustering, & Ray-Bracket Anchoring
# ---------------------------------------------------------------------------

def select_dual_heap_topk(
    scores: np.ndarray,
    margins_for_bdry: np.ndarray,
    k_fail: int,
    k_bdry: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(scores)
    kf = min(k_fail, n)
    fail_idx = np.argpartition(scores, -kf)[-kf:]
    fail_idx = fail_idx[np.argsort(scores[fail_idx])[::-1]]

    dist = np.abs(margins_for_bdry).copy()
    dist[fail_idx] = np.inf
    kb = min(k_bdry, max(0, n - kf))
    if kb > 0:
        bdry_idx = np.argpartition(dist, kb - 1)[:kb]
        bdry_idx = bdry_idx[np.argsort(dist[bdry_idx])]
    else:
        bdry_idx = np.empty(0, dtype=np.int64)
    return np.concatenate([fail_idx, bdry_idx]), fail_idx, bdry_idx


def cluster_failure_modes(
    gradients: np.ndarray,
    points: np.ndarray,
    cosine_threshold: float = 0.80,
    min_cluster_frac: float = 0.12,
    max_modes: int = 4,
) -> Tuple[ModeGeometry, np.ndarray]:
    n = len(gradients)
    centers: List[np.ndarray] = []
    members: List[List[int]] = []

    for i in range(n):
        g = gradients[i]
        if np.linalg.norm(g) < 1e-8:
            continue
        if not centers:
            centers.append(g.copy())
            members.append([i])
            continue
        sims = np.array([float(np.dot(g, c)) for c in centers])
        best = int(np.argmax(sims))
        if sims[best] >= cosine_threshold or len(centers) >= max_modes:
            members[best].append(i)
            mean_g = np.mean(gradients[members[best]], axis=0)
            norm = np.linalg.norm(mean_g)
            if norm > 1e-12:
                centers[best] = mean_g / norm
        else:
            centers.append(g.copy())
            members.append([i])

    min_count = max(2, int(math.ceil(min_cluster_frac * n)))
    major = [k for k, m in enumerate(members) if len(m) >= min_count]
    if not major:
        major = [int(np.argmax([len(m) for m in members]))]

    # Merge any major cluster centers that drifted close together (cos >= 0.75)
    # so Stage 1 never creates duplicate clones of the same failure mode.
    major = sorted(major, key=lambda k: len(members[k]), reverse=True)
    merged_axes: List[np.ndarray] = []
    merged_weights: List[int] = []
    for k in major:
        c_vec = centers[k]
        w_cnt = len(members[k])
        merged = False
        for j, ma in enumerate(merged_axes):
            if float(np.dot(c_vec, ma)) >= 0.75:
                comb = merged_weights[j] * ma + w_cnt * c_vec
                cn = float(np.linalg.norm(comb))
                if cn > 1e-12:
                    merged_axes[j] = comb / cn
                merged_weights[j] += w_cnt
                merged = True
                break
        if not merged:
            merged_axes.append(c_vec.copy())
            merged_weights.append(w_cnt)

    axes = np.array(merged_axes, dtype=np.float64)
    assign = np.argmax(gradients @ axes.T, axis=1)
    final_axes, final_offsets = [], []
    for m_idx in range(len(axes)):
        sel = np.where(assign == m_idx)[0]
        if len(sel) == 0:
            continue
        a = np.mean(gradients[sel], axis=0)
        a /= max(np.linalg.norm(a), 1e-12)
        c = float(np.mean(points[sel] @ a))
        final_axes.append(a)
        final_offsets.append(c)

    geom = ModeGeometry(
        axes=np.asarray(final_axes, dtype=np.float64),
        offsets=np.asarray(final_offsets, dtype=np.float64),
    )
    assign = np.argmax(gradients @ geom.axes.T, axis=1)
    return geom, assign


def select_diverse_topk_anchors(
    points: np.ndarray,
    fail_local_count: int,
    n_anchors: int,
) -> np.ndarray:
    n = len(points)
    n_anchors = min(n_anchors, n)
    selected: List[int] = [0]
    if n_anchors >= 2 and fail_local_count < n:
        selected.append(fail_local_count)
    n_top = min(max(2, n_anchors // 4), fail_local_count)
    for idx in range(1, n_top):
        if len(selected) < n_anchors and idx not in selected:
            selected.append(idx)

    chosen_mask = np.zeros(n, dtype=bool)
    chosen_mask[selected] = True
    diff = points[:, None, :] - points[selected][None, :, :]
    min_dist2 = np.min(np.sum(diff * diff, axis=2), axis=1)
    min_dist2[chosen_mask] = -1.0

    while len(selected) < n_anchors:
        nxt = int(np.argmax(min_dist2))
        if min_dist2[nxt] < 0:
            break
        selected.append(nxt)
        chosen_mask[nxt] = True
        d2 = np.sum((points - points[nxt]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)
        min_dist2[chosen_mask] = -1.0
    return np.asarray(selected, dtype=np.int64)


class ParallelSpicePool:
    """Thread-safe parallel ngspice worker pool with exact call accounting."""

    def __init__(self, spec, scratch_dir: Path, n_workers: int, max_budget: int) -> None:
        self.n_workers = max(1, int(n_workers))
        self.workers: List[SpiceOracle] = []
        per_worker_budget = max(max_budget, 10000)
        for i in range(self.n_workers):
            wdir = scratch_dir / f"worker_{i}"
            shutil.copytree(spec.spice_dir, wdir)
            self.workers.append(SpiceOracle(replace(spec, spice_dir=wdir), per_worker_budget))

    @property
    def total_calls(self) -> int:
        return sum(w.calls for w in self.workers)

    def evaluate(self, points: np.ndarray, desc: str = "SPICE") -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        n = len(points)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        active = min(self.n_workers, n)
        chunks = np.array_split(points, active)

        def _run(item):
            oracle, pts = item
            batch = oracle.evaluate(pts, desc)
            if not batch.valid.all():
                raise RuntimeError(f"Non-finite ngspice measurement during {desc}")
            return batch.measure

        if active == 1:
            return _run((self.workers[0], chunks[0]))
        with ThreadPoolExecutor(max_workers=active) as pool:
            parts = list(pool.map(_run, zip(self.workers[:active], chunks)))
        return np.concatenate(parts, axis=0)


def ray_bracket_physical_boundary(
    axis: np.ndarray,
    t_start: float,
    spec: FailureSpec,
    spice_pool: ParallelSpicePool,
    max_rays: int = 8,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Locate physical crossing c_0 along the origin ray t * a in ~4-8 SPICE calls."""
    t_base = max(1.0, float(t_start))
    t_grid = np.array([t_base, t_base + 1.0, t_base + 2.0, t_base + 3.0], dtype=np.float64)
    x_grid = t_grid[:, None] * axis[None, :]
    y_grid = spice_pool.evaluate(x_grid, desc="Ray bracket init")
    m_grid = spec.margin(y_grid)

    all_x = [x_grid]
    all_y = [y_grid]
    all_t = list(t_grid)
    all_m = list(m_grid)

    if np.all(m_grid <= 0.0) and len(all_t) < max_rays:
        t_ext = np.array([t_base + 4.0, t_base + 5.0, t_base + 6.0, t_base + 7.5], dtype=np.float64)
        x_ext = t_ext[:, None] * axis[None, :]
        y_ext = spice_pool.evaluate(x_ext, desc="Ray bracket ext+")
        all_x.append(x_ext)
        all_y.append(y_ext)
        all_t.extend(t_ext.tolist())
        all_m.extend(spec.margin(y_ext).tolist())
    elif np.all(m_grid > 0.0) and len(all_t) < max_rays:
        t_ext = np.array(
            [max(0.0, t_base - 3.0), max(0.0, t_base - 2.0), max(0.0, t_base - 1.0), t_base - 0.5],
            dtype=np.float64,
        )
        x_ext = t_ext[:, None] * axis[None, :]
        y_ext = spice_pool.evaluate(x_ext, desc="Ray bracket ext-")
        all_x.append(x_ext)
        all_y.append(y_ext)
        all_t.extend(t_ext.tolist())
        all_m.extend(spec.margin(y_ext).tolist())

    order = np.argsort(all_t)
    ts = np.asarray(all_t, dtype=np.float64)[order]
    ms = np.asarray(all_m, dtype=np.float64)[order]

    c0 = float(ts[-1])
    for i in range(len(ts) - 1):
        if ms[i] <= 0.0 < ms[i + 1]:
            c0 = float(ts[i] - ms[i] * (ts[i + 1] - ts[i]) / (ms[i + 1] - ms[i]))
            break
    else:
        if np.all(ms <= 0.0):
            # Never crossed failure along the entire ray: keep far boundary ts[-1], NOT ts[0]!
            c0 = float(ts[-1])
        elif np.all(ms > 0.0):
            c0 = float(ts[0])
        else:
            c0 = float(ts[int(np.argmin(np.abs(ms)))])

    return c0, np.concatenate(all_x, axis=0), np.concatenate(all_y, axis=0)


def probe_candidate_mode_ray(
    axis: np.ndarray,
    c_min: float,
    spec: FailureSpec,
    spice_pool,
    max_offset_gap: float = 2.80,
) -> Tuple[bool, float, np.ndarray, np.ndarray]:
    """Verify whether a candidate missed-mode direction has a competitive physical failure.

    Uses strictly 4 parallel evaluations spanning [c_min - 0.2, c_min + max_offset_gap]
    (plus 4 inward points only if even the innermost point already fails). Allowing
    up to c_min + 2.8σ catches stealth modes whose initial surrogate direction is tilted
    up to ~50° (c*/cos(50°) ≈ 6.2σ), which closed-loop physical boundary normal feedback
    then straightens onto the true axis a*. Single-mode circuits reject in 4 calls.
    """
    a = np.asarray(axis, dtype=np.float64).reshape(-1)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    t_lo = max(1.0, float(c_min) - 0.2)
    t_hi = float(c_min) + float(max_offset_gap)
    t_grid = np.linspace(t_lo, t_hi, 4, dtype=np.float64)
    x_grid = t_grid[:, None] * a[None, :]
    y_grid = spice_pool.evaluate(x_grid, desc="Mode-discovery ray")
    m_grid = spec.margin(y_grid)

    if np.all(m_grid <= 0.0):
        return False, t_hi + 1.0, x_grid, y_grid

    all_x = [x_grid]
    all_y = [y_grid]
    all_t = list(t_grid)
    all_m = list(m_grid)
    if m_grid[0] > 0.0 and t_lo > 0.5:
        t_in = np.linspace(max(0.0, t_lo - 2.5), max(0.25, t_lo - 0.4), 4, dtype=np.float64)
        x_in = t_in[:, None] * a[None, :]
        y_in = spice_pool.evaluate(x_in, desc="Mode-discovery inward")
        all_x.append(x_in)
        all_y.append(y_in)
        all_t.extend(t_in.tolist())
        all_m.extend(spec.margin(y_in).tolist())

    order = np.argsort(all_t)
    ts = np.asarray(all_t, dtype=np.float64)[order]
    ms = np.asarray(all_m, dtype=np.float64)[order]
    c_new = float(ts[0])
    for i in range(len(ts) - 1):
        if ms[i] <= 0.0 < ms[i + 1]:
            c_new = float(ts[i] - ms[i] * (ts[i + 1] - ts[i]) / (ms[i + 1] - ms[i]))
            break
    found = c_new <= t_hi + 0.05
    return found, c_new, np.concatenate(all_x, axis=0), np.concatenate(all_y, axis=0)


def estimate_physical_boundary_normal(
    u_all: np.ndarray,
    t_all: np.ndarray,
    a_cur: np.ndarray,
    existing_axes: Optional[np.ndarray] = None,
    max_rot_deg: float = 12.0,
    min_r2: float = 0.15,
    damping: float = 0.65,
) -> Tuple[Optional[np.ndarray], float, float]:
    """Estimate exact physical boundary normal a_phys = (a_cur - w_u) / ||a_cur - w_u||
    via closed-form LOO-CV Dual-Ridge regression of linear tilt t*(u) - c0 ≈ w_u^T u.
    """
    n = len(t_all)
    if n < 16:
        return None, 0.0, 0.0
    y_tilt = t_all - float(np.mean(t_all))
    var_yt = float(np.var(y_tilt))
    if var_yt <= 1e-6:
        return None, 0.0, 0.0

    K_u = u_all @ u_all.T
    avg_diag = max(float(np.mean(np.diag(K_u))), 1.0)
    eye_u = np.eye(n, dtype=np.float64)
    best_u_mse = float("inf")
    best_u_alpha = None
    for lam_frac in (0.1, 0.5, 2.0, 8.0):
        lam_u = avg_diag * lam_frac
        try:
            Mi = np.linalg.inv(K_u + lam_u * eye_u)
        except np.linalg.LinAlgError:
            continue
        al = Mi @ y_tilt
        le = al / np.maximum(np.diag(Mi), 1e-12)
        mse_u = float(np.mean(le * le))
        if mse_u < best_u_mse:
            best_u_mse = mse_u
            best_u_alpha = al
    if best_u_alpha is None:
        return None, 0.0, 0.0

    r2_u = float(1.0 - best_u_mse / var_yt)
    if r2_u <= min_r2:
        return None, 0.0, r2_u

    w_u = u_all.T @ best_u_alpha
    step_scale = float(damping * min(max(r2_u, 0.0), 1.0)) if damping < 1.0 else 1.0
    a_phys = a_cur - step_scale * w_u
    a_phys /= max(float(np.linalg.norm(a_phys)), 1e-12)
    cos_p = float(np.clip(np.dot(a_cur, a_phys), -1.0, 1.0))
    ang_p = math.degrees(math.acos(cos_p))
    if ang_p > max_rot_deg:
        tang = a_phys - cos_p * a_cur
        tang /= max(float(np.linalg.norm(tang)), 1e-12)
        rad = math.radians(max_rot_deg)
        a_phys = math.cos(rad) * a_cur + math.sin(rad) * tang
        ang_p = float(max_rot_deg)

    if existing_axes is not None and len(existing_axes) > 0:
        if float(np.max(existing_axes @ a_phys)) >= 0.70:
            return None, 0.0, r2_u

    if ang_p <= 0.1:
        return None, 0.0, r2_u
    return a_phys, ang_p, r2_u


def discover_missed_mode(
    surrogate,
    geom: ModeGeometry,
    pool_x: np.ndarray,
    pool_margin0: np.ndarray,
    spec: FailureSpec,
    spice_pool,
    rng: np.random.Generator,
    uncovered_rho: float = 0.25,
    max_cos: float = 0.55,
    n_target: int = 8192,
) -> Optional[Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, str]]:
    """Unified iterative uncovered-region Top-K mode discovery (zero geometry special cases).

    Masks out the positive tails of all already-discovered modes via the single geometric
    complement U = {x ~ N(0, I) : max_m (a_m^T x) <= rho}, which uniformly retains opposing
    (-a_m), orthogonal, and oblique uncovered modes without out-of-distribution norm scaling.
    Reuses the exact same HOIST Top-K gradient clustering inside U and verifies candidate
    directions physically with a 4-point ray probe.
    """
    A = geom.axes
    c_min = float(np.min(geom.offsets))

    # Collect standard-Gaussian points inside the uncovered region U = {max(x @ A^T) <= rho}
    keep0 = np.max(pool_x @ A.T, axis=1) <= float(uncovered_rho)
    u_x_list = [pool_x[keep0]]
    u_m_list = [pool_margin0[keep0]]
    n_have = int(np.sum(keep0))

    for _ in range(12):
        if n_have >= n_target:
            break
        z_chunk = rng.normal(size=(8192, surrogate.dim))
        k_chunk = np.max(z_chunk @ A.T, axis=1) <= float(uncovered_rho)
        if np.any(k_chunk):
            zc_keep = z_chunk[k_chunk]
            _, pn = surrogate.encode_raw(zc_keep, batch_size=1024)
            mc = spec.sign * (pn.double().numpy() - surrogate.threshold_norm)
            u_x_list.append(zc_keep)
            u_m_list.append(mc)
            n_have += len(zc_keep)

    if n_have < 64:
        return None

    u_x = np.concatenate(u_x_list, axis=0)[: max(n_target, len(u_x_list[0]))]
    u_m = np.concatenate(u_m_list, axis=0)[: len(u_x)]

    # Exact same HOIST Top-K gradient extraction inside U
    k_scan = min(64, len(u_x))
    top_loc = np.argpartition(u_m, -k_scan)[-k_scan:]
    top_loc = top_loc[np.argsort(u_m[top_loc])[::-1]]
    cand_x = u_x[top_loc]
    cand_g = surrogate.failure_gradients(cand_x)

    distinct = np.max(cand_g @ A.T, axis=1) < float(max_cos)
    if int(np.sum(distinct)) < 3:
        return None

    sub_g = cand_g[distinct]
    sub_x = cand_x[distinct]
    sub_geom, sub_assign = cluster_failure_modes(
        sub_g, sub_x, cosine_threshold=0.50, min_cluster_frac=0.12, max_modes=3
    )

    # Verify candidate clusters physically in descending order of cluster support
    order = sorted(
        range(sub_geom.num_modes),
        key=lambda cm: int(np.sum(sub_assign == cm)),
        reverse=True,
    )
    for cm in order:
        a_cand = sub_geom.axes[cm]
        if float(np.max(A @ a_cand)) >= max_cos:
            continue
        found, c_new, ray_x, ray_y = probe_candidate_mode_ray(a_cand, c_min, spec, spice_pool)
        if found:
            cm_x = sub_x[sub_assign == cm]
            return a_cand, c_new, ray_x, ray_y, (cm_x if len(cm_x) else sub_x), "uncovered_topk_grad"

    return None


# ---------------------------------------------------------------------------
# 5. End-to-End Unified HOIST-BCDIS Engine
# ---------------------------------------------------------------------------

def run_bcdis_core(
    case_name: str,
    surrogate,
    spec: FailureSpec,
    spice_pool,
    out_dir: Path,
    historical_training_calls: int = 0,
    seed: int = 46,
    pool_size: int = 16384,
    pool_scale: float = 1.0,
    k_fail: int = 64,
    k_bdry: int = 64,
    n_anchor_lines: int = 10,
    batch_pairs: int = 8,
    max_batches: int = 32,
    min_pairs: int = 16,
    target_fom: float = 0.1,
    consecutive_ok: int = 2,
    n_cheap_pairs: int = 2048,
    corr_samples: int = 2,
    use_outer_cv: bool = True,
    use_sharp_control: bool = True,
    refresh_axis: bool = True,
    disable_residual_head: bool = False,
    fixed_probe_delta: Optional[float] = None,
    use_mis_correction: bool = True,
    enable_mode_discovery: bool = True,
    use_voronoi: bool = True,
    max_modes: int = 4,
    blind_init_axis: bool = False,
    max_total_spice: Optional[int] = None,
    workers: int = 4,
    device: str = "cpu",
    timer: Optional[TimingTracker] = None,
) -> Dict:
    """Core unified HOIST-BCDIS engine accepting any surrogate + physical/analytical oracle."""
    if timer is None:
        timer = TimingTracker()
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    # Dedicated independent RNG streams guarantee Common Random Numbers (CRN)
    # across ablations (e.g., outer-CV cheap draws never desync batch lines).
    rng_cheap = np.random.default_rng(seed + 100003)
    rng_lines = np.random.default_rng(seed + 200009)
    rng_mis = np.random.default_rng(seed + 300017)

    # ---- Stage 1: Dual-Heap Large Top-K Discovery (0 SPICE) ----
    t0 = time.perf_counter()
    pool_x = (rng.normal(size=(pool_size, surrogate.dim)) * pool_scale).astype(np.float64)
    _, pool_pred_norm = surrogate.encode_raw(pool_x, batch_size=1024)
    pool_margin0 = spec.sign * (pool_pred_norm.double().numpy() - surrogate.threshold_norm)

    if blind_init_axis:
        # Ablation: discard HOIST Top-K, use random nominal-pool samples instead
        rand_idx = rng.choice(pool_size, size=min(k_fail + k_bdry, pool_size), replace=False)
        topk_union = rand_idx
        topk_fail = rand_idx[: min(k_fail, len(rand_idx))]
    else:
        topk_union, topk_fail, _ = select_dual_heap_topk(
            pool_margin0, pool_margin0, k_fail=k_fail, k_bdry=k_bdry
        )
    topk_x = pool_x[topk_union]
    topk_grads = surrogate.failure_gradients(topk_x)
    geom, topk_assign = cluster_failure_modes(topk_grads, topk_x, max_modes=max_modes)
    geom.use_voronoi = bool(use_voronoi)
    initial_num_modes = geom.num_modes
    initial_topk_set = set(topk_union.tolist())
    # Cache gradients of pool indices we've already differentiated
    grad_cache: Dict[int, np.ndarray] = {
        int(idx): topk_grads[i] for i, idx in enumerate(topk_union)
    }
    # Use a fixed subset of pool (top 2048 candidates by raw HOIST) for fast Top-K refresh
    refresh_pool_k = min(2048, pool_size)
    refresh_pool_idx = np.argpartition(pool_margin0, -refresh_pool_k)[-refresh_pool_k:]
    refresh_pool_x = pool_x[refresh_pool_idx]
    timer.add("topk_discovery_s", time.perf_counter() - t0)

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Stage 2: Unified Physical MPP Geometry Calibration & Uncovered-Region Mode Discovery ----
    heads: List[UnifiedBoundaryResidualHead] = []
    proposals: List[AxialSplineProposal] = []
    mode_cross_x: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    mode_phys_x: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    mode_phys_hit: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    anchor_summary_modes: List[Dict] = []
    discovered_modes_log: List[Dict] = []

    def _calibrate_mode_anchors(
        m_idx: int,
        a_m: np.ndarray,
        cand_x_mode: np.ndarray,
        n_fail_first: int,
        c0_ray_override: Optional[Tuple[float, np.ndarray, np.ndarray]] = None,
    ) -> Tuple[UnifiedBoundaryResidualHead, AxialSplineProposal, Dict]:
        a_cur = np.asarray(a_m, dtype=np.float64).copy()
        a_cur /= max(float(np.linalg.norm(a_cur)), 1e-12)

        if len(cand_x_mode) > 0:
            loc_sel = select_diverse_topk_anchors(cand_x_mode, n_fail_first, n_anchor_lines)
            anc_x_raw = cand_x_mode[loc_sel]
        else:
            anc_x_raw = rng.normal(size=(n_anchor_lines, surrogate.dim))
        if len(anc_x_raw) < n_anchor_lines:
            extra = rng.normal(size=(n_anchor_lines - len(anc_x_raw), surrogate.dim))
            anc_x_raw = np.vstack([anc_x_raw, extra])
        anc_u = anc_x_raw - (anc_x_raw @ a_cur)[:, None] * a_cur[None, :]

        t_a0 = time.perf_counter()
        if c0_ray_override is not None:
            c0_ray, ray_x, ray_y = c0_ray_override
        else:
            c0_ray, ray_x, ray_y = ray_bracket_physical_boundary(
                a_cur, float(geom.offsets[m_idx]), spec, spice_pool
            )
        step0 = 0.35
        probes_anc = np.stack(
            [anc_u + (c0_ray - step0) * a_cur[None, :], anc_u + (c0_ray + step0) * a_cur[None, :]],
            axis=1,
        ).reshape(-1, surrogate.dim)
        y_anc = spice_pool.evaluate(probes_anc, desc=f"M{m_idx} Top-K anchor lines").reshape(-1, 2)
        timer.add("spice_anchor_s", time.perf_counter() - t_a0)

        t_f0 = time.perf_counter()
        r_anc = spec.margin(y_anc)
        slope_anc = (r_anc[:, 1] - r_anc[:, 0]) / (2.0 * step0)
        valid_anc = slope_anc > 0.0
        cr_anc = np.full(len(anc_u), c0_ray, dtype=np.float64)
        cr_anc[valid_anc] = np.clip(
            c0_ray - r_anc[valid_anc].mean(axis=1) / slope_anc[valid_anc],
            c0_ray - 3.0 * step0,
            c0_ray + 3.0 * step0,
        )
        c0_cur = float(c0_ray)
        std_cur = float(max(np.std(cr_anc, ddof=1) if len(cr_anc) > 1 else 0.20, 0.08))
        brk_rate = float(np.mean((r_anc[:, 0] > 0.0) != (r_anc[:, 1] > 0.0)))

        phys_x_chunks = [ray_x, probes_anc]
        phys_y_chunks = [ray_y, y_anc.reshape(-1)]
        cross_x_chunks = [anc_u + cr_anc[:, None] * a_cur[None, :]]

        # Textbook Subspace HL-RF MPP Calibration: if initial physical crossings show
        # significant axis tilt (std > 0.35σ or low bracket rate), descend the physical
        # reliability index c0(a) toward the Most Probable Failure Point using minimum-norm
        # randomized directional derivatives right on the active physical boundary x0 = c0*a.
        mpp_iters = 0
        mpp_total_rot_deg = 0.0
        other_axes = (
            np.delete(geom.axes, m_idx, axis=0) if geom.num_modes > 1 else None
        )
        if refresh_axis and (std_cur > 0.35 or brk_rate < 0.60):
            eps_fd = 0.20
            m_dirs = 12
            for _ in range(12):
                t_m0 = time.perf_counter()
                x0 = c0_cur * a_cur
                z_cal = rng.normal(size=(m_dirs, surrogate.dim))
                U_cal = z_cal - (z_cal @ a_cur)[:, None] * a_cur[None, :]
                pts_pos = x0[None, :] + eps_fd * U_cal
                pts_neg = x0[None, :] - eps_fd * U_cal
                pts_ax = np.vstack([x0 + eps_fd * a_cur, x0 - eps_fd * a_cur])
                pts_all = np.vstack([pts_ax, pts_pos, pts_neg])
                y_fd = spice_pool.evaluate(pts_all, desc=f"M{m_idx} HL-RF MPP grad")
                timer.add("spice_anchor_s", time.perf_counter() - t_m0)
                phys_x_chunks.append(pts_all)
                phys_y_chunks.append(y_fd)

                r_fd = spec.margin(y_fd)
                g_par = float((r_fd[0] - r_fd[1]) / (2.0 * eps_fd))
                if g_par <= 1e-8:
                    break
                r_pos = r_fd[2 : 2 + m_dirs]
                r_neg = r_fd[2 + m_dirs :]
                d_perp_vals = (r_pos - r_neg) / (2.0 * eps_fd)

                K_cal = U_cal @ U_cal.T
                reg_cal = 0.05 * max(float(np.mean(np.diag(K_cal))), 1.0)
                try:
                    alpha_g = np.linalg.solve(K_cal + reg_cal * np.eye(m_dirs), d_perp_vals)
                except np.linalg.LinAlgError:
                    break
                g_perp = U_cal.T @ alpha_g
                g_full = g_par * a_cur + g_perp
                gn = float(np.linalg.norm(g_full))
                if gn <= 1e-12:
                    break
                a_try = g_full / gn
                ang_try = math.degrees(math.acos(float(np.clip(np.dot(a_cur, a_try), -1.0, 1.0))))
                if ang_try < 1.5:
                    break

                t_r0 = time.perf_counter()
                c0_try, rx_try, ry_try = ray_bracket_physical_boundary(
                    a_try, max(1.0, c0_cur - 2.0), spec, spice_pool
                )
                timer.add("spice_anchor_s", time.perf_counter() - t_r0)
                phys_x_chunks.append(rx_try)
                phys_y_chunks.append(ry_try)
                if c0_try < c0_cur - 0.02:
                    a_cur = a_try
                    c0_cur = float(c0_try)
                    mpp_iters += 1
                    mpp_total_rot_deg += float(ang_try)
                else:
                    # Standard iHL-RF half-step damping fallback on curved surfaces
                    a_half = a_cur + a_try
                    hn = float(np.linalg.norm(a_half))
                    if hn <= 1e-12:
                        break
                    a_half = a_half / hn
                    ang_half = math.degrees(math.acos(float(np.clip(np.dot(a_cur, a_half), -1.0, 1.0))))
                    t_rh = time.perf_counter()
                    c0_half, rx_h, ry_h = ray_bracket_physical_boundary(
                        a_half, max(1.0, c0_cur - 2.0), spec, spice_pool
                    )
                    timer.add("spice_anchor_s", time.perf_counter() - t_rh)
                    phys_x_chunks.append(rx_h)
                    phys_y_chunks.append(ry_h)
                    if c0_half < c0_cur - 0.02:
                        a_cur = a_half
                        c0_cur = float(c0_half)
                        mpp_iters += 1
                        mpp_total_rot_deg += float(ang_half)
                    else:
                        break

            # Re-anchor clean physical crossings around the converged MPP axis a_cur
            if mpp_iters > 0:
                t_a1 = time.perf_counter()
                anc_u = anc_x_raw - (anc_x_raw @ a_cur)[:, None] * a_cur[None, :]
                probes_anc2 = np.stack(
                    [anc_u + (c0_cur - step0) * a_cur[None, :], anc_u + (c0_cur + step0) * a_cur[None, :]],
                    axis=1,
                ).reshape(-1, surrogate.dim)
                y_anc2 = spice_pool.evaluate(probes_anc2, desc=f"M{m_idx} MPP anchor lines").reshape(-1, 2)
                timer.add("spice_anchor_s", time.perf_counter() - t_a1)
                r_anc2 = spec.margin(y_anc2)
                sl_anc2 = (r_anc2[:, 1] - r_anc2[:, 0]) / (2.0 * step0)
                val_anc2 = sl_anc2 > 0.0
                cr_anc2 = np.full(len(anc_u), c0_cur, dtype=np.float64)
                cr_anc2[val_anc2] = np.clip(
                    c0_cur - r_anc2[val_anc2].mean(axis=1) / sl_anc2[val_anc2],
                    c0_cur - 3.0 * step0,
                    c0_cur + 3.0 * step0,
                )
                brk_rate = float(np.mean((r_anc2[:, 0] > 0.0) != (r_anc2[:, 1] > 0.0)))
                phys_x_chunks.append(probes_anc2)
                phys_y_chunks.append(y_anc2.reshape(-1))
                cross_x_chunks = [anc_u + cr_anc2[:, None] * a_cur[None, :]]

        geom.axes[m_idx] = a_cur
        all_cross_x = np.concatenate(cross_x_chunks, axis=0)
        all_cross_t = all_cross_x @ a_cur
        all_cross_u = all_cross_x - all_cross_t[:, None] * a_cur[None, :]
        c0_init = float(c0_cur if mpp_iters > 0 else np.mean(all_cross_t))
        std_init = float(max(np.std(all_cross_t, ddof=1) if len(all_cross_t) > 1 else 0.20, 0.08))
        geom.offsets[m_idx] = c0_init

        all_anc_x = np.concatenate(phys_x_chunks, axis=0)
        all_anc_y = np.concatenate(phys_y_chunks, axis=0)
        mode_phys_x[m_idx].append(all_anc_x)
        mode_phys_hit[m_idx].append(spec.is_failure(all_anc_y))
        mode_cross_x[m_idx].append(all_cross_x)

        head = UnifiedBoundaryResidualHead(c0=c0_init, crossing_std=std_init)
        if not disable_residual_head:
            head.fit(surrogate, all_cross_u, all_cross_t, a_cur)

        prop = AxialSplineProposal(shift=c0_init)
        slope_init = min(1.0 / max(std_init, 0.08), 15.0)
        if not prop.fit_from_probit(intercept=-c0_init * slope_init, slope=slope_init):
            prop.fit_from_probit(intercept=-c0_init * 4.0, slope=4.0)
        assert prop.check_invertibility() < 1e-8

        info = dict(
            mode=m_idx,
            c0_ray=round(c0_cur, 4),
            c0_init=round(c0_init, 4),
            std_init=round(std_init, 4),
            anchor_bracket_rate=brk_rate,
            mpp_iters=mpp_iters,
            mpp_rot_deg=round(mpp_total_rot_deg, 2),
        )
        timer.add("feedback_update_s", time.perf_counter() - t_f0)
        return head, prop, info

    for m_idx in range(geom.num_modes):
        a_m = geom.axes[m_idx]
        mode_mask = np.where(topk_assign == m_idx)[0]
        mode_fail_cnt = int(np.sum(mode_mask < len(topk_fail)))
        head, prop, info = _calibrate_mode_anchors(m_idx, a_m, topk_x[mode_mask], mode_fail_cnt)
        heads.append(head)
        proposals.append(prop)
        anchor_summary_modes.append(info)

    # Prune any spurious initial surrogate cluster that had zero physical failures along its ray
    if geom.num_modes > 1:
        keep_ids = [
            m for m in range(geom.num_modes)
            if any(bool(np.any(h)) for h in mode_phys_hit[m])
        ]
        if keep_ids and len(keep_ids) < geom.num_modes:
            geom.axes = geom.axes[keep_ids]
            geom.offsets = geom.offsets[keep_ids]
            heads = [heads[m] for m in keep_ids]
            proposals = [proposals[m] for m in keep_ids]
            mode_cross_x = [mode_cross_x[m] for m in keep_ids]
            mode_phys_x = [mode_phys_x[m] for m in keep_ids]
            mode_phys_hit = [mode_phys_hit[m] for m in keep_ids]
            anchor_summary_modes = [anchor_summary_modes[m] for m in keep_ids]
            for new_i, inf in enumerate(anchor_summary_modes):
                inf["mode"] = new_i

    # Merge any calibrated modes that converged to the same physical MPP axis (cos > 0.85)
    if geom.num_modes > 1:
        order_m = sorted(range(geom.num_modes), key=lambda m: float(geom.offsets[m]))
        dedup_ids: List[int] = []
        for m in order_m:
            if not dedup_ids or all(float(np.dot(geom.axes[m], geom.axes[k])) <= 0.85 for k in dedup_ids):
                dedup_ids.append(m)
        if len(dedup_ids) < geom.num_modes:
            geom.axes = geom.axes[dedup_ids]
            geom.offsets = geom.offsets[dedup_ids]
            heads = [heads[m] for m in dedup_ids]
            proposals = [proposals[m] for m in dedup_ids]
            mode_cross_x = [mode_cross_x[m] for m in dedup_ids]
            mode_phys_x = [mode_phys_x[m] for m in dedup_ids]
            mode_phys_hit = [mode_phys_hit[m] for m in dedup_ids]
            anchor_summary_modes = [anchor_summary_modes[m] for m in dedup_ids]
            for new_i, inf in enumerate(anchor_summary_modes):
                inf["mode"] = new_i

    # Complete uncovered-region mode discovery & Stage-2 MPP calibration BEFORE Stage 3 IS
    while enable_mode_discovery and (geom.num_modes < max_modes):
        t_md0 = time.perf_counter()
        found_pack = discover_missed_mode(
            surrogate=surrogate,
            geom=geom,
            pool_x=pool_x,
            pool_margin0=pool_margin0,
            spec=spec,
            spice_pool=spice_pool,
            rng=rng,
        )
        timer.add("feedback_update_s", time.perf_counter() - t_md0)
        if found_pack is None:
            break
        a_new, c_ray_new, ray_x_new, ray_y_new, anc_pool_new, trig_src = found_pack
        new_m_idx = geom.add_mode(a_new, c_ray_new)
        mode_cross_x.append([])
        mode_phys_x.append([])
        mode_phys_hit.append([])
        new_head, new_prop, new_anc_info = _calibrate_mode_anchors(
            new_m_idx,
            geom.axes[new_m_idx],
            anc_pool_new,
            len(anc_pool_new),
            c0_ray_override=(c_ray_new, ray_x_new, ray_y_new),
        )
        heads.append(new_head)
        proposals.append(new_prop)
        anchor_summary_modes.append(new_anc_info)
        spawn_info = dict(
            stage="stage2_calibration",
            new_mode_idx=new_m_idx,
            trigger=trig_src,
            c0_ray_before_mpp=round(c_ray_new, 4),
            c0_init=new_anc_info["c0_init"],
            mpp_iters=new_anc_info["mpp_iters"],
            mpp_rot_deg=new_anc_info["mpp_rot_deg"],
            max_cos_to_prev=round(float(np.max(geom.axes[:-1] @ geom.axes[new_m_idx])), 4),
        )
        discovered_modes_log.append(spawn_info)
        print(
            f"[HOIST-BCDIS][{case_name}][ModeDiscovery] DISCOVERED Mode {new_m_idx} "
            f"(trigger={trig_src}, c0_ray={c_ray_new:.3f} -> c0_mpp={new_anc_info['c0_init']:.3f}, "
            f"mpp_rot={new_anc_info['mpp_rot_deg']:.1f}deg, max_cos={spawn_info['max_cos_to_prev']:+.3f}) "
            f"-> active modes={geom.num_modes}",
            flush=True,
        )

    anchor_calls = spice_pool.total_calls
    print(
        f"[HOIST-BCDIS][{case_name}][Anchor] initial_modes={initial_num_modes} -> active_modes={geom.num_modes} "
        f"stage2_spice={anchor_calls} c0={anchor_summary_modes[0]['c0_init']:.4f} "
        f"std={anchor_summary_modes[0]['std_init']:.4f} brk={anchor_summary_modes[0]['anchor_bracket_rate']:.1%}",
        flush=True,
    )

    # ---- Stage 3: Pure Unbiased Voronoi Multi-Mode BC-DIS ----
    beta_per_mode = [0.0 for _ in range(geom.num_modes)]
    mode_batch_pairs: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    mode_batch_mu_var: List[List[float]] = [[] for _ in range(geom.num_modes)]
    mode_batch_beta: List[List[float]] = [[] for _ in range(geom.num_modes)]
    mode_hist_phys_pair: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    mode_hist_surr_pair: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    # Zero-SPICE False-Negative recovery & probability-mass decomposition trackers
    mode_hist_miss_pair: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    mode_hist_hit_pair: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    mode_hist_mis_only_miss_pair: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    mode_hist_mis_only_total_pair: List[List[np.ndarray]] = [[] for _ in range(geom.num_modes)]
    fn_counts = dict(
        all_spice_n=0,
        all_spice_fail=0,
        all_base_tp=0,
        all_base_fn=0,
        all_base_fp=0,
        all_base_tn=0,
        mis_n=0,
        mis_fail=0,
        mis_base_tp=0,
        mis_base_fn=0,
        mis_head_pre_tp=0,
        mis_head_ucb_tp=0,
    )
    last_promoted_idx = np.array([], dtype=np.int64)
    last_demoted_idx = np.array([], dtype=np.int64)
    mode_discovery_done = True

    batch_logs: List[Dict] = []
    all_records_per_batch: List[Dict] = []
    stable_count = 0
    status = "budget_exhausted"
    epoch_start_batch = 1

    for b in range(1, max_batches + 1):
        batch_record = dict(batch=b, num_modes=geom.num_modes, modes=[])

        for m_idx in range(geom.num_modes):
            a_m = geom.axes[m_idx].copy()
            a_m /= np.linalg.norm(a_m)
            prop = proposals[m_idx]
            head = heads[m_idx]
            beta_m = beta_per_mode[m_idx] if (use_outer_cv and head.weights is not None) else 0.0

            # (A) Frozen single-pass HOIST outer CV baseline mu_surr (0 SPICE)
            t0 = time.perf_counter()
            if beta_m > 0.0:
                z_c = rng_cheap.normal(size=(n_cheap_pairs, surrogate.dim))
                u_c = z_c - (z_c @ a_m)[:, None] * a_m[None, :]
                u_c_ant = np.stack([u_c, -u_c], axis=1).reshape(-1, surrogate.dim)
                t_c = head.predict(surrogate, u_c_ant, a_m, return_std=False)
                t_low_c = geom.voronoi_lower_bound(m_idx, u_c_ant)
                g_c_pairs = ndtr(-np.maximum(t_c, t_low_c)).reshape(-1, 2).mean(axis=1)
                mu_surr = float(np.mean(g_c_pairs))
                var_mu_surr = float(np.var(g_c_pairs, ddof=1) / len(g_c_pairs))
            else:
                mu_surr = 0.0
                var_mu_surr = 0.0

            # (B) Draw batch antithetic orthogonal line pairs (U, -U)
            z_b = rng_lines.normal(size=(batch_pairs, surrogate.dim))
            u_b = z_b - (z_b @ a_m)[:, None] * a_m[None, :]
            u_lines = np.stack([u_b, -u_b], axis=1).reshape(-1, surrogate.dim)
            n_lines = len(u_lines)
            t_low = geom.voronoi_lower_bound(m_idx, u_lines)

            # Single-pass UnifiedBoundaryResidualHead navigation + per-line uncertainty!
            t_pred, sigma_t = head.predict(surrogate, u_lines, a_m, return_std=True)
            g_surr = ndtr(-np.maximum(t_pred, t_low))
            if fixed_probe_delta is not None:
                delta = np.full(n_lines, float(fixed_probe_delta), dtype=np.float64)
            else:
                delta = np.clip(2.2 * sigma_t, 0.10, 0.50)
            timer.add("surrogate_nav_cv_s", time.perf_counter() - t0)

            # (C) Per-line Uncertainty-Scaled Adaptive 2-Point Bracketing Probes
            t_p1 = t_pred.copy()
            x_p1 = u_lines + t_p1[:, None] * a_m[None, :]
            t0 = time.perf_counter()
            y_p1 = spice_pool.evaluate(x_p1, desc=f"B{b}M{m_idx} probe1")
            timer.add("spice_line_probe_s", time.perf_counter() - t0)
            r1 = spec.margin(y_p1)

            step_dir = np.where(r1 > 0.0, -1.0, 1.0)
            t_p2 = np.clip(t_p1 + step_dir * delta, -8.0, 10.0)
            x_p2 = u_lines + t_p2[:, None] * a_m[None, :]
            t0 = time.perf_counter()
            y_p2 = spice_pool.evaluate(x_p2, desc=f"B{b}M{m_idx} probe2")
            timer.add("spice_line_probe_s", time.perf_counter() - t0)
            r2 = spec.margin(y_p2)

            dt_probe = t_p2 - t_p1
            phys_slope = (r2 - r1) / np.where(np.abs(dt_probe) > 1e-8, dt_probe, 1.0)
            valid_phys = (np.abs(dt_probe) > 1e-8) & (phys_slope > 0.0)
            crossing = t_p1.copy()
            lo_clip = np.minimum(t_p1, t_p2) - 2.5 * delta
            hi_clip = np.maximum(t_p1, t_p2) + 2.5 * delta
            crossing[valid_phys] = np.clip(
                t_p1[valid_phys] - r1[valid_phys] / phys_slope[valid_phys],
                lo_clip[valid_phys],
                hi_clip[valid_phys],
            )
            bracketed = (r1 > 0.0) != (r2 > 0.0)
            bracket_rate = float(np.mean(bracketed))

            # (D) Exact Sharp-Step Control Variate + Bounded-Weight MIS Correction
            sigma_loc = np.where(
                bracketed,
                np.clip(0.5 * np.abs(dt_probe), 0.04, 0.25),
                np.clip(np.abs(dt_probe), 0.10, 0.35),
            )
            if use_sharp_control:
                g_phys = ndtr(-np.maximum(crossing, t_low))
            else:
                soft = sigma_loc / 4.0
                g_phys = ndtr(-np.maximum(crossing, t_low) / np.hypot(1.0, soft))

            if use_mis_correction:
                if corr_samples == 2:
                    t_broad = prop.sample(n_lines, rng_mis)
                    t_local = crossing + sigma_loc * rng_mis.normal(size=n_lines)
                    t_eval = np.stack([t_broad, t_local], axis=1)
                elif corr_samples == 1:
                    use_local = rng_mis.random(size=n_lines) >= 0.5
                    t_broad = prop.sample(n_lines, rng_mis)
                    t_local = crossing + sigma_loc * rng_mis.normal(size=n_lines)
                    t_eval = np.where(use_local, t_local, t_broad)[:, None]
                else:
                    raise ValueError("corr_samples must be 1 or 2")

                x_eval = (u_lines[:, None, :] + t_eval[:, :, None] * a_m[None, None, :]).reshape(-1, surrogate.dim)
                t0 = time.perf_counter()
                y_eval = spice_pool.evaluate(x_eval, desc=f"B{b}M{m_idx} MIS").reshape(n_lines, corr_samples)
                timer.add("spice_line_mis_s", time.perf_counter() - t0)

                broad_log_ratio = prop.axial_log_ratio(t_eval)
                local_log_ratio = -np.log(sigma_loc[:, None]) + 0.5 * (
                    t_eval * t_eval - ((t_eval - crossing[:, None]) / sigma_loc[:, None]) ** 2
                )
                weights = np.exp(math.log(2.0) - np.logaddexp(broad_log_ratio, local_log_ratio))
                assert np.isfinite(weights).all() and float(weights.max()) <= 20.001

                in_cell = t_eval >= t_low[:, None]
                truth_hit = spec.is_failure(y_eval) & in_cell
                if use_sharp_control:
                    ctrl_val = ((t_eval > crossing[:, None]) & in_cell).astype(np.float64)
                else:
                    soft = sigma_loc / 4.0
                    ctrl_val = ndtr((t_eval - crossing[:, None]) / soft[:, None]) * in_cell.astype(np.float64)

                inner_res = np.mean(weights * (truth_hit.astype(np.float64) - ctrl_val), axis=1)
                all_x_m = np.concatenate([x_p1, x_p2, x_eval], axis=0)
                all_y_m = np.concatenate([y_p1, y_p2, y_eval.reshape(-1)], axis=0)
                mis_mismatch_rate = float(np.mean(truth_hit != (ctrl_val > 0.5)))
            else:
                inner_res = np.zeros(n_lines, dtype=np.float64)
                all_x_m = np.concatenate([x_p1, x_p2], axis=0)
                all_y_m = np.concatenate([y_p1, y_p2], axis=0)
                mis_mismatch_rate = 0.0

            line_phys = g_phys + inner_res
            pair_phys = line_phys.reshape(-1, 2).mean(axis=1)
            pair_surr = g_surr.reshape(-1, 2).mean(axis=1)
            pair_est = beta_m * mu_surr + (pair_phys - beta_m * pair_surr)

            mode_batch_pairs[m_idx].append(pair_est)
            mode_batch_mu_var[m_idx].append(var_mu_surr)
            mode_batch_beta[m_idx].append(beta_m)
            mode_hist_phys_pair[m_idx].append(pair_phys)
            mode_hist_surr_pair[m_idx].append(pair_surr)

            # Store full d-dim physical crossing points & all SPICE points for closed-loop update
            mode_cross_x[m_idx].append(u_lines + crossing[:, None] * a_m[None, :])
            mode_phys_x[m_idx].append(all_x_m)
            mode_phys_hit[m_idx].append(spec.is_failure(all_y_m))

            # ---- Zero-SPICE False-Negative Recovery & P_miss Decomposition ----
            t_fn0 = time.perf_counter()
            _, all_base_norm = surrogate.encode_raw(all_x_m, batch_size=1024)
            all_base_fail = (spec.sign * (all_base_norm.double().numpy() - surrogate.threshold_norm)) > 0.0
            all_spice_fail = spec.is_failure(all_y_m)
            fn_counts["all_spice_n"] += int(len(all_spice_fail))
            fn_counts["all_spice_fail"] += int(np.sum(all_spice_fail))
            fn_counts["all_base_tp"] += int(np.sum(all_spice_fail & all_base_fail))
            fn_counts["all_base_fn"] += int(np.sum(all_spice_fail & (~all_base_fail)))
            fn_counts["all_base_fp"] += int(np.sum((~all_spice_fail) & all_base_fail))
            fn_counts["all_base_tn"] += int(np.sum((~all_spice_fail) & (~all_base_fail)))

            t_eff = np.maximum(crossing, t_low)
            n_q = 16
            q_frac = (np.arange(n_q, dtype=np.float64) + 0.5) / n_q
            tail_mass = np.clip(ndtr(-t_eff), 1e-300, 1.0 - 1e-15)
            v_grid = np.clip(tail_mass[:, None] * q_frac[None, :], 1e-300, 1.0 - 1e-15)
            t_grid = -ndtri(v_grid)
            x_grid = (u_lines[:, None, :] + t_grid[:, :, None] * a_m[None, None, :]).reshape(-1, surrogate.dim)
            _, q_base_norm = surrogate.encode_raw(x_grid, batch_size=1024)
            q_base_safe = (
                spec.sign * (q_base_norm.double().numpy() - surrogate.threshold_norm) <= 0.0
            ).reshape(n_lines, n_q)
            g_phys_miss = g_phys * np.mean(q_base_safe, axis=1)

            if use_mis_correction:
                base_fail_eval = all_base_fail[2 * n_lines :].reshape(n_lines, corr_samples)
                spice_fail_eval = spec.is_failure(y_eval)
                head_pre_fail_eval = t_eval > t_pred[:, None]
                head_ucb_fail_eval = t_eval > (t_pred - 2.2 * sigma_t)[:, None]
                fn_counts["mis_n"] += int(spice_fail_eval.size)
                fn_counts["mis_fail"] += int(np.sum(spice_fail_eval))
                fn_counts["mis_base_tp"] += int(np.sum(spice_fail_eval & base_fail_eval))
                fn_counts["mis_base_fn"] += int(np.sum(spice_fail_eval & (~base_fail_eval)))
                fn_counts["mis_head_pre_tp"] += int(np.sum(spice_fail_eval & head_pre_fail_eval))
                fn_counts["mis_head_ucb_tp"] += int(np.sum(spice_fail_eval & head_ucb_fail_eval))

                base_safe_eval = (~base_fail_eval).astype(np.float64)
                inner_res_miss = np.mean(weights * (truth_hit.astype(np.float64) - ctrl_val) * base_safe_eval, axis=1)
                line_mis_only_miss = np.mean(weights * truth_hit.astype(np.float64) * base_safe_eval, axis=1)
                line_mis_only_tot = np.mean(weights * truth_hit.astype(np.float64), axis=1)
            else:
                inner_res_miss = np.zeros_like(g_phys_miss)
                line_mis_only_miss = np.zeros_like(g_phys_miss)
                line_mis_only_tot = np.zeros_like(g_phys_miss)

            line_miss = g_phys_miss + inner_res_miss
            line_hit = line_phys - line_miss
            pair_miss = line_miss.reshape(-1, 2).mean(axis=1)
            pair_hit = line_hit.reshape(-1, 2).mean(axis=1)
            mode_hist_miss_pair[m_idx].append(pair_miss)
            mode_hist_hit_pair[m_idx].append(pair_hit)
            mode_hist_mis_only_miss_pair[m_idx].append(line_mis_only_miss.reshape(-1, 2).mean(axis=1))
            mode_hist_mis_only_total_pair[m_idx].append(line_mis_only_tot.reshape(-1, 2).mean(axis=1))

            x_c0_ref = u_lines + head.c0 * a_m[None, :]
            _, base_c0_norm = surrogate.encode_raw(x_c0_ref, batch_size=1024)
            base_margin_at_c0 = spec.sign * (base_c0_norm.double().numpy() - surrogate.threshold_norm)
            timer.add("fn_diag_s", time.perf_counter() - t_fn0)

            corr_u = (
                float(np.corrcoef(pair_phys, pair_surr)[0, 1])
                if np.std(pair_phys) > 1e-15 and np.std(pair_surr) > 1e-15
                else 0.0
            )
            batch_record["modes"].append(
                dict(
                    mode=m_idx,
                    n_lines=n_lines,
                    delta_mean=round(float(np.mean(delta)), 4),
                    beta=round(float(beta_m), 4),
                    mu_surr=float(mu_surr),
                    mean_pair_phys=float(np.mean(pair_phys)),
                    mean_pair_est=float(np.mean(pair_est)),
                    mean_inner_res=float(np.mean(inner_res)),
                    std_pair_phys=float(np.std(pair_phys, ddof=1)),
                    std_pair_est=float(np.std(pair_est, ddof=1)),
                    outer_corr=round(corr_u, 4),
                    bracket_rate=round(bracket_rate, 4),
                    mis_mismatch_rate=round(mis_mismatch_rate, 4),
                    mean_pair_miss=float(np.mean(pair_miss)),
                    batch_base_fn_rate=round(
                        float(np.sum(all_spice_fail & (~all_base_fail)) / max(int(np.sum(all_spice_fail)), 1)),
                        4,
                    ),
                )
            )
            all_records_per_batch.append(
                dict(
                    batch=b,
                    mode=m_idx,
                    pair_phys=pair_phys,
                    pair_surr=pair_surr,
                    pair_est=pair_est,
                    pair_miss=pair_miss,
                    pair_hit=pair_hit,
                    crossing=crossing,
                    t_pred=t_pred,
                    sigma_t=sigma_t,
                    base_margin_at_c0=base_margin_at_c0,
                    g_phys=g_phys,
                    g_surr=g_surr,
                    g_miss=line_miss,
                    g_hit=line_hit,
                    inner_res=inner_res,
                )
            )

        # ---- Exact Martingale Pooling Across Active Voronoi Epoch & Automatic Stopping ----
        total_pf = 0.0
        total_var = 0.0
        min_pairs_across_modes = 10**9
        per_mode_pf = []
        for m_idx in range(geom.num_modes):
            all_p = np.concatenate(mode_batch_pairs[m_idx])
            n_tot = len(all_p)
            min_pairs_across_modes = min(min_pairs_across_modes, n_tot)
            pf_m = float(np.mean(all_p))
            per_mode_pf.append(pf_m)
            var_sum = 0.0
            for p_arr, v_mu, bm in zip(
                mode_batch_pairs[m_idx], mode_batch_mu_var[m_idx], mode_batch_beta[m_idx]
            ):
                nb = len(p_arr)
                s2_b = float(np.var(p_arr, ddof=1)) if nb > 1 else 0.0
                var_sum += nb * s2_b + (nb * nb) * (bm * bm) * v_mu
            total_pf += pf_m
            total_var += var_sum / (n_tot * n_tot)

        total_se = math.sqrt(max(total_var, 0.0))
        fom = total_se / total_pf if total_pf > 0.0 else 999.0
        if not math.isfinite(fom):
            fom = 999.0
        cum_new_spice = spice_pool.total_calls
        cum_total_spice = int(historical_training_calls) + cum_new_spice

        # Do not stop before running closed-loop mode discovery at least once (if enabled)
        can_stop = mode_discovery_done
        ok = can_stop and (min_pairs_across_modes >= min_pairs) and (fom <= target_fom)
        stable_count = stable_count + 1 if ok else 0
        batch_record.update(
            cum_pairs=min_pairs_across_modes,
            cum_new_spice=cum_new_spice,
            cum_total_spice=cum_total_spice,
            pf=total_pf,
            per_mode_pf=per_mode_pf,
            se=total_se,
            fom=fom,
            stable_count=stable_count,
        )
        batch_logs.append(batch_record)

        def _compute_fn_summary() -> Dict:
            pf_miss_tot = sum(
                float(np.mean(np.concatenate(mode_hist_miss_pair[m])))
                for m in range(geom.num_modes)
                if mode_hist_miss_pair[m]
            )
            pf_hit_tot = sum(
                float(np.mean(np.concatenate(mode_hist_hit_pair[m])))
                for m in range(geom.num_modes)
                if mode_hist_hit_pair[m]
            )
            pf_phys_tot = pf_miss_tot + pf_hit_tot
            pf_mis_only_miss = sum(
                float(np.mean(np.concatenate(mode_hist_mis_only_miss_pair[m])))
                for m in range(geom.num_modes)
                if mode_hist_mis_only_miss_pair[m]
            )
            pf_mis_only_tot = sum(
                float(np.mean(np.concatenate(mode_hist_mis_only_total_pair[m])))
                for m in range(geom.num_modes)
                if mode_hist_mis_only_total_pair[m]
            )
            all_cr = np.concatenate([r["crossing"] for r in all_records_per_batch])
            all_bm = np.concatenate([r["base_margin_at_c0"] for r in all_records_per_batch])
            corr_base = (
                float(-np.corrcoef(all_bm, all_cr)[0, 1])
                if len(all_cr) > 2 and np.std(all_bm) > 1e-15 and np.std(all_cr) > 1e-15
                else 0.0
            )
            b2_recs = [r for r in all_records_per_batch if r["batch"] >= max(2, epoch_start_batch + 1)]
            if b2_recs:
                b2_cr = np.concatenate([r["crossing"] for r in b2_recs])
                b2_tp = np.concatenate([r["t_pred"] for r in b2_recs])
                corr_head = (
                    float(np.corrcoef(b2_tp, b2_cr)[0, 1])
                    if len(b2_cr) > 2 and np.std(b2_tp) > 1e-15 and np.std(b2_cr) > 1e-15
                    else 0.0
                )
            else:
                corr_head = 0.0
            n_fail_all = max(fn_counts["all_spice_fail"], 1)
            n_fail_mis = max(fn_counts["mis_fail"], 1)
            return dict(
                pf_phys_unbiased=pf_phys_tot,
                pf_base_hit=pf_hit_tot,
                pf_base_miss=pf_miss_tot,
                pf_base_miss_ratio=round(pf_miss_tot / pf_phys_tot, 6) if pf_phys_tot > 0 else 0.0,
                pf_mis_only_total=pf_mis_only_tot,
                pf_mis_only_base_miss=pf_mis_only_miss,
                pf_mis_only_base_miss_ratio=(
                    round(pf_mis_only_miss / pf_mis_only_tot, 6) if pf_mis_only_tot > 0 else 0.0
                ),
                all_spice_evals=fn_counts["all_spice_n"],
                all_spice_true_fails=fn_counts["all_spice_fail"],
                all_base_hoist_fn_count=fn_counts["all_base_fn"],
                all_base_hoist_fn_rate=round(fn_counts["all_base_fn"] / n_fail_all, 6),
                all_base_hoist_recall=round(fn_counts["all_base_tp"] / n_fail_all, 6),
                mis_evals=fn_counts["mis_n"],
                mis_true_fails=fn_counts["mis_fail"],
                mis_base_hoist_fn_rate=round(fn_counts["mis_base_fn"] / n_fail_mis, 6),
                mis_base_hoist_recall=round(fn_counts["mis_base_tp"] / n_fail_mis, 6),
                mis_residual_head_pre_recall=round(fn_counts["mis_head_pre_tp"] / n_fail_mis, 6),
                mis_residual_head_ucb_recall=round(fn_counts["mis_head_ucb_tp"] / n_fail_mis, 6),
                boundary_corr_base_hoist_margin=round(corr_base, 4),
                boundary_corr_residual_head_pre=round(corr_head, 4),
            )

        def _write_summary(cur_status: str) -> Dict:
            cur_summary = dict(
                algorithm="HOIST-BCDIS",
                case=case_name,
                threshold=spec.threshold,
                direction=spec.direction,
                seed=seed,
                status=cur_status,
                initial_num_modes=initial_num_modes,
                num_modes=geom.num_modes,
                discovered_modes=discovered_modes_log,
                config=dict(
                    pool_size=pool_size,
                    pool_scale=pool_scale,
                    k_fail=k_fail,
                    k_bdry=k_bdry,
                    n_anchor_lines=n_anchor_lines,
                    batch_pairs=batch_pairs,
                    max_batches=max_batches,
                    min_pairs=min_pairs,
                    target_fom=target_fom,
                    consecutive_ok=consecutive_ok,
                    n_cheap_pairs=n_cheap_pairs,
                    corr_samples=corr_samples,
                    use_outer_cv=use_outer_cv,
                    use_sharp_control=use_sharp_control,
                    refresh_axis=refresh_axis,
                    disable_residual_head=disable_residual_head,
                    fixed_probe_delta=fixed_probe_delta,
                    use_mis_correction=use_mis_correction,
                    enable_mode_discovery=enable_mode_discovery,
                    use_voronoi=use_voronoi,
                    max_modes=max_modes,
                    blind_init_axis=blind_init_axis,
                    workers=workers,
                    device=device,
                ),
                anchor_calls=anchor_calls,
                anchor_modes=anchor_summary_modes,
                historical_training_calls=int(historical_training_calls),
                new_spice_calls=batch_logs[-1]["cum_new_spice"],
                total_spice_calls=batch_logs[-1]["cum_total_spice"],
                total_pairs=batch_logs[-1]["cum_pairs"],
                pf=batch_logs[-1]["pf"],
                per_mode_pf=batch_logs[-1]["per_mode_pf"],
                yield_est=1.0 - batch_logs[-1]["pf"],
                se=batch_logs[-1]["se"],
                fom=batch_logs[-1]["fom"],
                fn_diagnostics=_compute_fn_summary(),
                timing=timer.summary(),
                batches=batch_logs,
            )
            (out_dir / "summary.json").write_text(
                json.dumps(cur_summary, indent=2, allow_nan=False) + "\n"
            )
            return cur_summary

        mean_brk = float(np.mean([m["bracket_rate"] for m in batch_record["modes"]]))
        mean_mis = float(np.mean([m["mis_mismatch_rate"] for m in batch_record["modes"]]))
        m0_info = batch_record["modes"][0]
        print(
            f"[HOIST-BCDIS][{case_name}][B{b:02d}] M={geom.num_modes} pairs={min_pairs_across_modes:3d} "
            f"new_spice={cum_new_spice:4d} total_spice={cum_total_spice:4d} "
            f"pf={total_pf:.5e} se={total_se:.3e} fom={fom:.4f} "
            f"stable={stable_count}/{consecutive_ok} | "
            f"brk={mean_brk:.1%} mis={mean_mis:.1%} "
            f"rho={m0_info['outer_corr']:+.3f} beta={m0_info['beta']:.2f} "
            f"wall={timer.summary()['total_wall_s']:.1f}s",
            flush=True,
        )

        if stable_count >= consecutive_ok:
            status = "fom_reached"
            _write_summary(status)
            break

        if max_total_spice is not None:
            per_line_cost = 2 + (corr_samples if use_mis_correction else 0)
            next_batch_cost = geom.num_modes * (2 * batch_pairs) * per_line_cost
            if cum_total_spice + next_batch_cost > int(max_total_spice):
                status = "budget_exhausted"
                _write_summary(status)
                break
        if b == max_batches:
            _write_summary(status)
            break

        # ---- Batch-End Closed-Loop Update (ResidualHead + Top-K Refresh + Dynamic Mode Discovery) ----
        t0 = time.perf_counter()
        head_logs = []
        for m_idx in range(geom.num_modes):
            a_m = geom.axes[m_idx]
            x_cross_all = np.concatenate(mode_cross_x[m_idx], axis=0)
            t_all_m = x_cross_all @ a_m
            u_all_m = x_cross_all - t_all_m[:, None] * a_m[None, :]
            if disable_residual_head:
                heads[m_idx].c0 = float(np.mean(t_all_m))
                heads[m_idx].crossing_std = float(max(np.std(t_all_m, ddof=1), 0.05))
                heads[m_idx].weights = None
                heads[m_idx].last_loo_pred = None
                head_info = dict(
                    n=len(t_all_m),
                    c0=round(heads[m_idx].c0, 4),
                    crossing_std=round(heads[m_idx].crossing_std, 4),
                    residual_std=round(heads[m_idx].crossing_std, 4),
                    loo_r2=0.0,
                    best_lambda=0.0,
                    active=False,
                )
            else:
                head_info = heads[m_idx].fit(surrogate, u_all_m, t_all_m, a_m)

            # Refresh Top-K via optimistic boundary risk strictly within mode m_idx's Voronoi cell
            # so multi-mode axis refinement never pulls secondary modes back toward Mode 0!
            rp_t = refresh_pool_x @ a_m
            rp_u = refresh_pool_x - rp_t[:, None] * a_m[None, :]
            rp_t_low = geom.voronoi_lower_bound(m_idx, rp_u)
            rp_in_cell = rp_t >= rp_t_low
            if geom.num_modes == 1 or int(np.sum(rp_in_cell)) >= max(16, k_fail // 2):
                cell_loc = np.where(rp_in_cell)[0]
                rp_pred, rp_std = heads[m_idx].predict(surrogate, rp_u[cell_loc], a_m, return_std=True)
                ucb_risk = rp_t[cell_loc] - (rp_pred - 1.5 * rp_std)
                mean_risk = rp_t[cell_loc] - rp_pred
                sub_union, _, _ = select_dual_heap_topk(ucb_risk, mean_risk, k_fail, k_bdry)
                new_loc_union = cell_loc[sub_union]
                new_global_idx = refresh_pool_idx[new_loc_union]
            else:
                new_global_idx = np.empty(0, dtype=np.int64)
            new_set = set(new_global_idx.tolist())
            promoted_list = sorted(new_set - initial_topk_set)
            demoted_list = sorted(initial_topk_set - new_set) if m_idx == 0 else []
            promoted_cnt = len(promoted_list)
            if m_idx == 0:
                last_promoted_idx = np.asarray(promoted_list, dtype=np.int64)
                last_demoted_idx = np.asarray(demoted_list, dtype=np.int64)
            head_info["topk_promoted_vs_initial"] = promoted_cnt

            # Smoothly refine mode axis using the shared physical boundary normal estimator
            # (or refreshed Top-K surrogate gradients inside mode m_idx's Voronoi cell).
            axis_deg = 0.0
            a_new_axis = None
            if refresh_axis and len(t_all_m) >= 20:
                other_ax = np.delete(geom.axes, m_idx, axis=0) if geom.num_modes > 1 else None
                a_phys, ang_p, _ = estimate_physical_boundary_normal(
                    u_all_m, t_all_m, a_m,
                    existing_axes=other_ax,
                    max_rot_deg=12.0,
                    min_r2=0.15,
                    damping=0.65,
                )
                if a_phys is not None:
                    a_new_axis = a_phys
                    axis_deg = ang_p

            if a_new_axis is None and refresh_axis and (not disable_residual_head) and promoted_cnt > 0 and len(new_global_idx) >= 8:
                missing = [int(i) for i in new_global_idx if int(i) not in grad_cache]
                if missing:
                    new_g = surrogate.failure_gradients(pool_x[missing])
                    for gi, gvec in zip(missing, new_g):
                        grad_cache[gi] = gvec
                g_mean = np.mean([grad_cache[int(i)] for i in new_global_idx], axis=0)
                gnorm = np.linalg.norm(g_mean)
                if gnorm > 1e-12:
                    g_dir = g_mean / gnorm
                    a_blend = 0.90 * a_m + 0.10 * g_dir
                    a_blend /= np.linalg.norm(a_blend)
                    cos_ang = float(np.clip(np.dot(a_m, a_blend), -1.0, 1.0))
                    ang = math.degrees(math.acos(cos_ang))
                    if ang > 1.5:
                        tang = a_blend - cos_ang * a_m
                        tang /= max(np.linalg.norm(tang), 1e-12)
                        rad = math.radians(1.5)
                        a_blend = math.cos(rad) * a_m + math.sin(rad) * tang
                        ang = 1.5
                    a_new_axis = a_blend
                    axis_deg = ang

            if a_new_axis is not None:
                geom.axes[m_idx] = a_new_axis
                t_all_m = x_cross_all @ a_new_axis
                u_all_m = x_cross_all - t_all_m[:, None] * a_new_axis[None, :]
                if disable_residual_head:
                    heads[m_idx].c0 = float(np.mean(t_all_m))
                    heads[m_idx].crossing_std = float(max(np.std(t_all_m, ddof=1), 0.05))
                    heads[m_idx].weights = None
                    heads[m_idx].last_loo_pred = None
                    head_info = dict(
                        n=len(t_all_m),
                        c0=round(heads[m_idx].c0, 4),
                        crossing_std=round(heads[m_idx].crossing_std, 4),
                        residual_std=round(heads[m_idx].crossing_std, 4),
                        loo_r2=0.0,
                        best_lambda=0.0,
                        active=False,
                    )
                else:
                    head_info = heads[m_idx].fit(surrogate, u_all_m, t_all_m, a_new_axis)
                head_info["topk_promoted_vs_initial"] = promoted_cnt

            head_info["axis_rot_deg"] = round(axis_deg, 4)
            head_logs.append(head_info)
            geom.offsets[m_idx] = heads[m_idx].c0

            all_x_lab = np.concatenate(mode_phys_x[m_idx], axis=0)
            all_t_lab = all_x_lab @ geom.axes[m_idx]
            all_hit_lab = np.concatenate(mode_phys_hit[m_idx])
            proposals[m_idx].fit_from_labels(
                all_t_lab,
                all_hit_lab,
                prior_intercept=proposals[m_idx].probit_intercept,
                prior_slope=proposals[m_idx].probit_slope,
            )

            # Update outer CV weight beta via exact closed-form LOO predictions (100% F_b-measurable!)
            if use_outer_cv and (not disable_residual_head) and heads[m_idx].weights is not None:
                n_anc_m = len(mode_cross_x[m_idx][0])
                loo_pred = heads[m_idx].last_loo_pred
                n_hist_lines = len(t_all_m) - n_anc_m
                if loo_pred is not None and len(loo_pred) == len(t_all_m) and n_hist_lines >= 16:
                    t_loo_lines = loo_pred[n_anc_m:]
                    t_low_hist = geom.voronoi_lower_bound(m_idx, u_all_m[n_anc_m:])
                    g_loo_pair = ndtr(-np.maximum(t_loo_lines, t_low_hist)).reshape(-1, 2).mean(axis=1)
                    g_phys_pair_hist = ndtr(-np.maximum(t_all_m[n_anc_m:], t_low_hist)).reshape(-1, 2).mean(axis=1)
                    var_loo = float(np.var(g_loo_pair, ddof=1))
                    if var_loo > 1e-24:
                        cov_pl = float(np.cov(g_phys_pair_hist, g_loo_pair, ddof=1)[0, 1])
                        beta_per_mode[m_idx] = float(np.clip(cov_pl / var_loo, 0.0, 1.0))
                    else:
                        beta_per_mode[m_idx] = float(np.clip(0.8 * heads[m_idx].loo_r2, 0.0, 0.90))
                else:
                    beta_per_mode[m_idx] = float(np.clip(0.8 * heads[m_idx].loo_r2, 0.0, 0.90))
            else:
                beta_per_mode[m_idx] = 0.0
        batch_record["boundary_heads"] = head_logs
        timer.add("feedback_update_s", time.perf_counter() - t0)

        _write_summary("running")

    # ---- Save Structured Artifacts ----
    summary = _write_summary(status)
    promoted_x = pool_x[last_promoted_idx] if len(last_promoted_idx) > 0 else np.empty((0, surrogate.dim))
    demoted_x = pool_x[last_demoted_idx] if len(last_demoted_idx) > 0 else np.empty((0, surrogate.dim))
    np.savez(
        out_dir / "records.npz",
        pair_phys=np.concatenate([r["pair_phys"] for r in all_records_per_batch]),
        pair_surr=np.concatenate([r["pair_surr"] for r in all_records_per_batch]),
        pair_est=np.concatenate([r["pair_est"] for r in all_records_per_batch]),
        pair_miss=np.concatenate([r["pair_miss"] for r in all_records_per_batch]),
        pair_hit=np.concatenate([r["pair_hit"] for r in all_records_per_batch]),
        crossing=np.concatenate([r["crossing"] for r in all_records_per_batch]),
        t_pred=np.concatenate([r["t_pred"] for r in all_records_per_batch]),
        sigma_t=np.concatenate([r["sigma_t"] for r in all_records_per_batch]),
        base_margin_at_c0=np.concatenate([r["base_margin_at_c0"] for r in all_records_per_batch]),
        g_phys=np.concatenate([r["g_phys"] for r in all_records_per_batch]),
        g_surr=np.concatenate([r["g_surr"] for r in all_records_per_batch]),
        g_miss=np.concatenate([r["g_miss"] for r in all_records_per_batch]),
        g_hit=np.concatenate([r["g_hit"] for r in all_records_per_batch]),
        inner_res=np.concatenate([r["inner_res"] for r in all_records_per_batch]),
        topk_initial_x=topk_x,
        topk_promoted_x=promoted_x,
        topk_demoted_x=demoted_x,
        axes=geom.axes,
        offsets=geom.offsets,
    )
    return summary


def run_bcdis(
    case_name: str,
    out_dir: Path,
    seed: int = 46,
    pool_size: int = 16384,
    pool_scale: float = 1.0,
    k_fail: int = 64,
    k_bdry: int = 64,
    n_anchor_lines: int = 10,
    batch_pairs: int = 8,
    max_batches: int = 32,
    min_pairs: int = 16,
    target_fom: float = 0.1,
    consecutive_ok: int = 2,
    n_cheap_pairs: int = 2048,
    corr_samples: int = 2,
    use_outer_cv: bool = True,
    use_sharp_control: bool = True,
    refresh_axis: bool = True,
    disable_residual_head: bool = False,
    fixed_probe_delta: Optional[float] = None,
    use_mis_correction: bool = True,
    enable_mode_discovery: bool = True,
    use_voronoi: bool = True,
    max_modes: int = 4,
    blind_init_axis: bool = False,
    max_total_spice: Optional[int] = None,
    workers: int = 4,
    device: str = "cpu",
    threshold_override: Optional[float] = None,
    direction: str = "gt",
    oracle_factory: Optional[Callable] = None,
    manifest_path: Optional[Path] = None,
) -> Dict:
    """Run unified Top-K-centered HOIST-BCDIS on a real SPICE SRAM benchmark case."""
    timer = TimingTracker()
    t0 = time.perf_counter()
    mpath = Path(manifest_path) if manifest_path is not None else ROOT / "data/legacy_manifest.json"
    manifest = json.loads(mpath.read_text())
    case_info = manifest["cases"][case_name]
    threshold = float(threshold_override) if threshold_override is not None else float(case_info["threshold"])
    spec = FailureSpec(threshold=threshold, direction=direction)
    oracle_spec = OracleParser.parse(_resolve_manifest_entry(case_info["circuit"]))
    surrogate = HoistSurrogate(case_info, spec, device=device)
    timer.add("model_load_s", time.perf_counter() - t0)

    scratch_root = Path(tempfile.mkdtemp(prefix="bcdis_spice_"))
    try:
        if oracle_factory is not None:
            spice_pool = oracle_factory(oracle_spec, scratch_root, workers)
        else:
            max_spice = (
                (12 + 2 * n_anchor_lines) * max_modes
                + max_batches * batch_pairs * 2 * (2 + corr_samples) * max_modes
                + 256
            )
            spice_pool = ParallelSpicePool(oracle_spec, scratch_root, workers, max_spice)
        return run_bcdis_core(
            case_name=case_name,
            surrogate=surrogate,
            spec=spec,
            spice_pool=spice_pool,
            out_dir=out_dir,
            historical_training_calls=int(case_info["train_spice"]),
            seed=seed,
            pool_size=pool_size,
            pool_scale=pool_scale,
            k_fail=k_fail,
            k_bdry=k_bdry,
            n_anchor_lines=n_anchor_lines,
            batch_pairs=batch_pairs,
            max_batches=max_batches,
            min_pairs=min_pairs,
            target_fom=target_fom,
            consecutive_ok=consecutive_ok,
            n_cheap_pairs=n_cheap_pairs,
            corr_samples=corr_samples,
            use_outer_cv=use_outer_cv,
            use_sharp_control=use_sharp_control,
            refresh_axis=refresh_axis,
            disable_residual_head=disable_residual_head,
            fixed_probe_delta=fixed_probe_delta,
            use_mis_correction=use_mis_correction,
            enable_mode_discovery=enable_mode_discovery,
            use_voronoi=use_voronoi,
            max_modes=max_modes,
            blind_init_axis=blind_init_axis,
            workers=workers,
            device=device,
            timer=timer,
            max_total_spice=max_total_spice,
        )
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HOIST-BCDIS unified TCAD estimator.")
    parser.add_argument("--case", choices=["case18", "case243", "case1203"], default="case18")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--pool-size", type=int, default=16384)
    parser.add_argument("--pool-scale", type=float, default=1.0)
    parser.add_argument("--k-fail", type=int, default=64)
    parser.add_argument("--k-bdry", type=int, default=64)
    parser.add_argument("--n-anchor-lines", type=int, default=10)
    parser.add_argument("--batch-pairs", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=32)
    parser.add_argument("--min-pairs", type=int, default=16)
    parser.add_argument("--target-fom", type=float, default=0.1)
    parser.add_argument("--consecutive-ok", type=int, default=2)
    parser.add_argument("--n-cheap-pairs", type=int, default=2048)
    parser.add_argument("--corr-samples", type=int, choices=[1, 2], default=2)
    parser.add_argument("--no-outer-cv", action="store_true")
    parser.add_argument("--soft-control", action="store_true")
    parser.add_argument("--no-refresh-axis", action="store_true")
    parser.add_argument("--disable-residual-head", action="store_true")
    parser.add_argument("--fixed-probe-delta", type=float, default=None)
    parser.add_argument("--no-mis-correction", action="store_true")
    parser.add_argument("--no-mode-discovery", action="store_true")
    parser.add_argument("--no-voronoi", action="store_true")
    parser.add_argument("--max-modes", type=int, default=4)
    parser.add_argument("--blind-init-axis", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--direction", choices=["gt", "lt"], default="gt")
    args = parser.parse_args()

    res = run_bcdis(
        case_name=args.case,
        out_dir=args.out,
        seed=args.seed,
        pool_size=args.pool_size,
        pool_scale=args.pool_scale,
        k_fail=args.k_fail,
        k_bdry=args.k_bdry,
        n_anchor_lines=args.n_anchor_lines,
        batch_pairs=args.batch_pairs,
        max_batches=args.max_batches,
        min_pairs=args.min_pairs,
        target_fom=args.target_fom,
        consecutive_ok=args.consecutive_ok,
        n_cheap_pairs=args.n_cheap_pairs,
        corr_samples=args.corr_samples,
        use_outer_cv=not args.no_outer_cv,
        use_sharp_control=not args.soft_control,
        refresh_axis=not args.no_refresh_axis,
        disable_residual_head=args.disable_residual_head,
        fixed_probe_delta=args.fixed_probe_delta,
        use_mis_correction=not args.no_mis_correction,
        enable_mode_discovery=not args.no_mode_discovery,
        use_voronoi=not args.no_voronoi,
        max_modes=args.max_modes,
        blind_init_axis=args.blind_init_axis,
        workers=args.workers,
        device=args.device,
        threshold_override=args.threshold,
        direction=args.direction,
    )
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "case",
                    "status",
                    "initial_num_modes",
                    "num_modes",
                    "discovered_modes",
                    "pf",
                    "per_mode_pf",
                    "se",
                    "fom",
                    "total_pairs",
                    "anchor_calls",
                    "new_spice_calls",
                    "total_spice_calls",
                    "anchor_modes",
                    "fn_diagnostics",
                    "timing",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
