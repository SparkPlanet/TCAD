from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from baselines.shared.result import YieldEstimate
from baselines.shared.circuit import CircuitSpec
from baselines.shared.oracle import SpiceOracle
from baselines.shared.statistics import (
    failure_mask,
    isotropic_mixture_logpdf,
    sample_isotropic_mixture,
    standard_normal_logpdf,
    weighted_probability,
)
from v16_surrogate.data import SdatDataset


@dataclass(frozen=True)
class LrtaTraining:
    x: np.ndarray
    y_norm: np.ndarray
    nom_measure: float
    dev_std: float


def load_sdat_training(path: str | Path) -> LrtaTraining:
    ds = SdatDataset(path)
    x = ds.all_params.numpy().reshape(len(ds), -1).astype(np.float32)
    mask = ds._mask.numpy().reshape(-1).astype(bool)
    x = x[:, mask]
    y = ds.all_labels.numpy().reshape(-1).astype(np.float32)
    return LrtaTraining(
        x=x,
        y_norm=y,
        nom_measure=float(ds.stats["nom_measure"]),
        dev_std=float(ds.stats["dev_std"]),
    )


def append_tail_training(
    training: LrtaTraining,
    tail_npz: str | Path,
    count: int,
) -> LrtaTraining:
    if count <= 0:
        return training
    data = np.load(tail_npz)
    z = data["z"].reshape(len(data["z"]), -1).astype(np.float32)
    measure = data["measure"].astype(np.float64)
    valid = np.isfinite(measure)
    z = z[valid][:count]
    measure = measure[valid][:count]
    y = ((measure - training.nom_measure) / training.dev_std).astype(np.float32)
    return LrtaTraining(
        x=np.concatenate([training.x, z], axis=0),
        y_norm=np.concatenate([training.y_norm, y], axis=0),
        nom_measure=training.nom_measure,
        dev_std=training.dev_std,
    )


class LowRankTensorRegressor(nn.Module):
    """Low-rank tensor approximation response surface.

    This follows the LRTA/PCE form more closely than the earlier ridge-polynomial
    approximation:

        f(x) = b + w'x + sum_r c_r [ prod_i v_{r,i}(x_i) - 1 ],
        v_{r,i}(x_i) = 1 + sum_{k=1}^p a_{r,i,k} psi_k(x_i).

    The one-dimensional basis functions ``psi_k`` are normalized probabilists'
    Hermite polynomials for standard-normal process variables.  The linear term
    is kept explicitly because it makes the low-rank tensor terms easier to
    optimize from small initial designs.
    """

    def __init__(self, dim: int, rank2: int, rank3: int):
        super().__init__()
        self.dim = int(dim)
        self.rank = max(1, int(rank2))
        # Keep the old CLI names compatible.  In the corrected LRTA model,
        # ``rank2`` controls the CP rank and ``rank3`` controls polynomial
        # richness, capped at cubic Hermite terms because higher orders are
        # unstable for the available small SPICE budgets.
        self.degree = int(np.clip(rank3, 1, 3))
        self.bias = nn.Parameter(torch.zeros(()))
        self.linear = nn.Linear(dim, 1, bias=False)
        self.coeff = nn.Parameter(torch.randn(self.rank, dim, self.degree) * (0.01 / math.sqrt(dim)))
        self.weight = nn.Parameter(torch.zeros(self.rank))

    def basis(self, x: torch.Tensor) -> torch.Tensor:
        terms = [x]
        if self.degree >= 2:
            terms.append((x.square() - 1.0) / math.sqrt(2.0))
        if self.degree >= 3:
            terms.append((x * x * x - 3.0 * x) / math.sqrt(6.0))
        return torch.stack(terms, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bias + self.linear(x).squeeze(-1)
        if self.rank <= 0:
            return y
        psi = self.basis(x)
        factor = 1.0 + torch.einsum("bdp,rdp->brd", psi, self.coeff)
        # Products over hundreds of dimensions can become numerically extreme
        # during early training.  Sign/log evaluation preserves the CP product
        # structure while preventing NaNs from single bad factors.
        sign = torch.prod(torch.sign(factor), dim=2)
        log_abs = torch.sum(torch.log(torch.clamp(torch.abs(factor), min=1e-6)), dim=2)
        product = sign * torch.exp(torch.clamp(log_abs, min=-30.0, max=30.0))
        return y + ((product - 1.0) * self.weight).sum(dim=1)


@dataclass
class LrtaTrace:
    epoch: list[int]
    train_loss: list[float]
    val_loss: list[float]


@dataclass
class LrtaActiveTrace:
    round: list[int]
    spice_calls: list[int]
    training_samples: list[int]
    active_failures: list[int]
    best_measure: list[float]
    predicted_pf: list[float]
    predicted_fom: list[float]
    relative_pf_change: list[float]
    stable: list[int]


def _split_train_val(
    x: np.ndarray,
    y: np.ndarray,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    n_val = max(1, int(round(len(x) * val_fraction))) if len(x) > 4 else 0
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def _standardize_train(
    x_train: np.ndarray,
    x_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # LRTA uses polynomial basis functions of the original process variables.
    # These variables are already normalized to N(0, 1) by the circuit parser /
    # dataset generator.  Re-standardizing by the finite training design breaks
    # the Hermite/PCE interpretation and changes the MC distribution used for
    # the final yield estimate.
    mean = np.zeros((1, x_train.shape[1]), dtype=np.float32)
    std = np.ones((1, x_train.shape[1]), dtype=np.float32)
    return x_train, x_val, mean.reshape(-1), std.reshape(-1)


def train_lrta(
    training: LrtaTraining,
    rank2: int,
    rank3: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    val_fraction: float,
    patience: int,
    device: str,
    seed: int,
    tail_threshold_norm: float | None = None,
    tail_weight: float = 1.0,
) -> tuple[LowRankTensorRegressor, np.ndarray, np.ndarray, LrtaTrace]:
    torch.manual_seed(seed)
    x_tr, y_tr, x_val, y_val = _split_train_val(training.x, training.y_norm, val_fraction, seed)
    x_tr, x_val, x_mean, x_std = _standardize_train(x_tr, x_val)
    model = LowRankTensorRegressor(x_tr.shape[1], rank2, rank3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    def weights_for(y_np: np.ndarray) -> np.ndarray:
        if tail_threshold_norm is None or tail_weight <= 1.0:
            return np.ones_like(y_np, dtype=np.float32)
        # Smoothly upweight large responses and strongly upweight known tail
        # samples.  This keeps LRTA a response-surface method, but prevents the
        # high-sigma labels from being numerically ignored by thousands of
        # central samples.
        scale = max(1.0, abs(float(tail_threshold_norm)) / 4.0)
        soft = 1.0 / (1.0 + np.exp(-(y_np - 0.5 * float(tail_threshold_norm)) / scale))
        hard = (y_np >= float(tail_threshold_norm)).astype(np.float32)
        return (1.0 + (tail_weight - 1.0) * np.maximum(soft, hard)).astype(np.float32)

    w_tr = weights_for(y_tr)
    w_val = weights_for(y_val)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr).float(),
            torch.from_numpy(y_tr).float(),
            torch.from_numpy(w_tr).float(),
        ),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    x_val_t = torch.from_numpy(x_val).float().to(device)
    y_val_t = torch.from_numpy(y_val).float().to(device)
    w_val_t = torch.from_numpy(w_val).float().to(device)
    trace = LrtaTrace(epoch=[], train_loss=[], val_loss=[])
    best_state = None
    best_val = float("inf")
    bad_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for xb, yb, wb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            wb = wb.to(device)
            opt.zero_grad(set_to_none=True)
            err = model(xb) - yb
            loss = torch.mean(wb * err.square()) / torch.clamp(torch.mean(wb), min=1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            total += float(loss.detach().cpu()) * len(xb)
            seen += len(xb)
        model.eval()
        with torch.no_grad():
            if len(x_val):
                val_err = model(x_val_t) - y_val_t
                val_loss = float(
                    (torch.mean(w_val_t * val_err.square()) / torch.clamp(torch.mean(w_val_t), min=1e-6))
                    .detach()
                    .cpu()
                )
            else:
                val_loss = total / max(1, seen)
        train_loss = total / max(1, seen)
        trace.epoch.append(epoch)
        trace.train_loss.append(train_loss)
        trace.val_loss.append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if patience > 0 and bad_epochs >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, x_mean.astype(np.float32), x_std.astype(np.float32), trace


def predict_mc_probability(
    model: LowRankTensorRegressor,
    dim: int,
    threshold_norm: float,
    objective: str,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    mc_samples: int,
    batch_size: int,
    device: str,
    seed: int,
) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    failures = 0
    seen = 0
    with torch.no_grad():
        while seen < mc_samples:
            n = min(batch_size, mc_samples - seen)
            x = rng.standard_normal((n, dim)).astype(np.float32)
            x = (x - x_mean.reshape(1, -1)) / x_std.reshape(1, -1)
            pred = model(torch.from_numpy(x).to(device)).detach().cpu().numpy()
            if objective == "max":
                failures += int(np.sum(pred >= threshold_norm))
            else:
                failures += int(np.sum(pred <= threshold_norm))
            seen += n
    pf = failures / float(mc_samples)
    se = math.sqrt(pf * (1.0 - pf) / mc_samples) if mc_samples else float("nan")
    return pf, se, failures


def calibrated_tail_threshold(
    model: LowRankTensorRegressor,
    path: str | Path,
    threshold: float,
    threshold_norm: float,
    objective: str,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    device: str,
    batch_size: int,
) -> dict[str, float | int]:
    """Calibrate the model-space threshold using verified tail samples.

    The LRTA surrogate can be accurate in rank order but slightly miscalibrated
    around the failure boundary.  This routine uses SPICE-verified tail samples
    only to choose the model prediction cutoff whose number of predicted
    failures matches the verified number of failures in that tail set.  It does
    not change the response surface; it only shifts the final model-MC decision
    threshold.
    """
    data = np.load(path)
    z = data["z"].reshape(len(data["z"]), -1).astype(np.float32)
    measure = data["measure"].astype(np.float64)
    valid = np.isfinite(measure)
    if not np.any(valid):
        return {
            "calibrated_threshold_norm": float(threshold_norm),
            "calibration_tail_valid": 0,
            "calibration_true_failures": 0,
            "calibration_raw_pred_failures": 0,
        }
    pred = predict_values(
        model=model,
        x=z[valid],
        x_mean=x_mean,
        x_std=x_std,
        batch_size=batch_size,
        device=device,
    )
    if objective == "max":
        true_fail = measure[valid] >= threshold
        raw_pred_fail = pred >= threshold_norm
        true_count = int(np.sum(true_fail))
        if true_count <= 0:
            cutoff = float(np.max(pred) + 1e-6)
        elif true_count >= len(pred):
            cutoff = float(np.min(pred) - 1e-6)
        else:
            cutoff = float(np.sort(pred)[-true_count])
    else:
        true_fail = measure[valid] <= threshold
        raw_pred_fail = pred <= threshold_norm
        true_count = int(np.sum(true_fail))
        if true_count <= 0:
            cutoff = float(np.min(pred) - 1e-6)
        elif true_count >= len(pred):
            cutoff = float(np.max(pred) + 1e-6)
        else:
            cutoff = float(np.sort(pred)[true_count - 1])
    calibrated_pred_fail = pred >= cutoff if objective == "max" else pred <= cutoff
    return {
        "calibrated_threshold_norm": cutoff,
        "calibration_tail_valid": int(len(pred)),
        "calibration_true_failures": true_count,
        "calibration_raw_pred_failures": int(np.sum(raw_pred_fail)),
        "calibration_calibrated_pred_failures": int(np.sum(calibrated_pred_fail)),
        "calibration_threshold_shift_norm": float(cutoff - threshold_norm),
    }


def predict_values(
    model: LowRankTensorRegressor,
    x: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    batch_size: int,
    device: str,
) -> np.ndarray:
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = (x[start : start + batch_size].astype(np.float32) - x_mean.reshape(1, -1)) / x_std.reshape(1, -1)
            preds.append(model(torch.from_numpy(xb).to(device)).detach().cpu().numpy())
    return np.concatenate(preds) if preds else np.empty(0, dtype=np.float32)


def append_spice_batch(
    training: LrtaTraining,
    z: np.ndarray,
    measure: np.ndarray,
) -> tuple[LrtaTraining, int]:
    valid = np.isfinite(measure)
    if not np.any(valid):
        return training, 0
    z_valid = np.asarray(z[valid], dtype=np.float32)
    y = ((measure[valid] - training.nom_measure) / training.dev_std).astype(np.float32)
    return (
        LrtaTraining(
            x=np.concatenate([training.x, z_valid], axis=0),
            y_norm=np.concatenate([training.y_norm, y], axis=0),
            nom_measure=training.nom_measure,
            dev_std=training.dev_std,
        ),
        int(valid.sum()),
    )


def training_from_spice_batch(
    *,
    z: np.ndarray,
    measure: np.ndarray,
    nom_measure: float,
) -> LrtaTraining:
    valid = np.isfinite(measure)
    if not np.any(valid):
        raise RuntimeError("cannot initialize LRTA training: no valid SPICE measurements")
    z_valid = np.asarray(z[valid], dtype=np.float32)
    measure_valid = np.asarray(measure[valid], dtype=np.float64)
    delta = measure_valid - float(nom_measure)
    dev_std = float(np.sqrt(np.mean(delta * delta)))
    if not np.isfinite(dev_std) or dev_std <= 0.0:
        dev_std = 1.0
    y = (delta / dev_std).astype(np.float32)
    return LrtaTraining(
        x=z_valid,
        y_norm=y,
        nom_measure=float(nom_measure),
        dev_std=dev_std,
    )


def lhs_samples(seed: int, count: int, dimension: int, scale: float) -> np.ndarray:
    from scipy.stats import norm, qmc

    sampler = qmc.LatinHypercube(d=dimension, seed=seed)
    unit = np.clip(sampler.random(count), 1e-12, 1.0 - 1e-12)
    return (norm.ppf(unit) * scale).astype(np.float64)


def initial_samples_z(
    seed: int,
    count: int,
    dimension: int,
    scale: float,
    method: str,
) -> np.ndarray:
    if method == "lhs":
        return lhs_samples(seed, count, dimension, scale)
    if method == "gaussian":
        rng = np.random.default_rng(seed)
        return (rng.standard_normal((count, dimension)) * float(scale)).astype(np.float64)
    raise ValueError(f"unknown LRTA initial method: {method}")


def select_boundary_active_indices(
    pred: np.ndarray,
    threshold_norm: float,
    objective: str,
    count: int,
    rng: np.random.Generator,
    exploration_ratio: float,
) -> np.ndarray:
    """Select LRTA adaptive samples around the predicted failure boundary.

    The LRTA paper describes adaptive sampling around the failure region rather
    than pure maximization of the current surrogate.  In practice, pure top-tail
    selection overfits to extreme predicted responses and inflates model-MC Pf.
    This selector uses three strata:

    * near-boundary candidates with smallest distance to the threshold;
    * a smaller set of predicted failures, preferring mild failures close to the
      boundary over extreme outliers;
    * random exploration from the remaining candidate pool.
    """
    total = min(int(count), len(pred))
    if total <= 0:
        return np.empty(0, dtype=np.int64)
    exploration_ratio = float(np.clip(exploration_ratio, 0.0, 0.8))
    explore_n = int(round(total * exploration_ratio))
    fail_n = int(round(total * 0.25))
    boundary_n = max(0, total - explore_n - fail_n)
    selected: list[int] = []
    selected_set: set[int] = set()

    signed = pred - float(threshold_norm) if objective == "max" else float(threshold_norm) - pred
    boundary_order = np.argsort(np.abs(signed))
    for idx in boundary_order:
        if len(selected) >= boundary_n:
            break
        selected.append(int(idx))
        selected_set.add(int(idx))

    fail_candidates = np.flatnonzero(signed >= 0.0)
    if len(fail_candidates):
        # Prefer boundary failures, not the largest predicted responses.
        fail_order = fail_candidates[np.argsort(np.abs(signed[fail_candidates]))]
        for idx in fail_order:
            if len(selected) >= boundary_n + fail_n:
                break
            ii = int(idx)
            if ii not in selected_set:
                selected.append(ii)
                selected_set.add(ii)

    need = total - len(selected)
    if need > 0:
        remaining = np.asarray([i for i in range(len(pred)) if i not in selected_set], dtype=np.int64)
        if len(remaining):
            selected.extend(rng.choice(remaining, size=min(need, len(remaining)), replace=False).astype(int).tolist())

    return np.asarray(selected[:total], dtype=np.int64)


def predict_topk_z(
    *,
    model: LowRankTensorRegressor,
    dim: int,
    objective: str,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    mc_samples: int,
    top_k: int,
    batch_size: int,
    device: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    retained_z = np.empty((0, dim), dtype=np.float32)
    retained_pred = np.empty(0, dtype=np.float32)
    remaining = int(mc_samples)
    while remaining > 0:
        count = min(int(batch_size), remaining)
        z = rng.standard_normal((count, dim)).astype(np.float32)
        pred = predict_values(
            model=model,
            x=z,
            x_mean=x_mean,
            x_std=x_std,
            batch_size=batch_size,
            device=device,
        ).astype(np.float32)
        if len(retained_pred):
            z_all = np.concatenate([retained_z, z], axis=0)
            pred_all = np.concatenate([retained_pred, pred], axis=0)
        else:
            z_all = z
            pred_all = pred
        keep = min(int(top_k), len(pred_all))
        if objective == "max":
            idx = np.argpartition(-pred_all, keep - 1)[:keep]
            order = np.argsort(-pred_all[idx])
        else:
            idx = np.argpartition(pred_all, keep - 1)[:keep]
            order = np.argsort(pred_all[idx])
        selected = idx[order]
        retained_z = z_all[selected]
        retained_pred = pred_all[selected]
        remaining -= count
    return retained_z.astype(np.float64), retained_pred.astype(np.float64)


def coverage_audit_probability(
    *,
    oracle: SpiceOracle,
    model: LowRankTensorRegressor,
    dim: int,
    threshold: float,
    objective: str,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    mc_samples: int,
    mc_batch_size: int,
    device: str,
    seed: int,
    max_top_k: int,
    batch_size: int,
    coverage_window: int,
    audit_layers: int,
    audit_per_layer: int,
    tau_sat: float,
    tau_density: float,
    eta: float,
    fom_target: float,
    trace_path: str | Path | None = None,
) -> tuple[float, float, str, dict[str, float | int], list[dict[str, float | int]]]:
    final_retained_k = min(int(mc_samples), int(max_top_k) + int(audit_layers) * int(batch_size))
    top_z, _ = predict_topk_z(
        model=model,
        dim=dim,
        objective=objective,
        x_mean=x_mean,
        x_std=x_std,
        mc_samples=mc_samples,
        top_k=final_retained_k,
        batch_size=mc_batch_size,
        device=device,
        seed=seed,
    )
    measures = np.full(len(top_z), np.nan, dtype=np.float64)
    rng = np.random.default_rng(seed + 911)

    def is_failure(values: np.ndarray) -> np.ndarray:
        return values >= threshold if objective == "max" else values <= threshold

    def validate_positions(positions: list[int] | range, label: str) -> None:
        pending = [int(p) for p in positions if 0 <= int(p) < len(top_z) and not np.isfinite(measures[int(p)])]
        if not pending or oracle.remaining <= 0:
            return
        count = min(len(pending), oracle.remaining)
        batch = oracle.evaluate(top_z[pending[:count]], label)
        measures[np.asarray(pending[:count], dtype=np.int64)] = batch.measure

    rounds: list[dict[str, float | int]] = []
    status = "max_top_k"
    stop_round: dict[str, float | int] | None = None
    previous_k = 0
    global_tail_audit_enabled = False
    local_fom_stable_rounds = 0
    frontier_beta_alpha = 1.0
    frontier_beta_beta = 1.0
    tail_prior_strength = 20.0
    tail_closure_z = 1.96
    tail_closure_weight = 0.03
    tail_closure_fom_cap = 0.12
    tail_closure_decay = 0.75
    smoothed_tail_fom = 0.0

    def tail_audit_edges(k: int) -> list[tuple[int, int]]:
        if k >= len(top_z):
            return []
        strata = max(1, int(audit_layers))
        edges: list[tuple[int, int]] = []
        start = int(k)
        width = max(1, int(batch_size))
        for _ in range(strata - 1):
            end = min(len(top_z), start + width)
            if start < end:
                edges.append((start, end))
            start = end
            width *= 2
            if start >= len(top_z):
                return edges
        if start < len(top_z):
            edges.append((start, len(top_z)))
        return edges

    def estimate_frontier_gated_tail(
        k: int,
        strata_edges: list[tuple[int, int]],
    ) -> tuple[float, float, float, int, int]:
        variance = 0.0
        expected_failures = 0.0
        unresolved_expected = 0.0
        audit_valid = 0
        audit_failures = 0
        eps = 1e-9

        frontier_start = max(0, int(k) - int(batch_size))
        frontier_end = int(k)
        frontier_measures = measures[frontier_start:frontier_end]
        frontier_valid = np.isfinite(frontier_measures)
        b_t = int(np.sum(frontier_valid))
        if b_t == 0:
            return 0.0, 0.0, 0.0, 0, 0
        c_t = int(np.sum(is_failure(frontier_measures[frontier_valid])))
        p_hat_t = (c_t + frontier_beta_alpha) / (
            b_t + frontier_beta_alpha + frontier_beta_beta
        )
        p_hat_t = min(max(float(p_hat_t), eps), 1.0 - eps)

        for start_rank, end_rank in strata_edges:
            n_weight = int(end_rank) - int(start_rank)
            if n_weight <= 0:
                continue
            layer_measures = measures[start_rank:end_rank]
            valid = np.isfinite(layer_measures)
            n_h = int(np.sum(valid))
            m_h = int(np.sum(is_failure(layer_measures[valid]))) if n_h > 0 else 0
            m_unverified = n_weight - n_h
            audit_valid += n_h
            audit_failures += m_h
            if m_unverified <= 0:
                expected_failures += m_h
                continue

            alpha_h = tail_prior_strength * p_hat_t + m_h
            beta_h = tail_prior_strength * (1.0 - p_hat_t) + n_h - m_h
            alpha_h = max(eps, float(alpha_h))
            beta_h = max(eps, float(beta_h))
            mu_h = alpha_h / (alpha_h + beta_h)
            sigma2_h = (alpha_h * beta_h) / (
                (alpha_h + beta_h) ** 2 * (alpha_h + beta_h + 1.0)
            )
            var_fh = (
                m_unverified * mu_h * (1.0 - mu_h)
                + m_unverified * (m_unverified - 1.0) * sigma2_h
            )
            variance += var_fh / (mc_samples**2)
            expected_failures += m_h + m_unverified * mu_h
            unresolved_expected += m_unverified * mu_h

        return (
            float(expected_failures),
            float(unresolved_expected),
            float(variance),
            int(audit_valid),
            int(audit_failures),
        )

    for round_idx, k in enumerate(range(batch_size, max_top_k + 1, batch_size), start=1):
        k = min(int(k), int(max_top_k), len(top_z))
        validate_positions(range(previous_k, k), f"LRTA coverage round {round_idx}")
        previous_k = k

        top_measures = measures[:k]
        top_valid = np.isfinite(top_measures)
        top_failures = int(np.sum(is_failure(top_measures[top_valid])))
        pf_top = float(top_failures / mc_samples)

        sat = float("inf")
        density = float("inf")
        if len(rounds) >= coverage_window:
            old = rounds[-coverage_window]
            old_failures = int(old["tail_failure_count"])
            old_k = int(old["top_k"])
            delta_failures = top_failures - old_failures
            delta_k = max(1, k - old_k)
            sat = float(delta_failures / max(top_failures, 1))
            boundary_density = delta_failures / delta_k
            average_density = top_failures / max(k, 1)
            density = float(boundary_density / max(average_density, 1e-12))

        audit_edges = tail_audit_edges(k)
        frontier_edges = audit_edges[:-1] if len(audit_edges) > 1 else []
        sampled_audit_edges = audit_edges if global_tail_audit_enabled else frontier_edges
        for layer, (start_rank, end_rank) in enumerate(sampled_audit_edges, start=1):
            layer_positions = np.arange(start_rank, end_rank, dtype=np.int64)
            sample_n = min(int(audit_per_layer), len(layer_positions))
            if sample_n <= 0:
                continue
            sampled = rng.choice(layer_positions, size=sample_n, replace=False)
            validate_positions(sampled.tolist(), f"LRTA audit round {round_idx} layer {layer + 1}")

        frontier_tail_estimated, _, frontier_tail_variance, _, frontier_audit_failures = (
            estimate_frontier_gated_tail(k, frontier_edges)
        )
        global_tail_estimated, unresolved_tail_failures, global_tail_variance, audit_valid, audit_failures = (
            estimate_frontier_gated_tail(k, audit_edges)
        )

        audit_variance = 0.0
        residual_variance = 0.0
        for start_rank, end_rank in frontier_edges:
            layer_measures = measures[start_rank:end_rank]
            valid = np.isfinite(layer_measures)
            n_h = int(np.sum(valid))
            if n_h == 0:
                continue
            m_h = int(np.sum(is_failure(layer_measures[valid])))
            n_weight = end_rank - start_rank
            p_tilde = (m_h + 1.0) / (n_h + 2.0)
            audit_variance += (
                (n_weight / mc_samples) ** 2
                * p_tilde
                * (1.0 - p_tilde)
                / max(n_h, 1)
            )
            residual_variance += (
                n_weight
                / (mc_samples**2)
                * n_h
                * p_tilde
                * (1.0 - p_tilde)
                / max(n_h, 1)
            )

        # Match the HOIST stopping convention: Pf uses only SPICE-confirmed
        # failures, while unresolved retained-tail mass enters the FOM.
        verified_tail_failures = top_failures + max(0, int(frontier_audit_failures))
        pf = float(verified_tail_failures / mc_samples)
        v_mc = pf * max(1.0 - pf, 0.0) / mc_samples
        unverified_variance = float(frontier_tail_variance)
        local_v_total = float(v_mc + audit_variance + residual_variance + unverified_variance)
        local_fom = float(np.sqrt(local_v_total) / pf) if pf > 0.0 else float("inf")
        local_fom_ok = local_fom <= fom_target
        if not global_tail_audit_enabled:
            local_fom_stable_rounds = local_fom_stable_rounds + 1 if local_fom_ok else 0
            if local_fom_stable_rounds >= 3:
                global_tail_audit_enabled = True

        tail_upper_failures = unresolved_tail_failures + (
            tail_closure_z * np.sqrt(global_tail_variance) * mc_samples
        )
        tail_closure_ratio = tail_upper_failures / max(verified_tail_failures, 1.0)
        tail_fom_scale = tail_closure_weight / max(float(eta), 1e-300)
        tail_fom_raw = min(tail_closure_fom_cap, tail_closure_ratio * tail_fom_scale)
        tail_fom_excess = min(
            tail_closure_fom_cap,
            max(0.0, tail_closure_ratio - float(eta)) * tail_fom_scale,
        )
        # Avoid a step-like FOM drop when the frontier audit first sees a clean
        # layer.  The tail-risk penalty may increase immediately, but it is
        # released gradually as repeated rounds support closure.
        smoothed_tail_fom = max(float(tail_fom_excess), float(smoothed_tail_fom) * tail_closure_decay)
        tail_closure_variance = (smoothed_tail_fom * pf) ** 2
        reported_audit_variance = float(audit_variance + residual_variance)
        tail_variance = float(unverified_variance + tail_closure_variance)
        v_total = float(v_mc + reported_audit_variance + tail_variance)
        fom = float(np.sqrt(v_total) / pf) if pf > 0.0 else float("inf")
        coverage_ok = len(rounds) >= coverage_window
        fom_ok = fom <= fom_target
        converged = coverage_ok and fom_ok
        row: dict[str, float | int] = {
            "round": round_idx,
            "top_k": k,
            "valid_top_spice": int(np.sum(top_valid)),
            "tail_failure_count": top_failures,
            "audit_valid_spice": audit_valid,
            "audit_failure_count": audit_failures,
            "tail_estimated_failures": frontier_tail_estimated,
            "tail_unresolved_failures": unresolved_tail_failures,
            "tail_upper_failures": tail_upper_failures,
            "pf_top_only": pf_top,
            "failure_probability": pf,
            "yield": 1.0 - pf,
            "v_mc": v_mc,
            "v_audit": reported_audit_variance,
            "v_tail": tail_variance,
            "v_audit_strata": audit_variance,
            "v_residual_diag": residual_variance,
            "v_tail_beta_diag": unverified_variance,
            "v_tail_closure_diag": tail_closure_variance,
            "v_local_total": local_v_total,
            "v_total": v_total,
            "local_fom": local_fom,
            "fom": fom,
            "tail_closure_ratio": tail_closure_ratio,
            "tail_closed": int(tail_closure_ratio <= float(eta)),
            "global_tail_audit": int(global_tail_audit_enabled),
            "tail_fom": tail_fom_excess,
            "tail_fom_smoothed": smoothed_tail_fom,
            "tail_fom_raw": tail_fom_raw,
            "s_sat": sat,
            "s_density": density,
            "u_tail": tail_upper_failures / mc_samples,
            "coverage_ok": int(coverage_ok),
            "local_fom_ok": int(local_fom_ok),
            "fom_ok": int(fom_ok),
            "converged": int(converged),
            "spice_calls": int(oracle.calls),
        }
        rounds.append(row)
        print(
            f"LRTA coverage round={round_idx} K={k} C={top_failures} "
            f"pf={pf:.6e} fom={fom:.4f} "
            f"Ssat={sat:.4g} Sdensity={density:.4g} "
            f"Utail={tail_upper_failures / mc_samples:.4e}"
        )
        if converged:
            status = "converged"
            stop_round = row
            break
        if oracle.remaining <= 0:
            status = "budget_exhausted"
            stop_round = row
            break

    if stop_round is None and rounds:
        stop_round = rounds[-1]
    if trace_path and rounds:
        path = Path(trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(rounds[0].keys())
        lines = ["\t".join(keys)]
        for row in rounds:
            lines.append("\t".join(str(row[key]) for key in keys))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if stop_round is None:
        stop_round = {
            "failure_probability": 0.0,
            "fom": float("inf"),
            "v_total": float("inf"),
        }
        status = "no_rounds"
    pf = float(stop_round["failure_probability"])
    se = float(np.sqrt(float(stop_round.get("v_total", 0.0))))
    return pf, se, status, stop_round, rounds


def project_to_boundary(
    oracle: SpiceOracle,
    point: np.ndarray,
    threshold: float,
    objective: str,
    steps: int,
) -> np.ndarray:
    point = np.asarray(point, dtype=np.float64)
    lo = np.zeros_like(point)
    hi = point.copy()
    for _ in range(max(0, steps)):
        if oracle.remaining <= 0:
            break
        mid = 0.5 * (lo + hi)
        batch = oracle.evaluate(mid[None, :], "LRTA boundary projection")
        if not batch.valid[0]:
            break
        failed = bool(failure_mask(batch.measure, threshold, objective)[0])
        if failed:
            hi = mid
        else:
            lo = mid
    return hi


def evaluate_tail_npz(
    model: LowRankTensorRegressor,
    path: str | Path,
    threshold: float,
    threshold_norm: float,
    objective: str,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    device: str,
    batch_size: int,
) -> dict[str, float | int]:
    data = np.load(path)
    z = data["z"].reshape(len(data["z"]), -1).astype(np.float32)
    measure = data["measure"].astype(np.float64)
    valid = np.isfinite(measure)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(z), batch_size):
            x = (z[start : start + batch_size] - x_mean.reshape(1, -1)) / x_std.reshape(1, -1)
            preds.append(model(torch.from_numpy(x).to(device)).detach().cpu().numpy())
    pred = np.concatenate(preds)
    if objective == "max":
        true_fail = measure[valid] >= threshold
        pred_fail = pred[valid] >= threshold_norm
    else:
        true_fail = measure[valid] <= threshold
        pred_fail = pred[valid] <= threshold_norm
    mae_norm = float(np.mean(np.abs(pred[valid] - ((measure[valid] - float(data["nom_measure"])) / float(data["dev_std"])))))
    return {
        "tail_valid": int(valid.sum()),
        "tail_true_failures": int(true_fail.sum()),
        "tail_pred_failures": int(pred_fail.sum()),
        "tail_precision": float(np.sum(true_fail & pred_fail) / max(1, pred_fail.sum())),
        "tail_recall": float(np.sum(true_fail & pred_fail) / max(1, true_fail.sum())),
        "tail_pred_norm_min": float(np.min(pred[valid])),
        "tail_pred_norm_max": float(np.max(pred[valid])),
        "tail_mae_norm": mae_norm,
    }


def run(
    training: LrtaTraining,
    threshold: float,
    objective: str,
    rank2: int,
    rank3: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    val_fraction: float,
    patience: int,
    mc_samples: int,
    mc_batch_size: int,
    device: str,
    seed: int,
    tail_weight: float = 1.0,
    tail_verify: str | None = None,
    calibrate_tail_threshold_flag: bool = False,
) -> tuple[YieldEstimate, LrtaTrace]:
    started = time.time()
    model, x_mean, x_std, trace = train_lrta(
        training=training,
        rank2=rank2,
        rank3=rank3,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        val_fraction=val_fraction,
        patience=patience,
        device=device,
        seed=seed,
        tail_threshold_norm=(threshold - training.nom_measure) / training.dev_std,
        tail_weight=tail_weight,
    )
    threshold_norm = (threshold - training.nom_measure) / training.dev_std
    pf, se, mc_failures = predict_mc_probability(
        model=model,
        dim=training.x.shape[1],
        threshold_norm=threshold_norm,
        objective=objective,
        x_mean=x_mean,
        x_std=x_std,
        mc_samples=mc_samples,
        batch_size=mc_batch_size,
        device=device,
        seed=seed + 1009,
    )
    metadata: dict[str, str | int | float] = {
        "status": "completed",
        "estimator": "model_mc_calibrated" if calibrate_tail_threshold_flag and tail_verify else "model_mc",
        "model_form": "low_rank_hermite_tensor",
        "training_samples": len(training.x),
        "rank2": rank2,
        "rank3": rank3,
        "epochs_completed": trace.epoch[-1] if trace.epoch else 0,
        "train_loss": trace.train_loss[-1] if trace.train_loss else float("nan"),
        "val_loss": trace.val_loss[-1] if trace.val_loss else float("nan"),
        "mc_samples": mc_samples,
        "mc_failures": mc_failures,
        "raw_model_failure_probability": pf,
        "raw_model_standard_error": se,
        "raw_model_mc_failures": mc_failures,
        "threshold": threshold,
        "threshold_norm": threshold_norm,
        "objective": objective,
        "seed": seed,
        "nom_measure": training.nom_measure,
        "dev_std": training.dev_std,
    }
    if tail_verify:
        metadata.update(
            evaluate_tail_npz(
                model=model,
                path=tail_verify,
                threshold=threshold,
                threshold_norm=threshold_norm,
                objective=objective,
                x_mean=x_mean,
                x_std=x_std,
                device=device,
                batch_size=mc_batch_size,
            )
        )
        if calibrate_tail_threshold_flag:
            calibration = calibrated_tail_threshold(
                model=model,
                path=tail_verify,
                threshold=threshold,
                threshold_norm=threshold_norm,
                objective=objective,
                x_mean=x_mean,
                x_std=x_std,
                device=device,
                batch_size=mc_batch_size,
            )
            metadata.update(calibration)
            pf, se, mc_failures = predict_mc_probability(
                model=model,
                dim=training.x.shape[1],
                threshold_norm=float(calibration["calibrated_threshold_norm"]),
                objective=objective,
                x_mean=x_mean,
                x_std=x_std,
                mc_samples=mc_samples,
                batch_size=mc_batch_size,
                device=device,
                seed=seed + 2003,
            )
            metadata["mc_failures"] = mc_failures
            metadata["calibrated_model_failure_probability"] = pf
            metadata["calibrated_model_standard_error"] = se
            metadata["calibrated_model_mc_failures"] = mc_failures
    return (
        YieldEstimate(
            method="lrta",
            failure_probability=pf,
            standard_error=se,
            spice_calls=len(training.x),
            failed_spice_calls=0,
            elapsed_seconds=time.time() - started,
            metadata=metadata,
        ),
        trace,
    )


def run_active(
    circuit: CircuitSpec,
    training: LrtaTraining | None,
    threshold: float,
    objective: str,
    rank2: int,
    rank3: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    val_fraction: float,
    patience: int,
    mc_samples: int,
    mc_batch_size: int,
    device: str,
    seed: int,
    spice_budget: int,
    spice_timeout: int,
    initial_samples: int,
    initial_method: str,
    initial_scale: float,
    active_rounds: int,
    active_batch: int,
    candidate_pool: int,
    candidate_scale: float,
    exploration_ratio: float,
    fom_target: float,
    tail_weight: float,
    is_rounds: int,
    is_batch: int,
    is_scale: float,
    is_nominal_ratio: float,
    is_centers: int,
    boundary_steps: int,
    min_active_rounds: int = 0,
    min_active_failures: int = 1,
    pf_stability_tol: float = 1.0,
    progress_path: str | Path | None = None,
    tail_verify: str | None = None,
    calibrate_tail_threshold_flag: bool = False,
    coverage_audit: bool = False,
    coverage_max_top_k: int = 5000,
    coverage_batch_size: int = 100,
    coverage_window: int = 5,
    coverage_audit_layers: int = 3,
    coverage_audit_per_layer: int = 100,
    coverage_tau_sat: float = 0.02,
    coverage_tau_density: float = 0.05,
    coverage_eta: float = 0.05,
    coverage_trace_path: str | Path | None = None,
) -> tuple[YieldEstimate, LrtaTrace, LrtaActiveTrace]:
    started = time.time()
    rng = np.random.default_rng(seed)
    oracle = SpiceOracle(circuit, spice_budget, spice_timeout)
    source_training_samples = 0 if training is None else len(training.x)
    active_trace = LrtaActiveTrace([], [], [], [], [], [], [], [], [])
    all_active_failures = 0
    failure_centers: list[np.ndarray] = []
    failure_measures: list[float] = []
    best_measure = -float("inf") if objective == "max" else float("inf")
    last_trace = LrtaTrace([], [], [])
    stop_reason = "not_started"

    def write_progress() -> None:
        if progress_path is None:
            return
        rows = [
            "round\tspice_calls\ttraining_samples\tactive_failures\tbest_measure"
            "\tpredicted_pf\tpredicted_fom\trelative_pf_change\tstable"
        ]
        for values in zip(
            active_trace.round,
            active_trace.spice_calls,
            active_trace.training_samples,
            active_trace.active_failures,
            active_trace.best_measure,
            active_trace.predicted_pf,
            active_trace.predicted_fom,
            active_trace.relative_pf_change,
            active_trace.stable,
        ):
            rows.append(
                f"{values[0]}\t{values[1]}\t{values[2]}\t{values[3]}"
                f"\t{values[4]:.12e}\t{values[5]:.12e}\t{values[6]:.12e}"
                f"\t{values[7]:.12e}\t{values[8]}"
            )
        Path(progress_path).parent.mkdir(parents=True, exist_ok=True)
        Path(progress_path).write_text("\n".join(rows) + "\n", encoding="utf-8")

    if training is None:
        if oracle.remaining <= 0:
            raise RuntimeError("LRTA fresh training requires positive SPICE budget")
        nominal_batch = oracle.evaluate(
            np.zeros((1, circuit.dimension), dtype=np.float64),
            "LRTA nominal",
        )
        valid_nominal = nominal_batch.measure[nominal_batch.valid]
        if len(valid_nominal) == 0:
            raise RuntimeError("LRTA nominal SPICE simulation failed")
        nom_measure = float(valid_nominal[0])
        init_n = min(initial_samples, oracle.remaining)
        if init_n <= 0:
            raise RuntimeError("LRTA fresh training requires --initial-samples > 0")
        init_z = initial_samples_z(seed, init_n, circuit.dimension, initial_scale, initial_method)
        init_batch = oracle.evaluate(init_z, f"LRTA initialization {initial_method}")
        combined_z = np.concatenate([nominal_batch.z, init_batch.z], axis=0)
        combined_measure = np.concatenate([nominal_batch.measure, init_batch.measure], axis=0)
        training = training_from_spice_batch(
            z=combined_z,
            measure=combined_measure,
            nom_measure=nom_measure,
        )
        valid_measure = init_batch.measure[init_batch.valid]
        if len(valid_measure):
            if objective == "max":
                best_measure = max(best_measure, float(np.max(valid_measure)))
            else:
                best_measure = min(best_measure, float(np.min(valid_measure)))
            failed = failure_mask(valid_measure, threshold, objective)
            all_active_failures += int(np.sum(failed))
            for z_row, measure in zip(init_batch.z[init_batch.valid][failed], valid_measure[failed]):
                failure_centers.append(np.asarray(z_row, dtype=np.float64))
                failure_measures.append(float(measure))
    elif initial_samples > 0 and oracle.remaining > 0:
        init_n = min(initial_samples, oracle.remaining)
        init_z = initial_samples_z(seed, init_n, circuit.dimension, initial_scale, initial_method)
        init_batch = oracle.evaluate(init_z, f"LRTA initialization {initial_method}")
        valid_measure = init_batch.measure[init_batch.valid]
        if len(valid_measure):
            if objective == "max":
                best_measure = max(best_measure, float(np.max(valid_measure)))
            else:
                best_measure = min(best_measure, float(np.min(valid_measure)))
            failed = failure_mask(valid_measure, threshold, objective)
            all_active_failures += int(np.sum(failed))
            for z_row, measure in zip(init_batch.z[init_batch.valid][failed], valid_measure[failed]):
                failure_centers.append(np.asarray(z_row, dtype=np.float64))
                failure_measures.append(float(measure))
        training, _ = append_spice_batch(training, init_batch.z, init_batch.measure)

    assert training is not None
    threshold_norm = (threshold - training.nom_measure) / training.dev_std
    model: LowRankTensorRegressor | None = None
    x_mean = x_std = None
    pf = se = float("nan")
    mc_failures = 0
    for round_index in range(0, active_rounds + 1):
        model, x_mean, x_std, last_trace = train_lrta(
            training=training,
            rank2=rank2,
            rank3=rank3,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            val_fraction=val_fraction,
            patience=patience,
            device=device,
            seed=seed + round_index * 17,
            tail_threshold_norm=threshold_norm,
            tail_weight=tail_weight,
        )
        pf, se, mc_failures = predict_mc_probability(
            model=model,
            dim=training.x.shape[1],
            threshold_norm=threshold_norm,
            objective=objective,
            x_mean=x_mean,
            x_std=x_std,
            mc_samples=mc_samples,
            batch_size=mc_batch_size,
            device=device,
            seed=seed + 1009 + round_index,
        )
        fom = se / pf if pf > 0 else float("inf")
        if active_trace.predicted_pf and pf > 0 and active_trace.predicted_pf[-1] > 0:
            rel_change = abs(pf - active_trace.predicted_pf[-1]) / max(abs(active_trace.predicted_pf[-1]), 1e-300)
        else:
            rel_change = float("inf")
        enough_rounds = round_index >= max(0, min_active_rounds)
        enough_failures = all_active_failures >= max(0, min_active_failures)
        stable = (
            pf > 0
            and fom <= fom_target
            and enough_rounds
            and enough_failures
            and (
                round_index == 0
                if min_active_rounds <= 0 and not active_trace.predicted_pf
                else rel_change <= pf_stability_tol
            )
        )
        active_trace.round.append(round_index)
        active_trace.spice_calls.append(oracle.calls)
        active_trace.training_samples.append(len(training.x))
        active_trace.active_failures.append(all_active_failures)
        active_trace.best_measure.append(best_measure)
        active_trace.predicted_pf.append(pf)
        active_trace.predicted_fom.append(fom)
        active_trace.relative_pf_change.append(rel_change)
        active_trace.stable.append(1 if stable else 0)
        write_progress()
        if round_index >= active_rounds or oracle.remaining <= 0:
            stop_reason = "max_rounds" if round_index >= active_rounds else "budget_exhausted"
            break
        if stable and not coverage_audit:
            stop_reason = "converged"
            break

        pool_n = max(active_batch, candidate_pool)
        pool = rng.standard_normal((pool_n, circuit.dimension)).astype(np.float32) * float(candidate_scale)
        pred = predict_values(
            model=model,
            x=pool,
            x_mean=x_mean,
            x_std=x_std,
            batch_size=mc_batch_size,
            device=device,
        )
        selected = select_boundary_active_indices(
            pred=pred,
            threshold_norm=threshold_norm,
            objective=objective,
            count=min(active_batch, oracle.remaining),
            rng=rng,
            exploration_ratio=exploration_ratio,
        )
        if len(selected) == 0:
            break
        active_z = pool[selected].astype(np.float64)
        active_batch_result = oracle.evaluate(active_z, f"LRTA active round {round_index + 1}")
        valid_measure = active_batch_result.measure[active_batch_result.valid]
        if len(valid_measure):
            if objective == "max":
                best_measure = max(best_measure, float(np.max(valid_measure)))
            else:
                best_measure = min(best_measure, float(np.min(valid_measure)))
            failed = failure_mask(valid_measure, threshold, objective)
            all_active_failures += int(np.sum(failed))
            for z_row, measure in zip(
                active_batch_result.z[active_batch_result.valid][failed],
                valid_measure[failed],
            ):
                failure_centers.append(np.asarray(z_row, dtype=np.float64))
                failure_measures.append(float(measure))
        training, _ = append_spice_batch(training, active_batch_result.z, active_batch_result.measure)
    if stop_reason == "not_started":
        stop_reason = "loop_completed"

    assert model is not None and x_mean is not None and x_std is not None
    model_pf = pf
    model_se = se
    model_failures = mc_failures
    estimator = "model_mc"
    is_samples = 0
    is_failures = 0
    is_rounds_completed = 0
    if is_rounds > 0 and failure_centers and oracle.remaining > 0:
        centers = np.asarray(failure_centers, dtype=np.float64)
        measures = np.asarray(failure_measures, dtype=np.float64)
        if objective == "max":
            order = np.argsort(-measures)
        else:
            order = np.argsort(measures)
        centers = centers[order[: max(1, min(is_centers, len(order)))]]
        if boundary_steps > 0:
            projected: list[np.ndarray] = []
            for center in centers:
                if oracle.remaining <= 0:
                    break
                projected.append(
                    project_to_boundary(
                        oracle=oracle,
                        point=center,
                        threshold=threshold,
                        objective=objective,
                        steps=boundary_steps,
                    )
                )
            if projected:
                centers = np.asarray(projected, dtype=np.float64)
        contributions_fail: list[np.ndarray] = []
        contributions_logw: list[np.ndarray] = []
        nominal_ratio = float(np.clip(is_nominal_ratio, 0.0, 0.95))
        for round_idx in range(1, is_rounds + 1):
            if oracle.remaining <= 0:
                break
            count = min(is_batch, oracle.remaining)
            from_nominal = rng.random(count) < nominal_ratio
            samples = np.empty((count, circuit.dimension), dtype=np.float64)
            n_nominal = int(from_nominal.sum())
            if n_nominal:
                samples[from_nominal] = rng.standard_normal((n_nominal, circuit.dimension))
            if n_nominal < count:
                samples[~from_nominal] = sample_isotropic_mixture(
                    rng,
                    count - n_nominal,
                    centers,
                    is_scale,
                )
            batch = oracle.evaluate(samples, f"LRTA-guided IS round {round_idx}")
            valid = batch.valid
            valid_z = batch.z[valid]
            valid_measure = batch.measure[valid]
            if len(valid_measure) == 0:
                continue
            failed = failure_mask(valid_measure, threshold, objective)
            log_nom = standard_normal_logpdf(valid_z)
            log_mix = isotropic_mixture_logpdf(valid_z, centers, is_scale)
            if nominal_ratio <= 0.0:
                log_prop = log_mix
            else:
                log_prop = np.logaddexp(
                    math.log(nominal_ratio) + log_nom,
                    math.log1p(-nominal_ratio) + log_mix,
                )
            contributions_fail.append(failed)
            contributions_logw.append(log_nom - log_prop)
            all_fail = np.concatenate(contributions_fail)
            all_logw = np.concatenate(contributions_logw)
            pf, se = weighted_probability(all_fail, all_logw)
            estimator = "guided_is"
            is_samples = int(len(all_fail))
            is_failures = int(np.sum(all_fail))
            is_rounds_completed = round_idx
            if pf > 0 and se / pf <= fom_target:
                break

    calibration: dict[str, float | int] = {}
    if estimator == "model_mc" and tail_verify and calibrate_tail_threshold_flag:
        calibration = calibrated_tail_threshold(
            model=model,
            path=tail_verify,
            threshold=threshold,
            threshold_norm=threshold_norm,
            objective=objective,
            x_mean=x_mean,
            x_std=x_std,
            device=device,
            batch_size=mc_batch_size,
        )
        pf, se, mc_failures = predict_mc_probability(
            model=model,
            dim=training.x.shape[1],
            threshold_norm=float(calibration["calibrated_threshold_norm"]),
            objective=objective,
            x_mean=x_mean,
            x_std=x_std,
            mc_samples=mc_samples,
            batch_size=mc_batch_size,
            device=device,
            seed=seed + 2003,
        )
        estimator = "model_mc_calibrated"

    fom_value = se / pf if pf > 0 else float("inf")
    final_stable = bool(
        pf > 0
        and fom_value <= fom_target
        and (active_trace.round[-1] if active_trace.round else 0) >= max(0, min_active_rounds)
        and all_active_failures >= max(0, min_active_failures)
        and (active_trace.stable[-1] == 1 if active_trace.stable else False)
    )
    final_status = "converged" if final_stable else ("not_converged_after_calibration" if stop_reason == "converged" else stop_reason)
    metadata: dict[str, str | int | float] = {
        "status": final_status,
        "stop_reason": stop_reason,
        "estimator": estimator,
        "model_form": "low_rank_hermite_tensor",
        "active_selector": "near_threshold_boundary",
        "training_samples": len(training.x),
        "rank2": rank2,
        "rank3": rank3,
        "epochs_completed": last_trace.epoch[-1] if last_trace.epoch else 0,
        "train_loss": last_trace.train_loss[-1] if last_trace.train_loss else float("nan"),
        "val_loss": last_trace.val_loss[-1] if last_trace.val_loss else float("nan"),
        "mc_samples": mc_samples,
        "mc_failures": mc_failures,
        "model_failure_probability": model_pf,
        "model_standard_error": model_se,
        "model_mc_failures": model_failures,
        "raw_model_failure_probability": model_pf,
        "raw_model_standard_error": model_se,
        "raw_model_mc_failures": model_failures,
        "active_spice_calls": oracle.calls,
        "active_failures": all_active_failures,
        "failure_centers": len(failure_centers),
        "best_measure": best_measure,
        "initial_samples": initial_samples,
        "initial_method": initial_method,
        "initial_scale": initial_scale,
        "active_rounds_completed": active_trace.round[-1] if active_trace.round else 0,
        "active_batch": active_batch,
        "min_active_rounds": min_active_rounds,
        "min_active_failures": min_active_failures,
        "pf_stability_tol": pf_stability_tol,
        "final_relative_pf_change": active_trace.relative_pf_change[-1] if active_trace.relative_pf_change else float("inf"),
        "final_stable": int(final_stable),
        "candidate_pool": candidate_pool,
        "candidate_scale": candidate_scale,
        "exploration_ratio": exploration_ratio,
        "tail_weight": tail_weight,
        "is_rounds_completed": is_rounds_completed,
        "is_samples": is_samples,
        "is_failures": is_failures,
        "is_scale": is_scale,
        "is_nominal_ratio": is_nominal_ratio,
        "is_centers": min(is_centers, len(failure_centers)) if failure_centers else 0,
        "boundary_steps": boundary_steps,
        "fom": fom_value,
        "threshold": threshold,
        "threshold_norm": threshold_norm,
        "objective": objective,
        "seed": seed,
        "nom_measure": training.nom_measure,
        "dev_std": training.dev_std,
    }
    if tail_verify:
        metadata.update(
            evaluate_tail_npz(
                model=model,
                path=tail_verify,
                threshold=threshold,
                threshold_norm=threshold_norm,
                objective=objective,
                x_mean=x_mean,
                x_std=x_std,
                device=device,
                batch_size=mc_batch_size,
            )
        )
    if calibration:
        metadata.update(calibration)
        metadata["calibrated_model_failure_probability"] = pf
        metadata["calibrated_model_standard_error"] = se
        metadata["calibrated_model_mc_failures"] = mc_failures
    if coverage_audit and estimator.startswith("model_mc"):
        coverage_pf, coverage_se, coverage_status, coverage_row, coverage_rounds = coverage_audit_probability(
            oracle=oracle,
            model=model,
            dim=training.x.shape[1],
            threshold=threshold,
            objective=objective,
            x_mean=x_mean,
            x_std=x_std,
            mc_samples=mc_samples,
            mc_batch_size=mc_batch_size,
            device=device,
            seed=seed + 3001,
            max_top_k=coverage_max_top_k,
            batch_size=coverage_batch_size,
            coverage_window=coverage_window,
            audit_layers=coverage_audit_layers,
            audit_per_layer=coverage_audit_per_layer,
            tau_sat=coverage_tau_sat,
            tau_density=coverage_tau_density,
            eta=coverage_eta,
            fom_target=fom_target,
            trace_path=coverage_trace_path,
        )
        metadata["pre_coverage_estimator"] = estimator
        metadata["pre_coverage_failure_probability"] = pf
        metadata["pre_coverage_standard_error"] = se
        metadata["pre_coverage_fom"] = fom_value
        metadata["coverage_status"] = coverage_status
        metadata["coverage_rounds"] = len(coverage_rounds)
        for key, value in coverage_row.items():
            metadata[f"coverage_{key}"] = value
        pf = coverage_pf
        se = coverage_se
        estimator = "model_mc_coverage_audit"
        fom_value = se / pf if pf > 0 else float("inf")
        final_status = "converged" if coverage_status == "converged" else coverage_status
        metadata["status"] = final_status
        metadata["estimator"] = estimator
        metadata["fom"] = fom_value
    return (
        YieldEstimate(
            method="lrta",
            failure_probability=pf,
            standard_error=se,
            spice_calls=source_training_samples + oracle.calls,
            failed_spice_calls=oracle.failed_calls,
            elapsed_seconds=time.time() - started,
            metadata=metadata,
        ),
        last_trace,
        active_trace,
    )
