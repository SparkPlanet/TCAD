from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from baselines.shared.circuit import CircuitSpec
from baselines.shared.directions import sparse_direction_candidates
from baselines.shared.initialization import (
    collect_failures,
    load_initial_failure_cache,
    save_initial_failure_cache,
)
from baselines.shared.oracle import OracleBatch, SpiceOracle
from baselines.shared.result import YieldEstimate
from baselines.shared.statistics import (
    failure_mask,
    isotropic_mixture_logpdf,
    sample_isotropic_mixture,
    standard_normal_logpdf,
)


class Oracle(Protocol):
    calls: int
    failed_calls: int

    @property
    def remaining(self) -> int: ...

    def evaluate(self, z: np.ndarray, description: str) -> OracleBatch: ...


@dataclass(frozen=True)
class AisConfig:
    """OpenYield AIS: equal-weight GMM built from top weighted failures, updated
    each round by merging old and new failures and selecting the most important."""

    initial_failures: int = 150
    pilot_batch: int = 50
    initial_samples: int | None = None
    initial_method: str = "gaussian"
    initial_bound: float = 1.0
    proposal_variance: float = 1.0
    nominal_ratio: float = 0.1
    anchor_ratio: float = 0.8
    is_batch: int = 512
    samples_per_center: int = 1
    retained_centers: int = 150
    min_rounds: int = 35
    max_rounds: int | None = None
    fom_window: int = 11
    fom_target: float = 0.05
    initial_cache_in: str | None = None
    initial_cache_out: str | None = None
    systematic_beta: float | None = None
    center_shrink: float = 1.0

    def validate(self) -> None:
        if not 0.0 < self.center_shrink <= 1.0:
            raise ValueError("center_shrink must be in (0, 1]")
        positive = {
            "initial_failures": self.initial_failures,
            "pilot_batch": self.pilot_batch,
            "is_batch": self.is_batch,
            "samples_per_center": self.samples_per_center,
            "retained_centers": self.retained_centers,
            "min_rounds": self.min_rounds,
            "fom_window": self.fom_window,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.initial_bound <= 0:
            raise ValueError("initial_bound must be positive")
        if self.initial_method not in {"gaussian", "gaussian_direct", "lhs", "lhs_batch", "adaptive_lhs", "subspace_lhs", "scaled_mixture", "multi_directional", "screen_directional", "directional"}:
            raise ValueError(
                "initial_method must be 'gaussian', 'gaussian_direct', 'lhs', 'lhs_batch', 'adaptive_lhs', 'subspace_lhs', 'scaled_mixture', 'multi_directional', 'screen_directional', or 'directional'"
            )
        if self.proposal_variance <= 0:
            raise ValueError("proposal_variance must be positive")
        if not 0.0 < self.nominal_ratio < 1.0:
            raise ValueError("nominal_ratio must be in (0, 1)")
        if not 0.0 <= self.anchor_ratio <= 1.0:
            raise ValueError("anchor_ratio must be in [0, 1]")
        if self.systematic_beta is not None and not 0 < self.systematic_beta <= 1:
            raise ValueError("systematic_beta must be in (0, 1]")
        if self.fom_target < 0:
            raise ValueError("fom_target must be non-negative")
        if self.max_rounds is not None and self.max_rounds <= 0:
            raise ValueError("max_rounds must be positive when specified")


@dataclass(frozen=True)
class AisTrace:
    termination: str
    initial_samples: int
    captured_failures: int
    round_estimates: tuple[float, ...]
    cumulative_estimates: tuple[float, ...]
    foms: tuple[float, ...]
    round_spice_calls: tuple[int, ...]
    round_max_weights: tuple[float, ...]
    round_ess: tuple[float, ...]
    importance_samples: int
    importance_failures: int
    contribution_sum: float
    contribution_square_sum: float


def _append_progress_row(
    progress_log: Path | None,
    *,
    round_index: int,
    spice_calls: int,
    round_estimate: float,
    cumulative_estimate: float,
    fom: float,
    importance_samples: int,
    importance_failures: int,
    active_centers: int,
    max_weight: float,
    round_ess: float,
) -> None:
    if progress_log is None:
        return
    progress_log.parent.mkdir(parents=True, exist_ok=True)
    if round_index == 1:
        progress_log.write_text(
            "round\tspice_calls\tround_estimate\tcumulative_estimate\tfom"
            "\timportance_samples\timportance_failures\tactive_centers"
            "\tmax_weight\tround_ess\n",
            encoding="utf-8",
        )
    with progress_log.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{round_index}\t{spice_calls}\t{round_estimate:.12e}"
            f"\t{cumulative_estimate:.12e}\t{fom:.12e}"
            f"\t{importance_samples}\t{importance_failures}\t{active_centers}"
            f"\t{max_weight:.12e}\t{round_ess:.12e}\n"
        )


def _fom_from_window(estimates: list[float], window: int) -> float:
    if len(estimates) <= 1:
        return float("inf")
    recent = estimates[-window:]
    mean = np.mean(recent)
    if mean <= 0:
        return float("inf")
    return float(np.std(recent) / mean)


def _relative_standard_error(total: float, total_sq: float, count: int) -> float:
    if count <= 1:
        return float("inf")
    estimate = total / count
    if estimate <= 0.0:
        return float("inf")
    variance = (total_sq - count * estimate * estimate) / (count - 1)
    return math.sqrt(max(0.0, variance) / count) / estimate


def _resample_by_importance(
    log_f: np.ndarray,
    log_g: np.ndarray,
    failed: np.ndarray,
    z: np.ndarray,
    retain: int,
) -> np.ndarray:
    """Select top-*retain* failures ranked by log importance weight."""
    failed_z = z[failed]
    if len(failed_z) == 0:
        return np.empty((0, z.shape[1]), dtype=np.float64)
    weight = log_f[failed] - log_g[failed]
    order = np.argsort(weight)[::-1]
    return failed_z[order[:retain]]


def _systematic_indices(log_weights, beta, count, rng):
    weights = np.exp(beta * (log_weights - log_weights.max()))
    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    positions = (np.arange(count) + rng.random()) / count
    return np.searchsorted(cdf, positions, side="right")


def _project_anchor(
    oracle: Oracle,
    point: np.ndarray,
    threshold: float,
    objective: str,
    steps: int = 12,
) -> np.ndarray:
    norm = float(np.linalg.norm(point))
    if norm == 0.0 or oracle.remaining < 3:
        return point
    direction = point / norm
    origin = oracle.evaluate(np.zeros((1, len(point))), "AIS anchor origin")
    upper = oracle.evaluate(point[None, :], "AIS anchor upper")
    if (
        not origin.valid[0]
        or not upper.valid[0]
        or failure_mask(origin.measure, threshold, objective)[0]
        or not failure_mask(upper.measure, threshold, objective)[0]
    ):
        return point
    low, high = 0.0, norm
    for _ in range(steps):
        if oracle.remaining <= 4:
            break
        mid = 0.5 * (low + high)
        batch = oracle.evaluate(
            (direction * mid)[None, :], "AIS anchor boundary"
        )
        if not batch.valid[0]:
            break
        if failure_mask(batch.measure, threshold, objective)[0]:
            high = mid
        else:
            low = mid
    return direction * high


def _select_anchor(
    oracle: Oracle,
    failures: np.ndarray,
    threshold: float,
    objective: str,
) -> np.ndarray:
    candidates = sparse_direction_candidates(failures)
    mean_failure = np.mean(np.asarray(failures, dtype=np.float64), axis=0)
    if np.linalg.norm(mean_failure) > 0.0:
        candidates.append(mean_failure)
    if not candidates:
        return mean_failure

    best: np.ndarray | None = None
    best_norm = float("inf")
    for candidate in candidates:
        if oracle.remaining < 3:
            break
        projected = _project_anchor(oracle, candidate, threshold, objective)
        batch = oracle.evaluate(projected[None, :], "AIS anchor verify")
        if not batch.valid[0]:
            continue
        if not failure_mask(batch.measure, threshold, objective)[0]:
            continue
        norm = float(np.linalg.norm(projected))
        if norm < best_norm:
            best = projected
            best_norm = norm

    return best if best is not None else _project_anchor(
        oracle,
        mean_failure,
        threshold,
        objective,
    )


def run_with_oracle(
    oracle: Oracle,
    dimension: int,
    threshold: float,
    objective: str,
    seed: int,
    config: AisConfig,
    progress_log: Path | None = None,
) -> AisTrace:
    config.validate()
    rng = np.random.default_rng(seed)
    proposal_scale = math.sqrt(config.proposal_variance)

    # ---- phase 1: directional failure-boundary discovery ----
    initial_start = oracle.calls
    if config.initial_cache_in:
        cache = load_initial_failure_cache(
            config.initial_cache_in,
            dimension=dimension,
            threshold=threshold,
            objective=objective,
            target_count=config.initial_failures,
        )
        discovered = cache.points
        initial_samples = cache.spice_calls
        print(
            "initialization cache: loaded "
            f"{len(discovered)} failures accounting_spice={initial_samples} "
            f"path={config.initial_cache_in}",
            flush=True,
        )
    else:
        discovered = collect_failures(
            config.initial_method,
            oracle,
            rng,
            seed,
            dimension,
            threshold,
            objective,
            config.pilot_batch,
            config.initial_samples,
            config.initial_failures,
            config.initial_bound,
        )
        initial_samples = oracle.calls - initial_start
        if config.initial_cache_out and len(discovered) > 0:
            save_initial_failure_cache(
                config.initial_cache_out,
                points=discovered,
                spice_calls=initial_samples,
                dimension=dimension,
                threshold=threshold,
                objective=objective,
                method=config.initial_method,
                seed=seed,
            )
            print(
                "initialization cache: saved "
                f"{len(discovered)} failures accounting_spice={initial_samples} "
                f"path={config.initial_cache_out}",
                flush=True,
            )
    if len(discovered) == 0:
        return AisTrace(
            termination="no_initial_failure",
            initial_samples=initial_samples,
            captured_failures=0,
            round_estimates=(),
            cumulative_estimates=(),
            foms=(),
            round_spice_calls=(),
            round_max_weights=(),
            round_ess=(),
            importance_samples=0,
            importance_failures=0,
            contribution_sum=0.0,
            contribution_square_sum=0.0,
        )

    accounting_offset = initial_samples if config.initial_cache_in else 0
    centers = list(discovered)
    # The pilot seeds the first mixture. Only IS failures have a recorded p/q.
    history = np.empty((0, dimension))
    history_log_weights = np.empty(0)
    anchor = _select_anchor(
        oracle,
        np.asarray(centers, dtype=np.float64),
        threshold,
        objective,
    )

    # ---- phase 2: adaptive IS with resampled GMM ----
    round_estimates: list[float] = []
    cumulative_estimates: list[float] = []
    foms: list[float] = []
    round_spice_calls: list[int] = []
    round_max_weights: list[float] = []
    round_ess_values: list[float] = []
    contribution_sum = 0.0
    contribution_square_sum = 0.0
    importance_samples = 0
    importance_failures = 0
    rounds = 0
    termination = "budget_exhausted"

    while len(centers) and oracle.remaining:
        if config.max_rounds is not None and rounds >= config.max_rounds:
            termination = "max_rounds"
            break

        current = np.asarray(centers, dtype=np.float64)
        proposal_centers = np.vstack(
            [np.zeros((1, dimension)), anchor[None, :], current]
        )
        proposal_weights = np.concatenate(
            (
                [config.nominal_ratio],
                [(1.0 - config.nominal_ratio) * config.anchor_ratio],
                np.full(
                    len(current),
                    (1.0 - config.nominal_ratio)
                    * (1.0 - config.anchor_ratio)
                    / len(current),
                ),
            )
        )
        count = min(
            config.samples_per_center * len(current),
            config.is_batch,
            oracle.remaining,
        )
        # Shrink only the proposal means. Keep the true failure samples for adaptation.
        proposal_centers *= config.center_shrink
        samples = sample_isotropic_mixture(
            rng, count, proposal_centers, proposal_scale, proposal_weights
        )
        batch = oracle.evaluate(samples, f"AIS round {rounds + 1}")
        valid = batch.valid
        valid_z = batch.z[valid]
        failed = failure_mask(batch.measure[valid], threshold, objective)

        log_f = standard_normal_logpdf(valid_z)
        log_g = isotropic_mixture_logpdf(
            valid_z, proposal_centers, proposal_scale, proposal_weights
        )
        contributions = failed.astype(np.float64) * np.exp(
            np.clip(log_f - log_g, -745.0, 700.0)
        )
        if len(contributions):
            max_weight = float(np.max(contributions))
            round_sum = float(np.sum(contributions))
            round_sq_sum = float(np.sum(contributions * contributions))
            round_ess = (
                round_sum * round_sum / round_sq_sum
                if round_sq_sum > 0.0
                else 0.0
            )
        else:
            max_weight = 0.0
            round_ess = 0.0

        if len(contributions):
            contribution_sum += float(np.sum(contributions))
            contribution_square_sum += float(np.sum(contributions * contributions))
            importance_samples += len(contributions)
            importance_failures += int(np.sum(failed))
            round_estimates.append(float(np.mean(contributions)))
            cumulative_estimates.append(
                contribution_sum / importance_samples if importance_samples else float("nan")
            )
        else:
            round_estimates.append(float("nan"))
            cumulative_estimates.append(float("nan"))

        fom = _relative_standard_error(
            contribution_sum, contribution_square_sum, importance_samples
        )
        foms.append(fom)
        reported_spice = accounting_offset + oracle.calls
        round_spice_calls.append(reported_spice)
        round_max_weights.append(max_weight)
        round_ess_values.append(round_ess)

        if config.systematic_beta is None:
            old_log_g = isotropic_mixture_logpdf(
                current, proposal_centers, proposal_scale, proposal_weights
            )
            centers = _resample_by_importance(
                np.concatenate([standard_normal_logpdf(current), log_f]),
                np.concatenate([old_log_g, log_g]),
                np.concatenate([np.ones(len(current), dtype=bool), failed]),
                np.vstack([current, valid_z]),
                config.retained_centers,
            )
        elif failed.any():
            candidates = np.vstack([history, valid_z[failed]])
            scores = np.concatenate([history_log_weights, log_f[failed] - log_g[failed]])
            selected = _systematic_indices(scores, config.systematic_beta,
                                           config.retained_centers, rng)
            centers = candidates[selected]
            # Multiplicity applies only to the next proposal, never to past observations.
            unique = np.unique(selected)
            history = candidates[unique]
            history_log_weights = scores[unique]
        rounds += 1
        _append_progress_row(
            progress_log,
            round_index=rounds,
            spice_calls=reported_spice,
            round_estimate=round_estimates[-1],
            cumulative_estimate=cumulative_estimates[-1],
            fom=fom,
            importance_samples=importance_samples,
            importance_failures=importance_failures,
            active_centers=len(centers),
            max_weight=max_weight,
            round_ess=round_ess,
        )

        if rounds >= config.min_rounds and fom <= config.fom_target:
            termination = "converged"
            break

    return AisTrace(
        termination=termination,
        initial_samples=initial_samples,
        captured_failures=config.initial_failures,
        round_estimates=tuple(round_estimates),
        cumulative_estimates=tuple(cumulative_estimates),
        foms=tuple(foms),
        round_spice_calls=tuple(round_spice_calls),
        round_max_weights=tuple(round_max_weights),
        round_ess=tuple(round_ess_values),
        importance_samples=importance_samples,
        importance_failures=importance_failures,
        contribution_sum=contribution_sum,
        contribution_square_sum=contribution_square_sum,
    )


def estimate_from_trace(trace: AisTrace) -> tuple[float, float]:
    if trace.importance_samples == 0:
        return 0.0, 0.0
    estimate = trace.contribution_sum / trace.importance_samples
    if trace.importance_samples == 1:
        return estimate, 0.0
    variance = (
        trace.contribution_square_sum
        - trace.importance_samples * estimate * estimate
    ) / (trace.importance_samples - 1)
    standard_error = math.sqrt(max(0.0, variance) / trace.importance_samples)
    return estimate, standard_error


def run(
    circuit: CircuitSpec,
    threshold: float,
    objective: str,
    spice_budget: int,
    spice_timeout: int,
    seed: int,
    initial_failures: int,
    pilot_batch: int,
    proposal_scale: float,
    is_batch: int,
    samples_per_center: int,
    retained_centers: int,
    min_rounds: int,
    fom_window: int,
    fom_target: float,
    initial_bound: float = 1.0,
    nominal_ratio: float = 0.1,
    anchor_ratio: float = 0.8,
    initial_samples: int | None = None,
    initial_method: str = "gaussian",
    max_rounds: int | None = None,
    progress_log: str | Path | None = None,
    initial_cache_in: str | None = None,
    initial_cache_out: str | None = None,
    systematic_beta: float | None = None,
    center_shrink: float = 1.0,
) -> tuple[YieldEstimate, AisTrace]:
    started = time.time()
    effective_budget = spice_budget
    if initial_cache_in:
        cache = load_initial_failure_cache(
            initial_cache_in,
            dimension=circuit.dimension,
            threshold=threshold,
            objective=objective,
            target_count=initial_failures,
        )
        effective_budget = max(0, spice_budget - cache.spice_calls)
    oracle = SpiceOracle(circuit, effective_budget, spice_timeout)
    config = AisConfig(
        initial_failures=initial_failures,
        pilot_batch=pilot_batch,
        initial_bound=initial_bound,
        initial_samples=initial_samples,
        initial_method=initial_method,
        proposal_variance=proposal_scale**2,
        nominal_ratio=nominal_ratio,
        center_shrink=center_shrink,
        anchor_ratio=anchor_ratio,
        is_batch=is_batch,
        samples_per_center=samples_per_center,
        retained_centers=retained_centers,
        min_rounds=min_rounds,
        max_rounds=max_rounds,
        fom_window=fom_window,
        fom_target=fom_target,
        initial_cache_in=initial_cache_in,
        initial_cache_out=initial_cache_out,
        systematic_beta=systematic_beta,
    )
    trace = run_with_oracle(
        oracle,
        circuit.dimension,
        threshold,
        objective,
        seed,
        config,
        Path(progress_log) if progress_log is not None else None,
    )
    probability, standard_error = estimate_from_trace(trace)
    result = YieldEstimate(
        method="ais",
        failure_probability=probability,
        standard_error=standard_error,
        spice_calls=(
            trace.initial_samples + oracle.calls
            if initial_cache_in
            else oracle.calls
        ),
        failed_spice_calls=oracle.failed_calls,
        elapsed_seconds=time.time() - started,
        metadata={
            "status": trace.termination,
            "active_centers": config.retained_centers,
            "is_batch": config.is_batch,
            "is_rounds": len(trace.round_estimates),
            "is_samples": trace.importance_samples,
            "is_failures": trace.importance_failures,
            "fom": trace.foms[-1] if trace.foms else float("inf"),
            "proposal_scale": proposal_scale,
            "center_shrink": center_shrink,
            "nominal_ratio": nominal_ratio,
            "anchor_ratio": anchor_ratio,
            "systematic_beta": systematic_beta,
            "initial_bound": initial_bound,
            "threshold": threshold,
            "objective": objective,
            "seed": seed,
        },
    )
    return result, trace
