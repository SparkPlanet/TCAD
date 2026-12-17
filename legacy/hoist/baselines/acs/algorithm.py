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
class AcsConfig:
    """OpenYield ACS: every discovered failure becomes a GMM component weighted
    by its standard-normal density, and the pool grows adaptively."""

    initial_failures: int = 10
    pilot_batch: int = 100
    initial_samples: int | None = None
    initial_method: str = "gaussian"
    initial_bound: float = 1.0
    proposal_variance: float = 1.0
    nominal_ratio: float = 0.1
    center_ratio: float = 0.2
    is_batch: int = 100
    max_centers: int = 512
    fom_window: int = 10
    min_rounds: int = 20
    max_rounds: int | None = None
    fom_target: float = 0.05
    progress_log: str | None = None
    initial_cache_in: str | None = None
    initial_cache_out: str | None = None
    density_beta: float = 1.0
    max_center_cosine: float | None = None
    center_shrink: float = 1.0

    def validate(self) -> None:
        if not 0.0 < self.center_shrink <= 1.0:
            raise ValueError("center_shrink must be in (0, 1]")
        positive = {
            "initial_failures": self.initial_failures,
            "pilot_batch": self.pilot_batch,
            "is_batch": self.is_batch,
            "max_centers": self.max_centers,
            "fom_window": self.fom_window,
            "min_rounds": self.min_rounds,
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
        if not 0.0 <= self.center_ratio <= 1.0:
            raise ValueError("center_ratio must be in [0, 1]")
        if not 0 < self.density_beta <= 1:
            raise ValueError("density_beta must be in (0, 1]")
        if self.max_center_cosine is not None and not 0 < self.max_center_cosine < 1:
            raise ValueError("max_center_cosine must be in (0, 1)")
        if self.fom_target < 0:
            raise ValueError("fom_target must be non-negative")
        if self.max_rounds is not None and self.max_rounds <= 0:
            raise ValueError("max_rounds must be positive when specified")


@dataclass(frozen=True)
class AcsTrace:
    termination: str
    initial_samples: int
    captured_failures: int
    total_failure_centers: int
    round_estimates: tuple[float, ...]
    cumulative_estimates: tuple[float, ...]
    foms: tuple[float, ...]
    round_spice_calls: tuple[int, ...]
    importance_samples: int
    importance_failures: int
    contribution_sum: float
    contribution_square_sum: float


def _density_weights(points: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """Temper only the proposal component probabilities."""
    logpdf = beta * standard_normal_logpdf(np.asarray(points, dtype=np.float64))
    weights = np.exp(logpdf - logpdf.max())
    weights /= weights.sum()
    return weights


def _distinct_centers(points: np.ndarray, limit: int, max_cosine: float) -> list[np.ndarray]:
    norms = np.linalg.norm(points, axis=1)
    directions = points / np.where(norms > 0, norms, 1.0)[:, None]
    kept = []
    for index in np.argsort(norms, kind="stable"):
        if kept:
            if norms[index] == 0 or np.any(directions[kept] @ directions[index] > max_cosine):
                continue
        kept.append(index)
        if len(kept) == limit:
            break
    return list(points[kept])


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


def _project_anchor(
    oracle: Oracle,
    point: np.ndarray,
    threshold: float,
    objective: str,
    steps: int = 12,
    expand: float = 1.5,
    max_radius: float | None = None,
) -> np.ndarray:
    norm = float(np.linalg.norm(point))
    if norm == 0.0 or oracle.remaining < 3:
        return point
    direction = point / norm
    origin = oracle.evaluate(np.zeros((1, len(point))), "ACS anchor origin")
    high = norm
    upper = oracle.evaluate((direction * high)[None, :], "ACS anchor upper")
    if (
        not origin.valid[0]
        or failure_mask(origin.measure, threshold, objective)[0]
    ):
        return point
    radius_cap = max_radius if max_radius is not None else max(norm, 12.0)
    while (
        upper.valid[0]
        and not failure_mask(upper.measure, threshold, objective)[0]
        and high < radius_cap
        and oracle.remaining > 4
    ):
        high = min(radius_cap, high * expand)
        upper = oracle.evaluate((direction * high)[None, :], "ACS anchor expand")
    if not upper.valid[0] or not failure_mask(upper.measure, threshold, objective)[0]:
        return point
    low = 0.0
    for _ in range(steps):
        if oracle.remaining <= 4:
            break
        mid = 0.5 * (low + high)
        batch = oracle.evaluate(
            (direction * mid)[None, :], "ACS anchor boundary"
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
    failure_norms = np.linalg.norm(failures, axis=1)
    min_failure_norm = float(np.min(failure_norms))
    max_radius = float(np.max(failure_norms))
    search_start = oracle.calls
    for candidate in candidates:
        if oracle.remaining < 3:
            break
        projected = _project_anchor(
            oracle,
            candidate,
            threshold,
            objective,
            max_radius=max_radius,
        )
        batch = oracle.evaluate(projected[None, :], "ACS anchor verify")
        if not batch.valid[0]:
            continue
        if not failure_mask(batch.measure, threshold, objective)[0]:
            continue
        norm = float(np.linalg.norm(projected))
        if norm < best_norm:
            best = projected
            best_norm = norm
            if best_norm <= 0.8 * min_failure_norm:
                break

    anchor = best if best is not None else _project_anchor(
        oracle,
        mean_failure,
        threshold,
        objective,
        max_radius=max_radius,
    )
    print(
        "ACS anchor diagnostics: "
        f"initial_min_norm={min_failure_norm:.6g} "
        f"anchor_norm={float(np.linalg.norm(anchor)):.6g} "
        f"anchor_search_spice={oracle.calls - search_start}",
        flush=True,
    )
    return anchor


def run_with_oracle(
    oracle: Oracle,
    dimension: int,
    threshold: float,
    objective: str,
    seed: int,
    config: AcsConfig,
) -> AcsTrace:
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
        return AcsTrace(
            termination="no_initial_failure",
            initial_samples=initial_samples,
            captured_failures=0,
            total_failure_centers=0,
            round_estimates=(),
            cumulative_estimates=(),
            foms=(),
            round_spice_calls=(),
            importance_samples=0,
            importance_failures=0,
            contribution_sum=0.0,
            contribution_square_sum=0.0,
        )

    accounting_offset = initial_samples if config.initial_cache_in else 0
    failures = list(discovered)
    initial_centers = np.asarray(failures, dtype=np.float64)
    anchor = _select_anchor(oracle, initial_centers, threshold, objective)
    if config.max_center_cosine is not None:
        failures = _distinct_centers(initial_centers, config.max_centers, config.max_center_cosine)

    # ---- phase 2: adaptive IS with growing GMM ----
    round_estimates: list[float] = []
    cumulative_estimates: list[float] = []
    foms: list[float] = []
    round_spice_calls: list[int] = []
    contribution_sum = 0.0
    contribution_square_sum = 0.0
    importance_samples = 0
    importance_failures = 0
    rounds = 0
    termination = "budget_exhausted"
    progress_path = Path(config.progress_log) if config.progress_log else None
    if progress_path is not None:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(
            "round\tspice_calls\tround_estimate\tcumulative_estimate\tfom\t"
            "is_samples\tis_failures\tcenters\tmax_weight\tround_ess\n",
            encoding="utf-8",
        )

    while oracle.remaining:
        if config.max_rounds is not None and rounds >= config.max_rounds:
            termination = "max_rounds"
            break

        centers = np.asarray(failures, dtype=np.float64)
        if config.center_ratio > 0.0 and len(centers):
            weights = _density_weights(centers, config.density_beta)
            proposal_centers = np.vstack(
                [np.zeros((1, dimension)), anchor[None, :], centers]
            )
            proposal_weights = np.concatenate(
                (
                    [config.nominal_ratio],
                    [(1.0 - config.nominal_ratio) * (1.0 - config.center_ratio)],
                    (1.0 - config.nominal_ratio) * config.center_ratio * weights,
                )
            )
        else:
            proposal_centers = np.vstack([np.zeros((1, dimension)), anchor[None, :]])
            proposal_weights = np.asarray(
                [config.nominal_ratio, 1.0 - config.nominal_ratio],
                dtype=np.float64,
            )
        count = min(config.is_batch, oracle.remaining)
        # Shrink only the proposal means. Keep the true failure samples for adaptation.
        proposal_centers *= config.center_shrink
        samples = sample_isotropic_mixture(
            rng, count, proposal_centers, proposal_scale, proposal_weights
        )
        batch = oracle.evaluate(samples, f"ACS round {rounds + 1}")
        valid = batch.valid
        valid_samples = batch.z[valid]
        failed = failure_mask(batch.measure[valid], threshold, objective)

        log_weights = standard_normal_logpdf(valid_samples) - isotropic_mixture_logpdf(
            valid_samples, proposal_centers, proposal_scale, proposal_weights
        )
        raw_weights = np.exp(np.clip(log_weights, -745.0, 700.0))
        contributions = failed.astype(np.float64) * raw_weights

        if len(contributions):
            contribution_sum += float(np.sum(contributions))
            contribution_square_sum += float(np.sum(contributions * contributions))
            importance_samples += len(contributions)
            importance_failures += int(np.sum(failed))
            round_estimates.append(float(np.mean(contributions)))
            cumulative_estimates.append(
                contribution_sum / importance_samples if importance_samples else float("nan")
            )
            round_max_weight = float(np.max(raw_weights)) if len(raw_weights) else float("nan")
            weight_sum = float(np.sum(raw_weights))
            weight_square_sum = float(np.sum(raw_weights * raw_weights))
            round_ess = (
                weight_sum * weight_sum / weight_square_sum
                if weight_square_sum > 0.0
                else float("nan")
            )
        else:
            round_estimates.append(float("nan"))
            cumulative_estimates.append(float("nan"))
            round_max_weight = float("nan")
            round_ess = float("nan")

        fom = _relative_standard_error(
            contribution_sum, contribution_square_sum, importance_samples
        )
        foms.append(fom)
        round_spice_calls.append(accounting_offset + oracle.calls)

        # Add newly discovered failures to the GMM pool
        failures.extend(valid_samples[failed])
        if config.max_center_cosine is not None:
            failures = _distinct_centers(np.asarray(failures), config.max_centers,
                                         config.max_center_cosine)
        elif len(failures) > config.max_centers:
            failure_array = np.asarray(failures, dtype=np.float64)
            order = np.argsort(np.linalg.norm(failure_array, axis=1))
            failures = list(failure_array[order[: config.max_centers]])
        rounds += 1
        if progress_path is not None:
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(
                    f"{rounds}\t{accounting_offset + oracle.calls}\t{round_estimates[-1]:.12e}\t"
                    f"{cumulative_estimates[-1]:.12e}\t{fom:.12e}\t"
                    f"{importance_samples}\t{importance_failures}\t{len(failures)}\t"
                    f"{round_max_weight:.12e}\t{round_ess:.12e}\n"
                )

        if rounds >= config.min_rounds and fom <= config.fom_target:
            termination = "converged"
            break

    return AcsTrace(
        termination=termination,
        initial_samples=initial_samples,
        captured_failures=config.initial_failures,
        total_failure_centers=len(failures),
        round_estimates=tuple(round_estimates),
        cumulative_estimates=tuple(cumulative_estimates),
        foms=tuple(foms),
        round_spice_calls=tuple(round_spice_calls),
        importance_samples=importance_samples,
        importance_failures=importance_failures,
        contribution_sum=contribution_sum,
        contribution_square_sum=contribution_square_sum,
    )


def estimate_from_trace(trace: AcsTrace) -> tuple[float, float]:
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
    fom_window: int,
    min_rounds: int,
    fom_target: float,
    initial_bound: float = 1.0,
    nominal_ratio: float = 0.1,
    center_ratio: float = 0.2,
    max_centers: int = 512,
    initial_samples: int | None = None,
    initial_method: str = "gaussian",
    max_rounds: int | None = None,
    progress_log: str | None = None,
    initial_cache_in: str | None = None,
    initial_cache_out: str | None = None,
    density_beta: float = 1.0,
    max_center_cosine: float | None = None,
    center_shrink: float = 1.0,
) -> tuple[YieldEstimate, AcsTrace]:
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
    config = AcsConfig(
        initial_failures=initial_failures,
        pilot_batch=pilot_batch,
        initial_bound=initial_bound,
        initial_samples=initial_samples,
        initial_method=initial_method,
        proposal_variance=proposal_scale**2,
        nominal_ratio=nominal_ratio,
        center_shrink=center_shrink,
        center_ratio=center_ratio,
        max_centers=max_centers,
        is_batch=is_batch,
        fom_window=fom_window,
        min_rounds=min_rounds,
        max_rounds=max_rounds,
        fom_target=fom_target,
        progress_log=progress_log,
        initial_cache_in=initial_cache_in,
        initial_cache_out=initial_cache_out,
        density_beta=density_beta,
        max_center_cosine=max_center_cosine,
    )
    trace = run_with_oracle(
        oracle, circuit.dimension, threshold, objective, seed, config
    )
    probability, standard_error = estimate_from_trace(trace)
    result = YieldEstimate(
        method="acs",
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
            "failure_centers": trace.total_failure_centers,
            "density_beta": density_beta,
            "max_center_cosine": max_center_cosine,
            "is_rounds": len(trace.round_estimates),
            "is_samples": trace.importance_samples,
            "is_failures": trace.importance_failures,
            "fom": trace.foms[-1] if trace.foms else float("inf"),
            "proposal_scale": proposal_scale,
            "center_shrink": center_shrink,
            "initial_bound": initial_bound,
            "threshold": threshold,
            "objective": objective,
            "seed": seed,
        },
    )
    return result, trace
