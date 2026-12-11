from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from baselines.shared.circuit import CircuitSpec
from baselines.shared.initialization import (
    collect_failures,
    load_initial_failure_cache,
    save_initial_failure_cache,
)
from baselines.shared.oracle import OracleBatch, SpiceOracle
from baselines.shared.result import YieldEstimate
from baselines.shared.statistics import failure_mask, standard_normal_logpdf
from baselines.shared.statistics import (
    isotropic_mixture_logpdf,
    sample_isotropic_mixture,
)


class Oracle(Protocol):
    calls: int
    failed_calls: int

    @property
    def remaining(self) -> int: ...

    def evaluate(self, z: np.ndarray, description: str) -> OracleBatch: ...


@dataclass(frozen=True)
class MnisConfig:
    initial_failures: int = 15
    initial_batch: int = 200
    initial_samples: int | None = None
    initial_method: str = "gaussian"
    initial_bound: float = 1.0
    is_batch: int = 150
    proposal_variance: float = 1.0
    nominal_ratio: float = 0.1
    proposal_centers: int = 1
    fom_target: float = 0.05
    min_rounds: int = 15
    max_rounds: int | None = None
    boundary_steps: int = 12
    boundary_tolerance: float = 1e-3
    design_iterations: int = 0
    design_candidates: int = 8
    tangent_step: float = 0.25
    tangent_decay: float = 0.7
    ray_expand: float = 1.25
    ray_max_scale: float = 2.0
    initial_cache_in: str | None = None
    initial_cache_out: str | None = None

    def validate(self) -> None:
        integer_fields = {
            "initial_failures": self.initial_failures,
            "initial_batch": self.initial_batch,
            "is_batch": self.is_batch,
            "proposal_centers": self.proposal_centers,
            "min_rounds": self.min_rounds,
            "boundary_steps": self.boundary_steps,
            "design_candidates": self.design_candidates,
        }
        for name, value in integer_fields.items():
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
        if self.fom_target < 0:
            raise ValueError("fom_target must be non-negative")
        if self.max_rounds is not None and self.max_rounds <= 0:
            raise ValueError("max_rounds must be positive when specified")
        if self.design_iterations < 0:
            raise ValueError("design_iterations must be non-negative")
        if self.boundary_tolerance <= 0:
            raise ValueError("boundary_tolerance must be positive")
        if self.tangent_step <= 0:
            raise ValueError("tangent_step must be positive")
        if not 0 < self.tangent_decay < 1:
            raise ValueError("tangent_decay must be in (0, 1)")
        if self.ray_expand <= 1:
            raise ValueError("ray_expand must be greater than 1")
        if self.ray_max_scale < 1:
            raise ValueError("ray_max_scale must be at least 1")


@dataclass(frozen=True)
class MnisTrace:
    termination: str
    initial_samples: int
    captured_failures: int
    initial_design_point_norm: float | None
    design_point: np.ndarray | None
    design_search_spice: int
    design_norm_history: tuple[float, ...]
    round_estimates: tuple[float, ...]
    cumulative_estimates: tuple[float, ...]
    foms: tuple[float, ...]
    round_sample_counts: tuple[int, ...]
    round_failure_counts: tuple[int, ...]
    round_total_spice_calls: tuple[int, ...]
    round_max_weights: tuple[float, ...]
    round_ess: tuple[float, ...]
    importance_samples: int
    importance_failures: int
    contribution_sum: float
    contribution_square_sum: float


def normal_logpdf(
    samples: np.ndarray,
    mean: np.ndarray,
    variance: float,
) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    dimension = samples.shape[1]
    centered = samples - mean
    return (
        -0.5 * np.sum(centered * centered, axis=1) / variance
        - 0.5 * dimension * math.log(2.0 * math.pi * variance)
    )


def select_minimum_norm_failure(failures: np.ndarray) -> np.ndarray:
    failures = np.asarray(failures, dtype=np.float64)
    if failures.ndim != 2 or len(failures) == 0:
        raise ValueError("failures must be a non-empty [N,D] array")
    return failures[np.argmin(np.linalg.norm(failures, axis=1))].copy()


def select_low_norm_failures(failures: np.ndarray, count: int) -> np.ndarray:
    failures = np.asarray(failures, dtype=np.float64)
    if failures.ndim != 2 or len(failures) == 0:
        raise ValueError("failures must be a non-empty [N,D] array")
    count = max(1, min(int(count), len(failures)))
    order = np.argsort(np.linalg.norm(failures, axis=1))
    return failures[order[:count]].copy()


def build_proposal_shift_centers(
    design_point: np.ndarray,
    failures: np.ndarray,
    center_count: int,
) -> np.ndarray:
    """Build shifted MNIS proposal centers without duplicating near-identical points."""
    design_point = np.asarray(design_point, dtype=np.float64)
    if center_count <= 1:
        return design_point[None, :].copy()
    candidates = [design_point]
    candidates.extend(select_low_norm_failures(failures, center_count).tolist())

    selected: list[np.ndarray] = []
    tolerance = 1e-10
    for candidate in candidates:
        point = np.asarray(candidate, dtype=np.float64)
        if not selected:
            selected.append(point.copy())
            continue
        distances = [float(np.linalg.norm(point - prior)) for prior in selected]
        if min(distances) > tolerance:
            selected.append(point.copy())
        if len(selected) >= center_count:
            break
    return np.asarray(selected, dtype=np.float64)


def density_weighted_center_weights(
    centers: np.ndarray,
    floor_fraction: float = 0.05,
) -> np.ndarray:
    """Assign conservative weights to shifted centers.

    Equal mixture weights are fragile in high dimension: a deep-tail center can
    receive the same proposal mass as a near-boundary center, which creates
    large likelihood-ratio spikes when samples land in regions poorly covered
    by the mixture.  Weighting centers by their standard-normal density keeps
    the MNIS estimator unchanged but makes the proposal more defensive.
    """
    centers = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    if len(centers) == 1:
        return np.ones(1, dtype=np.float64)
    log_scores = -0.5 * np.sum(centers * centers, axis=1)
    log_scores -= float(np.max(log_scores))
    weights = np.exp(np.clip(log_scores, -745.0, 0.0))
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        weights = np.ones(len(centers), dtype=np.float64)
    else:
        weights = weights / total
    floor = max(0.0, min(float(floor_fraction), 1.0 / len(centers)))
    if floor > 0.0:
        weights = (1.0 - floor * len(centers)) * weights + floor
    return weights / float(np.sum(weights))


def sparse_direction_candidates(failures: np.ndarray) -> list[np.ndarray]:
    """Generate denoised ray directions from fixed-budget random failures.

    In high dimension, an LHS/Gaussian failure can contain many irrelevant
    coordinates.  Projecting the full noisy vector back to the boundary often
    stays in an unnecessarily deep tail.  These candidates keep only the
    largest coordinates of the minimum-norm and mean failure directions, then
    the existing SPICE boundary projection verifies whether the sparse ray
    actually reaches failure.
    """
    failures = np.asarray(failures, dtype=np.float64)
    if failures.ndim != 2 or len(failures) == 0:
        return []
    dimension = failures.shape[1]
    bases = [select_minimum_norm_failure(failures)]
    mean_failure = np.mean(failures, axis=0)
    if np.linalg.norm(mean_failure) > 0.0:
        bases.append(mean_failure)

    keep_counts: list[int] = []
    for keep in (4, 8, 16, 32, 64, 128):
        if keep < dimension:
            keep_counts.append(keep)
    keep_counts.append(dimension)

    candidates: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for base in bases:
        abs_base = np.abs(base)
        if not np.any(abs_base > 0.0):
            continue
        order = np.argsort(abs_base)[::-1]
        for keep in keep_counts:
            active = tuple(sorted(int(i) for i in order[:keep]))
            if active in seen:
                continue
            seen.add(active)
            candidate = np.zeros(dimension, dtype=np.float64)
            candidate[list(active)] = base[list(active)]
            if np.linalg.norm(candidate) > 0.0:
                candidates.append(candidate)
    return candidates


def relative_standard_error(
    contribution_sum: float,
    contribution_square_sum: float,
    sample_count: int,
) -> float:
    if sample_count <= 1:
        return 1.0
    estimate = contribution_sum / sample_count
    if estimate == 0.0:
        return 1.0
    sample_variance = (
        contribution_square_sum - sample_count * estimate * estimate
    ) / (sample_count - 1)
    standard_error = math.sqrt(max(0.0, sample_variance) / sample_count)
    return standard_error / abs(estimate)


def collect_initial_failures(
    oracle: Oracle,
    rng: np.random.Generator,
    seed: int,
    dimension: int,
    threshold: float,
    objective: str,
    config: MnisConfig,
) -> tuple[np.ndarray, int]:
    if config.initial_cache_in:
        cache = load_initial_failure_cache(
            config.initial_cache_in,
            dimension=dimension,
            threshold=threshold,
            objective=objective,
            target_count=config.initial_failures,
        )
        print(
            "initialization cache: loaded "
            f"{len(cache.points)} failures accounting_spice={cache.spice_calls} "
            f"path={config.initial_cache_in}",
            flush=True,
        )
        return cache.points, cache.spice_calls
    started = oracle.calls
    failures = collect_failures(
        config.initial_method,
        oracle,
        rng,
        seed,
        dimension,
        threshold,
        objective,
        config.initial_batch,
        config.initial_samples,
        config.initial_failures,
        config.initial_bound,
    )
    initial_spice = oracle.calls - started
    if config.initial_cache_out and len(failures) > 0:
        save_initial_failure_cache(
            config.initial_cache_out,
            points=failures,
            spice_calls=initial_spice,
            dimension=dimension,
            threshold=threshold,
            objective=objective,
            method=config.initial_method,
            seed=seed,
        )
        print(
            "initialization cache: saved "
            f"{len(failures)} failures accounting_spice={initial_spice} "
            f"path={config.initial_cache_out}",
            flush=True,
        )
    return failures, initial_spice


def evaluate_failure(
    oracle: Oracle,
    point: np.ndarray,
    threshold: float,
    objective: str,
    description: str,
) -> bool | None:
    if oracle.remaining <= 0:
        return None
    batch = oracle.evaluate(point[None, :], description)
    if not batch.valid[0]:
        return None
    return bool(failure_mask(batch.measure, threshold, objective)[0])


def project_direction_to_failure_boundary(
    oracle: Oracle,
    direction: np.ndarray,
    initial_radius: float,
    threshold: float,
    objective: str,
    config: MnisConfig,
) -> np.ndarray | None:
    """Find the first failure on a ray by expansion followed by bisection."""
    direction = np.asarray(direction, dtype=np.float64)
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm == 0:
        return None
    direction = direction / direction_norm
    origin_failed = evaluate_failure(
        oracle,
        np.zeros_like(direction),
        threshold,
        objective,
        "MNIS origin feasibility",
    )
    if origin_failed is not False:
        return None
    high = float(initial_radius)
    maximum = float(initial_radius * config.ray_max_scale)
    failed = evaluate_failure(
        oracle,
        direction * high,
        threshold,
        objective,
        "MNIS ray feasibility",
    )
    while failed is False and high < maximum and oracle.remaining > 0:
        high = min(maximum, high * config.ray_expand)
        failed = evaluate_failure(
            oracle,
            direction * high,
            threshold,
            objective,
            "MNIS ray expansion",
        )
    if failed is not True:
        return None

    low = 0.0
    for _ in range(config.boundary_steps):
        if oracle.remaining <= 0 or high - low <= config.boundary_tolerance:
            break
        midpoint = (low + high) * 0.5
        failed = evaluate_failure(
            oracle,
            direction * midpoint,
            threshold,
            objective,
            "MNIS boundary projection",
        )
        if failed is None:
            break
        if failed:
            high = midpoint
        else:
            low = midpoint
    return direction * high


def select_design_point(
    oracle: Oracle,
    failures: np.ndarray,
    threshold: float,
    objective: str,
    config: MnisConfig,
) -> np.ndarray:
    """Use a representative failure direction and retain only verified boundaries."""
    origin_failed = evaluate_failure(
        oracle,
        np.zeros(failures.shape[1]),
        threshold,
        objective,
        "MNIS design origin",
    )
    if origin_failed is not False:
        return select_minimum_norm_failure(failures)
    candidates = sparse_direction_candidates(failures)
    if not candidates:
        candidates = [select_minimum_norm_failure(failures)]
    projected: list[np.ndarray] = []
    maximum_radius = float(np.max(np.linalg.norm(failures, axis=1)))
    for candidate in candidates:
        if oracle.remaining <= 0:
            break
        point = project_direction_to_failure_boundary(
            oracle,
            candidate,
            maximum_radius,
            threshold,
            objective,
            config,
        )
        if point is not None:
            projected.append(point)
    if projected:
        return select_minimum_norm_failure(np.asarray(projected))
    return select_minimum_norm_failure(failures)


def optimize_design_point(
    oracle: Oracle,
    rng: np.random.Generator,
    feasible_point: np.ndarray,
    threshold: float,
    objective: str,
    config: MnisConfig,
) -> tuple[np.ndarray, tuple[float, ...]]:
    """Approximate constrained norm minimization with tangent pattern search."""
    current = np.asarray(feasible_point, dtype=np.float64).copy()
    if config.design_iterations == 0:
        return current, (float(np.linalg.norm(current)),)
    projected = project_direction_to_failure_boundary(
        oracle,
        current,
        float(np.linalg.norm(current)),
        threshold,
        objective,
        config,
    )
    if projected is not None:
        current = projected
    history = [float(np.linalg.norm(current))]
    step = config.tangent_step

    for _ in range(config.design_iterations):
        if oracle.remaining <= 0:
            break
        current_norm = float(np.linalg.norm(current))
        unit = current / current_norm
        best = current
        best_norm = current_norm
        for _ in range(config.design_candidates):
            if oracle.remaining <= 0:
                break
            tangent = rng.standard_normal(len(current))
            tangent -= float(np.dot(tangent, unit)) * unit
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm == 0:
                continue
            tangent /= tangent_norm
            candidate_direction = unit + step * tangent
            candidate_direction /= np.linalg.norm(candidate_direction)
            candidate = project_direction_to_failure_boundary(
                oracle,
                candidate_direction,
                current_norm,
                threshold,
                objective,
                config,
            )
            if candidate is None:
                continue
            candidate_norm = float(np.linalg.norm(candidate))
            if candidate_norm < best_norm:
                best = candidate
                best_norm = candidate_norm
        if best_norm + config.boundary_tolerance < current_norm:
            current = best
        else:
            step *= config.tangent_decay
        history.append(float(np.linalg.norm(current)))
        if step < config.boundary_tolerance:
            break
    return current, tuple(history)


def run_with_oracle(
    oracle: Oracle,
    dimension: int,
    threshold: float,
    objective: str,
    seed: int,
    config: MnisConfig,
    progress_path: str | Path | None = None,
) -> MnisTrace:
    config.validate()
    rng = np.random.default_rng(seed)
    failures, initial_samples = collect_initial_failures(
        oracle,
        rng,
        seed,
        dimension,
        threshold,
        objective,
        config,
    )
    if len(failures) == 0:
        return MnisTrace(
            termination="no_initial_failure",
            initial_samples=initial_samples,
            captured_failures=0,
            initial_design_point_norm=None,
            design_point=None,
            design_search_spice=initial_samples,
            design_norm_history=(),
            round_estimates=(),
            cumulative_estimates=(),
            foms=(),
            round_sample_counts=(),
            round_failure_counts=(),
            round_total_spice_calls=(),
            round_max_weights=(),
            round_ess=(),
            importance_samples=0,
            importance_failures=0,
            contribution_sum=0.0,
            contribution_square_sum=0.0,
        )

    accounting_offset = initial_samples if config.initial_cache_in else 0
    initial_design_point = select_minimum_norm_failure(failures)
    robust_design_point = select_design_point(
        oracle, failures, threshold, objective, config
    )
    design_point, design_norm_history = optimize_design_point(
        oracle,
        rng,
        robust_design_point,
        threshold,
        objective,
        config,
    )
    design_search_spice = accounting_offset + oracle.calls
    shift_centers = build_proposal_shift_centers(
        design_point,
        failures,
        config.proposal_centers,
    )
    initial_failure_norms = np.linalg.norm(failures, axis=1)
    shift_center_norms = np.linalg.norm(shift_centers, axis=1)
    initial_norm_min = float(np.min(initial_failure_norms))
    initial_norm_median = float(np.median(initial_failure_norms))
    initial_norm_max = float(np.max(initial_failure_norms))
    design_point_norm = float(np.linalg.norm(design_point))
    center_norm_text = ",".join(f"{value:.6g}" for value in shift_center_norms)
    print(
        "MNIS design diagnostics: "
        f"initial_failures={len(failures)} "
        f"initial_norm_min={initial_norm_min:.6g} "
        f"initial_norm_median={initial_norm_median:.6g} "
        f"initial_norm_max={initial_norm_max:.6g} "
        f"design_norm={design_point_norm:.6g} "
        f"center_norms=[{center_norm_text}]",
        flush=True,
    )
    round_estimates: list[float] = []
    cumulative_estimates: list[float] = []
    foms: list[float] = []
    round_sample_counts: list[int] = []
    round_failure_counts: list[int] = []
    round_total_spice_calls: list[int] = []
    round_max_weights: list[float] = []
    round_ess: list[float] = []
    contribution_sum = 0.0
    contribution_square_sum = 0.0
    importance_samples = 0
    importance_failures = 0
    rounds = 0
    progress_file = Path(progress_path) if progress_path is not None else None
    if progress_file is not None:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(
            f"# initial_failures={len(failures)}\n"
            f"# initial_norm_min={initial_norm_min:.12e}\n"
            f"# initial_norm_median={initial_norm_median:.12e}\n"
            f"# initial_norm_max={initial_norm_max:.12e}\n"
            f"# design_norm={design_point_norm:.12e}\n"
            f"# center_norms={center_norm_text}\n"
            "round\tspice_calls\tround_samples\tround_failures"
            "\tround_estimate\tcumulative_estimate\tfom"
            "\tmax_weight\tround_ess\n",
            encoding="utf-8",
        )

    while oracle.remaining > 0:
        if config.max_rounds is not None and rounds >= config.max_rounds:
            break
        if (
            rounds >= config.min_rounds
            and foms
            and foms[-1] <= config.fom_target
        ):
            break

        count = min(config.is_batch, oracle.remaining)
        proposal_scale = math.sqrt(config.proposal_variance)
        proposal_centers = np.vstack([np.zeros(dimension), shift_centers])
        shifted_weights = density_weighted_center_weights(shift_centers)
        proposal_weights = np.concatenate(
            [
                np.asarray([config.nominal_ratio], dtype=np.float64),
                (1.0 - config.nominal_ratio) * shifted_weights,
            ]
        )
        samples = sample_isotropic_mixture(
            rng,
            count,
            proposal_centers,
            proposal_scale,
            proposal_weights,
        )
        batch = oracle.evaluate(samples, f"MNIS IS round {rounds + 1}")
        valid = batch.valid
        valid_samples = batch.z[valid]
        failed = failure_mask(batch.measure[valid], threshold, objective)
        log_weights = standard_normal_logpdf(valid_samples) - isotropic_mixture_logpdf(
            valid_samples,
            proposal_centers,
            proposal_scale,
            proposal_weights,
        )
        contributions = failed.astype(np.float64) * np.exp(
            np.clip(log_weights, -745.0, 700.0)
        )
        if len(contributions):
            weights = np.exp(np.clip(log_weights, -745.0, 700.0))
            weight_sum = float(np.sum(weights))
            weight_square_sum = float(np.sum(weights * weights))
            ess = (
                weight_sum * weight_sum / weight_square_sum
                if weight_square_sum > 0.0
                else 0.0
            )
            contribution_sum += float(np.sum(contributions))
            contribution_square_sum += float(np.sum(contributions * contributions))
            importance_samples += len(contributions)
            importance_failures += int(np.count_nonzero(failed))
            round_estimates.append(float(np.mean(contributions)))
            cumulative_estimates.append(contribution_sum / importance_samples)
            foms.append(
                relative_standard_error(
                    contribution_sum,
                    contribution_square_sum,
                    importance_samples,
                )
            )
            round_sample_counts.append(len(contributions))
            round_failure_counts.append(int(np.count_nonzero(failed)))
            round_total_spice_calls.append(accounting_offset + oracle.calls)
            round_max_weights.append(float(np.max(weights)))
            round_ess.append(float(ess))
            if progress_file is not None:
                with progress_file.open("a", encoding="utf-8") as handle:
                    handle.write(
                    f"{rounds + 1}\t{accounting_offset + oracle.calls}\t{len(contributions)}"
                        f"\t{int(np.count_nonzero(failed))}"
                        f"\t{round_estimates[-1]:.12e}"
                        f"\t{cumulative_estimates[-1]:.12e}"
                        f"\t{foms[-1]:.12e}"
                        f"\t{round_max_weights[-1]:.12e}"
                        f"\t{round_ess[-1]:.12e}\n"
                    )
                print(
                    "MNIS round "
                    f"{rounds + 1}: spice={accounting_offset + oracle.calls} "
                    f"failures={int(np.count_nonzero(failed))}/{len(contributions)} "
                    f"pf={cumulative_estimates[-1]:.6e} "
                    f"fom={foms[-1]:.6e} "
                    f"maxw={round_max_weights[-1]:.3e} "
                    f"ess={round_ess[-1]:.1f}",
                    flush=True,
                )
        rounds += 1

    if foms and rounds >= config.min_rounds and foms[-1] <= config.fom_target:
        termination = "converged"
    elif config.max_rounds is not None and rounds >= config.max_rounds:
        termination = "max_rounds"
    else:
        termination = "budget_exhausted"
    return MnisTrace(
        termination=termination,
        initial_samples=initial_samples,
        captured_failures=len(failures),
        initial_design_point_norm=float(np.linalg.norm(initial_design_point)),
        design_point=design_point,
        design_search_spice=design_search_spice,
        design_norm_history=design_norm_history,
        round_estimates=tuple(round_estimates),
        cumulative_estimates=tuple(cumulative_estimates),
        foms=tuple(foms),
        round_sample_counts=tuple(round_sample_counts),
        round_failure_counts=tuple(round_failure_counts),
        round_total_spice_calls=tuple(round_total_spice_calls),
        round_max_weights=tuple(round_max_weights),
        round_ess=tuple(round_ess),
        importance_samples=importance_samples,
        importance_failures=importance_failures,
        contribution_sum=contribution_sum,
        contribution_square_sum=contribution_square_sum,
    )


def estimate_from_trace(trace: MnisTrace) -> tuple[float, float]:
    count = trace.importance_samples
    if count == 0:
        return float("nan"), float("nan")
    estimate = trace.contribution_sum / count
    if count == 1:
        return estimate, 0.0
    sample_variance = (
        trace.contribution_square_sum - count * estimate * estimate
    ) / (count - 1)
    standard_error = math.sqrt(max(0.0, sample_variance) / count)
    return estimate, standard_error


def run(
    circuit: CircuitSpec,
    threshold: float,
    objective: str,
    spice_budget: int,
    spice_timeout: int,
    seed: int,
    config: MnisConfig,
    progress_path: str | Path | None = None,
) -> tuple[YieldEstimate, MnisTrace]:
    started = time.time()
    effective_budget = spice_budget
    if config.initial_cache_in:
        cache = load_initial_failure_cache(
            config.initial_cache_in,
            dimension=circuit.dimension,
            threshold=threshold,
            objective=objective,
            target_count=config.initial_failures,
        )
        effective_budget = max(0, spice_budget - cache.spice_calls)
    oracle = SpiceOracle(circuit, effective_budget, spice_timeout)
    trace = run_with_oracle(
        oracle=oracle,
        dimension=circuit.dimension,
        threshold=threshold,
        objective=objective,
        seed=seed,
        config=config,
        progress_path=progress_path,
    )
    probability, standard_error = estimate_from_trace(trace)
    result = YieldEstimate(
        method="mnis",
        failure_probability=probability,
        standard_error=standard_error,
        spice_calls=(
            trace.initial_samples + oracle.calls
            if config.initial_cache_in
            else oracle.calls
        ),
        failed_spice_calls=oracle.failed_calls,
        elapsed_seconds=time.time() - started,
        metadata={
            "status": trace.termination,
            "initial_samples": trace.initial_samples,
            "captured_failures": trace.captured_failures,
            "initial_design_point_norm": trace.initial_design_point_norm,
            "design_point_norm": (
                float(np.linalg.norm(trace.design_point))
                if trace.design_point is not None
                else float("nan")
            ),
            "design_search_spice": trace.design_search_spice,
            "importance_spice": trace.importance_samples,
            "design_iterations_completed": max(
                0, len(trace.design_norm_history) - 1
            ),
            "importance_rounds": len(trace.round_estimates),
            "importance_samples": trace.importance_samples,
            "importance_failures": trace.importance_failures,
            "final_fom": trace.foms[-1] if trace.foms else float("inf"),
            "initial_bound": config.initial_bound,
            "proposal_variance": config.proposal_variance,
            "proposal_centers": config.proposal_centers,
            "threshold": threshold,
            "objective": objective,
            "seed": seed,
        },
    )
    return result, trace
