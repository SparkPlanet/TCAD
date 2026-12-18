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
class HscsConfig:
    initial_failures: int = 12
    initial_batch: int = 100
    initial_samples: int | None = None
    initial_method: str = "gaussian"
    initial_bound: float = 1.0
    clusters: int | None = None
    boundary_directions: int = 3
    boundary_steps: int = 12
    boundary_tolerance: float = 1e-3
    proposal_variance: float = 1.0
    nominal_ratio: float = 0.1
    is_batch: int = 100
    min_rounds: int = 30
    max_rounds: int | None = None
    fom_target: float = 0.1
    cluster_iterations: int = 100
    cluster_tolerance: float = 1e-8
    boundary_perturbation: float = 0.25
    cluster_proposal: bool = False
    progress_log: str | None = None
    initial_cache_in: str | None = None
    initial_cache_out: str | None = None

    def validate(self) -> None:
        positive_integers = {
            "initial_failures": self.initial_failures,
            "initial_batch": self.initial_batch,
            "boundary_directions": self.boundary_directions,
            "boundary_steps": self.boundary_steps,
            "is_batch": self.is_batch,
            "min_rounds": self.min_rounds,
            "cluster_iterations": self.cluster_iterations,
        }
        for name, value in positive_integers.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.clusters is not None and self.clusters <= 0:
            raise ValueError("clusters must be positive when specified")
        if self.max_rounds is not None and self.max_rounds <= 0:
            raise ValueError("max_rounds must be positive when specified")
        if self.initial_bound <= 0:
            raise ValueError("initial_bound must be positive")
        if self.initial_method not in {"gaussian", "gaussian_direct", "lhs", "lhs_batch", "adaptive_lhs", "subspace_lhs", "scaled_mixture", "multi_directional", "screen_directional", "directional"}:
            raise ValueError(
                "initial_method must be 'gaussian', 'gaussian_direct', 'lhs', 'lhs_batch', 'adaptive_lhs', 'subspace_lhs', 'scaled_mixture', 'multi_directional', 'screen_directional', or 'directional'"
            )
        if self.boundary_tolerance <= 0:
            raise ValueError("boundary_tolerance must be positive")
        if self.proposal_variance <= 0:
            raise ValueError("proposal_variance must be positive")
        if not 0.0 <= self.nominal_ratio < 1.0:
            raise ValueError("nominal_ratio must be in [0, 1)")
        if self.fom_target < 0:
            raise ValueError("fom_target must be non-negative")
        if self.cluster_tolerance <= 0:
            raise ValueError("cluster_tolerance must be positive")
        if self.boundary_perturbation <= 0:
            raise ValueError("boundary_perturbation must be positive")


@dataclass(frozen=True)
class HscsTrace:
    termination: str
    initial_samples: int
    captured_failures: int
    cluster_count: int
    cluster_weights: tuple[float, ...]
    boundary_points: np.ndarray | None
    boundary_spice_calls: int
    importance_samples: int
    importance_failures: int
    importance_spice_calls: int
    round_estimates: tuple[float, ...]
    cumulative_estimates: tuple[float, ...]
    foms: tuple[float, ...]
    round_total_spice_calls: tuple[int, ...]
    contribution_sum: float
    contribution_square_sum: float


def unit_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("values must be a two-dimensional array")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("directions must be non-zero")
    return values / norms


def radial_likelihood_weights(samples: np.ndarray) -> np.ndarray:
    """Relative standard-normal likelihood weights used by weighted spherical K-means.

    Original HSCS paper uses exp(-radius) to bias cluster centroids toward
    failures closer to the nominal point.
    """
    radii = np.linalg.norm(np.asarray(samples, dtype=np.float64), axis=1)
    weights = np.exp(-radii)
    return weights / np.sum(weights)


def directional_cluster(
    samples: np.ndarray,
    cluster_count: int,
    weights: np.ndarray | None = None,
    *,
    seed: int = 0,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted spherical K-means using cosine similarity."""
    directions = unit_rows(samples)
    if not 1 <= cluster_count <= len(directions):
        raise ValueError("cluster_count must be between 1 and sample count")
    if weights is None:
        weights = np.full(len(directions), 1.0 / len(directions))
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(directions),) or np.any(weights < 0):
        raise ValueError("weights must be non-negative with shape [N]")
    if weights.sum() <= 0:
        raise ValueError("weights must have positive sum")
    weights = weights / weights.sum()

    rng = np.random.default_rng(seed)
    first = int(np.argmax(weights))
    center_indices = [first]
    while len(center_indices) < cluster_count:
        similarities = directions @ directions[center_indices].T
        distance = 1.0 - np.max(similarities, axis=1)
        distance[center_indices] = 0.0
        probabilities = weights * np.maximum(distance, 0.0) ** 2
        if probabilities.sum() == 0:
            candidates = np.setdiff1d(
                np.arange(len(directions)), np.asarray(center_indices)
            )
            center_indices.append(int(candidates[0]))
        else:
            center_indices.append(
                int(rng.choice(len(directions), p=probabilities / probabilities.sum()))
            )
    centers = directions[center_indices].copy()

    labels = np.zeros(len(directions), dtype=np.int64)
    for _ in range(max_iterations):
        labels = np.argmax(directions @ centers.T, axis=1)
        new_centers: list[np.ndarray] = []
        remap = np.full(cluster_count, -1, dtype=np.int64)
        for cluster in range(cluster_count):
            members = labels == cluster
            if not members.any():
                continue
            remap[cluster] = len(new_centers)
            center = np.sum(
                directions[members] * weights[members, None],
                axis=0,
            )
            center_norm = np.linalg.norm(center)
            if center_norm == 0:
                center = directions[np.flatnonzero(members)[0]]
            else:
                center = center / center_norm
            new_centers.append(center)
        labels = remap[labels]
        updated = np.asarray(new_centers)
        if updated.shape == centers.shape:
            alignment = np.sum(updated * centers, axis=1)
            if np.max(1.0 - alignment) <= tolerance:
                centers = updated
                break
        centers = updated
        cluster_count = len(centers)

    labels = np.argmax(directions @ centers.T, axis=1)
    cluster_weights = np.asarray(
        [weights[labels == cluster].sum() for cluster in range(len(centers))]
    )
    cluster_weights /= cluster_weights.sum()
    return labels, centers, cluster_weights


def relative_standard_error(
    contribution_sum: float,
    contribution_square_sum: float,
    sample_count: int,
) -> float:
    """Paper FOM: standard error of the Pf estimator divided by Pf."""
    if sample_count <= 1:
        return float("inf")
    estimate = contribution_sum / sample_count
    if estimate <= 0:
        return float("inf")
    sample_variance = (
        contribution_square_sum - sample_count * estimate * estimate
    ) / (sample_count - 1)
    standard_error = math.sqrt(max(0.0, sample_variance) / sample_count)
    return standard_error / estimate


def sample_around_direction(
    direction: np.ndarray,
    radius: float,
    count: int,
    rng: np.random.Generator,
    perturbation_scale: float,
) -> np.ndarray:
    """Sample points on a hypersphere of *radius*, concentrated near *direction*.

    Random tangent vectors are orthogonalised and used to perturb the
    direction; the result is normalised back to the sphere so every sample
    sits exactly at the requested radius.  This matches the spherical-shell
    checks in the original HSCS paper.
    """
    direction = np.asarray(direction, dtype=np.float64)
    dim = len(direction)
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm == 0:
        raise ValueError("direction must be non-zero")
    unit = direction / direction_norm

    tangent = rng.standard_normal((count, dim))
    parallel = (tangent @ unit)[:, None] * unit[None, :]
    tangent = tangent - parallel
    norms = np.linalg.norm(tangent, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    tangent /= norms

    perturbed = unit[None, :] + perturbation_scale * tangent
    return unit_rows(perturbed) * radius


def project_failure_to_boundary(
    oracle: Oracle,
    centroid_direction: np.ndarray,
    rng: np.random.Generator,
    threshold: float,
    objective: str,
    config: HscsConfig,
    r_max: float,
    description: str = "HSCS boundary projection",
) -> np.ndarray | None:
    """Bisect a fixed ray after verifying a safe lower and failed upper end."""
    direction = np.asarray(centroid_direction, dtype=np.float64)
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm == 0 or r_max <= 0.0 or oracle.remaining <= 0:
        return None
    direction = direction / direction_norm

    origin = oracle.evaluate(
        np.zeros((1, len(direction))), f"{description} origin"
    )
    if not origin.valid[0]:
        return None
    if failure_mask(origin.measure, threshold, objective)[0]:
        return None

    upper = oracle.evaluate((direction * r_max)[None, :], f"{description} upper")
    if not upper.valid[0]:
        return None
    if not failure_mask(upper.measure, threshold, objective)[0]:
        return None

    low = 0.0
    high = r_max
    for _ in range(config.boundary_steps):
        if oracle.remaining <= 0 or high - low <= config.boundary_tolerance:
            break
        mid = 0.5 * (low + high)
        samples = (direction * mid)[None, :]
        batch = oracle.evaluate(samples, description)
        if not batch.valid[0]:
            break
        if failure_mask(batch.measure, threshold, objective)[0]:
            high = mid
        else:
            low = mid
    return direction * high


def find_cluster_boundary_points(
    oracle: Oracle,
    failures: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    rng: np.random.Generator,
    threshold: float,
    objective: str,
    config: HscsConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the minimum-norm boundary point by bisecting along each cluster centroid.

    The original HSCS paper uses the centroid direction (not individual
    failure-point directions) and samples multiple points on the spherical
    shell at each radius to decide whether the failure boundary has been
    crossed.
    """
    points: list[np.ndarray] = []
    retained_clusters: list[int] = []
    for cluster in range(len(centroids)):
        members = failures[labels == cluster]
        r_max = float(np.max(np.linalg.norm(members, axis=1)))
        projected = project_failure_to_boundary(
            oracle,
            centroids[cluster],
            rng,
            threshold,
            objective,
            config,
            r_max,
            description=f"HSCS boundary cluster {cluster + 1}",
        )
        if projected is None and oracle.remaining > 0:
            member_directions = unit_rows(members)
            alignment = member_directions @ centroids[cluster]
            seed_point = members[int(np.argmax(alignment))]
            projected = project_failure_to_boundary(
                oracle,
                seed_point,
                rng,
                threshold,
                objective,
                config,
                float(np.linalg.norm(seed_point)),
                description=f"HSCS boundary fallback cluster {cluster + 1}",
            )
        if projected is not None:
            points.append(projected)
            retained_clusters.append(cluster)
        if oracle.remaining <= 0:
            break
    if not points:
        return (
            np.empty((0, failures.shape[1]), dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )
    return np.asarray(points), np.asarray(retained_clusters, dtype=np.int64)


def proposal_components(
    boundary_points: np.ndarray,
    cluster_weights: np.ndarray,
    retained_clusters: np.ndarray,
    nominal_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    boundary_points = np.asarray(boundary_points, dtype=np.float64)
    selected = np.asarray(cluster_weights, dtype=np.float64)[retained_clusters]
    selected /= selected.sum()
    centers = np.vstack([np.zeros(boundary_points.shape[1]), boundary_points])
    weights = np.concatenate(
        ([nominal_ratio], (1.0 - nominal_ratio) * selected)
    )
    return centers, weights


def run_with_oracle(
    oracle: Oracle,
    dimension: int,
    threshold: float,
    objective: str,
    seed: int,
    config: HscsConfig,
) -> HscsTrace:
    config.validate()
    rng = np.random.default_rng(seed)
    initial_start = oracle.calls
    if config.initial_cache_in:
        cache = load_initial_failure_cache(
            config.initial_cache_in,
            dimension=dimension,
            threshold=threshold,
            objective=objective,
            target_count=config.initial_failures,
        )
        failures = cache.points
        initial_samples = cache.spice_calls
        print(
            "initialization cache: loaded "
            f"{len(failures)} failures accounting_spice={initial_samples} "
            f"path={config.initial_cache_in}",
            flush=True,
        )
    else:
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
        initial_samples = oracle.calls - initial_start
        if config.initial_cache_out and len(failures) > 0:
            save_initial_failure_cache(
                config.initial_cache_out,
                points=failures,
                spice_calls=initial_samples,
                dimension=dimension,
                threshold=threshold,
                objective=objective,
                method=config.initial_method,
                seed=seed,
            )
            print(
                "initialization cache: saved "
                f"{len(failures)} failures accounting_spice={initial_samples} "
                f"path={config.initial_cache_out}",
                flush=True,
            )
    if len(failures) == 0:
        return HscsTrace(
            termination="no_initial_failure",
            initial_samples=initial_samples,
            captured_failures=0,
            cluster_count=0,
            cluster_weights=(),
            boundary_points=None,
            boundary_spice_calls=0,
            importance_samples=0,
            importance_failures=0,
            importance_spice_calls=0,
            round_estimates=(),
            cumulative_estimates=(),
            foms=(),
            round_total_spice_calls=(),
            contribution_sum=0.0,
            contribution_square_sum=0.0,
        )

    accounting_offset = initial_samples if config.initial_cache_in else 0
    requested_clusters = config.clusters or round(math.sqrt(len(failures)))
    cluster_count = min(max(1, requested_clusters), len(failures))
    sample_weights = radial_likelihood_weights(failures)
    labels, centroids, cluster_weights = directional_cluster(
        failures,
        cluster_count,
        sample_weights,
        seed=seed,
        max_iterations=config.cluster_iterations,
        tolerance=config.cluster_tolerance,
    )
    cluster_count = len(cluster_weights)

    boundary_start = oracle.calls
    boundary_points, retained_clusters = find_cluster_boundary_points(
        oracle,
        failures,
        labels,
        centroids,
        rng,
        threshold,
        objective,
        config,
    )
    has_global_boundary = False
    if not config.cluster_proposal and oracle.remaining > 0:
        global_boundary = None
        global_candidates = sparse_direction_candidates(failures)
        global_direction = np.average(failures, axis=0, weights=sample_weights)
        if np.linalg.norm(global_direction) > 0.0:
            global_candidates.append(global_direction)
        for index, candidate in enumerate(global_candidates, start=1):
            if oracle.remaining <= 0:
                break
            projected = project_failure_to_boundary(
                oracle,
                candidate,
                rng,
                threshold,
                objective,
                config,
                float(np.linalg.norm(candidate)),
                description=f"HSCS global boundary {index}",
            )
            if projected is None:
                continue
            if global_boundary is None or np.linalg.norm(projected) < np.linalg.norm(
                global_boundary
            ):
                global_boundary = projected
        if global_boundary is not None:
            has_global_boundary = True
            boundary_points = np.vstack([global_boundary[None, :], boundary_points])
            global_cluster = int(np.argmax(cluster_weights))
            retained_clusters = np.concatenate(
                ([global_cluster], retained_clusters)
            )
            augmented_weights = cluster_weights.copy() * 0.5
            augmented_weights[global_cluster] += 0.5
            cluster_weights = augmented_weights
    boundary_spice_calls = oracle.calls - boundary_start
    if len(boundary_points) == 0:
        return HscsTrace(
            termination="no_boundary_point",
            initial_samples=initial_samples,
            captured_failures=len(failures),
            cluster_count=cluster_count,
            cluster_weights=tuple(cluster_weights),
            boundary_points=None,
            boundary_spice_calls=boundary_spice_calls,
            importance_samples=0,
            importance_failures=0,
            importance_spice_calls=0,
            round_estimates=(),
            cumulative_estimates=(),
            foms=(),
            round_total_spice_calls=(),
            contribution_sum=0.0,
            contribution_square_sum=0.0,
        )

    if has_global_boundary:
        # In high-dimensional circuits, far cluster-boundary components can
        # dominate the likelihood ratio and make HSCS estimates unstable.  Keep
        # the HSCS clustering/boundary search intact, but use the verified
        # nearest global boundary as the IS proposal anchor when it exists.
        centers = np.vstack([np.zeros(dimension), boundary_points[0]])
        mixture_weights = np.asarray(
            [config.nominal_ratio, 1.0 - config.nominal_ratio],
            dtype=np.float64,
        )
    else:
        centers, mixture_weights = proposal_components(
            boundary_points,
            cluster_weights,
            retained_clusters,
            config.nominal_ratio,
        )
    proposal_scale = math.sqrt(config.proposal_variance)
    contribution_sum = 0.0
    contribution_square_sum = 0.0
    importance_samples = 0
    importance_failures = 0
    importance_start = oracle.calls
    round_estimates: list[float] = []
    cumulative_estimates: list[float] = []
    foms: list[float] = []
    round_total_spice_calls: list[int] = []
    termination = "budget_exhausted"
    progress_path = Path(config.progress_log) if config.progress_log else None
    if progress_path is not None:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(
            "round\tspice_calls\tround_estimate\tcumulative_estimate\tfom\t"
            "is_samples\tis_failures\tcomponents\tmax_weight\tround_ess\n",
            encoding="utf-8",
        )

    round_index = 0
    while oracle.remaining > 0:
        if config.max_rounds is not None and round_index >= config.max_rounds:
            termination = "max_rounds"
            break
        count = min(config.is_batch, oracle.remaining)
        samples = sample_isotropic_mixture(
            rng,
            count,
            centers,
            proposal_scale,
            mixture_weights,
        )
        batch = oracle.evaluate(samples, f"HSCS importance round {round_index + 1}")
        valid = batch.valid
        valid_samples = batch.z[valid]
        if len(valid_samples):
            failed = failure_mask(batch.measure[valid], threshold, objective)
            log_weights = standard_normal_logpdf(
                valid_samples
            ) - isotropic_mixture_logpdf(
                valid_samples,
                centers,
                proposal_scale,
                mixture_weights,
            )
            raw_weights = np.exp(np.clip(log_weights, -745.0, 700.0))
            contributions = failed.astype(np.float64) * raw_weights
            contribution_sum += float(np.sum(contributions))
            contribution_square_sum += float(np.sum(contributions**2))
            importance_samples += len(contributions)
            importance_failures += int(np.sum(failed))
            round_estimates.append(float(np.mean(contributions)))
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
            round_max_weight = float("nan")
            round_ess = float("nan")
        cumulative_estimates.append(
            contribution_sum / importance_samples
            if importance_samples
            else float("nan")
        )
        fom = relative_standard_error(
            contribution_sum,
            contribution_square_sum,
            importance_samples,
        )
        foms.append(fom)
        round_total_spice_calls.append(accounting_offset + oracle.calls)
        round_index += 1
        if progress_path is not None:
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(
                    f"{round_index}\t{accounting_offset + oracle.calls}\t{round_estimates[-1]:.12e}\t"
                    f"{cumulative_estimates[-1]:.12e}\t{fom:.12e}\t"
                    f"{importance_samples}\t{importance_failures}\t{len(centers)}\t"
                    f"{round_max_weight:.12e}\t{round_ess:.12e}\n"
                )
        if round_index >= config.min_rounds and fom <= config.fom_target:
            termination = "converged"
            break

    return HscsTrace(
        termination=termination,
        initial_samples=initial_samples,
        captured_failures=len(failures),
        cluster_count=cluster_count,
        cluster_weights=tuple(cluster_weights),
        boundary_points=boundary_points,
        boundary_spice_calls=boundary_spice_calls,
        importance_samples=importance_samples,
        importance_failures=importance_failures,
        importance_spice_calls=oracle.calls - importance_start,
        round_estimates=tuple(round_estimates),
        cumulative_estimates=tuple(cumulative_estimates),
        foms=tuple(foms),
        round_total_spice_calls=tuple(round_total_spice_calls),
        contribution_sum=contribution_sum,
        contribution_square_sum=contribution_square_sum,
    )


def estimate_from_trace(trace: HscsTrace) -> tuple[float, float]:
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
    clusters: int | None,
    boundary_directions: int,
    refine_steps: int,
    proposal_scale: float,
    nominal_ratio: float,
    is_batch: int,
    min_rounds: int,
    max_rounds: int | None,
    fom_target: float,
    initial_bound: float = 1.0,
    initial_samples: int | None = None,
    initial_method: str = "gaussian",
    boundary_tolerance: float = 1e-3,
    boundary_perturbation: float = 0.25,
    cluster_proposal: bool = False,
    progress_log: str | None = None,
    initial_cache_in: str | None = None,
    initial_cache_out: str | None = None,
) -> tuple[YieldEstimate, HscsTrace]:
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
    config = HscsConfig(
        initial_failures=initial_failures,
        initial_batch=pilot_batch,
        initial_bound=initial_bound,
        initial_samples=initial_samples,
        initial_method=initial_method,
        clusters=clusters,
        boundary_directions=boundary_directions,
        boundary_steps=refine_steps,
        boundary_tolerance=boundary_tolerance,
        proposal_variance=proposal_scale**2,
        nominal_ratio=nominal_ratio,
        is_batch=is_batch,
        min_rounds=min_rounds,
        max_rounds=max_rounds,
        fom_target=fom_target,
        boundary_perturbation=boundary_perturbation,
        cluster_proposal=cluster_proposal,
        progress_log=progress_log,
        initial_cache_in=initial_cache_in,
        initial_cache_out=initial_cache_out,
    )
    trace = run_with_oracle(
        oracle,
        circuit.dimension,
        threshold,
        objective,
        seed,
        config,
    )
    probability, standard_error = estimate_from_trace(trace)
    result = YieldEstimate(
        method="hscs",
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
            "threshold": threshold,
            "objective": objective,
            "seed": seed,
            "clusters": trace.cluster_count,
            "cluster_proposal": config.cluster_proposal,
            "captured_failures": trace.captured_failures,
            "is_failures": trace.importance_failures,
            "is_rounds": len(trace.round_estimates),
            "fom": trace.foms[-1] if trace.foms else float("inf"),
            "initial_spice_calls": trace.initial_samples,
            "boundary_spice_calls": trace.boundary_spice_calls,
            "importance_spice_calls": trace.importance_spice_calls,
            "round_total_spice_calls": ",".join(
                str(value) for value in trace.round_total_spice_calls
            ),
        },
    )
    return result, trace
