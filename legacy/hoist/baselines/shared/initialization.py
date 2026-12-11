from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.stats import norm, qmc

from .oracle import OracleBatch
from .statistics import failure_mask


class Oracle(Protocol):
    calls: int

    @property
    def remaining(self) -> int: ...

    def evaluate(self, z: np.ndarray, description: str) -> OracleBatch: ...


@dataclass(frozen=True)
class InitialFailureCache:
    points: np.ndarray
    spice_calls: int


def save_initial_failure_cache(
    path: str | Path,
    *,
    points: np.ndarray,
    spice_calls: int,
    dimension: int,
    threshold: float,
    objective: str,
    method: str,
    seed: int,
) -> None:
    cache_path = Path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        points=np.asarray(points, dtype=np.float64),
        spice_calls=np.asarray([int(spice_calls)], dtype=np.int64),
        dimension=np.asarray([int(dimension)], dtype=np.int64),
        threshold=np.asarray([float(threshold)], dtype=np.float64),
        objective=np.asarray([objective]),
        method=np.asarray([method]),
        seed=np.asarray([int(seed)], dtype=np.int64),
    )


def load_initial_failure_cache(
    path: str | Path,
    *,
    dimension: int,
    threshold: float,
    objective: str,
    target_count: int | None = None,
) -> InitialFailureCache:
    cache_path = Path(path)
    with np.load(cache_path, allow_pickle=False) as data:
        points = np.asarray(data["points"], dtype=np.float64)
        spice_calls = int(np.asarray(data["spice_calls"])[0])
        cached_dimension = int(np.asarray(data["dimension"])[0])
        cached_threshold = float(np.asarray(data["threshold"])[0])
        cached_objective = str(np.asarray(data["objective"])[0])
    if points.ndim != 2:
        raise ValueError(f"initial cache {cache_path} has invalid points shape {points.shape}")
    if cached_dimension != dimension or points.shape[1] != dimension:
        raise ValueError(
            f"initial cache dimension mismatch: cache={cached_dimension}/{points.shape[1]} "
            f"current={dimension}"
        )
    if not np.isclose(cached_threshold, threshold, rtol=1e-12, atol=1e-18):
        raise ValueError(
            f"initial cache threshold mismatch: cache={cached_threshold} current={threshold}"
        )
    if cached_objective != objective:
        raise ValueError(
            f"initial cache objective mismatch: cache={cached_objective} current={objective}"
        )
    if target_count is not None and len(points) < target_count:
        raise ValueError(
            f"initial cache has only {len(points)} failures, need {target_count}"
        )
    if target_count is not None:
        points = points[:target_count]
    return InitialFailureCache(points=points, spice_calls=spice_calls)


@dataclass(frozen=True)
class DirectionalInitConfig:
    gradient_probes: int = 64
    perturbation_radius: float = 0.5
    gradient_sparsity: int = 16
    direction_count: int = 6
    direction_spread: float = 0.35
    initial_radius: float = 1.0
    ray_expand: float = 1.6
    maximum_radius: float = 12.0
    boundary_steps: int = 10
    refine_iterations: int = 2
    refine_candidates: int = 2
    refine_step: float = 0.35
    refine_decay: float = 0.65
    fallback_batch: int = 256
    fallback_scale: float = 1.0
    maximum_budget_fraction: float = 0.2


def collect_lhs_failures(
    oracle: Oracle,
    seed: int,
    dimension: int,
    threshold: float,
    objective: str,
    sample_count: int,
    target_count: int,
    scale: float = 1.0,
) -> np.ndarray:
    """Fixed-cost Latin-hypercube sampling in Gaussian probability space."""
    count = min(sample_count, oracle.remaining)
    if count <= 0:
        return np.empty((0, dimension), dtype=np.float64)
    sampler = qmc.LatinHypercube(d=dimension, seed=seed)
    unit = np.clip(sampler.random(count), 1e-12, 1.0 - 1e-12)
    samples = norm.ppf(unit) * scale
    batch = oracle.evaluate(samples, "initialization LHS")
    valid = batch.valid
    failed = failure_mask(batch.measure[valid], threshold, objective)
    failures = batch.z[valid][failed]
    if len(failures) == 0:
        return np.empty((0, dimension), dtype=np.float64)
    order = np.argsort(np.linalg.norm(failures, axis=1))
    return failures[order[:target_count]]


def collect_batched_lhs_failures(
    oracle: Oracle,
    seed: int,
    dimension: int,
    threshold: float,
    objective: str,
    batch_size: int,
    sample_count: int,
    target_count: int,
    scale: float = 1.0,
) -> np.ndarray:
    """Budgeted batched LHS failure collection with early stopping.

    Unlike ``collect_lhs_failures``, this does not force the full fixed-cost
    LHS design to be evaluated before returning.  Each batch is an independent
    LHS design in Gaussian probability space.  It remains a non-directional
    random initializer: no response gradients, surrogate predictions, or
    boundary-search information are used.
    """
    failures: list[np.ndarray] = []
    budget = min(max(int(sample_count), 0), oracle.remaining)
    if budget <= 0:
        return np.empty((0, dimension), dtype=np.float64)

    used = 0
    batch_index = 0
    print(
        "initialization lhs_batch start: "
        f"budget={budget} batch_size={batch_size} target_failures={target_count} "
        f"scale={scale}",
        flush=True,
    )
    while used < budget and oracle.remaining > 0 and len(failures) < target_count:
        count = min(batch_size, budget - used, oracle.remaining)
        if count <= 0:
            break
        sampler = qmc.LatinHypercube(d=dimension, seed=seed + batch_index)
        unit = np.clip(sampler.random(count), 1e-12, 1.0 - 1e-12)
        samples = norm.ppf(unit) * scale
        batch = oracle.evaluate(samples, "initialization batched LHS")
        used += count
        batch_index += 1
        valid = batch.valid
        failed = failure_mask(batch.measure[valid], threshold, objective)
        failures.extend(batch.z[valid][failed])
        print(
            "initialization lhs_batch batch_done: "
            f"batch={batch_index} used={used}/{budget} "
            f"oracle_calls={oracle.calls} failures={len(failures)}/{target_count}",
            flush=True,
        )
    print(
        "initialization lhs_batch done: "
        f"used={used}/{budget} oracle_calls={oracle.calls} "
        f"failures={len(failures)}/{target_count}",
        flush=True,
    )
    if not failures:
        return np.empty((0, dimension), dtype=np.float64)
    values = np.asarray(failures, dtype=np.float64)
    order = np.argsort(np.linalg.norm(values, axis=1))
    return values[order[:target_count]]


def collect_adaptive_lhs_failures(
    oracle: Oracle,
    seed: int,
    dimension: int,
    threshold: float,
    objective: str,
    batch_size: int,
    sample_count: int,
    target_count: int,
    max_scale: float = 2.0,
) -> np.ndarray:
    """Budgeted iterative LHS with a non-directional scale ladder."""
    failures: list[np.ndarray] = []
    budget = min(max(int(sample_count), 0), oracle.remaining)
    if budget <= 0:
        return np.empty((0, dimension), dtype=np.float64)

    final_scale = max(float(max_scale), 1e-12)
    if final_scale <= 1.0:
        scale_ladder = np.asarray([final_scale], dtype=np.float64)
    else:
        base = np.asarray([1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5], dtype=np.float64)
        scale_ladder = base[base <= final_scale + 1e-12]
        if len(scale_ladder) == 0 or scale_ladder[-1] < final_scale:
            scale_ladder = np.append(scale_ladder, final_scale)

    used = 0
    batch_index = 0
    print(
        "initialization adaptive_lhs start: "
        f"budget={budget} batch_size={batch_size} target_failures={target_count} "
        f"scale_ladder={','.join(f'{s:.3g}' for s in scale_ladder)}",
        flush=True,
    )
    while used < budget and oracle.remaining > 0 and len(failures) < target_count:
        count = min(batch_size, budget - used, oracle.remaining)
        if count <= 0:
            break
        current_scale = float(scale_ladder[min(batch_index, len(scale_ladder) - 1)])
        sampler = qmc.LatinHypercube(d=dimension, seed=seed + batch_index)
        unit = np.clip(sampler.random(count), 1e-12, 1.0 - 1e-12)
        samples = norm.ppf(unit) * current_scale
        batch = oracle.evaluate(samples, "initialization adaptive LHS")
        used += count
        batch_index += 1
        valid = batch.valid
        failed = failure_mask(batch.measure[valid], threshold, objective)
        new_failures = batch.z[valid][failed]
        failures.extend(new_failures)
        min_norm = (
            float(np.min(np.linalg.norm(new_failures, axis=1)))
            if len(new_failures)
            else float("nan")
        )
        print(
            "initialization adaptive_lhs batch_done: "
            f"batch={batch_index} scale={current_scale:.6g} "
            f"used={used}/{budget} oracle_calls={oracle.calls} "
            f"new_failures={len(new_failures)} failures={len(failures)}/{target_count} "
            f"new_min_norm={min_norm:.6g}",
            flush=True,
        )

    print(
        "initialization adaptive_lhs done: "
        f"used={used}/{budget} oracle_calls={oracle.calls} "
        f"failures={len(failures)}/{target_count}",
        flush=True,
    )
    if not failures:
        return np.empty((0, dimension), dtype=np.float64)
    values = np.asarray(failures, dtype=np.float64)
    order = np.argsort(np.linalg.norm(values, axis=1))
    return values[order[:target_count]]


def collect_subspace_lhs_failures(
    oracle: Oracle,
    seed: int,
    dimension: int,
    threshold: float,
    objective: str,
    batch_size: int,
    sample_count: int,
    target_count: int,
    max_scale: float = 3.0,
) -> np.ndarray:
    """Budgeted random-subspace LHS failure discovery.

    This is a non-directional initializer for high-dimensional cases.  Each
    batch samples a random low-dimensional coordinate subset and leaves the
    remaining coordinates at nominal.  It avoids the high-norm failure points
    produced by full-dimensional inflated LHS while still covering many
    coordinate groups over the initialization budget.
    """
    failures: list[np.ndarray] = []
    budget = min(max(int(sample_count), 0), oracle.remaining)
    if budget <= 0:
        return np.empty((0, dimension), dtype=np.float64)

    final_scale = max(float(max_scale), 1e-12)
    scale_ladder = np.asarray([1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
    scale_ladder = scale_ladder[scale_ladder <= final_scale + 1e-12]
    if len(scale_ladder) == 0:
        scale_ladder = np.asarray([final_scale], dtype=np.float64)
    elif scale_ladder[-1] < final_scale:
        scale_ladder = np.append(scale_ladder, final_scale)
    subspace_ladder = [8, 16, 32, 64, 128, 256]
    subspace_ladder = [min(dimension, k) for k in subspace_ladder if k <= dimension]
    if not subspace_ladder:
        subspace_ladder = [dimension]

    used = 0
    batch_index = 0
    rng = np.random.default_rng(seed)
    print(
        "initialization subspace_lhs start: "
        f"budget={budget} batch_size={batch_size} target_failures={target_count} "
        f"subspaces={','.join(str(k) for k in subspace_ladder)} "
        f"scales={','.join(f'{s:.3g}' for s in scale_ladder)}",
        flush=True,
    )
    while used < budget and oracle.remaining > 0 and len(failures) < target_count:
        count = min(batch_size, budget - used, oracle.remaining)
        if count <= 0:
            break
        subspace_dim = subspace_ladder[batch_index % len(subspace_ladder)]
        scale = float(scale_ladder[min(batch_index // len(subspace_ladder), len(scale_ladder) - 1)])
        sampler = qmc.LatinHypercube(d=subspace_dim, seed=seed + batch_index)
        unit = np.clip(sampler.random(count), 1e-12, 1.0 - 1e-12)
        active_values = norm.ppf(unit) * scale
        samples = np.zeros((count, dimension), dtype=np.float64)
        for row in range(count):
            active = rng.choice(dimension, size=subspace_dim, replace=False)
            samples[row, active] = active_values[row]
        batch = oracle.evaluate(samples, "initialization subspace LHS")
        used += count
        batch_index += 1
        valid = batch.valid
        failed = failure_mask(batch.measure[valid], threshold, objective)
        new_failures = batch.z[valid][failed]
        failures.extend(new_failures)
        min_norm = (
            float(np.min(np.linalg.norm(new_failures, axis=1)))
            if len(new_failures)
            else float("nan")
        )
        print(
            "initialization subspace_lhs batch_done: "
            f"batch={batch_index} subspace_dim={subspace_dim} scale={scale:.6g} "
            f"used={used}/{budget} oracle_calls={oracle.calls} "
            f"new_failures={len(new_failures)} failures={len(failures)}/{target_count} "
            f"new_min_norm={min_norm:.6g}",
            flush=True,
        )

    print(
        "initialization subspace_lhs done: "
        f"used={used}/{budget} oracle_calls={oracle.calls} "
        f"failures={len(failures)}/{target_count}",
        flush=True,
    )
    if not failures:
        return np.empty((0, dimension), dtype=np.float64)
    values = np.asarray(failures, dtype=np.float64)
    order = np.argsort(np.linalg.norm(values, axis=1))
    return values[order[:target_count]]


def collect_gaussian_failures(
    oracle: Oracle,
    rng: np.random.Generator,
    dimension: int,
    threshold: float,
    objective: str,
    batch_size: int,
    target_count: int,
    scale: float = 1.0,
    max_samples: int | None = None,
) -> np.ndarray:
    """Budgeted adaptive Gaussian failure collection.

    The search uses a small scale ladder before staying at the requested final
    scale.  This keeps the initializer close to the original random Gaussian
    failure discovery, while avoiding the pathological behavior where Gaussian
    initialization consumes the full baseline safety budget before the actual
    importance-sampling stage starts.
    """
    failures: list[np.ndarray] = []
    budget = oracle.remaining if max_samples is None else min(max_samples, oracle.remaining)
    if budget <= 0:
        return np.empty((0, dimension), dtype=np.float64)

    final_scale = max(float(scale), 1e-12)
    if final_scale > 1.0:
        scale_ladder = np.unique(
            np.concatenate(
                [
                    np.linspace(1.0, final_scale, num=4, dtype=np.float64),
                    np.asarray([final_scale], dtype=np.float64),
                ]
            )
        )
    else:
        scale_ladder = np.asarray([final_scale], dtype=np.float64)

    used = 0
    round_index = 0
    while used < budget and oracle.remaining > 0 and len(failures) < target_count:
        count = min(batch_size, budget - used, oracle.remaining)
        current_scale = float(scale_ladder[min(round_index, len(scale_ladder) - 1)])
        samples = rng.standard_normal((count, dimension)) * current_scale
        batch = oracle.evaluate(samples, "initialization Gaussian")
        used += count
        round_index += 1
        valid = batch.valid
        failed = failure_mask(batch.measure[valid], threshold, objective)
        failures.extend(batch.z[valid][failed])
    if not failures:
        return np.empty((0, dimension), dtype=np.float64)
    values = np.asarray(failures, dtype=np.float64)
    order = np.argsort(np.linalg.norm(values, axis=1))
    return values[order[:target_count]]


def collect_direct_gaussian_failures(
    oracle: Oracle,
    rng: np.random.Generator,
    dimension: int,
    threshold: float,
    objective: str,
    batch_size: int,
    target_count: int,
    scale: float = 1.0,
    max_samples: int | None = None,
) -> np.ndarray:
    """Budgeted Gaussian failure collection at the requested scale only.

    This is useful for high-dimensional cases where the adaptive ladder spends
    too much budget at near-nominal scales before reaching the intended
    exploration radius.  It remains a plain random initializer and does not use
    model predictions or response gradients.
    """
    failures: list[np.ndarray] = []
    budget = oracle.remaining if max_samples is None else min(max_samples, oracle.remaining)
    if budget <= 0:
        return np.empty((0, dimension), dtype=np.float64)

    used = 0
    current_scale = max(float(scale), 1e-12)
    while used < budget and oracle.remaining > 0 and len(failures) < target_count:
        count = min(batch_size, budget - used, oracle.remaining)
        samples = rng.standard_normal((count, dimension)) * current_scale
        batch = oracle.evaluate(samples, "initialization Gaussian direct")
        used += count
        valid = batch.valid
        failed = failure_mask(batch.measure[valid], threshold, objective)
        failures.extend(batch.z[valid][failed])
    if not failures:
        return np.empty((0, dimension), dtype=np.float64)
    values = np.asarray(failures, dtype=np.float64)
    order = np.argsort(np.linalg.norm(values, axis=1))
    return values[order[:target_count]]


def collect_scaled_mixture_failures(
    oracle: Oracle,
    rng: np.random.Generator,
    dimension: int,
    threshold: float,
    objective: str,
    batch_size: int,
    target_count: int,
    scale: float = 1.1,
    max_samples: int | None = None,
    nominal_ratio: float = 0.5,
) -> np.ndarray:
    """Budgeted non-directional variance-scaled mixture failure discovery.

    Samples from ``q = a N(0, I) + (1-a) N(0, scale^2 I)``.  The samples are
    only used to find verified failure centers for downstream baselines; final
    probability estimation remains the responsibility of the baseline's exact
    IS estimator.  This improves rare-event discovery without using response
    gradients, surrogate predictions, or boundary search.
    """
    failures: list[np.ndarray] = []
    budget = oracle.remaining if max_samples is None else min(max_samples, oracle.remaining)
    if budget <= 0:
        return np.empty((0, dimension), dtype=np.float64)

    current_scale = max(float(scale), 1.0)
    alpha = float(np.clip(nominal_ratio, 0.0, 1.0))
    used = 0
    batch_index = 0
    print(
        "initialization scaled_mixture start: "
        f"budget={budget} batch_size={batch_size} target_failures={target_count} "
        f"scale={current_scale} nominal_ratio={alpha}",
        flush=True,
    )
    while used < budget and oracle.remaining > 0 and len(failures) < target_count:
        count = min(batch_size, budget - used, oracle.remaining)
        if count <= 0:
            break
        use_nominal = rng.random(count) < alpha
        scales = np.where(use_nominal, 1.0, current_scale).astype(np.float64)
        samples = rng.standard_normal((count, dimension)) * scales[:, None]
        batch = oracle.evaluate(samples, "initialization scaled mixture")
        used += count
        batch_index += 1
        valid = batch.valid
        failed = failure_mask(batch.measure[valid], threshold, objective)
        failures.extend(batch.z[valid][failed])
        print(
            "initialization scaled_mixture batch_done: "
            f"batch={batch_index} used={used}/{budget} "
            f"oracle_calls={oracle.calls} failures={len(failures)}/{target_count}",
            flush=True,
        )
    print(
        "initialization scaled_mixture done: "
        f"used={used}/{budget} oracle_calls={oracle.calls} "
        f"failures={len(failures)}/{target_count}",
        flush=True,
    )
    if not failures:
        return np.empty((0, dimension), dtype=np.float64)
    values = np.asarray(failures, dtype=np.float64)
    order = np.argsort(np.linalg.norm(values, axis=1))
    return values[order[:target_count]]


def _cosine_separated(
    point: np.ndarray,
    accepted: list[np.ndarray],
    threshold: float,
) -> bool:
    point_norm = float(np.linalg.norm(point))
    if point_norm == 0.0:
        return False
    unit = point / point_norm
    for other in accepted:
        other_norm = float(np.linalg.norm(other))
        if other_norm == 0.0:
            continue
        if abs(float(np.dot(unit, other / other_norm))) >= threshold:
            return False
    return True


def collect_multistart_directional_failures(
    oracle: Oracle,
    rng: np.random.Generator,
    dimension: int,
    threshold: float,
    objective: str,
    target_count: int,
    max_samples: int | None = None,
) -> np.ndarray:
    """Multi-start directional boundary discovery for high-dimensional cases.

    This is intentionally stronger than the original directional initializer,
    but it is still SPICE-counted and does not use surrogate predictions.  It
    repeatedly estimates independent local active directions, projects several
    nearby rays to the failure boundary, accepts only low-norm cosine-separated
    boundary points, and stops when enough points are collected or the
    initialization budget is exhausted.
    """
    started = oracle.calls
    budget = oracle.remaining if max_samples is None else min(max_samples, oracle.remaining)
    if budget <= 0:
        return np.empty((0, dimension), dtype=np.float64)

    accepted: list[np.ndarray] = []
    max_starts = max(8, min(32, target_count * 2))
    directions_per_start = max(4, min(8, target_count))
    duplicate_cosine = 0.95
    norm_accept_max = 10.0
    print(
        "multi_directional initialization: start "
        f"target_count={target_count} dimension={dimension} budget={budget} "
        f"max_starts={max_starts} directions_per_start={directions_per_start}",
        flush=True,
    )

    for start_index in range(1, max_starts + 1):
        used = oracle.calls - started
        remaining_budget = budget - used
        if len(accepted) >= target_count or remaining_budget <= 0 or oracle.remaining <= 0:
            break
        # Keep each active-direction estimate moderately cheap so that the
        # initializer explores multiple starts instead of spending the whole
        # budget on one sparse gradient recovery.
        gradient_probes = max(8, min(32, (remaining_budget - 32) // 2))
        if gradient_probes < 8:
            break
        config = DirectionalInitConfig(
            gradient_probes=gradient_probes,
            perturbation_radius=0.5,
            gradient_sparsity=min(16, dimension),
            direction_count=directions_per_start,
            direction_spread=0.35,
            initial_radius=1.0,
            ray_expand=1.5,
            maximum_radius=8.0,
            boundary_steps=10,
            refine_iterations=0,
            fallback_batch=0,
            fallback_scale=1.0,
            maximum_budget_fraction=1.0,
        )
        primary = estimate_active_direction(
            oracle, rng, dimension, objective, config
        )
        if primary is None:
            print(
                "multi_directional initialization: start_failed "
                f"start={start_index} calls={oracle.calls - started}/{budget}",
                flush=True,
            )
            continue
        directions = _candidate_directions(
            primary,
            rng,
            directions_per_start,
            config.direction_spread,
        )
        for direction in directions:
            if (
                len(accepted) >= target_count
                or oracle.calls - started >= budget
                or oracle.remaining <= 0
            ):
                break
            point = bracket_and_project(
                oracle, direction, threshold, objective, config
            )
            if point is None:
                continue
            norm = float(np.linalg.norm(point))
            if norm > norm_accept_max:
                print(
                    "multi_directional initialization: reject_high_norm "
                    f"norm={norm:.6g} calls={oracle.calls - started}/{budget}",
                    flush=True,
                )
                continue
            if not _cosine_separated(point, accepted, duplicate_cosine):
                print(
                    "multi_directional initialization: reject_duplicate "
                    f"norm={norm:.6g} calls={oracle.calls - started}/{budget}",
                    flush=True,
                )
                continue
            accepted.append(point)
            print(
                "multi_directional initialization: accepted "
                f"{len(accepted)}/{target_count} norm={norm:.6g} "
                f"start={start_index} calls={oracle.calls - started}/{budget}",
                flush=True,
            )

    if not accepted:
        return np.empty((0, dimension), dtype=np.float64)
    values = np.asarray(accepted, dtype=np.float64)
    order = np.argsort(np.linalg.norm(values, axis=1))
    print(
        "multi_directional initialization: done "
        f"accepted={len(values)}/{target_count} calls={oracle.calls - started}/{budget}",
        flush=True,
    )
    return values[order[:target_count]]


def collect_screen_directional_failures(
    oracle: Oracle,
    rng: np.random.Generator,
    dimension: int,
    threshold: float,
    objective: str,
    batch_size: int,
    target_count: int,
    max_samples: int | None = None,
    perturbation_radius: float = 0.5,
) -> np.ndarray:
    """Screen many nominal perturbation directions, then project the best rays.

    This is a counted high-dimensional initializer: it first spends SPICE calls
    on broad random directions near nominal, ranks directions by the measured
    tail response, keeps cosine-separated candidates, then obtains verified
    failure-boundary points by expansion and bisection.  It uses neither
    surrogate predictions nor response gradients from the proposed method.
    """
    started = oracle.calls
    budget = oracle.remaining if max_samples is None else min(max_samples, oracle.remaining)
    if budget <= 0:
        return np.empty((0, dimension), dtype=np.float64)

    # Reserve enough calls for scale probing and ray projection.  Each projected
    # direction needs roughly origin + expansion + boundary_steps calls; keep a
    # conservative reserve so screening does not consume the whole initializer
    # budget.  The scale-probe stage is important in high dimension: directions
    # that look best at a small nominal perturbation are not always the first
    # directions to cross the true tail threshold.
    projection_steps = 10
    reserve_per_candidate = projection_steps + 5
    max_screen_candidates = max(target_count * 32, target_count + 8)
    max_projection_candidates = max(target_count * 8, target_count + 4)
    reserve = min(budget // 2, max_projection_candidates * reserve_per_candidate)
    screen_budget = max(batch_size, budget - reserve)
    screen_budget = min(screen_budget, budget)

    directions: list[np.ndarray] = []
    scores: list[float] = []
    display_scores: list[float] = []
    used = 0
    batch_index = 0
    radius = max(float(perturbation_radius), 1e-12)
    print(
        "screen_directional initialization: start "
        f"budget={budget} screen_budget={screen_budget} batch_size={batch_size} "
        f"target_count={target_count} radius={radius}",
        flush=True,
    )
    while used < screen_budget and oracle.remaining > reserve_per_candidate:
        # Use antithetic SPSA-style pairs.  Each pair spends two counted SPICE
        # calls and yields one signed sensitive direction.
        pair_count = min(
            max(batch_size // 2, 1),
            max((screen_budget - used) // 2, 0),
            max(oracle.remaining // 2, 0),
        )
        if pair_count <= 0:
            break
        # Rademacher sphere directions give every coordinate equal coverage and
        # avoid high-norm full-dimensional LHS samples.
        dirs = rng.choice((-1.0, 1.0), size=(pair_count, dimension)).astype(np.float64)
        dirs /= np.sqrt(dimension)
        points = np.vstack((dirs * radius, -dirs * radius))
        batch = oracle.evaluate(points, "screen directional antithetic perturbation")
        used += 2 * pair_count
        batch_index += 1
        plus_valid = batch.valid[:pair_count]
        minus_valid = batch.valid[pair_count:]
        plus_measure = batch.measure[:pair_count].astype(np.float64)
        minus_measure = batch.measure[pair_count:].astype(np.float64)
        valid_pair = plus_valid & minus_valid
        if np.any(valid_pair):
            for direction, y_plus, y_minus in zip(
                dirs[valid_pair],
                plus_measure[valid_pair],
                minus_measure[valid_pair],
            ):
                delta = float(y_plus - y_minus)
                if objective == "max":
                    oriented = direction if delta >= 0.0 else -direction
                    score = abs(delta)
                    display = max(float(y_plus), float(y_minus))
                else:
                    oriented = -direction if delta >= 0.0 else direction
                    score = abs(delta)
                    display = min(float(y_plus), float(y_minus))
                directions.append(oriented)
                scores.append(score)
                display_scores.append(display)
        if display_scores:
            values = np.asarray(display_scores, dtype=np.float64)
            best = float(np.max(values) if objective == "max" else np.min(values))
        else:
            best = float("nan")
        print(
            "screen_directional initialization: screen_batch_done "
            f"batch={batch_index} used={used}/{screen_budget} "
            f"oracle_calls={oracle.calls - started}/{budget} valid={len(scores)} "
            f"best_measure={best:.6g}",
            flush=True,
        )

    if not directions:
        return np.empty((0, dimension), dtype=np.float64)
    score_array = np.asarray(scores, dtype=np.float64)
    direction_array = np.asarray(directions, dtype=np.float64)
    display_score_array = np.asarray(display_scores, dtype=np.float64)
    order = np.argsort(score_array)[::-1]

    candidate_dirs: list[np.ndarray] = []
    candidate_scores: list[float] = []
    duplicate_cosine = 0.98
    # SPSA-style aggregate directions from counted nominal perturbations.  In
    # very high dimensions, a single random Rademacher ray is unlikely to align
    # with the failure direction, but the correlation between ray signs and
    # measured tail response gives a counted estimate of a sensitive direction.
    if len(direction_array) >= 4:
        center = float(np.median(score_array))
        weights = score_array - center
        weights = np.maximum(weights, 0.0)
        if float(np.sum(weights)) > 0.0:
            aggregate = np.average(direction_array, axis=0, weights=weights)
            norm = float(np.linalg.norm(aggregate))
            if norm > 0.0:
                aggregate /= norm
                candidate_dirs.append(aggregate)
                candidate_scores.append(
                    float(
                        np.max(display_score_array)
                        if objective == "max"
                        else np.min(display_score_array)
                    )
                )
        # Bootstrap variants add limited spread around the aggregate direction
        # without using any uncounted circuit information.
        top_count = min(len(order), max(target_count * 16, 32))
        top_indices = order[:top_count]
        for _ in range(max(target_count * 2, 8)):
            if len(top_indices) < 4:
                break
            subset_count = min(len(top_indices), max(16, len(top_indices) // 2))
            subset = rng.choice(top_indices, size=subset_count, replace=False)
            local_scores = score_array[subset]
            local_weights = np.maximum(local_scores, 0.0)
            if float(np.sum(local_weights)) <= 0.0:
                continue
            aggregate = np.average(direction_array[subset], axis=0, weights=local_weights)
            norm = float(np.linalg.norm(aggregate))
            if norm <= 0.0:
                continue
            aggregate /= norm
            if _cosine_separated(aggregate, candidate_dirs, duplicate_cosine):
                candidate_dirs.append(aggregate)
                candidate_scores.append(
                    float(
                        np.max(display_score_array[subset])
                        if objective == "max"
                        else np.min(display_score_array[subset])
                    )
                )
    for idx in order:
        direction = directions[int(idx)]
        if _cosine_separated(direction, candidate_dirs, duplicate_cosine):
            candidate_dirs.append(direction)
            candidate_scores.append(float(display_score_array[int(idx)]))
        if len(candidate_dirs) >= max_screen_candidates:
            break
    print(
        "screen_directional initialization: screening_done "
        f"screen_calls={oracle.calls - started}/{budget} "
        f"candidate_dirs={len(candidate_dirs)}",
        flush=True,
    )

    # Validate the best locally sensitive directions at larger radii before
    # spending bisection calls.  This is still a counted black-box search, but
    # it prevents local nominal sensitivity from dominating the initializer.
    scale_radii = (2.0, 4.0, 8.0)
    scale_probe: list[tuple[float, float, int, np.ndarray]] = []
    fallback_probe: list[tuple[float, float, int, np.ndarray]] = []
    projection_reserve = min(
        reserve,
        max(target_count, 4) * reserve_per_candidate,
    )
    scale_stop_calls = max(screen_budget, budget - projection_reserve)
    for direction_index, direction in enumerate(candidate_dirs, start=1):
        if (
            len(scale_probe) >= max_projection_candidates
            or oracle.calls - started >= scale_stop_calls
            or oracle.remaining <= reserve_per_candidate
        ):
            break
        best_measure = candidate_scores[direction_index - 1]
        first_fail_radius = float("inf")
        for radius_candidate in scale_radii:
            if (
                oracle.calls - started >= scale_stop_calls
                or oracle.remaining <= reserve_per_candidate
            ):
                break
            measure = _evaluate_measure(
                oracle,
                direction * radius_candidate,
                "screen directional scale probe",
            )
            if measure is None:
                continue
            if objective == "max":
                best_measure = max(best_measure, float(measure))
            else:
                best_measure = min(best_measure, float(measure))
            if failure_mask(np.array([measure]), threshold, objective)[0]:
                first_fail_radius = radius_candidate
                break
        score_for_sort = -best_measure if objective == "max" else best_measure
        item = (first_fail_radius, score_for_sort, direction_index, direction)
        if np.isfinite(first_fail_radius):
            scale_probe.append(item)
            print(
                "screen_directional initialization: scale_hit "
                f"candidate={direction_index}/{len(candidate_dirs)} "
                f"radius={first_fail_radius:.6g} measure={best_measure:.6g} "
                f"calls={oracle.calls - started}/{budget}",
                flush=True,
            )
        else:
            fallback_probe.append(item)
    if scale_probe:
        scale_probe.sort(key=lambda item: (item[0], item[1]))
        projection_items = scale_probe[:max_projection_candidates]
    else:
        fallback_probe.sort(key=lambda item: item[1])
        projection_items = fallback_probe[:max_projection_candidates]
    print(
        "screen_directional initialization: scale_probe_done "
        f"hits={len(scale_probe)} candidates_for_projection={len(projection_items)} "
        f"calls={oracle.calls - started}/{budget}",
        flush=True,
    )

    accepted: list[np.ndarray] = []
    config = DirectionalInitConfig(
        gradient_probes=0,
        perturbation_radius=radius,
        gradient_sparsity=0,
        direction_count=0,
        direction_spread=0.0,
        initial_radius=1.0,
        ray_expand=1.5,
        maximum_radius=8.0,
        boundary_steps=projection_steps,
        refine_iterations=0,
        fallback_batch=0,
        fallback_scale=1.0,
        maximum_budget_fraction=1.0,
    )
    for projection_index, (_, _, direction_index, direction) in enumerate(projection_items, start=1):
        if (
            len(accepted) >= target_count
            or oracle.calls - started >= budget
            or oracle.remaining <= reserve_per_candidate
        ):
            break
        point = bracket_and_project(oracle, direction, threshold, objective, config)
        if point is None:
            print(
                "screen_directional initialization: projection_missed "
                f"candidate={projection_index}/{len(projection_items)} "
                f"screen_rank={direction_index} "
                f"calls={oracle.calls - started}/{budget}",
                flush=True,
            )
            continue
        norm = float(np.linalg.norm(point))
        if not _cosine_separated(point, accepted, 0.95):
            print(
                "screen_directional initialization: reject_duplicate "
                f"candidate={direction_index} norm={norm:.6g} "
                f"calls={oracle.calls - started}/{budget}",
                flush=True,
            )
            continue
        accepted.append(point)
        print(
            "screen_directional initialization: accepted "
            f"{len(accepted)}/{target_count} candidate={projection_index} "
            f"screen_rank={direction_index} "
            f"screen_measure={candidate_scores[direction_index - 1]:.6g} "
            f"norm={norm:.6g} calls={oracle.calls - started}/{budget}",
            flush=True,
        )

    if not accepted:
        return np.empty((0, dimension), dtype=np.float64)
    values = np.asarray(accepted, dtype=np.float64)
    order = np.argsort(np.linalg.norm(values, axis=1))
    print(
        "screen_directional initialization: done "
        f"accepted={len(values)}/{target_count} calls={oracle.calls - started}/{budget}",
        flush=True,
    )
    return values[order[:target_count]]


def collect_failures(
    method: str,
    oracle: Oracle,
    rng: np.random.Generator,
    seed: int,
    dimension: int,
    threshold: float,
    objective: str,
    batch_size: int,
    sample_count: int | None,
    target_count: int,
    scale: float,
) -> np.ndarray:
    if method == "gaussian":
        return collect_gaussian_failures(
            oracle,
            rng,
            dimension,
            threshold,
            objective,
            batch_size,
            target_count,
            scale,
            sample_count,
        )
    if method == "gaussian_direct":
        return collect_direct_gaussian_failures(
            oracle,
            rng,
            dimension,
            threshold,
            objective,
            batch_size,
            target_count,
            scale,
            sample_count,
        )
    if method == "scaled_mixture":
        return collect_scaled_mixture_failures(
            oracle,
            rng,
            dimension,
            threshold,
            objective,
            batch_size,
            target_count,
            scale,
            sample_count,
        )
    if method == "lhs":
        return collect_lhs_failures(
            oracle,
            seed,
            dimension,
            threshold,
            objective,
            sample_count or batch_size,
            target_count,
            scale,
        )
    if method == "lhs_batch":
        return collect_batched_lhs_failures(
            oracle,
            seed,
            dimension,
            threshold,
            objective,
            batch_size,
            sample_count or batch_size,
            target_count,
            scale,
        )
    if method == "adaptive_lhs":
        return collect_adaptive_lhs_failures(
            oracle,
            seed,
            dimension,
            threshold,
            objective,
            batch_size,
            sample_count or batch_size,
            target_count,
            scale,
        )
    if method == "subspace_lhs":
        return collect_subspace_lhs_failures(
            oracle,
            seed,
            dimension,
            threshold,
            objective,
            batch_size,
            sample_count or batch_size,
            target_count,
            scale,
        )
    if method == "multi_directional":
        return collect_multistart_directional_failures(
            oracle=oracle,
            rng=rng,
            dimension=dimension,
            threshold=threshold,
            objective=objective,
            target_count=target_count,
            max_samples=sample_count,
        )
    if method == "screen_directional":
        return collect_screen_directional_failures(
            oracle=oracle,
            rng=rng,
            dimension=dimension,
            threshold=threshold,
            objective=objective,
            batch_size=batch_size,
            target_count=target_count,
            max_samples=sample_count,
            perturbation_radius=scale,
        )
    if method == "directional":
        directional_budget = min(sample_count or oracle.remaining, oracle.remaining)
        boundary_steps = 10
        per_direction_cost = boundary_steps + 8
        direction_count = max(
            target_count * 4,
            min(target_count * 16, max(target_count, directional_budget // per_direction_cost // 2)),
        )
        reserved_for_directions = direction_count * per_direction_cost
        probe_budget = max(32, directional_budget - reserved_for_directions)
        gradient_probes = max(16, min(dimension, probe_budget // 2))
        print(
            "directional initialization: budgeted config "
            f"budget={directional_budget} gradient_probes={gradient_probes} "
            f"direction_count={direction_count} boundary_steps={boundary_steps}",
            flush=True,
        )
        return collect_initial_failures(
            oracle=oracle,
            rng=rng,
            dimension=dimension,
            threshold=threshold,
            objective=objective,
            target_count=target_count,
            config=DirectionalInitConfig(
                gradient_probes=gradient_probes,
                gradient_sparsity=min(16, dimension),
                direction_count=direction_count,
                direction_spread=0.35,
                initial_radius=1.0,
                ray_expand=1.5,
                maximum_radius=8.0,
                boundary_steps=boundary_steps,
                refine_iterations=0,
                fallback_batch=0,
                fallback_scale=scale,
                maximum_budget_fraction=1.0,
            ),
        )
    raise ValueError(
        "initial_method must be 'gaussian', 'gaussian_direct', 'lhs', "
        "'lhs_batch', 'adaptive_lhs', 'subspace_lhs', 'scaled_mixture', "
        "'multi_directional', 'screen_directional', or 'directional'"
    )


def _evaluate_measure(
    oracle: Oracle,
    point: np.ndarray,
    description: str,
) -> float | None:
    if oracle.remaining <= 0:
        return None
    batch = oracle.evaluate(point[None, :], description)
    if not batch.valid[0]:
        return None
    return float(batch.measure[0])


def estimate_active_direction(
    oracle: Oracle,
    rng: np.random.Generator,
    dimension: int,
    objective: str,
    config: DirectionalInitConfig,
    center: np.ndarray | None = None,
) -> np.ndarray | None:
    """Estimate the steepest failure direction with random two-sided probes."""
    if center is None:
        center = np.zeros(dimension, dtype=np.float64)
    else:
        center = np.asarray(center, dtype=np.float64)
    probe_rows: list[np.ndarray] = []
    derivatives: list[float] = []
    started_calls = oracle.calls
    print(
        "directional initialization: estimating active direction "
        f"with {config.gradient_probes} two-sided probes",
        flush=True,
    )
    for _ in range(config.gradient_probes):
        if oracle.remaining < 2:
            break
        direction = rng.choice((-1.0, 1.0), size=dimension) / np.sqrt(dimension)
        plus = _evaluate_measure(
            oracle,
            center + direction * config.perturbation_radius,
            "directional initialization +probe",
        )
        minus = _evaluate_measure(
            oracle,
            center - direction * config.perturbation_radius,
            "directional initialization -probe",
        )
        if plus is None or minus is None:
            continue
        derivative = (plus - minus) / (2.0 * config.perturbation_radius)
        probe_rows.append(direction)
        derivatives.append(derivative)
    if not probe_rows:
        print(
            "directional initialization: active-direction estimate failed "
            f"after {oracle.calls - started_calls} SPICE calls",
            flush=True,
        )
        return None
    design = np.asarray(probe_rows)
    response = np.asarray(derivatives)
    estimate: np.ndarray
    if dimension > len(response) and 0 < config.gradient_sparsity < dimension:
        from sklearn.linear_model import OrthogonalMatchingPursuit

        # Circuit measures may be around 1e-12, while OMP uses an absolute
        # residual tolerance internally. Normalize the directional derivatives
        # before sparse recovery so a physically meaningful gradient is not
        # mistaken for numerical zero.
        response_scale = float(np.max(np.abs(response)))
        normalized_response = (
            response / response_scale if response_scale > 0.0 else response
        )
        sparse_count = min(
            config.gradient_sparsity,
            max(1, len(response) // 2),
        )
        solver = OrthogonalMatchingPursuit(
            n_nonzero_coefs=sparse_count,
            fit_intercept=False,
            tol=None,
        )
        solver.fit(design, normalized_response)
        estimate = np.asarray(solver.coef_, dtype=np.float64)
        if not np.any(np.isfinite(estimate)) or np.linalg.norm(estimate) == 0.0:
            estimate = design.T @ normalized_response
    else:
        estimate = design.T @ response
    norm = float(np.linalg.norm(estimate))
    if norm == 0.0:
        print(
            "directional initialization: active-direction norm is zero "
            f"after {oracle.calls - started_calls} SPICE calls",
            flush=True,
        )
        return None
    direction = estimate / norm
    print(
        "directional initialization: active direction ready "
        f"valid_probes={len(probe_rows)} "
        f"spice={oracle.calls - started_calls}",
        flush=True,
    )
    return direction if objective == "max" else -direction


def _candidate_directions(
    primary: np.ndarray,
    rng: np.random.Generator,
    count: int,
    spread: float,
) -> list[np.ndarray]:
    directions = [primary]
    if len(primary) == 1:
        return [primary.copy() for _ in range(count)]
    while len(directions) < count:
        tangent = rng.standard_normal(len(primary))
        tangent -= float(np.dot(tangent, primary)) * primary
        norm = float(np.linalg.norm(tangent))
        if norm == 0.0:
            continue
        tangent /= norm
        direction = primary + spread * tangent
        directions.append(direction / np.linalg.norm(direction))
    return directions


def bracket_and_project(
    oracle: Oracle,
    direction: np.ndarray,
    threshold: float,
    objective: str,
    config: DirectionalInitConfig,
) -> np.ndarray | None:
    """Find and bisect a verified safe-to-failure bracket on one fixed ray."""
    started_calls = oracle.calls
    origin_measure = _evaluate_measure(
        oracle, np.zeros_like(direction), "directional initialization origin"
    )
    if origin_measure is None:
        return None
    if failure_mask(np.array([origin_measure]), threshold, objective)[0]:
        return np.zeros_like(direction)

    low = 0.0
    high = config.initial_radius
    high_measure = _evaluate_measure(
        oracle, direction * high, "directional initialization ray"
    )
    while (
        high_measure is not None
        and not failure_mask(np.array([high_measure]), threshold, objective)[0]
        and high < config.maximum_radius
        and oracle.remaining > 0
    ):
        low = high
        high = min(config.maximum_radius, high * config.ray_expand)
        high_measure = _evaluate_measure(
            oracle, direction * high, "directional initialization ray"
        )
    if high_measure is None or not failure_mask(
        np.array([high_measure]), threshold, objective
    )[0]:
        print(
            "directional initialization: ray missed failure "
            f"max_radius={high:.6g} spice={oracle.calls - started_calls}",
            flush=True,
        )
        return None

    for _ in range(config.boundary_steps):
        if oracle.remaining <= 0:
            break
        midpoint = 0.5 * (low + high)
        measure = _evaluate_measure(
            oracle,
            direction * midpoint,
            "directional initialization boundary",
        )
        if measure is None:
            break
        if failure_mask(np.array([measure]), threshold, objective)[0]:
            high = midpoint
        else:
            low = midpoint
    point = direction * high
    print(
        "directional initialization: boundary found "
        f"norm={float(np.linalg.norm(point)):.6g} "
        f"spice={oracle.calls - started_calls}",
        flush=True,
    )
    return point


def refine_minimum_norm_boundary(
    oracle: Oracle,
    rng: np.random.Generator,
    point: np.ndarray,
    threshold: float,
    objective: str,
    config: DirectionalInitConfig,
) -> np.ndarray:
    """Local tangent search for a lower-norm verified boundary point."""
    current = np.asarray(point, dtype=np.float64).copy()
    step = config.refine_step
    for _ in range(config.refine_iterations):
        required = 2 * config.gradient_probes + config.boundary_steps + 3
        if oracle.remaining < required:
            break
        current_norm = float(np.linalg.norm(current))
        if current_norm == 0.0 or oracle.remaining <= 0:
            break
        primary = current / current_norm
        best = current
        best_norm = current_norm
        local_direction = estimate_active_direction(
            oracle,
            rng,
            len(primary),
            objective,
            config,
            center=current,
        )
        if local_direction is not None and oracle.remaining > config.boundary_steps + 3:
            local_config = DirectionalInitConfig(
                **{
                    **config.__dict__,
                    "initial_radius": max(0.5, current_norm / config.ray_expand),
                    "maximum_radius": current_norm * config.ray_expand,
                    "refine_iterations": 0,
                }
            )
            candidate = bracket_and_project(
                oracle,
                local_direction,
                threshold,
                objective,
                local_config,
            )
            if candidate is not None:
                norm = float(np.linalg.norm(candidate))
                if norm < best_norm:
                    best = candidate
                    best_norm = norm
        for _ in range(config.refine_candidates):
            if oracle.remaining <= config.boundary_steps + 3:
                break
            tangent = rng.standard_normal(len(primary))
            tangent -= float(np.dot(tangent, primary)) * primary
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm == 0.0:
                continue
            tangent /= tangent_norm
            direction = primary + step * tangent
            direction /= np.linalg.norm(direction)
            candidate_config = DirectionalInitConfig(
                **{
                    **config.__dict__,
                    "initial_radius": max(0.5, current_norm / config.ray_expand),
                    "maximum_radius": current_norm * config.ray_expand,
                    "refine_iterations": 0,
                }
            )
            candidate = bracket_and_project(
                oracle,
                direction,
                threshold,
                objective,
                candidate_config,
            )
            if candidate is None:
                continue
            norm = float(np.linalg.norm(candidate))
            if norm < best_norm:
                best = candidate
                best_norm = norm
        current = best
        step *= config.refine_decay
    return current


def collect_initial_failures(
    oracle: Oracle,
    rng: np.random.Generator,
    dimension: int,
    threshold: float,
    objective: str,
    target_count: int,
    config: DirectionalInitConfig,
) -> np.ndarray:
    """Dimension-scalable failure discovery with Gaussian fallback.

    Directional boundary points seed the method-specific proposal. If the
    local response does not expose a usable direction, target-distribution
    samples provide a conservative fallback.
    """
    points: list[np.ndarray] = []
    print(
        "directional initialization: start "
        f"target_count={target_count} dimension={dimension} "
        f"remaining={oracle.remaining}",
        flush=True,
    )
    directional_cost_floor = (
        2 * config.gradient_probes
        + target_count * (config.boundary_steps + 4)
    )
    total_budget = int(getattr(oracle, "budget", oracle.remaining))
    directional_allowance = max(
        0, int(total_budget * config.maximum_budget_fraction)
    )
    primary = (
        estimate_active_direction(oracle, rng, dimension, objective, config)
        if min(oracle.remaining, directional_allowance) >= directional_cost_floor
        else None
    )
    if primary is not None:
        directions = _candidate_directions(
            primary,
            rng,
            max(config.direction_count, target_count),
            config.direction_spread,
        )
        for direction in directions:
            if oracle.remaining <= 0 or len(points) >= target_count:
                break
            point = bracket_and_project(
                oracle, direction, threshold, objective, config
            )
            if point is not None:
                if not _cosine_separated(point, points, 0.95):
                    print(
                        "directional initialization: reject_duplicate "
                        f"norm={float(np.linalg.norm(point)):.6g}",
                        flush=True,
                    )
                    continue
                points.append(point)
                print(
                    "directional initialization: captured "
                    f"{len(points)}/{target_count}",
                    flush=True,
                )
        if points and config.refine_iterations > 0:
            best_index = int(np.argmin(np.linalg.norm(points, axis=1)))
            points[best_index] = refine_minimum_norm_boundary(
                oracle,
                rng,
                points[best_index],
                threshold,
                objective,
                config,
            )

    while (
        oracle.remaining > 0
        and len(points) < target_count
        and config.fallback_batch > 0
    ):
        count = min(config.fallback_batch, oracle.remaining)
        samples = (
            rng.standard_normal((count, dimension)) * config.fallback_scale
        )
        batch = oracle.evaluate(samples, "initialization Gaussian fallback")
        valid = batch.valid
        failed = failure_mask(batch.measure[valid], threshold, objective)
        new_points = batch.z[valid][failed]
        points.extend(new_points)
        print(
            "directional initialization: fallback batch "
            f"samples={count} failures={len(new_points)} "
            f"captured={len(points)}/{target_count}",
            flush=True,
        )

    if not points:
        return np.empty((0, dimension), dtype=np.float64)
    return np.asarray(points[:target_count], dtype=np.float64)
