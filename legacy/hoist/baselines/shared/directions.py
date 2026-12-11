from __future__ import annotations

import numpy as np


def select_minimum_norm_point(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or len(points) == 0:
        raise ValueError("points must be a non-empty [N,D] array")
    return points[np.argmin(np.linalg.norm(points, axis=1))].copy()


def sparse_direction_candidates(points: np.ndarray) -> list[np.ndarray]:
    """Generate denoised ray directions from fixed-budget random failures.

    In high dimension, a random failure can include many irrelevant coordinates.
    Boundary projection along the full vector may therefore stay much deeper in
    the tail than necessary.  The candidates below keep only the largest
    coordinates of the minimum-norm and mean failure directions; callers still
    verify each candidate with SPICE before using it.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or len(points) == 0:
        return []

    dimension = points.shape[1]
    bases = [select_minimum_norm_point(points)]
    mean_point = np.mean(points, axis=0)
    if np.linalg.norm(mean_point) > 0.0:
        bases.append(mean_point)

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
