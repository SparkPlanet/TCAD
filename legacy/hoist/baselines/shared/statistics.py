from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp


def failure_mask(values: np.ndarray, threshold: float, objective: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if objective == "max":
        return values >= threshold
    if objective == "min":
        return values <= threshold
    raise ValueError("objective must be 'max' or 'min'")


def standard_normal_logpdf(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (
        -0.5 * np.sum(x * x, axis=1)
        - 0.5 * x.shape[1] * math.log(2.0 * math.pi)
    )


def isotropic_mixture_logpdf(
    x: np.ndarray,
    centers: np.ndarray,
    scale: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    centers = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    if scale <= 0:
        raise ValueError("scale must be positive")
    if weights is None:
        weights = np.full(len(centers), 1.0 / len(centers))
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    centered = (x[:, None, :] - centers[None, :, :]) / scale
    components = (
        -0.5 * np.sum(centered * centered, axis=2)
        - x.shape[1] * math.log(scale)
        - 0.5 * x.shape[1] * math.log(2.0 * math.pi)
        + np.log(weights.clip(min=1e-300))[None, :]
    )
    return logsumexp(components, axis=1)


def sample_isotropic_mixture(
    rng: np.random.Generator,
    count: int,
    centers: np.ndarray,
    scale: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    centers = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    if weights is None:
        weights = np.full(len(centers), 1.0 / len(centers))
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    selected = rng.choice(len(centers), size=count, p=weights)
    return centers[selected] + rng.standard_normal((count, centers.shape[1])) * scale


def weighted_probability(
    failures: np.ndarray,
    log_weights: np.ndarray,
) -> tuple[float, float]:
    contributions = np.asarray(failures, dtype=np.float64) * np.exp(
        np.clip(log_weights, -745.0, 700.0)
    )
    if len(contributions) == 0:
        return float("nan"), float("nan")
    estimate = float(np.mean(contributions))
    standard_error = (
        float(np.std(contributions, ddof=1) / math.sqrt(len(contributions)))
        if len(contributions) > 1
        else 0.0
    )
    return estimate, standard_error
