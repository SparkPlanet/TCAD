from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import logsumexp
from scipy.stats import chi

from baselines.shared.circuit import CircuitSpec
from baselines.shared.oracle import OracleBatch, SpiceOracle
from baselines.shared.result import YieldEstimate
from baselines.shared.statistics import failure_mask, standard_normal_logpdf


class Oracle(Protocol):
    calls: int
    failed_calls: int

    @property
    def remaining(self) -> int: ...

    def evaluate(self, z: np.ndarray, description: str) -> OracleBatch: ...


@dataclass(frozen=True)
class OptimisConfig:
    onion_shells: int = 32
    onion_samples_per_shell: int = 64
    onion_min_radius_prob: float = 0.5
    onion_max_radius_prob: float = 1.0 - 1e-8
    onion_radius_scale: float = 1.0
    onion_boundary_steps: int = 0
    onion_stop_failure_rate: float = 0.0
    onion_min_failures: int = 32
    onion_stop_after_min_failures: bool = False
    onion_max_samples: int | None = None
    directional_samples_per_failure: int = 0
    directional_noise: float = 0.12
    directional_radius_scale: float = 1.05
    directional_max_samples: int | None = None
    flow_layers: int = 4
    flow_hidden: int = 432
    flow_net_blocks: int = 4
    flow_epochs: int = 500
    flow_batch_size: int = 64
    flow_lr: float = 1e-3
    flow_weight_decay: float = 1e-5
    flow_scale_clip: float = 2.0
    flow_jitter: float = 0.01
    flow_type: str = "spline"
    flow_bins: int = 8
    flow_tail_bound: float = 8.0
    flow_min_bin_width: float = 1e-3
    flow_min_bin_height: float = 1e-3
    flow_min_derivative: float = 1e-3
    flow_include_raw_failures: bool = True
    flow_restarts: int = 1
    flow_backend: str = "nflows"
    flow_standardize: bool = True
    flow_scale_floor: float = 0.25
    flow_temperature: float = 1.0
    nominal_ratio: float = 0.05
    center_ratio: float = 0.0
    shell_ratio: float = 0.0
    shell_radius_scale: float = 1.0
    center_scale: float = 1.0
    center_weighting: str = "uniform"
    center_weight_power: float | None = None
    center_shrink: float = 1.0
    flow_prior_beta: float = 0.0
    flow_refit_every: int = 0
    is_batch: int = 512
    min_rounds: int = 5
    max_rounds: int | None = None
    fom_target: float = 0.1
    device: str = "cpu"

    def validate(self) -> None:
        positive_int = {
            "onion_shells": self.onion_shells,
            "onion_samples_per_shell": self.onion_samples_per_shell,
            "onion_min_failures": self.onion_min_failures,
            "flow_layers": self.flow_layers,
            "flow_hidden": self.flow_hidden,
            "flow_net_blocks": self.flow_net_blocks,
            "flow_epochs": self.flow_epochs,
            "flow_batch_size": self.flow_batch_size,
            "flow_bins": self.flow_bins,
            "flow_restarts": self.flow_restarts,
            "is_batch": self.is_batch,
            "min_rounds": self.min_rounds,
        }
        for name, value in positive_int.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.onion_boundary_steps < 0:
            raise ValueError("onion_boundary_steps must be non-negative")
        if self.onion_max_samples is not None and self.onion_max_samples <= 0:
            raise ValueError("onion_max_samples must be positive when specified")
        if not 0.0 <= self.onion_min_radius_prob < self.onion_max_radius_prob < 1.0:
            raise ValueError("onion radius probability bounds must satisfy 0 <= min < max < 1")
        if self.onion_radius_scale <= 0.0:
            raise ValueError("onion_radius_scale must be positive")
        if self.onion_stop_failure_rate < 0.0:
            raise ValueError("onion_stop_failure_rate must be non-negative")
        if self.directional_samples_per_failure < 0:
            raise ValueError("directional_samples_per_failure must be non-negative")
        if self.directional_noise < 0.0:
            raise ValueError("directional_noise must be non-negative")
        if self.directional_radius_scale <= 0.0:
            raise ValueError("directional_radius_scale must be positive")
        if self.directional_max_samples is not None and self.directional_max_samples <= 0:
            raise ValueError("directional_max_samples must be positive when specified")
        if self.flow_lr <= 0.0:
            raise ValueError("flow_lr must be positive")
        if not 0.0 < self.center_shrink <= 1.0:
            raise ValueError("center_shrink must be in (0, 1]")
        if self.flow_prior_beta < 0.0:
            raise ValueError("flow_prior_beta must be non-negative")
        if self.flow_refit_every < 0:
            raise ValueError("flow_refit_every must be non-negative")
        if self.flow_weight_decay < 0.0:
            raise ValueError("flow_weight_decay must be non-negative")
        if self.flow_scale_clip <= 0.0:
            raise ValueError("flow_scale_clip must be positive")
        if self.flow_jitter < 0.0:
            raise ValueError("flow_jitter must be non-negative")
        if self.flow_type not in {"realnvp", "spline"}:
            raise ValueError("flow_type must be one of: realnvp, spline")
        if self.flow_backend not in {"nflows", "native"}:
            raise ValueError("flow_backend must be one of: nflows, native")
        if self.flow_temperature <= 0.0:
            raise ValueError("flow_temperature must be positive")
        if self.flow_scale_floor <= 0.0:
            raise ValueError("flow_scale_floor must be positive")
        if self.flow_tail_bound <= 0.0:
            raise ValueError("flow_tail_bound must be positive")
        if not 0.0 < self.flow_min_bin_width < 1.0 / self.flow_bins:
            raise ValueError("flow_min_bin_width must be in (0, 1 / flow_bins)")
        if not 0.0 < self.flow_min_bin_height < 1.0 / self.flow_bins:
            raise ValueError("flow_min_bin_height must be in (0, 1 / flow_bins)")
        if self.flow_min_derivative <= 0.0:
            raise ValueError("flow_min_derivative must be positive")
        if not 0.0 <= self.nominal_ratio < 1.0:
            raise ValueError("nominal_ratio must be in [0, 1)")
        if not 0.0 <= self.center_ratio < 1.0:
            raise ValueError("center_ratio must be in [0, 1)")
        if not 0.0 <= self.shell_ratio < 1.0:
            raise ValueError("shell_ratio must be in [0, 1)")
        if self.nominal_ratio + self.center_ratio + self.shell_ratio >= 1.0:
            raise ValueError("nominal_ratio + center_ratio + shell_ratio must be less than 1")
        if self.shell_radius_scale <= 0.0:
            raise ValueError("shell_radius_scale must be positive")
        if self.center_scale <= 0.0:
            raise ValueError("center_scale must be positive")
        if self.center_weighting not in {"uniform", "nominal"}:
            raise ValueError("center_weighting must be one of: uniform, nominal")
        if self.center_weight_power is not None and self.center_weight_power < 0.0:
            raise ValueError("center_weight_power must be non-negative when specified")
        if self.fom_target < 0.0:
            raise ValueError("fom_target must be non-negative")
        if self.max_rounds is not None and self.max_rounds <= 0:
            raise ValueError("max_rounds must be positive when specified")


@dataclass(frozen=True)
class OnionRow:
    shell: int
    radius_prob_low: float
    radius_prob_high: float
    spice_calls: int
    valid: int
    failures: int
    failure_rate: float
    radius_low: float
    radius_high: float


@dataclass(frozen=True)
class OptimisTrace:
    termination: str
    onion_samples: int
    onion_failures: int
    directional_samples: int
    directional_failures: int
    onion_rows: tuple[OnionRow, ...]
    flow_train_samples: int
    flow_final_loss: float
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


class _CouplingLayer(nn.Module):
    def __init__(self, dim: int, hidden: int, mask: torch.Tensor, scale_clip: float):
        super().__init__()
        self.register_buffer("mask", mask.view(1, dim))
        self.scale_clip = float(scale_clip)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_masked = x * self.mask
        s_t = self.net(x_masked)
        s, t = s_t.chunk(2, dim=1)
        inv_mask = 1.0 - self.mask
        s = torch.tanh(s) * self.scale_clip * inv_mask
        t = t * inv_mask
        y = x_masked + inv_mask * (x * torch.exp(s) + t)
        log_det = s.sum(dim=1)
        return y, log_det

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_masked = y * self.mask
        s_t = self.net(y_masked)
        s, t = s_t.chunk(2, dim=1)
        inv_mask = 1.0 - self.mask
        s = torch.tanh(s) * self.scale_clip * inv_mask
        t = t * inv_mask
        x = y_masked + inv_mask * ((y - t) * torch.exp(-s))
        log_det = -s.sum(dim=1)
        return x, log_det


class RealNVPFlow(nn.Module):
    def __init__(self, dim: int, layers: int, hidden: int, scale_clip: float):
        super().__init__()
        masks = []
        base = torch.arange(dim) % 2
        for index in range(layers):
            mask = base if index % 2 == 0 else 1 - base
            masks.append(mask.float())
        self.dim = dim
        self.layers = nn.ModuleList(
            _CouplingLayer(dim, hidden, mask, scale_clip) for mask in masks
        )

    def _base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return -0.5 * (z * z).sum(dim=1) - 0.5 * self.dim * math.log(2.0 * math.pi)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        log_det = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        for layer in reversed(self.layers):
            z, ld = layer.inverse(z)
            log_det = log_det + ld
        return self._base_log_prob(z) + log_det

    def sample_and_log_prob(self, count: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.randn(count, self.dim, device=device)
        x = z
        log_det = torch.zeros(count, dtype=z.dtype, device=device)
        for layer in self.layers:
            x, ld = layer(x)
            log_det = log_det + ld
        log_prob = self._base_log_prob(z) - log_det
        return x, log_prob


def _gather_spline_bins(values: torch.Tensor, bin_indices: torch.Tensor) -> torch.Tensor:
    return torch.gather(values, dim=-1, index=bin_indices.unsqueeze(-1)).squeeze(-1)


def _unconstrained_rational_quadratic_spline(
    inputs: torch.Tensor,
    unnormalized_widths: torch.Tensor,
    unnormalized_heights: torch.Tensor,
    unnormalized_derivatives: torch.Tensor,
    *,
    inverse: bool,
    tail_bound: float,
    min_bin_width: float,
    min_bin_height: float,
    min_derivative: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_bins = unnormalized_widths.size(-1)
    left = bottom = -float(tail_bound)
    right = top = float(tail_bound)
    inside = (inputs >= left) & (inputs <= right)

    widths = min_bin_width + (1.0 - min_bin_width * num_bins) * F.softmax(
        unnormalized_widths, dim=-1
    )
    heights = min_bin_height + (1.0 - min_bin_height * num_bins) * F.softmax(
        unnormalized_heights, dim=-1
    )
    derivatives = min_derivative + F.softplus(unnormalized_derivatives)

    cumwidths = F.pad(torch.cumsum(widths, dim=-1), (1, 0), value=0.0)
    cumheights = F.pad(torch.cumsum(heights, dim=-1), (1, 0), value=0.0)
    cumwidths = cumwidths * (right - left) + left
    cumheights = cumheights * (top - bottom) + bottom
    cumwidths = cumwidths.clone()
    cumheights = cumheights.clone()
    cumwidths[..., 0] = left
    cumwidths[..., -1] = right
    cumheights[..., 0] = bottom
    cumheights[..., -1] = top
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]
    heights = cumheights[..., 1:] - cumheights[..., :-1]
    deltas = heights / widths

    search_bins = cumheights if inverse else cumwidths
    bin_indices = torch.sum(inputs.unsqueeze(-1) >= search_bins[..., 1:-1], dim=-1)
    bin_indices = torch.clamp(bin_indices, min=0, max=num_bins - 1)

    input_cumwidths = _gather_spline_bins(cumwidths, bin_indices)
    input_bin_widths = _gather_spline_bins(widths, bin_indices)
    input_cumheights = _gather_spline_bins(cumheights, bin_indices)
    input_heights = _gather_spline_bins(heights, bin_indices)
    input_delta = _gather_spline_bins(deltas, bin_indices)
    input_derivatives = _gather_spline_bins(derivatives, bin_indices)
    input_derivatives_plus_one = _gather_spline_bins(derivatives[..., 1:], bin_indices)

    if inverse:
        shifted = inputs - input_cumheights
        derivative_sum = input_derivatives + input_derivatives_plus_one - 2.0 * input_delta
        a = shifted * derivative_sum + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - shifted * derivative_sum
        c = -input_delta * shifted
        discriminant = torch.clamp(b * b - 4.0 * a * c, min=1e-12)
        theta = (2.0 * c) / (-b - torch.sqrt(discriminant))
        theta = torch.clamp(theta, 0.0, 1.0)
        outputs_inside = input_cumwidths + theta * input_bin_widths
    else:
        theta = (inputs - input_cumwidths) / input_bin_widths
        theta = torch.clamp(theta, 0.0, 1.0)
        theta_one_minus = theta * (1.0 - theta)
        numerator = input_heights * (
            input_delta * theta * theta
            + input_derivatives * theta_one_minus
        )
        denominator = input_delta + (
            input_derivatives + input_derivatives_plus_one - 2.0 * input_delta
        ) * theta_one_minus
        outputs_inside = input_cumheights + numerator / denominator

    theta_one_minus = theta * (1.0 - theta)
    denominator = input_delta + (
        input_derivatives + input_derivatives_plus_one - 2.0 * input_delta
    ) * theta_one_minus
    derivative_numerator = input_delta * input_delta * (
        input_derivatives_plus_one * theta * theta
        + 2.0 * input_delta * theta_one_minus
        + input_derivatives * (1.0 - theta) * (1.0 - theta)
    )
    logabsdet_inside = torch.log(derivative_numerator) - 2.0 * torch.log(denominator)
    if inverse:
        logabsdet_inside = -logabsdet_inside

    outputs = torch.where(inside, outputs_inside, inputs)
    logabsdet = torch.where(inside, logabsdet_inside, torch.zeros_like(inputs))
    return outputs, logabsdet


class _SplineCouplingLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden: int,
        mask: torch.Tensor,
        bins: int,
        tail_bound: float,
        min_bin_width: float,
        min_bin_height: float,
        min_derivative: float,
    ):
        super().__init__()
        self.register_buffer("mask", mask.view(1, dim))
        self.register_buffer("transform_indices", torch.nonzero(1.0 - mask, as_tuple=False).flatten())
        self.bins = int(bins)
        self.tail_bound = float(tail_bound)
        self.min_bin_width = float(min_bin_width)
        self.min_bin_height = float(min_bin_height)
        self.min_derivative = float(min_derivative)
        self.params_per_dim = 3 * self.bins + 1
        output_dim = int(self.transform_indices.numel()) * self.params_per_dim
        self.net = (
            nn.Sequential(
                nn.Linear(dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, output_dim),
            )
            if output_dim > 0
            else None
        )

    def _params(self, x_masked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.net is None:
            raise RuntimeError("spline coupling layer has no transformed dimensions")
        params = self.net(x_masked)
        batch = params.size(0)
        transform_dims = int(self.transform_indices.numel())
        params = params.view(batch, transform_dims, self.params_per_dim)
        widths = params[..., : self.bins]
        heights = params[..., self.bins : 2 * self.bins]
        derivatives = params[..., 2 * self.bins :]
        return widths, heights, derivatives

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.net is None:
            return x, torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        x_masked = x * self.mask
        widths, heights, derivatives = self._params(x_masked)
        transformed, log_det = _unconstrained_rational_quadratic_spline(
            x[:, self.transform_indices],
            widths,
            heights,
            derivatives,
            inverse=False,
            tail_bound=self.tail_bound,
            min_bin_width=self.min_bin_width,
            min_bin_height=self.min_bin_height,
            min_derivative=self.min_derivative,
        )
        y = x.clone()
        y[:, self.transform_indices] = transformed
        return y, log_det.sum(dim=1)

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.net is None:
            return y, torch.zeros(y.size(0), dtype=y.dtype, device=y.device)
        y_masked = y * self.mask
        widths, heights, derivatives = self._params(y_masked)
        transformed, log_det = _unconstrained_rational_quadratic_spline(
            y[:, self.transform_indices],
            widths,
            heights,
            derivatives,
            inverse=True,
            tail_bound=self.tail_bound,
            min_bin_width=self.min_bin_width,
            min_bin_height=self.min_bin_height,
            min_derivative=self.min_derivative,
        )
        x = y.clone()
        x[:, self.transform_indices] = transformed
        return x, log_det.sum(dim=1)


class SplineFlow(nn.Module):
    def __init__(
        self,
        dim: int,
        layers: int,
        hidden: int,
        bins: int,
        tail_bound: float,
        min_bin_width: float,
        min_bin_height: float,
        min_derivative: float,
    ):
        super().__init__()
        masks = []
        base = torch.arange(dim) % 2
        for index in range(layers):
            mask = base if index % 2 == 0 else 1 - base
            masks.append(mask.float())
        self.dim = dim
        self.layers = nn.ModuleList(
            _SplineCouplingLayer(
                dim,
                hidden,
                mask,
                bins,
                tail_bound,
                min_bin_width,
                min_bin_height,
                min_derivative,
            )
            for mask in masks
        )

    def _base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return -0.5 * (z * z).sum(dim=1) - 0.5 * self.dim * math.log(2.0 * math.pi)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        log_det = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        for layer in reversed(self.layers):
            z, ld = layer.inverse(z)
            log_det = log_det + ld
        return self._base_log_prob(z) + log_det

    def sample_and_log_prob(self, count: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.randn(count, self.dim, device=device)
        x = z
        log_det = torch.zeros(count, dtype=z.dtype, device=device)
        for layer in self.layers:
            x, ld = layer(x)
            log_det = log_det + ld
        log_prob = self._base_log_prob(z) - log_det
        return x, log_prob


OptimisFlow = nn.Module


class NFlowsWrapper(nn.Module):
    def __init__(self, flow: nn.Module, dim: int, temperature: float = 1.0):
        super().__init__()
        self.flow = flow
        self.dim = int(dim)
        self.temperature = float(temperature)

    def _temperature_base_log_prob(self, noise: torch.Tensor) -> torch.Tensor:
        temperature = torch.as_tensor(
            self.temperature,
            dtype=noise.dtype,
            device=noise.device,
        )
        return (
            -0.5 * torch.sum((noise / temperature) ** 2, dim=1)
            - self.dim * torch.log(temperature)
            - 0.5 * self.dim * math.log(2.0 * math.pi)
        )

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        if self.training or self.temperature == 1.0:
            return self.flow.log_prob(x)
        noise, logabsdet = self.flow._transform(x, context=None)
        return self._temperature_base_log_prob(noise) + logabsdet

    def sample_and_log_prob(self, count: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.temperature == 1.0:
            samples, log_prob = self.flow.sample_and_log_prob(count)
            return samples.to(device), log_prob.to(device)
        noise = torch.randn(count, self.dim, device=device) * self.temperature
        samples, logabsdet = self.flow._transform.inverse(noise, context=None)
        log_prob = self._temperature_base_log_prob(noise) - logabsdet
        return samples.to(device), log_prob.to(device)


class StandardizedFlowWrapper(nn.Module):
    def __init__(self, flow: OptimisFlow, mean: np.ndarray, scale: np.ndarray):
        super().__init__()
        mean_t = torch.as_tensor(mean, dtype=torch.float32).view(1, -1)
        scale_t = torch.as_tensor(scale, dtype=torch.float32).view(1, -1)
        self.flow = flow
        self.register_buffer("mean", mean_t)
        self.register_buffer("scale", scale_t)
        self.dim = int(mean_t.numel())

    @property
    def _log_abs_det(self) -> torch.Tensor:
        return torch.log(self.scale).sum()

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        scale = self.scale.to(device=x.device, dtype=x.dtype)
        standardized = (x - mean) / scale
        return self.flow.log_prob(standardized) - torch.log(scale).sum()

    def sample_and_log_prob(self, count: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        samples, base_log_prob = self.flow.sample_and_log_prob(count, device)
        mean = self.mean.to(device=samples.device, dtype=samples.dtype)
        scale = self.scale.to(device=samples.device, dtype=samples.dtype)
        transformed = samples * scale + mean
        return transformed, base_log_prob - torch.log(scale).sum()


def _make_nflows_flow(
    dim: int,
    config: OptimisConfig,
    device: torch.device,
) -> NFlowsWrapper:
    try:
        from nflows.distributions.normal import StandardNormal
        from nflows.flows.base import Flow
        from nflows.nn.nets import ResidualNet
        from nflows.transforms.base import CompositeTransform
        from nflows.transforms.coupling import (
            AffineCouplingTransform,
            PiecewiseRationalQuadraticCouplingTransform,
        )
        from nflows.transforms.permutations import ReversePermutation
    except ImportError as exc:
        raise RuntimeError(
            "OPTIMIS flow_backend='nflows' requires the nflows package. "
            "Install it with: python -m pip install nflows"
        ) from exc

    def make_net(in_features: int, out_features: int) -> nn.Module:
        return ResidualNet(
            in_features=in_features,
            out_features=out_features,
            hidden_features=config.flow_hidden,
            num_blocks=config.flow_net_blocks,
            activation=F.relu,
            dropout_probability=0.0,
            use_batch_norm=False,
        )

    transforms = []
    base_mask = (torch.arange(dim) % 2).float()
    for index in range(config.flow_layers):
        mask = base_mask if index % 2 == 0 else 1.0 - base_mask
        if config.flow_type == "spline":
            transforms.append(
                PiecewiseRationalQuadraticCouplingTransform(
                    mask=mask,
                    transform_net_create_fn=make_net,
                    num_bins=config.flow_bins,
                    tails="linear",
                    tail_bound=config.flow_tail_bound,
                    min_bin_width=config.flow_min_bin_width,
                    min_bin_height=config.flow_min_bin_height,
                    min_derivative=config.flow_min_derivative,
                    apply_unconditional_transform=False,
                )
            )
        else:
            transforms.append(
                AffineCouplingTransform(
                    mask=mask,
                    transform_net_create_fn=make_net,
                )
            )
        transforms.append(ReversePermutation(features=dim))

    transform = CompositeTransform(transforms)
    distribution = StandardNormal(shape=[dim])
    flow = Flow(transform, distribution).to(device)
    return NFlowsWrapper(flow, dim, temperature=config.flow_temperature)


def _make_flow(dim: int, config: OptimisConfig, device: torch.device) -> OptimisFlow:
    if config.flow_backend == "nflows":
        return _make_nflows_flow(dim, config, device)
    if config.flow_type == "spline":
        return SplineFlow(
            dim=dim,
            layers=config.flow_layers,
            hidden=config.flow_hidden,
            bins=config.flow_bins,
            tail_bound=config.flow_tail_bound,
            min_bin_width=config.flow_min_bin_width,
            min_bin_height=config.flow_min_bin_height,
            min_derivative=config.flow_min_derivative,
        ).to(device)
    return RealNVPFlow(
        dim=dim,
        layers=config.flow_layers,
        hidden=config.flow_hidden,
        scale_clip=config.flow_scale_clip,
    ).to(device)


def _resolve_device(device: str) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for OPTIMIS flow but is unavailable")
    return resolved


def _sample_shell(
    rng: np.random.Generator,
    count: int,
    dimension: int,
    prob_low: float,
    prob_high: float,
    radius_scale: float = 1.0,
) -> np.ndarray:
    direction = rng.standard_normal((count, dimension))
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = direction / np.maximum(norm, 1e-300)
    radial_prob = rng.uniform(prob_low, prob_high, size=count)
    radius = chi.ppf(radial_prob, df=dimension) * radius_scale
    return direction * radius[:, None]


def _onion_edges(config: OptimisConfig) -> np.ndarray:
    return np.linspace(
        config.onion_min_radius_prob,
        config.onion_max_radius_prob,
        config.onion_shells + 1,
        dtype=np.float64,
    )


def _sample_shell_mixture(
    rng: np.random.Generator,
    count: int,
    dimension: int,
    edges: np.ndarray,
    radius_scale: float,
) -> np.ndarray:
    if count <= 0:
        return np.empty((0, dimension), dtype=np.float64)
    shell_count = len(edges) - 1
    if shell_count <= 0:
        raise ValueError("at least one onion shell is required")
    indices = rng.integers(0, shell_count, size=count)
    samples = np.empty((count, dimension), dtype=np.float64)
    for shell_index in range(shell_count):
        selected = indices == shell_index
        selected_count = int(np.sum(selected))
        if selected_count == 0:
            continue
        samples[selected] = _sample_shell(
            rng,
            selected_count,
            dimension,
            float(edges[shell_index]),
            float(edges[shell_index + 1]),
            radius_scale,
        )
    return samples


def _shell_mixture_log_prob(
    x: np.ndarray,
    edges: np.ndarray,
    radius_scale: float,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return np.empty(0, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be a 2D array")
    shell_count = len(edges) - 1
    if shell_count <= 0:
        raise ValueError("at least one onion shell is required")
    dim = x.shape[1]
    radii = np.linalg.norm(x, axis=1) / radius_scale
    probs = chi.cdf(radii, df=dim)
    log_surface = math.log(2.0) + 0.5 * dim * math.log(math.pi) - math.lgamma(0.5 * dim)
    log_q = np.full(len(x), -np.inf, dtype=np.float64)
    for shell_index in range(shell_count):
        low = float(edges[shell_index])
        high = float(edges[shell_index + 1])
        selected = (probs >= low) & (probs <= high)
        if not np.any(selected):
            continue
        shell_prob = high - low
        r = np.maximum(np.linalg.norm(x[selected], axis=1), 1e-300)
        log_q[selected] = (
            -math.log(shell_count)
            - math.log(shell_prob)
            + chi.logpdf(r / radius_scale, df=dim)
            - math.log(radius_scale)
            - log_surface
            - (dim - 1) * np.log(r)
        )
    return log_q


def _project_to_boundary(
    oracle: Oracle,
    point: np.ndarray,
    threshold: float,
    objective: str,
    steps: int,
) -> np.ndarray:
    if steps <= 0 or oracle.remaining <= 0:
        return point
    norm = float(np.linalg.norm(point))
    if norm <= 0.0:
        return point
    direction = point / norm
    low = 0.0
    high = norm
    for _ in range(steps):
        if oracle.remaining <= 0:
            break
        mid = 0.5 * (low + high)
        batch = oracle.evaluate((direction * mid)[None, :], "OPTIMIS boundary projection")
        if not batch.valid[0]:
            break
        if failure_mask(batch.measure, threshold, objective)[0]:
            high = mid
        else:
            low = mid
    return direction * high


def _perturb_direction(
    rng: np.random.Generator,
    direction: np.ndarray,
    noise_scale: float,
) -> np.ndarray:
    direction = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 0.0:
        return direction
    unit = direction / norm
    if noise_scale <= 0.0:
        return unit
    noise = rng.standard_normal(unit.shape)
    noise = noise - float(np.dot(noise, unit)) * unit
    candidate = unit + noise_scale * noise
    candidate_norm = float(np.linalg.norm(candidate))
    if candidate_norm <= 0.0:
        return unit
    return candidate / candidate_norm


def _collect_directional_failures(
    oracle: Oracle,
    seeds: np.ndarray,
    threshold: float,
    objective: str,
    seed: int,
    config: OptimisConfig,
) -> tuple[np.ndarray, int, int]:
    if (
        config.directional_samples_per_failure <= 0
        or len(seeds) == 0
        or oracle.remaining <= 0
    ):
        return np.empty((0, seeds.shape[1] if seeds.ndim == 2 else 0), dtype=np.float64), 0, 0
    rng = np.random.default_rng(seed + 7919)
    dimension = seeds.shape[1]
    max_samples = config.directional_max_samples
    if max_samples is None:
        max_samples = len(seeds) * config.directional_samples_per_failure
    max_samples = min(max_samples, oracle.remaining)
    candidates: list[np.ndarray] = []
    order = rng.permutation(len(seeds))
    for index in order:
        center = seeds[index]
        radius = float(np.linalg.norm(center)) * config.directional_radius_scale
        if radius <= 0.0:
            continue
        for _ in range(config.directional_samples_per_failure):
            if len(candidates) >= max_samples:
                break
            direction = _perturb_direction(rng, center, config.directional_noise)
            if float(np.linalg.norm(direction)) <= 0.0:
                continue
            candidates.append(direction * radius)
        if len(candidates) >= max_samples:
            break
    if not candidates:
        return np.empty((0, dimension), dtype=np.float64), 0, 0
    samples = np.asarray(candidates, dtype=np.float64)
    batch = oracle.evaluate(samples, "OPTIMIS directional refinement")
    valid = batch.valid
    failed = failure_mask(batch.measure[valid], threshold, objective)
    failed_z = batch.z[valid][failed]
    refined: list[np.ndarray] = []
    for point in failed_z:
        if oracle.remaining <= 0:
            break
        refined.append(
            _project_to_boundary(
                oracle,
                point,
                threshold,
                objective,
                config.onion_boundary_steps,
            )
        )
    return (
        np.asarray(refined, dtype=np.float64)
        if refined
        else np.empty((0, dimension), dtype=np.float64),
        int(np.sum(valid)),
        int(np.sum(failed)),
    )


def _collect_onion_failures(
    oracle: Oracle,
    dimension: int,
    threshold: float,
    objective: str,
    seed: int,
    config: OptimisConfig,
) -> tuple[np.ndarray, tuple[OnionRow, ...]]:
    rng = np.random.default_rng(seed)
    edges = _onion_edges(config)
    failures: list[np.ndarray] = []
    rows: list[OnionRow] = []
    used = 0
    max_samples = config.onion_max_samples or oracle.remaining

    # Start from the outer shell and move inward, matching the onion idea that
    # high-sigma shells are more failure-rich.
    for shell_index in range(config.onion_shells - 1, -1, -1):
        if oracle.remaining <= 0 or used >= max_samples:
            break
        count = min(
            config.onion_samples_per_shell,
            oracle.remaining,
            max_samples - used,
        )
        low = float(edges[shell_index])
        high = float(edges[shell_index + 1])
        samples = _sample_shell(
            rng,
            count,
            dimension,
            low,
            high,
            config.onion_radius_scale,
        )
        before = oracle.calls
        batch = oracle.evaluate(samples, f"OPTIMIS onion shell {shell_index + 1}")
        used += len(batch.z)
        valid = batch.valid
        failed = failure_mask(batch.measure[valid], threshold, objective)
        failed_z = batch.z[valid][failed]
        if len(failed_z):
            if config.onion_boundary_steps > 0:
                for point in failed_z:
                    if config.flow_include_raw_failures:
                        failures.append(point)
                    if oracle.remaining <= 0:
                        if not config.flow_include_raw_failures:
                            break
                    else:
                        failures.append(
                            _project_to_boundary(
                                oracle,
                                point,
                                threshold,
                                objective,
                                config.onion_boundary_steps,
                            )
                        )
            else:
                failures.extend(failed_z)
        failure_rate = float(np.mean(failed)) if np.any(valid) else 0.0
        row = OnionRow(
            shell=shell_index + 1,
            radius_prob_low=low,
            radius_prob_high=high,
            spice_calls=oracle.calls,
            valid=int(np.sum(valid)),
            failures=int(np.sum(failed)),
            failure_rate=failure_rate,
            radius_low=float(chi.ppf(low, df=dimension) * config.onion_radius_scale),
            radius_high=float(chi.ppf(high, df=dimension) * config.onion_radius_scale),
        )
        rows.append(row)
        if config.onion_stop_after_min_failures and len(failures) >= config.onion_min_failures:
            break
        if (
            len(failures) >= config.onion_min_failures
            and failure_rate <= config.onion_stop_failure_rate
            and oracle.calls > before
        ):
            break

    if not failures:
        return np.empty((0, dimension), dtype=np.float64), tuple(rows)
    return np.asarray(failures, dtype=np.float64), tuple(rows)


def _train_flow(
    failures: np.ndarray,
    seed: int,
    config: OptimisConfig,
) -> tuple[OptimisFlow, float]:
    torch.manual_seed(seed)
    device = _resolve_device(config.device)
    failures = np.asarray(failures, dtype=np.float32)
    dim = failures.shape[1]
    if config.flow_standardize:
        mean = failures.mean(axis=0)
        scale = failures.std(axis=0)
        scale = np.maximum(scale, config.flow_scale_floor).astype(np.float32)
        train_data = (failures - mean) / scale
    else:
        mean = np.zeros(dim, dtype=np.float32)
        scale = np.ones(dim, dtype=np.float32)
        train_data = failures
    flow = _make_flow(dim, config, device)
    optimizer = torch.optim.AdamW(
        flow.parameters(),
        lr=config.flow_lr,
        weight_decay=config.flow_weight_decay,
    )
    data = torch.from_numpy(train_data.astype(np.float32)).to(device)
    if config.flow_prior_beta > 0.0:
        lp_np = standard_normal_logpdf(failures.astype(np.float64))
        lw = config.flow_prior_beta * (lp_np - lp_np.max())
        sw = np.exp(np.clip(lw, -60.0, 0.0))
        sw = sw / max(float(sw.sum()), 1e-30) * len(sw)
        sample_weights = torch.from_numpy(sw.astype(np.float32)).to(device)
    else:
        sample_weights = None
    generator = torch.Generator(device=device).manual_seed(seed)
    final_loss = float("nan")
    for _ in range(config.flow_epochs):
        order = torch.randperm(data.size(0), generator=generator, device=device)
        for start in range(0, data.size(0), config.flow_batch_size):
            idx = order[start : start + config.flow_batch_size]
            batch = data[idx]
            if config.flow_jitter > 0.0:
                batch = batch + torch.randn_like(batch) * config.flow_jitter
            lp_batch = flow.log_prob(batch)
            if sample_weights is not None:
                bw = sample_weights[idx]
                loss = -(bw * lp_batch).sum() / bw.sum().clamp_min(1e-12)
            else:
                loss = -lp_batch.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            optimizer.step()
            final_loss = float(loss.detach().cpu())
    flow.eval()
    if config.flow_standardize:
        flow = StandardizedFlowWrapper(flow, mean, scale).to(device)
        flow.eval()
    return flow, final_loss


def _train_flow_ensemble(
    failures: np.ndarray,
    seed: int,
    config: OptimisConfig,
) -> tuple[tuple[OptimisFlow, ...], tuple[float, ...]]:
    flows: list[OptimisFlow] = []
    losses: list[float] = []
    for restart in range(config.flow_restarts):
        flow, loss = _train_flow(failures, seed + 1009 * restart, config)
        flows.append(flow)
        losses.append(loss)
    return tuple(flows), tuple(losses)


def _flow_log_prob_np(flow: OptimisFlow, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    values: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            chunk = torch.from_numpy(x[start : start + batch_size].astype(np.float32)).to(device)
            values.append(flow.log_prob(chunk).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(values) if values else np.empty(0, dtype=np.float64)


def _flow_mixture_log_prob_np(
    flows: tuple[OptimisFlow, ...],
    x: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if not flows:
        raise ValueError("at least one flow is required")
    if len(flows) == 1:
        return _flow_log_prob_np(flows[0], x, device, batch_size)
    component_logs = [
        _flow_log_prob_np(flow, x, device, batch_size) - math.log(len(flows))
        for flow in flows
    ]
    return logsumexp(np.vstack(component_logs), axis=0)


def _center_mixture_log_prob(
    x: np.ndarray,
    centers: np.ndarray,
    scale: float,
    center_log_weights: np.ndarray | None = None,
    batch_size: int = 512,
) -> np.ndarray:
    if len(x) == 0:
        return np.empty(0, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    dim = centers.shape[1]
    log_norm = -0.5 * dim * math.log(2.0 * math.pi) - dim * math.log(scale)
    if center_log_weights is None:
        center_log_weights = np.full(len(centers), -math.log(len(centers)), dtype=np.float64)
    else:
        center_log_weights = np.asarray(center_log_weights, dtype=np.float64)
        if center_log_weights.shape != (len(centers),):
            raise ValueError("center_log_weights must have one value per center")
    values: list[np.ndarray] = []
    inv_var = 1.0 / (scale * scale)
    for start in range(0, len(x), batch_size):
        chunk = np.asarray(x[start : start + batch_size], dtype=np.float64)
        diff = chunk[:, None, :] - centers[None, :, :]
        sqdist = np.sum(diff * diff, axis=2)
        values.append(
            logsumexp(
                center_log_weights[None, :] + log_norm - 0.5 * inv_var * sqdist,
                axis=1,
            )
        )
    return np.concatenate(values)


def _center_log_weights(
    centers: np.ndarray,
    weighting: str,
    power: float | None = None,
) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float64)
    if len(centers) == 0:
        return np.empty(0, dtype=np.float64)
    if power is None:
        power = 0.0 if weighting == "uniform" else 1.0
    if power == 0.0:
        return np.full(len(centers), -math.log(len(centers)), dtype=np.float64)
    if weighting not in {"uniform", "nominal"}:
        raise ValueError("center_weighting must be one of: uniform, nominal")
    log_weights = power * standard_normal_logpdf(centers)
    return log_weights - logsumexp(log_weights)


def _sample_proposal(
    flows: tuple[OptimisFlow, ...],
    centers: np.ndarray,
    rng: np.random.Generator,
    count: int,
    dimension: int,
    nominal_ratio: float,
    center_ratio: float,
    shell_ratio: float,
    shell_edges: np.ndarray | None,
    shell_radius_scale: float,
    center_scale: float,
    center_log_weights: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    if not flows:
        raise ValueError("at least one flow is required")
    component_draw = rng.random(count)
    choose_nominal = component_draw < nominal_ratio
    choose_center = (
        (component_draw >= nominal_ratio)
        & (component_draw < nominal_ratio + center_ratio)
    )
    choose_shell = (
        (component_draw >= nominal_ratio + center_ratio)
        & (component_draw < nominal_ratio + center_ratio + shell_ratio)
    )
    choose_flow = ~(choose_nominal | choose_center | choose_shell)
    samples = np.empty((count, dimension), dtype=np.float64)

    nominal_count = int(np.sum(choose_nominal))
    if nominal_count:
        samples[choose_nominal] = rng.standard_normal((nominal_count, dimension))

    center_count = int(np.sum(choose_center))
    if center_count:
        center_prob = np.exp(center_log_weights)
        center_prob = center_prob / np.sum(center_prob)
        center_indices = rng.choice(len(centers), size=center_count, p=center_prob)
        noise = rng.standard_normal((center_count, dimension)) * center_scale
        samples[choose_center] = centers[center_indices] + noise

    shell_count = int(np.sum(choose_shell))
    if shell_count:
        if shell_edges is None:
            raise ValueError("shell_edges is required when shell_ratio > 0")
        samples[choose_shell] = _sample_shell_mixture(
            rng,
            shell_count,
            dimension,
            shell_edges,
            shell_radius_scale,
        )

    flow_count = int(np.sum(choose_flow))
    if flow_count:
        flow_indices = rng.integers(0, len(flows), size=flow_count)
        flow_samples = np.empty((flow_count, dimension), dtype=np.float64)
        for flow_index, flow in enumerate(flows):
            selected = flow_indices == flow_index
            selected_count = int(np.sum(selected))
            if selected_count == 0:
                continue
            with torch.inference_mode():
                samples_t, _ = flow.sample_and_log_prob(selected_count, device)
            flow_samples[selected] = samples_t.detach().cpu().numpy().astype(np.float64)
        samples[choose_flow] = flow_samples

    return samples


def _proposal_logpdf(
    z: np.ndarray,
    log_p: np.ndarray,
    log_flow_q: np.ndarray,
    nominal_ratio: float,
    log_center_q: np.ndarray | None = None,
    center_ratio: float = 0.0,
    log_shell_q: np.ndarray | None = None,
    shell_ratio: float = 0.0,
) -> np.ndarray:
    if nominal_ratio <= 0.0 and center_ratio <= 0.0 and shell_ratio <= 0.0:
        return log_flow_q
    terms = []
    if nominal_ratio > 0.0:
        terms.append(math.log(nominal_ratio) + log_p)
    if center_ratio > 0.0:
        if log_center_q is None:
            raise ValueError("log_center_q is required when center_ratio > 0")
        terms.append(math.log(center_ratio) + log_center_q)
    if shell_ratio > 0.0:
        if log_shell_q is None:
            raise ValueError("log_shell_q is required when shell_ratio > 0")
        terms.append(math.log(shell_ratio) + log_shell_q)
    flow_ratio = 1.0 - nominal_ratio - center_ratio - shell_ratio
    if flow_ratio > 0.0:
        terms.append(math.log(flow_ratio) + log_flow_q)
    terms = np.vstack(terms)
    return logsumexp(terms, axis=0)


def _relative_standard_error(total: float, total_sq: float, count: int) -> float:
    if count <= 1:
        return float("inf")
    estimate = total / count
    if estimate <= 0.0:
        return float("inf")
    variance = (total_sq - count * estimate * estimate) / (count - 1)
    return math.sqrt(max(0.0, variance) / count) / estimate


def _append_progress_row(
    progress_log: Path | None,
    *,
    round_index: int,
    spice_calls: int,
    round_estimate: float,
    cumulative_estimate: float,
    fom: float,
    round_valid: int,
    round_failures: int,
    round_failure_rate: float,
    importance_samples: int,
    importance_failures: int,
    mean_weight: float,
    mean_failed_weight: float,
    max_weight: float,
    round_ess: float,
) -> None:
    if progress_log is None:
        return
    progress_log.parent.mkdir(parents=True, exist_ok=True)
    if round_index == 1:
        progress_log.write_text(
            "round\tspice_calls\tround_estimate\tcumulative_estimate\tfom"
            "\tround_valid\tround_failures\tround_failure_rate"
            "\timportance_samples\timportance_failures"
            "\tmean_weight\tmean_failed_weight\tmax_weight\tround_ess\n",
            encoding="utf-8",
        )
    with progress_log.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{round_index}\t{spice_calls}\t{round_estimate:.12e}"
            f"\t{cumulative_estimate:.12e}\t{fom:.12e}"
            f"\t{round_valid}\t{round_failures}\t{round_failure_rate:.12e}"
            f"\t{importance_samples}\t{importance_failures}"
            f"\t{mean_weight:.12e}\t{mean_failed_weight:.12e}"
            f"\t{max_weight:.12e}\t{round_ess:.12e}\n"
        )


def run_with_oracle(
    oracle: Oracle,
    dimension: int,
    threshold: float,
    objective: str,
    seed: int,
    config: OptimisConfig,
    progress_log: Path | None = None,
) -> OptimisTrace:
    config.validate()
    rng = np.random.default_rng(seed + 17)
    onion_start = oracle.calls
    failures, onion_rows = _collect_onion_failures(
        oracle,
        dimension,
        threshold,
        objective,
        seed,
        config,
    )
    onion_samples = oracle.calls - onion_start
    onion_failure_count = len(failures)
    directional_start = oracle.calls
    directional_valid = 0
    directional_failed = 0
    if len(failures):
        extra_failures, directional_valid, directional_failed = _collect_directional_failures(
            oracle,
            failures,
            threshold,
            objective,
            seed,
            config,
        )
        if len(extra_failures):
            failures = np.vstack([failures, extra_failures])
    directional_samples = oracle.calls - directional_start
    if len(failures) < max(2, min(config.onion_min_failures, dimension)):
        return OptimisTrace(
            termination="insufficient_onion_failures",
            onion_samples=onion_samples,
            onion_failures=onion_failure_count,
            directional_samples=directional_samples,
            directional_failures=directional_failed,
            onion_rows=onion_rows,
            flow_train_samples=0,
            flow_final_loss=float("nan"),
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

    flows, final_losses = _train_flow_ensemble(failures, seed + 101, config)
    final_loss = float(np.mean(final_losses)) if final_losses else float("nan")
    device = _resolve_device(config.device)
    proposal_centers = failures * config.center_shrink
    center_log_weights = _center_log_weights(
        proposal_centers,
        config.center_weighting,
        config.center_weight_power,
    )
    failure_pool = failures.copy()
    refit_count = 0
    shell_edges = _onion_edges(config) if config.shell_ratio > 0.0 else None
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
    termination = "budget_exhausted"
    rounds = 0

    while oracle.remaining > 0:
        if config.max_rounds is not None and rounds >= config.max_rounds:
            termination = "max_rounds"
            break
        count = min(config.is_batch, oracle.remaining)
        samples = _sample_proposal(
            flows,
            proposal_centers,
            rng,
            count,
            dimension,
            config.nominal_ratio,
            config.center_ratio,
            config.shell_ratio,
            shell_edges,
            config.shell_radius_scale,
            config.center_scale,
            center_log_weights,
            device,
        )
        batch = oracle.evaluate(samples, f"OPTIMIS IS round {rounds + 1}")
        valid = batch.valid
        valid_z = batch.z[valid]
        failed = failure_mask(batch.measure[valid], threshold, objective)
        log_p = standard_normal_logpdf(valid_z)
        valid_flow_log_q = _flow_mixture_log_prob_np(
            flows,
            valid_z,
            device,
            batch_size=max(256, min(4096, len(valid_z))),
        )
        log_center_q = (
            _center_mixture_log_prob(
                valid_z,
                proposal_centers,
                config.center_scale,
                center_log_weights=center_log_weights,
                batch_size=max(256, min(4096, len(valid_z))),
            )
            if config.center_ratio > 0.0
            else None
        )
        log_shell_q = (
            _shell_mixture_log_prob(
                valid_z,
                shell_edges,
                config.shell_radius_scale,
            )
            if config.shell_ratio > 0.0 and shell_edges is not None
            else None
        )
        log_q = _proposal_logpdf(
            valid_z,
            log_p,
            valid_flow_log_q,
            config.nominal_ratio,
            log_center_q=log_center_q,
            center_ratio=config.center_ratio,
            log_shell_q=log_shell_q,
            shell_ratio=config.shell_ratio,
        )
        weights = np.exp(np.clip(log_p - log_q, -745.0, 700.0))
        contributions = failed.astype(np.float64) * weights

        if len(contributions):
            round_sum = float(np.sum(contributions))
            round_sq_sum = float(np.sum(contributions * contributions))
            round_estimate = float(np.mean(contributions))
            max_weight = float(np.max(contributions))
            raw_weights = np.exp(np.clip(log_p - log_q, -745.0, 700.0))
            mean_weight = float(np.mean(raw_weights))
            round_failure_count = int(np.sum(failed))
            mean_failed_weight = (
                float(np.mean(raw_weights[failed]))
                if round_failure_count > 0
                else 0.0
            )
            round_failure_rate = round_failure_count / max(len(contributions), 1)
            round_ess = (
                round_sum * round_sum / round_sq_sum
                if round_sq_sum > 0.0
                else 0.0
            )
            contribution_sum += round_sum
            contribution_square_sum += round_sq_sum
            importance_samples += len(contributions)
            importance_failures += round_failure_count
            cumulative = contribution_sum / importance_samples
        else:
            round_estimate = float("nan")
            cumulative = float("nan")
            max_weight = 0.0
            mean_weight = 0.0
            mean_failed_weight = 0.0
            round_failure_count = 0
            round_failure_rate = 0.0
            round_ess = 0.0

        fom = _relative_standard_error(
            contribution_sum,
            contribution_square_sum,
            importance_samples,
        )
        rounds += 1
        round_estimates.append(round_estimate)
        cumulative_estimates.append(cumulative)
        foms.append(fom)
        round_spice_calls.append(oracle.calls)
        round_max_weights.append(max_weight)
        round_ess_values.append(round_ess)
        _append_progress_row(
            progress_log,
            round_index=rounds,
            spice_calls=oracle.calls,
            round_estimate=round_estimate,
            cumulative_estimate=cumulative,
            fom=fom,
            round_valid=len(contributions),
            round_failures=round_failure_count,
            round_failure_rate=round_failure_rate,
            importance_samples=importance_samples,
            importance_failures=importance_failures,
            mean_weight=mean_weight,
            mean_failed_weight=mean_failed_weight,
            max_weight=max_weight,
            round_ess=round_ess,
        )
        if (
            config.flow_refit_every > 0
            and refit_count < 3
            and rounds % config.flow_refit_every == 0
            and len(valid_z[failed]) > 0
        ):
            failure_pool = np.vstack([failure_pool, valid_z[failed]])
            if len(failure_pool) > 512:
                norms = np.linalg.norm(failure_pool, axis=1)
                keep = np.argsort(norms)[:512]
                failure_pool = failure_pool[keep]
            refit_count += 1
            flows, final_losses = _train_flow_ensemble(
                failure_pool, seed + 101 + 97 * refit_count, config
            )
            final_loss = float(np.mean(final_losses)) if final_losses else final_loss
            proposal_centers = failure_pool * config.center_shrink
            center_log_weights = _center_log_weights(
                proposal_centers,
                config.center_weighting,
                config.center_weight_power,
            )
        if rounds >= config.min_rounds and fom <= config.fom_target:
            termination = "converged"
            break

    return OptimisTrace(
        termination=termination,
        onion_samples=onion_samples,
        onion_failures=onion_failure_count,
        directional_samples=directional_samples,
        directional_failures=directional_failed,
        onion_rows=onion_rows,
        flow_train_samples=len(failures),
        flow_final_loss=final_loss,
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


def estimate_from_trace(trace: OptimisTrace) -> tuple[float, float]:
    if trace.importance_samples == 0:
        return float("nan"), float("nan")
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
    config: OptimisConfig,
    progress_log: str | Path | None = None,
) -> tuple[YieldEstimate, OptimisTrace]:
    started = time.time()
    oracle = SpiceOracle(circuit, spice_budget, spice_timeout)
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
        method="optimis",
        failure_probability=probability,
        standard_error=standard_error,
        spice_calls=oracle.calls,
        failed_spice_calls=oracle.failed_calls,
        elapsed_seconds=time.time() - started,
        metadata={
            "status": trace.termination,
            "fom": trace.foms[-1] if trace.foms else float("nan"),
            "onion_samples": trace.onion_samples,
            "onion_failures": trace.onion_failures,
            "directional_samples": trace.directional_samples,
            "directional_failures": trace.directional_failures,
            "flow_train_samples": trace.flow_train_samples,
            "flow_final_loss": trace.flow_final_loss,
            "flow_restarts": config.flow_restarts,
            "flow_jitter": config.flow_jitter,
            "flow_temperature": config.flow_temperature,
            "is_rounds": len(trace.round_estimates),
            "is_samples": trace.importance_samples,
            "is_failures": trace.importance_failures,
            "flow_type": config.flow_type,
            "flow_backend": config.flow_backend,
            "flow_standardize": config.flow_standardize,
            "flow_scale_floor": config.flow_scale_floor,
            "flow_bins": config.flow_bins,
            "flow_tail_bound": config.flow_tail_bound,
            "nominal_ratio": config.nominal_ratio,
            "center_ratio": config.center_ratio,
            "shell_ratio": config.shell_ratio,
            "shell_radius_scale": config.shell_radius_scale,
            "center_scale": config.center_scale,
            "center_weighting": config.center_weighting,
            "center_weight_power": config.center_weight_power,
            "flow_include_raw_failures": config.flow_include_raw_failures,
            "onion_radius_scale": config.onion_radius_scale,
            "onion_boundary_steps": config.onion_boundary_steps,
            "onion_stop_after_min_failures": config.onion_stop_after_min_failures,
            "directional_samples_per_failure": config.directional_samples_per_failure,
            "directional_noise": config.directional_noise,
            "directional_radius_scale": config.directional_radius_scale,
            "directional_max_samples": config.directional_max_samples,
            "threshold": threshold,
            "objective": objective,
            "seed": seed,
        },
    )
    return result, trace
