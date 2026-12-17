#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from baselines.shared.circuit import CircuitTxtParser
from baselines.shared.result import write_result

from .algorithm import OptimisConfig, run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone OPTIMIS-style onion-sampling + flow-IS baseline"
    )
    parser.add_argument("--circuit", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--objective", choices=("auto", "max", "min"), default="auto")
    parser.add_argument(
        "--safety-max-spice",
        type=int,
        default=100000,
        help="Emergency cap; normal termination is FOM convergence.",
    )
    parser.add_argument("--spice-timeout", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", required=True)
    parser.add_argument("--onion-shells", type=int, default=32)
    parser.add_argument("--onion-samples-per-shell", type=int, default=64)
    parser.add_argument("--onion-min-radius-prob", type=float, default=0.5)
    parser.add_argument("--onion-max-radius-prob", type=float, default=1.0 - 1e-8)
    parser.add_argument("--onion-radius-scale", type=float, default=1.0)
    parser.add_argument(
        "--onion-boundary-steps",
        type=int,
        default=0,
        help=(
            "Bisection steps used to project each onion failure back to the "
            "nominal-to-failure boundary before flow training. The paper-aligned "
            "default is 0 because Algorithm 1 retains onion failures."
        ),
    )
    parser.add_argument("--onion-stop-failure-rate", type=float, default=0.0)
    parser.add_argument("--onion-min-failures", type=int, default=32)
    parser.add_argument(
        "--onion-stop-after-min-failures",
        action="store_true",
        help="Stop onion sampling as soon as onion-min-failures training points are collected.",
    )
    parser.add_argument("--onion-max-samples", type=int, default=None)
    parser.add_argument(
        "--directional-samples-per-failure",
        type=int,
        default=0,
        help=(
            "Extra SPICE-verified angular perturbations sampled around each "
            "discovered onion failure before flow training."
        ),
    )
    parser.add_argument("--directional-noise", type=float, default=0.12)
    parser.add_argument("--directional-radius-scale", type=float, default=1.05)
    parser.add_argument("--directional-max-samples", type=int, default=None)
    parser.add_argument("--flow-layers", type=int, default=4)
    parser.add_argument("--flow-hidden", type=int, default=432)
    parser.add_argument(
        "--flow-net-blocks",
        type=int,
        default=4,
        help="ResidualNet block count inside each nflows coupling transform.",
    )
    parser.add_argument("--flow-epochs", type=int, default=500)
    parser.add_argument("--flow-batch-size", type=int, default=64)
    parser.add_argument("--flow-lr", type=float, default=1e-3)
    parser.add_argument("--flow-weight-decay", type=float, default=1e-5)
    parser.add_argument("--flow-scale-clip", type=float, default=2.0)
    parser.add_argument("--flow-jitter", type=float, default=0.01)
    parser.add_argument(
        "--flow-type",
        choices=("realnvp", "spline"),
        default="spline",
        help="Normalizing-flow proposal family.",
    )
    parser.add_argument(
        "--flow-backend",
        choices=("nflows", "native"),
        default="nflows",
        help="Flow implementation backend. Use nflows for paper OPTIMIS runs.",
    )
    parser.add_argument("--flow-bins", type=int, default=8)
    parser.add_argument("--flow-tail-bound", type=float, default=8.0)
    parser.add_argument(
        "--flow-include-raw-failures",
        action="store_true",
        dest="flow_include_raw_failures",
        help=(
            "Also train the flow on raw onion failures in addition to projected "
            "boundary points. Enabled by default for paper-aligned OPTIMIS."
        ),
    )
    parser.add_argument(
        "--no-flow-include-raw-failures",
        action="store_false",
        dest="flow_include_raw_failures",
        help="Use only projected boundary points for flow training.",
    )
    parser.set_defaults(flow_include_raw_failures=True)
    parser.add_argument(
        "--flow-restarts",
        type=int,
        default=1,
        help=(
            "Number of independently initialized flows in the proposal ensemble. "
            "Sampling and IS weighting use the exact uniform mixture density."
        ),
    )
    parser.add_argument(
        "--no-flow-standardize",
        action="store_true",
        help="Disable affine standardization of onion training points before flow fitting.",
    )
    parser.add_argument(
        "--flow-scale-floor",
        type=float,
        default=0.25,
        help=(
            "Lower bound for per-dimension standardization scale. "
            "This regularizes small onion-failure training sets."
        ),
    )
    parser.add_argument(
        "--flow-temperature",
        type=float,
        default=1.0,
        help=(
            "Temperature for the nflows base distribution used as the IS proposal. "
            "Values > 1 broaden the learned flow while preserving exact proposal weights."
        ),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--nominal-ratio", type=float, default=0.05)
    parser.add_argument(
        "--center-ratio",
        type=float,
        default=0.0,
        help="Optional Gaussian mixture mass around discovered boundary/failure centers.",
    )
    parser.add_argument(
        "--shell-ratio",
        type=float,
        default=0.0,
        help=(
            "Optional defensive proposal mass from the OPTIMIS onion annulus "
            "distribution. The exact annulus density is included in IS weights."
        ),
    )
    parser.add_argument(
        "--shell-radius-scale",
        type=float,
        default=1.0,
        help=(
            "Radius scale for the defensive onion-annulus IS component. "
            "Keep this at 1.0 for standard-normal tail coverage; it is separate "
            "from onion-radius-scale used to discover failures."
        ),
    )
    parser.add_argument(
        "--center-scale",
        type=float,
        default=1.0,
        help="Standard deviation for the optional center Gaussian mixture.",
    )
    parser.add_argument(
        "--center-weighting",
        choices=("uniform", "nominal"),
        default="uniform",
        help="Mixture weights for the optional center Gaussian proposal.",
    )
    parser.add_argument(
        "--center-weight-power",
        type=float,
        default=None,
        help=(
            "Optional power on nominal log-density for center weights; "
            "0 is uniform, 1 is nominal weighting."
        ),
    )
    parser.add_argument("--center-shrink", type=float, default=1.0)
    parser.add_argument("--flow-prior-beta", type=float, default=0.0)
    parser.add_argument("--flow-refit-every", type=int, default=0)
    parser.add_argument("--is-batch", type=int, default=512)
    parser.add_argument("--min-rounds", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--fom-target", type=float, default=0.1)
    parser.add_argument(
        "--progress-log",
        default=None,
        help="Optional TSV file updated after each OPTIMIS IS round.",
    )
    args = parser.parse_args()

    circuit = CircuitTxtParser.parse(args.circuit)
    objective = circuit.objective if args.objective == "auto" else args.objective
    config = OptimisConfig(
        onion_shells=args.onion_shells,
        onion_samples_per_shell=args.onion_samples_per_shell,
        onion_min_radius_prob=args.onion_min_radius_prob,
        onion_max_radius_prob=args.onion_max_radius_prob,
        onion_radius_scale=args.onion_radius_scale,
        onion_boundary_steps=args.onion_boundary_steps,
        onion_stop_failure_rate=args.onion_stop_failure_rate,
        onion_min_failures=args.onion_min_failures,
        onion_stop_after_min_failures=args.onion_stop_after_min_failures,
        onion_max_samples=args.onion_max_samples,
        directional_samples_per_failure=args.directional_samples_per_failure,
        directional_noise=args.directional_noise,
        directional_radius_scale=args.directional_radius_scale,
        directional_max_samples=args.directional_max_samples,
        flow_layers=args.flow_layers,
        flow_hidden=args.flow_hidden,
        flow_net_blocks=args.flow_net_blocks,
        flow_epochs=args.flow_epochs,
        flow_batch_size=args.flow_batch_size,
        flow_lr=args.flow_lr,
        flow_weight_decay=args.flow_weight_decay,
        flow_scale_clip=args.flow_scale_clip,
        flow_jitter=args.flow_jitter,
        flow_type=args.flow_type,
        flow_backend=args.flow_backend,
        flow_bins=args.flow_bins,
        flow_tail_bound=args.flow_tail_bound,
        flow_include_raw_failures=args.flow_include_raw_failures,
        flow_restarts=args.flow_restarts,
        flow_standardize=not args.no_flow_standardize,
        flow_scale_floor=args.flow_scale_floor,
        flow_temperature=args.flow_temperature,
        nominal_ratio=args.nominal_ratio,
        center_ratio=args.center_ratio,
        shell_ratio=args.shell_ratio,
        shell_radius_scale=args.shell_radius_scale,
        center_scale=args.center_scale,
        center_weighting=args.center_weighting,
        center_weight_power=args.center_weight_power,
        center_shrink=args.center_shrink,
        flow_prior_beta=args.flow_prior_beta,
        flow_refit_every=args.flow_refit_every,
        is_batch=args.is_batch,
        min_rounds=args.min_rounds,
        max_rounds=args.max_rounds,
        fom_target=args.fom_target,
        device=args.device,
    )
    result, trace = run(
        circuit=circuit,
        threshold=args.threshold,
        objective=objective,
        spice_budget=args.safety_max_spice,
        spice_timeout=args.spice_timeout,
        seed=args.seed,
        config=config,
        progress_log=args.progress_log,
    )
    write_result(args.log, result)

    base_path = Path(args.log)
    rounds_path = base_path.with_suffix(".rounds.tsv")
    rows = [
        "round\tspice_calls\tround_estimate\tcumulative_estimate\tfom"
        "\tmax_weight\tround_ess"
    ]
    for index, values in enumerate(
        zip(
            trace.round_spice_calls,
            trace.round_estimates,
            trace.cumulative_estimates,
            trace.foms,
            trace.round_max_weights,
            trace.round_ess,
        ),
        start=1,
    ):
        spice_calls, round_est, cumulative, fom, max_weight, round_ess = values
        rows.append(
            f"{index}\t{spice_calls}\t{round_est:.12e}\t{cumulative:.12e}"
            f"\t{fom:.12e}\t{max_weight:.12e}\t{round_ess:.12e}"
        )
    rounds_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    onion_path = base_path.with_suffix(".onion.tsv")
    onion_rows = [
        "shell\tradius_prob_low\tradius_prob_high\tradius_low\tradius_high"
        "\tspice_calls\tvalid\tfailures\tfailure_rate"
    ]
    for row in trace.onion_rows:
        onion_rows.append(
            f"{row.shell}\t{row.radius_prob_low:.12e}\t{row.radius_prob_high:.12e}"
            f"\t{row.radius_low:.12e}\t{row.radius_high:.12e}"
            f"\t{row.spice_calls}\t{row.valid}\t{row.failures}"
            f"\t{row.failure_rate:.12e}"
        )
    onion_path.write_text("\n".join(onion_rows) + "\n", encoding="utf-8")

    print(result.as_text(), end="")
    print(f"log: {args.log}")
    print(f"round history: {rounds_path}")
    print(f"onion history: {onion_path}")


if __name__ == "__main__":
    main()
