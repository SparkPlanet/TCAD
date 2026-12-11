#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from baselines.shared.circuit import CircuitTxtParser
from baselines.shared.result import write_result

from .algorithm import MnisConfig, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone MNIS baseline")
    parser.add_argument("--circuit", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument(
        "--objective",
        choices=("auto", "max", "min"),
        default="auto",
    )
    parser.add_argument(
        "--safety-max-spice",
        type=int,
        default=100000,
        help="Emergency cap only; normal termination is FOM convergence.",
    )
    parser.add_argument("--spice-timeout", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", required=True)
    parser.add_argument(
        "--progress-log",
        help="Optional TSV path written after every importance-sampling round.",
    )
    parser.add_argument("--initial-failures", type=int, default=15)
    parser.add_argument("--initial-batch", type=int, default=200)
    parser.add_argument("--initial-samples", type=int, default=4096)
    parser.add_argument(
        "--initial-method",
        choices=("gaussian", "gaussian_direct", "lhs", "lhs_batch", "adaptive_lhs", "subspace_lhs", "scaled_mixture", "multi_directional", "screen_directional", "directional"),
        default="gaussian",
    )
    parser.add_argument(
        "--initial-bound",
        type=float,
        default=1.0,
        help="standard deviation multiplier for initial Gaussian exploration",
    )
    parser.add_argument("--is-batch", type=int, default=150)
    parser.add_argument("--proposal-variance", type=float, default=1.0)
    parser.add_argument("--nominal-ratio", type=float, default=0.1)
    parser.add_argument(
        "--proposal-centers",
        type=int,
        default=1,
        help="number of shifted failure/design centers in the MNIS proposal",
    )
    parser.add_argument("--fom-target", type=float, default=0.05)
    parser.add_argument("--min-rounds", type=int, default=15)
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--boundary-steps", type=int, default=12)
    parser.add_argument("--boundary-tolerance", type=float, default=1e-3)
    parser.add_argument("--design-iterations", type=int, default=0)
    parser.add_argument("--design-candidates", type=int, default=8)
    parser.add_argument("--tangent-step", type=float, default=0.25)
    parser.add_argument("--tangent-decay", type=float, default=0.7)
    parser.add_argument("--ray-expand", type=float, default=1.25)
    parser.add_argument("--ray-max-scale", type=float, default=2.0)
    parser.add_argument(
        "--initial-cache-in",
        default=None,
        help="Optional .npz cache of verified initial failure points to reuse.",
    )
    parser.add_argument(
        "--initial-cache-out",
        default=None,
        help="Optional .npz path where verified initial failure points are saved.",
    )
    args = parser.parse_args()
    circuit = CircuitTxtParser.parse(args.circuit)
    objective = circuit.objective if args.objective == "auto" else args.objective
    config = MnisConfig(
        initial_failures=args.initial_failures,
        initial_batch=args.initial_batch,
        initial_samples=args.initial_samples,
        initial_method=args.initial_method,
        initial_bound=args.initial_bound,
        is_batch=args.is_batch,
        proposal_variance=args.proposal_variance,
        nominal_ratio=args.nominal_ratio,
        proposal_centers=args.proposal_centers,
        fom_target=args.fom_target,
        min_rounds=args.min_rounds,
        max_rounds=args.max_rounds,
        boundary_steps=args.boundary_steps,
        boundary_tolerance=args.boundary_tolerance,
        design_iterations=args.design_iterations,
        design_candidates=args.design_candidates,
        tangent_step=args.tangent_step,
        tangent_decay=args.tangent_decay,
        ray_expand=args.ray_expand,
        ray_max_scale=args.ray_max_scale,
        initial_cache_in=args.initial_cache_in,
        initial_cache_out=args.initial_cache_out,
    )
    result, trace = run(
        circuit=circuit,
        threshold=args.threshold,
        objective=objective,
        spice_budget=args.safety_max_spice,
        spice_timeout=args.spice_timeout,
        seed=args.seed,
        config=config,
        progress_path=args.progress_log,
    )
    write_result(args.log, result)
    history_path = Path(args.log).with_suffix(".rounds.tsv")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        "round\tspice_calls\tround_samples\tround_failures"
        "\tround_estimate\tcumulative_estimate\tfom"
        "\tmax_weight\tround_ess"
    ]
    for index, values in enumerate(
        zip(
            trace.round_total_spice_calls,
            trace.round_sample_counts,
            trace.round_failure_counts,
            trace.round_estimates,
            trace.cumulative_estimates,
            trace.foms,
            trace.round_max_weights,
            trace.round_ess,
        ),
        start=1,
    ):
        (
            spice_calls,
            samples,
            failures,
            round_estimate,
            cumulative,
            fom,
            max_weight,
            round_ess,
        ) = values
        rows.append(
            f"{index}\t{spice_calls}\t{samples}\t{failures}"
            f"\t{round_estimate:.12e}\t{cumulative:.12e}\t{fom:.12e}"
            f"\t{max_weight:.12e}\t{round_ess:.12e}"
        )
    history_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    design_path = Path(args.log).with_suffix(".design.tsv")
    design_rows = ["iteration\tdesign_point_norm"]
    design_rows.extend(
        f"{index}\t{norm:.12e}"
        for index, norm in enumerate(trace.design_norm_history)
    )
    design_path.write_text("\n".join(design_rows) + "\n", encoding="utf-8")
    print(result.as_text(), end="")
    print(f"log: {args.log}")
    print(f"round history: {history_path}")
    print(f"design history: {design_path}")


if __name__ == "__main__":
    main()
