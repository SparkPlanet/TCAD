#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from baselines.shared.circuit import CircuitTxtParser
from baselines.shared.result import write_result

from .algorithm import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone HSCS baseline")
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
    parser.add_argument("--initial-failures", type=int, default=12)
    parser.add_argument("--pilot-batch", type=int, default=100)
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
    parser.add_argument(
        "--clusters",
        type=int,
        default=None,
        help="default: round(sqrt(initial_failures))",
    )
    parser.add_argument("--boundary-directions", type=int, default=3)
    parser.add_argument("--refine-steps", type=int, default=12)
    parser.add_argument("--boundary-tolerance", type=float, default=1e-3)
    parser.add_argument("--boundary-perturbation", type=float, default=0.25)
    parser.add_argument("--proposal-scale", type=float, default=1.0)
    parser.add_argument("--nominal-ratio", type=float, default=0.001)
    parser.add_argument(
        "--cluster-proposal",
        action="store_true",
        help="Retain all verified cluster boundary points in the HSCS mixture proposal.",
    )
    parser.add_argument("--is-batch", type=int, default=100)
    parser.add_argument("--progress-log", default=None)
    parser.add_argument("--initial-cache-in", default=None)
    parser.add_argument("--initial-cache-out", default=None)
    parser.add_argument("--min-rounds", type=int, default=30)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument(
        "--fom-target",
        type=float,
        default=0.2,
        help="stop when SE(Pf)/Pf reaches this value",
    )
    args = parser.parse_args()
    circuit = CircuitTxtParser.parse(args.circuit)
    objective = circuit.objective if args.objective == "auto" else args.objective
    result, trace = run(
        circuit=circuit,
        threshold=args.threshold,
        objective=objective,
        spice_budget=args.safety_max_spice,
        spice_timeout=args.spice_timeout,
        seed=args.seed,
        initial_failures=args.initial_failures,
        pilot_batch=args.pilot_batch,
        initial_samples=args.initial_samples,
        initial_method=args.initial_method,
        clusters=args.clusters,
        boundary_directions=args.boundary_directions,
        refine_steps=args.refine_steps,
        proposal_scale=args.proposal_scale,
        nominal_ratio=args.nominal_ratio,
        is_batch=args.is_batch,
        min_rounds=args.min_rounds,
        max_rounds=args.max_rounds,
        fom_target=args.fom_target,
        initial_bound=args.initial_bound,
        boundary_tolerance=args.boundary_tolerance,
        boundary_perturbation=args.boundary_perturbation,
        cluster_proposal=args.cluster_proposal,
        progress_log=args.progress_log,
        initial_cache_in=args.initial_cache_in,
        initial_cache_out=args.initial_cache_out,
    )
    write_result(args.log, result)

    # Round-by-round importance sampling history
    rounds_path = Path(args.log).with_suffix(".rounds.tsv")
    rounds_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        "round\tspice_calls\tround_estimate\tcumulative_estimate\tfom"
    ]
    for index, values in enumerate(
        zip(
            trace.round_total_spice_calls,
            trace.round_estimates,
            trace.cumulative_estimates,
            trace.foms,
        ),
        start=1,
    ):
        spice_calls, round_est, cumulative, fom = values
        rows.append(
            f"{index}\t{spice_calls}\t{round_est:.12e}\t{cumulative:.12e}\t{fom:.12e}"
        )
    rounds_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Cluster / boundary-point information
    clusters_path = Path(args.log).with_suffix(".clusters.tsv")
    if trace.boundary_points is not None and len(trace.boundary_points) > 0:
        cluster_rows = ["cluster\tweight\tboundary_norm"]
        for idx, (weight, point) in enumerate(
            zip(trace.cluster_weights, trace.boundary_points)
        ):
            cluster_rows.append(
                f"{idx + 1}\t{weight:.12e}\t{float(np.linalg.norm(point)):.12e}"
            )
        clusters_path.write_text("\n".join(cluster_rows) + "\n", encoding="utf-8")

    print(result.as_text(), end="")
    print(f"log: {args.log}")
    print(f"round history: {rounds_path}")
    if trace.boundary_points is not None and len(trace.boundary_points) > 0:
        print(f"cluster info: {clusters_path}")


if __name__ == "__main__":
    import numpy as np

    main()
