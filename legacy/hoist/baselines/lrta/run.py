#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from baselines.shared.circuit import CircuitTxtParser
from baselines.shared.result import write_result

from .algorithm import append_tail_training, load_sdat_training, run, run_active


def main() -> None:
    parser = argparse.ArgumentParser(description="LRTA low-rank tensor baseline")
    parser.add_argument("--circuit", required=True)
    parser.add_argument("--train", help="Existing .sdat training set")
    parser.add_argument(
        "--fresh-train",
        action="store_true",
        help=(
            "Build the LRTA training set from LRTA's own nominal + initial LHS "
            "SPICE samples instead of reusing an existing .sdat."
        ),
    )
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--objective", choices=("auto", "max", "min"), default="auto")
    parser.add_argument("--tail-verify", help="Optional tail SPICE validation npz")
    parser.add_argument(
        "--calibrate-tail-threshold",
        action="store_true",
        help=(
            "Use --tail-verify SPICE labels to calibrate the final model-MC "
            "decision threshold by matching the verified tail failure count."
        ),
    )
    parser.add_argument(
        "--augment-tail-train",
        type=int,
        default=0,
        help=(
            "Diagnostic only: append this many valid rows from --tail-verify to the "
            "training set. This uses screened tail data and should not be used as a fair baseline."
        ),
    )
    parser.add_argument("--log", required=True)
    parser.add_argument("--rank2", type=int, default=16)
    parser.add_argument("--rank3", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--tail-weight", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--mc-samples", type=int, default=1_000_000)
    parser.add_argument("--mc-batch-size", type=int, default=65536)
    parser.add_argument("--active-spice-budget", type=int, default=0)
    parser.add_argument("--spice-timeout", type=int, default=60)
    parser.add_argument("--initial-samples", type=int, default=512)
    parser.add_argument("--initial-method", choices=("lhs", "gaussian"), default="lhs")
    parser.add_argument("--initial-scale", type=float, default=2.0)
    parser.add_argument("--active-rounds", type=int, default=20)
    parser.add_argument("--active-batch", type=int, default=128)
    parser.add_argument("--candidate-pool", type=int, default=100000)
    parser.add_argument("--candidate-scale", type=float, default=1.0)
    parser.add_argument("--exploration-ratio", type=float, default=0.2)
    parser.add_argument("--fom-target", type=float, default=0.1)
    parser.add_argument(
        "--min-active-rounds",
        type=int,
        default=0,
        help="Require at least this many LRTA active rounds before early convergence is allowed.",
    )
    parser.add_argument(
        "--min-active-failures",
        type=int,
        default=1,
        help="Require at least this many SPICE-verified failures before early convergence is allowed.",
    )
    parser.add_argument(
        "--pf-stability-tol",
        type=float,
        default=1.0,
        help="Require relative Pf change between consecutive active iterations to be below this value.",
    )
    parser.add_argument(
        "--coverage-audit",
        action="store_true",
        help="After LRTA active training, use SPICE Top-K coverage/audit FoM as the final estimator.",
    )
    parser.add_argument("--coverage-max-top-k", type=int, default=5000)
    parser.add_argument("--coverage-batch-size", type=int, default=100)
    parser.add_argument("--coverage-window", type=int, default=5)
    parser.add_argument("--coverage-audit-layers", type=int, default=3)
    parser.add_argument("--coverage-audit-per-layer", type=int, default=100)
    parser.add_argument("--coverage-tau-sat", type=float, default=0.02)
    parser.add_argument("--coverage-tau-density", type=float, default=0.05)
    parser.add_argument("--coverage-eta", type=float, default=0.05)
    parser.add_argument("--is-rounds", type=int, default=0)
    parser.add_argument("--is-batch", type=int, default=512)
    parser.add_argument("--is-scale", type=float, default=1.0)
    parser.add_argument("--is-nominal-ratio", type=float, default=0.1)
    parser.add_argument("--is-centers", type=int, default=16)
    parser.add_argument("--boundary-steps", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=3301)
    args = parser.parse_args()

    circuit = CircuitTxtParser.parse(args.circuit)
    objective = circuit.objective if args.objective == "auto" else args.objective
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"requested {device}, but CUDA is not available")

    if args.fresh_train:
        if args.active_spice_budget <= 0:
            raise ValueError("--fresh-train requires --active-spice-budget > 0")
        training = None
    else:
        if not args.train:
            raise ValueError("--train is required unless --fresh-train is set")
        training = load_sdat_training(args.train)
    if args.augment_tail_train:
        if not args.tail_verify:
            raise ValueError("--augment-tail-train requires --tail-verify")
        if training is None:
            raise ValueError("--augment-tail-train cannot be used with --fresh-train")
        training = append_tail_training(training, args.tail_verify, args.augment_tail_train)
    if training is not None and training.x.shape[1] != circuit.dimension:
        raise ValueError(
            f"training dimension {training.x.shape[1]} does not match circuit dimension {circuit.dimension}"
        )
    active_trace = None
    if args.active_spice_budget > 0:
        progress_path = Path(args.log).with_suffix(".active.tsv")
        result, trace, active_trace = run_active(
            circuit=circuit,
            training=training,
            threshold=args.threshold,
            objective=objective,
            rank2=args.rank2,
            rank3=args.rank3,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            val_fraction=args.val_fraction,
            patience=args.patience,
            mc_samples=args.mc_samples,
            mc_batch_size=args.mc_batch_size,
            device=device,
            seed=args.seed,
            spice_budget=args.active_spice_budget,
            spice_timeout=args.spice_timeout,
            initial_samples=args.initial_samples,
            initial_method=args.initial_method,
            initial_scale=args.initial_scale,
            active_rounds=args.active_rounds,
            active_batch=args.active_batch,
            candidate_pool=args.candidate_pool,
            candidate_scale=args.candidate_scale,
            exploration_ratio=args.exploration_ratio,
            fom_target=args.fom_target,
            tail_weight=args.tail_weight,
            is_rounds=args.is_rounds,
            is_batch=args.is_batch,
            is_scale=args.is_scale,
            is_nominal_ratio=args.is_nominal_ratio,
            is_centers=args.is_centers,
            boundary_steps=args.boundary_steps,
            min_active_rounds=args.min_active_rounds,
            min_active_failures=args.min_active_failures,
            pf_stability_tol=args.pf_stability_tol,
            progress_path=progress_path,
            tail_verify=args.tail_verify,
            calibrate_tail_threshold_flag=args.calibrate_tail_threshold,
            coverage_audit=args.coverage_audit,
            coverage_max_top_k=args.coverage_max_top_k,
            coverage_batch_size=args.coverage_batch_size,
            coverage_window=args.coverage_window,
            coverage_audit_layers=args.coverage_audit_layers,
            coverage_audit_per_layer=args.coverage_audit_per_layer,
            coverage_tau_sat=args.coverage_tau_sat,
            coverage_tau_density=args.coverage_tau_density,
            coverage_eta=args.coverage_eta,
            coverage_trace_path=Path(args.log).with_suffix(".coverage.tsv"),
        )
    else:
        if training is None:
            raise ValueError("--fresh-train requires --active-spice-budget > 0")
        result, trace = run(
            training=training,
            threshold=args.threshold,
            objective=objective,
            rank2=args.rank2,
            rank3=args.rank3,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            val_fraction=args.val_fraction,
            patience=args.patience,
            mc_samples=args.mc_samples,
            mc_batch_size=args.mc_batch_size,
            device=device,
            seed=args.seed,
            tail_weight=args.tail_weight,
            tail_verify=args.tail_verify,
            calibrate_tail_threshold_flag=args.calibrate_tail_threshold,
        )
    write_result(args.log, result)
    trace_path = Path(args.log).with_suffix(".epochs.tsv")
    trace_path.write_text(
        "epoch\ttrain_loss\tval_loss\n"
        + "\n".join(
            f"{e}\t{tr:.12e}\t{va:.12e}"
            for e, tr, va in zip(trace.epoch, trace.train_loss, trace.val_loss)
        )
        + "\n",
        encoding="utf-8",
    )
    print(result.as_text(), end="")
    print(f"log: {args.log}")
    print(f"epoch history: {trace_path}")
    if active_trace is not None:
        print(f"active history: {Path(args.log).with_suffix('.active.tsv')}")


if __name__ == "__main__":
    main()
