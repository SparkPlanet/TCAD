from __future__ import annotations

import argparse

from .circuit import CircuitTxtParser


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--circuit", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--objective", choices=("auto", "max", "min"), default="auto")
    parser.add_argument("--spice-budget", type=int, required=True)
    parser.add_argument("--spice-timeout", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", required=True)


def load_common(args: argparse.Namespace):
    circuit = CircuitTxtParser.parse(args.circuit)
    objective = circuit.objective if args.objective == "auto" else args.objective
    return circuit, objective
