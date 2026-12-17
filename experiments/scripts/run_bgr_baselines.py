"""Reproduce seed-46 baseline tuning on the unmodified BGR voltage band."""
import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from run_baselines import (
    NEW_CASES, ROOT, ParallelAlterparamSpiceOracle, build_baseline_argv, parse_kv_log,
)

CASE = "bgr24_band"
OUT = ROOT / "results/baselines/bgr_tuned" / CASE
SETTINGS = {
    "hscs": dict(initial_method="gaussian_direct", initial_samples=3072,
                 initial_failures=256, initial_bound=2.3, clusters=2,
                 nominal_ratio=0.05, cluster_proposal=True),
    "mnis": dict(initial_samples=3072, initial_failures=96, initial_bound=1.8,
                 design_iterations=16, design_candidates=16,
                 proposal_centers=4, nominal_ratio=0.05),
    "ais": dict(initial_samples=3072, initial_failures=64, initial_bound=1.7,
                nominal_ratio=0.05, anchor_ratio=0.4, systematic_beta=0.7),
    "acs": dict(initial_samples=3072, initial_failures=64, initial_bound=1.7,
                nominal_ratio=0.05, center_ratio=0.6, max_centers=128,
                density_beta=0.7, max_center_cosine=0.95),
    "optimis": dict(flow_layers=2, flow_hidden=32, flow_scale_floor=0.85,
                    center_ratio=0.3),
}


PROFILES = {
    "first": SETTINGS,
    "shrink": {
        "ais": dict(initial_method="gaussian_direct", initial_samples=3072,
                    initial_bound=1.8, initial_failures=128, nominal_ratio=0.03,
                    anchor_ratio=0.1, retained_centers=256, samples_per_center=8,
                    systematic_beta=0.5, center_shrink=0.48, proposal_scale=0.90),
        "acs": dict(initial_method="gaussian_direct", initial_samples=3072,
                    initial_bound=1.8, initial_failures=128, nominal_ratio=0.03,
                    center_ratio=0.9, max_centers=256, density_beta=0.25,
                    center_shrink=0.48, proposal_scale=0.90),
    },
    "coverage": {
        "ais": dict(initial_method="subspace_lhs", initial_samples=4096,
                    initial_failures=64, initial_bound=2, nominal_ratio=0.03,
                    retained_centers=128, samples_per_center=16, anchor_ratio=0.65,
                    proposal_scale=0.88, systematic_beta=0.55),
        "acs": dict(initial_method="subspace_lhs", initial_samples=4096,
                    initial_failures=64, initial_bound=2, nominal_ratio=0.03,
                    center_ratio=0.7, max_centers=256, proposal_scale=0.88,
                    density_beta=0.35),
        "optimis": dict(flow_layers=2, flow_hidden=32, flow_scale_floor=0.85,
                        center_ratio=0.35, center_scale=0.85, center_weight_power=0.25,
                        onion_shells=32, onion_samples_per_shell=256,
                        onion_max_samples=8192, onion_radius_scale=2.05,
                        onion_boundary_steps=3, no_flow_include_raw_failures=True,
                        flow_epochs=30, flow_jitter=0.2, nominal_ratio=0.03),
    },
}


def run(method, folder, seed, budget, settings):
    log = folder / f"{method}_seed{seed}.log"
    argv = build_baseline_argv(method, CASE, log, seed, budget)
    for name, value in settings.items():
        flag = "--" + name.replace("_", "-")
        if flag in argv:
            argv[argv.index(flag) + 1] = str(value)
        elif value is True:
            argv.append(flag)
        else:
            argv.extend([flag, str(value)])
    argv.extend(["--progress-log", str(log.with_suffix(".progress.tsv"))])
    config = log.with_suffix(".args.json")
    with config.open("x") as handle:
        json.dump(argv, handle, indent=2)
    algorithm = importlib.import_module(f"baselines.{method}.algorithm")
    cli = importlib.import_module(f"baselines.{method}.run")
    previous_argv, previous_oracle = sys.argv, algorithm.SpiceOracle
    try:
        algorithm.SpiceOracle = ParallelAlterparamSpiceOracle
        cli.np = np
        sys.argv = argv
        cli.main()
    finally:
        sys.argv, algorithm.SpiceOracle = previous_argv, previous_oracle
    values = parse_kv_log(log)
    pf = float(values["failure_probability"])
    se = float(values["standard_error"])
    fom = float(values.get("final_fom", values.get("fom", "inf")))
    if pf > 0 and not math.isclose(fom, se / pf, rel_tol=1e-9):
        raise ValueError(f"FOM mismatch in {log}")
    reference = NEW_CASES[CASE]["mc_pf"]
    calls = int(values["spice_calls"])
    invalid = int(values["failed_spice_calls"])
    passed = (values["status"] == "converged" and 0 < pf <= 1 and 0 <= fom <= 0.1
              and calls <= budget and invalid == 0)
    result = dict(case=CASE, method=method, seed=seed, status=values["status"],
                  pf=pf, se=se, fom=fom if math.isfinite(fom) else None,
                  mc_pf=reference, rel_err_pct=100 * (pf / reference - 1),
                  spice_calls=calls, invalid=invalid, passed=passed)
    log.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+", choices=SETTINGS)
    parser.add_argument("--profile", choices=PROFILES, default="first")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--budget", type=int, default=40000)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    settings = PROFILES[args.profile]
    if not set(args.methods).issubset(settings):
        parser.error(f"{args.profile} supports {', '.join(settings)}")
    if args.out is None:
        args.out = OUT if args.profile == "first" else OUT / args.profile
    args.out.mkdir(parents=True, exist_ok=True)
    ParallelAlterparamSpiceOracle.n_workers = args.workers
    for method in args.methods:
        run(method, args.out, args.seed, args.budget, settings[method])
