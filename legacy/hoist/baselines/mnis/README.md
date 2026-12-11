# MNIS

This module implements mean-shifted importance sampling as an independent
baseline.

Primary reference:

- L. Dolecek, M. Qazi, D. Shah, and A. Chandrakasan, "Breaking the
  Simulation Barrier: SRAM Evaluation Through Norm Minimization," ICCAD 2008.
- Y. Liu, G. Dai, and W. W. Xing, "Seeking the Yield Barrier:
  High-Dimensional SRAM Evaluation Through Optimal Manifold," DAC 2023
  (comparison and convergence protocol).

Algorithm:

1. Draw a fixed-cost Latin-hypercube design in Gaussian probability space and
   retain feasible failed points.
2. Use the lowest-norm feasible point to initialize the constrained problem
   `min ||z||^2` subject to failure.
3. Project representative failure directions to a verified failure boundary.
4. Define a defensive proposal distribution that mixes the nominal
   standard normal with `N(z_design, proposal_variance * I)`.
5. Draw importance samples in fixed-size rounds.
6. Estimate failure probability with
   `I(failure) * f(z) / g(z)`, where `f` is the standard normal density.
7. Stop after the minimum number of rounds once the relative standard error
   `SE(P_fail) / P_fail` reaches the FOM target.

The objective and importance estimator follow the papers. The papers do not
publish a general-purpose black-box optimizer for the constrained norm
minimization. The ray projection and tangent pattern search in this module are
our numerical solver for that stated optimization problem; they are not copied
from OpenYield. OpenYield is used only as a secondary engineering reference.

MNIS is convergence-driven. `--safety-max-spice` is only an emergency cap for
an invalid proposal or unreachable FOM target; it is not the comparison
budget. The main log reports the actual simulation cost at convergence.
Per-round estimates, FOM, and cumulative SPICE calls are written to a sibling
`*.rounds.tsv` file.

Example:

```bash
uv_transfer_pack/.venv/bin/python -m baselines.mnis.run \
  --circuit data_gen/circuit/inv_3.txt \
  --threshold 1.28 \
  --objective max \
  --safety-max-spice 100000 \
  --initial-failures 15 \
  --initial-batch 200 \
  --initial-bound 1 \
  --is-batch 150 \
  --proposal-variance 1 \
  --min-rounds 15 \
  --fom-target 0.05 \
  --log artifacts/baselines/inv3_mnis.log
```
