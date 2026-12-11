# OPTIMIS-style baseline

This module is an independent implementation of the DAC 2023 OPTIMIS workflow:
onion sampling for failure-boundary-aware data collection, followed by a
normalizing-flow proposal for importance sampling.

The paper uses a normalizing-flow proposal.  Paper runs should use the
`nflows` backend from `bayesiains/nflows` (`--flow-backend nflows`, the
default).  A small native backend remains only as a dependency-light fallback
for tests and debugging.  The `nflows` backend supports RealNVP-style affine
coupling flows and rational-quadratic spline coupling flows.  The baseline role
is unchanged:

1. collect and retain failure samples from high-probability onion shells;
2. train one or more independently initialized flows on those failures;
3. optionally augment the training set with radial boundary projections as a
   non-paper extension;
4. draw importance samples from an exactly weighted defensive mixture of the
   flow ensemble, optional center Gaussians, and the nominal standard normal;
5. estimate `Pf` with `I(failure) * p(z) / q(z)`;
6. stop on `SE(Pf) / Pf <= --fom-target`.

Example smoke run:

```bash
uv_transfer_pack/.venv/bin/python -m baselines.optimis.run \
  --circuit openyield_dataset/sram_freepdk45_reduced/circuit/sram_6t_cell_read_error.txt \
  --threshold 1.737247e-02 \
  --objective max \
  --safety-max-spice 20000 \
  --onion-shells 32 \
  --onion-samples-per-shell 64 \
  --onion-min-failures 32 \
  --onion-radius-scale 1.8 \
  --onion-boundary-steps 0 \
  --flow-backend nflows \
  --flow-type spline \
  --flow-restarts 3 \
  --flow-epochs 300 \
  --center-ratio 0.3 \
  --center-weighting nominal \
  --is-batch 512 \
  --min-rounds 5 \
  --max-rounds 30 \
  --fom-target 0.1 \
  --seed 2026 \
  --log artifacts/experiments/sram18_pf5e5_optimis_probe/optimis.log
```
