# Decision: ΔP-driven cooling for all levels

Decided 2026-12-02, last updated 2026-12-03.

Every cooling level is ΔP-driven (flow is a model output); model inputs = current + inlet Tw per magnet only.
python_magnetcooling 446adac on `fix/dp-driven-all-levels` (not merged/pushed).

## Constraint

The commissioning model must run with NO experimental data except the expected
current and the inlet water temperature per magnet. flow_params (pump law) is kept as is, as a station input.

## Decision

Velocity from ΔP for every cooling level (mean, meanH, grad, gradH, gradHZ, gradHZH); the pump flow rate
is not used (only a velocity seed in compute_from_waterflow). Level names then only choose the FE Robin water
temperature (mean: Tw+dTw/2, grad: linear in z, gradHZ: axial flux) and global vs per-channel resolution
(templates python_magnetsetup cfpdes/Axi/*/channel-{mean,grad}.mustache).

Why: the python_magnetcooling refactor (c8362dc, CoolingLevel is_mean) tied the flow source to the name — mean*
used the flowmeter law split ∝ Sh, grad* ΔP. Pre-refactor workflow (python_magnetworkflows error.py at 1598194^):
mean and grad (global) BOTH flowmeter Q(I); all H modes converged U on ΔP per channel.

## Implementation status

python_magnetcooling 446adac on branch `fix/dp-driven-all-levels` (calcul24 ~/github/python_magnetcooling,
NOT merged into msite_to_assembly, NOT pushed); calcul22 python_magnetworkflows/python_magnetcooling checked out on a
local copy of that branch (via bundle), no pin committed in python_magnetworkflows.

## Not done / discussed

- Q-constrained common-ΔP split (rejected: needs measured Q).
- Per-housing offline calibration of Pextra + friction against flowmeter/0.89 (pupitre flowmeters ~11 % low, k_cal 0.89).
- Global modes taking their flow from the per-channel network (global equivalent channel gives 127 vs 120 l/s
  per-channel at the same ΔP).

## Related

- Results: [bitter_axi_cooling_review.md](bitter_axi_cooling_review.md).
- M9 cooling checks: Flow ∝ Rpm through origin (tap before pumps), k ≈ 0.90, Ptot − Pmagnet ≈ 2.3 MW,
  F_conv ~50–65 l/s.
