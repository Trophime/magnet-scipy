# magnet_hydraulics.py: speed- and cross-loop-independent resistance indicator

Status: proposed 2026-12-03, not implemented.
Script: [examples/magnet_hydraulics.py](../examples/magnet_hydraulics.py).

## Problem

The current magnet-resistance indicator `ψ = (ΔP − ΔP0)/n²` (ΔP = HP − BP of
the magnet's loop, ΔP0 fitted per assembly, n = pump speed) is biased by two
effects found on the Bitter runs:

1. **Pump-speed dependence (1–2 %).** The exponent of ΔP(Q) is not 2
   (m ≈ 1.93–1.98 on M9 Bitters, 2.05–2.13 on M10Bitters) and ΔP0 is not exact,
   so ψ changes with n. When the speed mix changes between periods, ψ moves
   without any resistance change. Example: M9Bitters-newBi10, July 2026 at
   2780 rpm vs September 2026 at 2070–2370 rpm: ψ +2 %, while ΔP and Q are
   unchanged at equal speed (2370 rpm: 14.5 → 14.6 bar, 111.4 → 111.7 l/s).
2. **The other loop's flow changes the measured ΔP.** On M10, at RpmB 2700 and
   the same Bitter flow (118 vs 119 l/s), HPB − BP = 19.8 bar with the insert
   loop stopped and 18.8 bar with it at ~145 l/s (−5 %). BP rises by
   ~0.14 bar per (Q_H / 100 l/s)². Bitters-only assemblies therefore show ψ
   ≈ 4.5 % higher. The "two bands" seen in some M9 insert periods are likely
   the same effect seen from the insert side. Check: [scratchpad
   m10/bp_check.py, results summarised in the M10 section of the session].

## Proposed fix

1. In `extract_plateaus`, also record the other loop's flow `Q_other`
   (`FlowH` for a Bitter magnet, `FlowB` for an insert; from the housing
   config of the other GR) and `BP`.
2. Fit per magnet (and housing):
   `ΔP = c[assembly] + R·Q² + s·Q_other²`
   (linear least squares; optionally `R·Q^m` with a single `m` per magnet).
   Report `s` (cross-loop sensitivity) and its uncertainty.
3. Indicators, all as % residuals over time:
   - pressure residual at the same `Q` and `Q_other`: uses the flowmeters;
   - flowmeter-free variant: fit `ΔP = c[assembly] + a·n² + s'·n_other²` and
     `Q = b·n` (per assembly) and track the residuals of each at comparable
     speed (the drift directions of the (φ, ψ) plane keep their meaning:
     magnet R ↑ → ΔP residual ↑ and Q residual ↓; flowmeter → Q only;
     pressure sensors → ΔP only; pump wear → both down).
4. Report trends per assembly, not across reassemblies (steps at
   reassembly are not trends).
5. Default `--n-min 2000` (2600 leaves too few plateaus for some magnets).

## Open questions (needed to choose the cross term)

- Where are HPB, HPH and BP on the cooling P&ID? Is BP a common return /
  suction header shared by both loops? If so, the right term may be the
  total flow `(Q + Q_other)²` rather than `Q_other²`.
- Is there a strainer/filter between the HP and BP taps, and what is done to
  it at a reassembly? (Several "drops at reassembly": M9Bitters 2020-02 and
  2023-01, newBi08 2025-01; M10Bitters 2019-10 without assembly change.)

## Verification

- newBi10: July vs September indicator difference < 0.5 % (no real change).
- M10Bitters: Bitters-only assemblies no longer offset by ~4.5 % from the
  adjacent assemblies with an insert.
- M9Bitters: the 2020–21 rise (+8 % in ψ at 2780–2800 rpm) is preserved.
