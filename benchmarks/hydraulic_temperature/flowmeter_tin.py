"""Flowmeter vs inlet water temperature, both loops: log(Q/n) and log(HP - BP) vs the loop's own Tin.

Exploratory script kept for the records (2026-12-04); see the "Temperature and load" section of
prompts/magnet_hydraulics_indicator_fix.md. Needs plateaus_<housing>.csv from extract.py.

By default plateaus whose flow is not a trusted meter reading are dropped (``common.clean_flow``:
flow-probe repairs, Q/n > 20 % off the assembly median); ``--raw`` keeps them.

Result with day groups (within-day variation only), psi flat in all four: Q/n -0.16 %/K of TinH (M9
insert), -0.22 (M10 insert), -0.15 %/K of TinB (M9 Bitters), -0.06 (M10 Bitters; +0.08 with psi +0.17
in --raw, where faulty plateaus dominate) -> the meter reading, not the flow; beta per flowmeter.

Usage::

    python benchmarks/hydraulic_temperature/flowmeter_tin.py M9
    python benchmarks/hydraulic_temperature/flowmeter_tin.py M10
    python benchmarks/hydraulic_temperature/flowmeter_tin.py M10 --raw
"""

import argparse

import numpy as np
import pandas as pd

from common import clean_flow, fit, loop_plateaus, plateaus_file, responses


def main() -> None:
    """Print, per loop and group level, the Tin (and Tin + teb) coefficients of Q/n and psi."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("housing", nargs="?", default="M9")
    ap.add_argument("--raw", action="store_true", help="keep plateaus with flow-probe faults (no clean_flow)")
    args = ap.parse_args()
    H = args.housing
    raw = pd.read_csv(plateaus_file(H))
    for loop in ("H", "B"):
        d = loop_plateaus(raw, loop)
        if not args.raw:
            d, dropped = clean_flow(d)
            print(f"   flow-probe check: dropped {dropped['repaired']} plateaus with repaired samples, "
                  f"{dropped['off_median']} with Q/n > 20 % off the assembly median")
        print(f"== {H} loop {loop}: {len(d)} plateaus, {d.assembly.nunique()} assemblies, Tin 5-95 % "
              f"{d.Tin.quantile(.05):.1f}-{d.Tin.quantile(.95):.1f} °C, within-day Tin ptp median "
              f"{d.groupby('day').Tin.agg(np.ptp).median():.1f} K")
        for group in ("assembly", "month", "day"):
            out = []
            for name, y in responses(d).items():
                for xs in (["Tin"], ["Tin", "teb"]):
                    co, _ = fit(d, y, xs, group)
                    out.append(f"{name} " + " ".join(f"{x} {v:+.3f}±{e:.3f}" for x, (v, e) in co.items()))
            print(f"  groups {group:8s} | " + " | ".join(out))


if __name__ == "__main__":
    main()
