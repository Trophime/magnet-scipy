"""Flowmeter vs inlet water temperature, both loops: log(Q/n) and log(HP - BP) vs the loop's own Tin.

Exploratory script kept for the records (2026-12-04); see the "Temperature and load" section of
prompts/magnet_hydraulics_indicator_fix.md. Needs plateaus_<housing>.csv from extract.py.

With day groups (within-day variation only): Q/n -0.16 %/K of TinH (M9 and M10 inserts), -0.15 %/K of
TinB (M9 Bitters), psi flat -> the meter reading, not the flow. M10 Bitters (+0.08 %/K, psi +0.17) is
not usable: no flow-probe repair in extract.py and M10 Flow2 has dropouts.

Usage::

    python benchmarks/hydraulic_temperature/flowmeter_tin.py M9
    python benchmarks/hydraulic_temperature/flowmeter_tin.py M10
"""

import sys

import numpy as np
import pandas as pd

from common import fit, loop_plateaus, plateaus_file, responses

H = sys.argv[1] if len(sys.argv) > 1 else "M9"


def main() -> None:
    """Print, per loop and group level, the Tin (and Tin + teb) coefficients of Q/n and psi."""
    raw = pd.read_csv(plateaus_file(H))
    for loop in ("H", "B"):
        d = loop_plateaus(raw, loop)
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
