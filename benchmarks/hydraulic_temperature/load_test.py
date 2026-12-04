"""Bitter-loop load test: does the exchanger-approach effect on psi follow the field, currents, Ptot or load history?

Exploratory script kept for the records (2026-12-04); see the "Temperature and load" section of
prompts/magnet_hydraulics_indicator_fix.md. Needs plateaus_<housing>.csv from extract.py.

Result on M9 (4 327 Bitter plateaus, 13 assemblies): with assembly groups psi +0.55 %/K of approach,
not replaced by Field, IB, IH, Ptot, force terms or load history; the coefficient comes from
M9_A200220_00 (+0.90) and M9_A220118_00 (+0.62) and drops to +0.13 (month groups) and +0.03 ± 0.015 %/K
(day groups): no load term.

Usage::

    python benchmarks/hydraulic_temperature/load_test.py M9
"""

import sys

import numpy as np
import pandas as pd

from common import fit, loop_plateaus, plateaus_file, responses, show

H = sys.argv[1] if len(sys.argv) > 1 else "M9"


def main() -> None:
    """Print the candidate fits, the fits per assembly, by group level and the quarterly medians."""
    d = loop_plateaus(pd.read_csv(plateaus_file(H)), "B")
    d["IBk"], d["IHk"] = d.IB / 1e3, d.IH / 1e3  # [kA]
    d["IB2"], d["IBIH"], d["IH2"] = d.IBk ** 2, d.IBk * d.IHk, d.IHk ** 2
    d["PB"] = d.UB * d.IB / 1e6  # [MW]
    d = d.dropna(subset=["Field", "Ptot", "Tout"])
    Y = responses(d)
    print(f"{H}: {len(d)} Bitter plateaus, {d.assembly.nunique()} assemblies")
    print("ranges (5-95 %):", {c: tuple(np.round(d[c].quantile([.05, .95]).to_numpy(), 2))
                                for c in ("teb", "approach", "heat", "Field", "IBk", "IHk", "Ptot")})
    A = np.column_stack([d.IHk, d.IBk, np.ones(len(d))])
    c, *_ = np.linalg.lstsq(A, d.Field, rcond=None)
    print(f"Field ≈ {c[0]:.3f}·IH + {c[1]:.3f}·IB + {c[2]:.3f} [T, kA], rms {np.std(d.Field - A @ c):.3f} T")
    print("correlation with approach:", d[["teb", "heat", "Field", "IBk", "IHk", "Ptot", "PB_ewm60", "Ptot_ewm60",
                                           "t_run", "TinB", "Tout", "debitbrut"]].corrwith(d.approach).round(2).to_dict())

    T = ["teb", "heat"]
    models = ([T + ["approach"], T + ["Field"], T + ["IBk"], T + ["IHk"], T + ["Ptot"], T + ["IBk", "IHk"],
               T + ["IB2", "IBIH"], T + ["IB2", "IBIH", "IH2"], T + ["PB"]]
              + [T + [f"PB_ewm{t}"] for t in (5, 15, 30, 60, 120)] + [T + [f"Ptot_ewm{t}"] for t in (15, 30, 60, 120)]
              + [T + ["t_run"], ["heat", "TinB"], ["heat", "teb", "TinB"]]
              + [T + ["approach", x] for x in ("Field", "Ptot", "PB_ewm60", "Ptot_ewm60", "t_run", "debitbrut")]
              + [T + ["approach", "IBk", "IHk"], T + ["approach", "IB2", "IBIH"]])
    for name, y in Y.items():
        print(f"\n== {name} (assembly groups): rms without extra terms {100 * fit(d, y, [])[1]:.3f} %")
        for xs in models:
            print("  " + show(*fit(d, y, xs)))

    for group in ("assembly", "month", "day"):
        print(f"\n== groups: {group} ({d[group].nunique()})")
        for name, y in Y.items():
            for xs in (T + ["approach"], T + ["Field"], T + ["Ptot"], T + ["approach", "debitbrut"]):
                print(f"  {name:4s} " + show(*fit(d, y, xs, group)))

    print("\n== psi: approach coefficient per assembly (teb, heat, approach)")
    for a, g in d.groupby("assembly"):
        g = g.copy()
        g.attrs = d.attrs
        co, _ = fit(g, responses(g)["psi"], T + ["approach"])
        print(f"  {a} {g.partners.iloc[0][:40]:40s} n {len(g):5d}  approach {co['approach'][0]:+.2f} %/K  "
              f"range {g.approach.quantile(.05):.1f}-{g.approach.quantile(.95):.1f} K")

    print("\n== quarterly medians, psi residual (speed and other-loop terms removed within the assembly)")
    for a in d.assembly.value_counts().index[:2]:
        g = d[d.assembly == a]
        X = np.column_stack([np.ones(len(g)), g[["lr", "lr2", "lr3", "ratio2"]].to_numpy()])
        y = Y["psi"].loc[g.index].to_numpy()
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        q = g.assign(res=100 * (y - X @ b)).groupby(g.date.dt.to_period("Q"))
        print(a)
        print(q.agg(n=("res", "size"), psi_res=("res", "median"), approach=("approach", "median"),
                    teb=("teb", "median"), Tin=("TinB", "median"), debitbrut=("debitbrut", "median"),
                    Ptot=("Ptot", "median")).round(2).to_string())


if __name__ == "__main__":
    main()
