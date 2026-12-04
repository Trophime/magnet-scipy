"""Pupitre (1 Hz) clock vs Cirrus: A1 ramp starts in ``Idcct1`` against Cirrus setpoint commands.

Exploratory script kept for the records (2026-12-03); see the "Clocks" section of
prompts/event_root_cause_classification.md. Result on M9 2026-09-19 (23 ramps): ramp start in
pupitre time = Cirrus command - 0.49 s (IQR -0.56 ... -0.44 s), i.e. Cirrus ≈ pupitre label + 0.5 s.
Ramps from 0 A start 4-5 s late (converter start-up, not clock).

Usage::

    python benchmarks/clock_alignment/ramps.py
"""

import numpy as np
import pandas as pd

from common import OUT, PUPITRE, load_pupitre, setpoints

DAY = "2026-09-19"
PUPITRE_FILE = PUPITRE / "M9" / "2026.09.19 - 14:18:49.txt"
WINDOW = ("16:00", "19:54:30")  # local time; the trip at 19:54:40 is left out


def ramp_offsets(cmds: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Fit each A1 up-ramp in the pupitre file and return its start minus the Cirrus command time.

    Parameters
    ----------
    cmds : :class:`~pandas.DataFrame`
        Cirrus A1 setpoints from :func:`common.setpoints` (``utc``).
    p : :class:`~pandas.DataFrame`
        Pupitre data from :func:`common.load_pupitre`: ``timestamp`` (naive
        UTC) and ``Idcct1`` [A].

    Returns
    -------
    :class:`~pandas.DataFrame`
        One row per ramp: command time, step [A], fitted slope [A/s],
        ``ramp_start_minus_cmd_s`` [s] and number of samples on the ramp.
    """
    ref = p.timestamp.min()
    tp = (p.timestamp - ref).dt.total_seconds().to_numpy()  # [s], plain floats
    ip = p.Idcct1.to_numpy(dtype=float)
    rows = []
    for r in cmds.itertuples():
        if r.target - r.prev < 400:
            continue
        tc = (pd.Timestamp(r.utc) - ref).total_seconds()
        near = (tp >= tc - 5) & (tp <= tc + 25)
        i0 = np.median(ip[near & (tp < tc - 1)])  # plateau before
        on = near & (ip > i0 + 40) & (ip < r.target - 40)
        if on.sum() < 4:
            continue
        a, b = np.polyfit(tp[on] - tc, ip[on], 1)
        rows.append({"cmd": r.Date, "step_A": r.target - r.prev, "slope_A_s": a,
                     "ramp_start_minus_cmd_s": (i0 - b) / a, "n": int(on.sum())})
    return pd.DataFrame(rows)


def main() -> None:
    """Run on M9 2026-09-19 and write pupitre_ramps.csv."""
    cmds = setpoints("A1", DAY)
    lo, hi = (pd.Timestamp(f"{DAY} {t}") for t in WINDOW)
    cmds = cmds[cmds.Date.between(lo, hi)]
    d = ramp_offsets(cmds, load_pupitre(PUPITRE_FILE, "M9", ["Idcct1"]))
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "pupitre_ramps.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.round(3).to_string(index=False))
    print(d.ramp_start_minus_cmd_s.describe().round(3).to_string())


if __name__ == "__main__":
    main()
