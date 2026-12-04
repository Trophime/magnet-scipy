"""pigbrother clock vs Cirrus on one day: ``Référence_A1`` ramp starts (Archive 120 Hz, Overview 1 Hz).

Exploratory script kept for the records (2026-12-03); see the "Clocks" section of
prompts/event_root_cause_classification.md. Files loaded with python_magnetrun, whose time is
``wf_start_time + i*dt + wf_start_offset`` (offset 0.5 s for Overview, 1/240 s for Archive files).
Result on M9 2026-09-19: pigbrother time gains +6.24 s/h (0.1735 %) on Cirrus within a file, rms 8 ms
over 23 ramps; offset at file start -5.57 s, Archive and Overview alike (with bare ``i*dt`` the Overview
reads 0.5 s lower: python_magnetrun's Overview offset is exactly that difference).

Usage::

    python benchmarks/clock_alignment/pb_ref.py
"""

import numpy as np
import pandas as pd

from common import OUT, PIGBROTHER, load_pigbrother, setpoints

DAY = "2026-09-19"
FILES = ("Fichiers_Archive/M9_Archive_260919-1418.tdms", "Fichiers_Archive/M9_Archive_260919-1939.tdms",
         "Overview/M9_Overview_260919-1418.tdms", "Overview/M9_Overview_260919-1939.tdms")


def reference(path) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """Return (python_magnetrun ``t`` [s since wf_start_time], Référence_A1 [A], wf_start_time) of one TDMS file."""
    g, t0 = load_pigbrother(path, "M9")
    return g["t"], np.asarray(g["Référence_A1"], dtype=float), t0


def ramp_offsets(path, cmds: pd.DataFrame) -> pd.DataFrame:
    """Fit each up-ramp of ``Référence_A1`` and return its start minus the Cirrus command time.

    Parameters
    ----------
    path : :class:`~pathlib.Path`
        Overview or Archive TDMS file.
    cmds : :class:`~pandas.DataFrame`
        Cirrus A1 setpoints from :func:`common.setpoints` (``utc``, ``target``, ``prev``).

    Returns
    -------
    :class:`~pandas.DataFrame`
        One row per matched ramp: file, command time, slope [A/s], hours since
        the file start and ``pb_ramp_start_minus_cirrus_s`` [s].
    """
    t, y, t0 = reference(path)
    rows = []
    for r in cmds.itertuples():
        tc = (pd.Timestamp(r.utc) - t0).total_seconds()  # command, in seconds since the file start
        if r.target - r.prev < 400 or not (t[0] + 10 < tc < t[-1] - 30):
            continue
        near = (t >= tc - 20) & (t <= tc + 60)
        i0 = np.median(y[near & (t <= tc - 2)])
        on = near & (y > i0 + 0.1 * (r.target - i0)) & (y < i0 + 0.9 * (r.target - i0))
        if on.sum() < 3:
            continue
        a, b = np.polyfit(t[on] - tc, y[on], 1)
        rows.append({"file": path.stem, "cmd_utc": r.utc, "target": r.target, "plateau_before": i0, "slope_A_s": a,
                     "elapsed_h": tc / 3600, "pb_ramp_start_minus_cirrus_s": (i0 - b) / a})
    return pd.DataFrame(rows)


def main() -> None:
    """Run on M9 2026-09-19, fit offset = a + b * elapsed per file, write pigbrother_ramps.csv."""
    cmds = setpoints("A1", DAY)
    d = pd.concat([ramp_offsets(PIGBROTHER / "M9" / f, cmds) for f in FILES], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "pigbrother_ramps.csv", index=False)
    ok = d[d.plateau_before > 100]  # ramps from 0 A start late (converter start-up)
    for f, s in ok.groupby("file"):
        b, a = np.polyfit(s.elapsed_h, s.pb_ramp_start_minus_cirrus_s, 1)
        res = s.pb_ramp_start_minus_cirrus_s - (a + b * s.elapsed_h)
        print(f"{f}: offset at file start {a:+.2f} s, drift {b:+.3f} s/h ({b / 36:.4f} %), "
              f"rms {res.std():.3f} s, n {len(s)}")


if __name__ == "__main__":
    main()
