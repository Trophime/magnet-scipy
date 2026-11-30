"""Validate the element inductance matrix and R tables on measured voltage taps.

For each voltage tap k of M9_A230801_00 (7 insert helix pairs, 2 Bitters):

    U_k(t) = R_k(I, Tin)·I + M[k, H]·dI_H/dt + M[k, B]·dI_B/dt

- ``M[k, c]`` is the paired magnettools matrix (``*_inductances_pairs.csv``)
  summed over the labels of circuit c (H = insert pairs, B = Bitters);
- ``R_k(I, Tin)`` comes from the FE element tables ``R_14Helices.csv`` and
  ``R_M9Bitters_18MW.csv`` (steady state, inlet water temperature ``Tw_input``).

Three checks against a pigbrother Archive file (120 Hz):

1. wiring: Σ insert taps = ``ALL internes``, Σ Bitter taps = ``ALL externes``;
2. resistive part, on steady plateaus: measured U_k vs R_k(I, Tin)·I;
3. inductive part, at each change of ramp rate: U_k = a + b·τ + c·τ² +
   α_k·(M[k, H]·dI_H/dt + M[k, B]·dI_B/dt), fitted over all corners.
   α_k = 1 when the matrix row of tap k is right. With the matrix fixed there
   is one coefficient per tap, so the L_H/M collinearity of the circuit-level
   identification (``identify_inductances_archive.py``) does not arise.

Tap ↔ element mapping (checked on a 26 kA plateau of run 231017, tap shares
vs table shares): Interne1…7 = H1H2…H13H14 (from the bore outwards),
Externe1 = B1 = Bi (``M9_newBi08``), Externe2 = B2 = Be (``M9Be``). Note that
``R_M9Bitters_18MW.csv`` lists Be first: the mapping is by name.

Results (2026-11-24, runs 231017-1224 and 240405-1524, lag 125 ms):

- wiring: exact (max |Σ taps − ALL| ≈ 6e-5 V);
- inductive: α = 0.99–1.08 for Bi, Be and H13H14, reproducible between the
  two runs. For the inner pairs α grows as their predicted signal shrinks
  (H11H12 1.07–1.09 … H1H2 3.1–3.2). Expressed as an extra inductance, it
  is roughly the same for each inner tap (≈ 50–90 µH), not proportional to
  the matrix row: this looks like flux picked up by the tap wiring rather
  than an error of the matrix. Its sum (≈ 0.45 mH) matches the excess of the
  measured circuit-level L_H over the computed 2.32 mH;
- resistive (run 231017, 12 plateaus): +1.7 to +5 % for H1H2…H11H12, −3 %
  for both Bitters, −14 % for H13H14 (in this assembly H14 is an HL-31 helix,
  H14072201; the FE table may describe another one: to check). Run 240405
  has no 120 s steady plateau.

Time bases: the Tin CSVs of the campaign directories use the record window
start as t = 0; the Archive file starts within a few seconds of it, which
is negligible for Tin (it drifts by a few K over the run).

Requires ``nptdms``, ``numpy``, ``pandas``, ``scipy`` and, for ``--plot``,
``matplotlib`` (e.g. the magnetdb-duckdb-demo venv). Archive files:
``~/LNCMIG-Data/records/pbsurv/M9/Fichiers_Archive``.

Example
-------
::

    ../magnetdb-duckdb-demo/.venv/bin/python examples/validate_voltage_taps.py \\
        ~/LNCMIG-Data/records/pbsurv/M9/Fichiers_Archive/M9_Archive_231017-1224.tdms \\
        --tin-h examples/M9_M23072801_C0_anchors/231017-122455_Tin_GR1.csv \\
        --tin-b examples/M9_M23072801_C0_anchors/231017-122455_Tin_GR2.csv \\
        --plot taps_231017.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from nptdms import TdmsFile
from scipy.signal import savgol_filter

FS = 120.0  # Archive sampling rate [Hz]
EXAMPLES = Path(__file__).resolve().parent / "M9_M23072801"

# tap channel -> (matrix label, circuit, R table column)
TAPS = {
    "Interne1": ("H1H2", "H", "R_H1H2[ohm]"),
    "Interne2": ("H3H4", "H", "R_H3H4[ohm]"),
    "Interne3": ("H5H6", "H", "R_H5H6[ohm]"),
    "Interne4": ("H7H8", "H", "R_H7H8[ohm]"),
    "Interne5": ("H9H10", "H", "R_H9H10[ohm]"),
    "Interne6": ("H11H12", "H", "R_H11H12[ohm]"),
    "Interne7": ("H13H14", "H", "R_H13H14[ohm]"),
    "Externe1": ("B1", "B", "R_M9_Bi[ohm]"),
    "Externe2": ("B2", "B", "R_M9_Be[ohm]"),
}
SUMS = {"H": "ALL internes", "B": "ALL externes"}


def _channel(tdms: TdmsFile, group: str, name: str) -> np.ndarray:
    """Read a channel, accepting spaces or underscores in its name."""
    names = [c.name for c in tdms[group].channels()]
    return tdms[group][name if name in names else name.replace(" ", "_")][:]


def circuit_coupling(matrix_csv: Path) -> pd.DataFrame:
    """Sum the element matrix over the labels of each circuit.

    Parameters
    ----------
    matrix_csv : Path
        Paired magnettools matrix [H], labels ``H1H2…``, ``B1``, ``B2``.

    Returns
    -------
    pandas.DataFrame
        ``M[k, c]`` [H], one row per element label, columns ``H`` and ``B``.
    """
    m = pd.read_csv(matrix_csv, index_col=0)
    if list(m.index) != list(m.columns):
        raise ValueError(f"{matrix_csv}: row and column labels differ")
    groups = {c: [lab for lab in m.columns if lab.startswith(c)] for c in ("H", "B")}
    return pd.DataFrame({c: m[labels].sum(axis=1) for c, labels in groups.items()})


class ElementResistance:
    """R_k(I, Tw_input) [ohm] from an FE element table (linear in I, then in Tw_input)."""

    def __init__(self, table: pd.DataFrame, column: str):
        self.temps = np.sort(table["Tw_input[C]"].unique())
        self.curves = []
        for temp in self.temps:
            sub = table[table["Tw_input[C]"] == temp].sort_values("I[A]")
            self.curves.append((sub["I[A]"].to_numpy(), sub[column].to_numpy()))

    def __call__(self, current: np.ndarray, tin: np.ndarray) -> np.ndarray:
        """Evaluate R [ohm] at current [A] and inlet temperature [°C] (clamped to the table)."""
        i = np.abs(np.asarray(current, dtype=float))
        t = np.clip(np.asarray(tin, dtype=float), self.temps[0], self.temps[-1])
        per_t = np.array([np.interp(i, x, y) for x, y in self.curves])  # (n_temps, n)
        k = np.clip(np.searchsorted(self.temps, t) - 1, 0, len(self.temps) - 2)
        t0, t1 = self.temps[k], self.temps[k + 1]
        w = (t - t0) / (t1 - t0)
        cols = np.arange(per_t.shape[1])
        return (1 - w) * per_t[k, cols] + w * per_t[k + 1, cols]


def _tin(path: Path | None, default: float, t: np.ndarray) -> np.ndarray:
    """Inlet temperature [°C] on the time grid t [s], from a time,temperature CSV."""
    if path is None:
        return np.full_like(t, default)
    d = pd.read_csv(path)
    return np.interp(t, d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy())


def plateaus(i_h: np.ndarray, i_b: np.ndarray, hold: float, keep: float, flat: float) -> list[slice]:
    """Steady stretches: both currents within ±flat [A] for hold [s]; keep the last keep [s]."""
    n_hold, n_keep, step = int(hold * FS), int(keep * FS), int(FS)
    out, s = [], 0
    while s + n_hold <= len(i_h):
        a, b = i_h[s:s + n_hold], i_b[s:s + n_hold]
        if np.ptp(a) < 2 * flat and np.ptp(b) < 2 * flat and max(a.mean(), b.mean()) > 1000:
            out.append(slice(s + n_hold - n_keep, s + n_hold))
            s += n_hold
        else:
            s += step
    return out


def change_points(di_h: np.ndarray, di_b: np.ndarray, threshold: float, window: float) -> list[int]:
    """Sample indices where the 1 s mean ramp rate of either circuit changes by > threshold [A/s]."""
    k = int(FS)
    kernel = np.ones(k) / k
    s_h, s_b = np.convolve(di_h, kernel, "same"), np.convolve(di_b, kernel, "same")
    jump = np.maximum(np.abs(s_h[k:] - s_h[:-k]), np.abs(s_b[k:] - s_b[:-k]))
    points, last = [], -(10**9)
    for i in np.where(jump > threshold)[0]:
        if i - last > 2 * window * FS:
            lo, hi = max(i - k, 0), min(i + k, len(jump) - 1)
            points.append(lo + int(np.argmax(jump[lo:hi])) + k // 2)
            last = i
    return points


def fit_gain(u: np.ndarray, u_pred: np.ndarray, points: list[int], window: float) -> tuple[float, float, int]:
    """Fit U = a + b·τ + c·τ² + α·u_pred over all corner windows.

    Parameters
    ----------
    u : numpy.ndarray
        Measured tap voltage [V].
    u_pred : numpy.ndarray
        Predicted inductive voltage of the tap [V].
    points : list of int
        Change points (sample indices).
    window : float
        Half window [s].

    Returns
    -------
    tuple
        ``(alpha, standard error, number of windows)``.
    """
    half = int(window * FS)
    blocks = [np.arange(c - half, c + half + 1, 4) for c in points if c - half >= 0 and c + half < len(u)]
    rows = sum(len(b) for b in blocks)
    a = np.zeros((rows, 1 + 3 * len(blocks)))
    y = np.zeros(rows)
    r = 0
    for k, idx in enumerate(blocks):
        tau = (idx - idx.mean()) / FS
        sl = slice(r, r + len(idx))
        a[sl, 0] = u_pred[idx]
        a[sl, 1 + 3 * k], a[sl, 2 + 3 * k], a[sl, 3 + 3 * k] = 1.0, tau, tau**2
        y[sl] = u[idx]
        r += len(idx)
    x, *_ = np.linalg.lstsq(a, y, rcond=None)
    res = y - a @ x
    cov = np.linalg.pinv(a.T @ a) * (res @ res) / max(rows - a.shape[1], 1)
    return float(x[0]), float(np.sqrt(cov[0, 0])), len(blocks)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path, help="pigbrother Archive .tdms file (120 Hz)")
    parser.add_argument("--matrix", type=Path, default=EXAMPLES / "M9_A230801_00_inductances_pairs.csv")
    parser.add_argument("--r-insert", type=Path, default=EXAMPLES / "R_14Helices.csv")
    parser.add_argument("--r-bitters", type=Path, default=EXAMPLES / "R_M9Bitters_18MW.csv")
    parser.add_argument("--tin-h", type=Path, help="insert inlet temperature CSV (time [s], T [°C])")
    parser.add_argument("--tin-b", type=Path, help="Bitters inlet temperature CSV (time [s], T [°C])")
    parser.add_argument("--tin", type=float, default=14.0, help="inlet temperature [°C] without CSV")
    parser.add_argument("--lag", type=float, default=0.125, help="current delay vs voltage [s]")
    parser.add_argument("--window", type=float, default=3.0, help="half window around a corner [s]")
    parser.add_argument("--threshold", type=float, default=20.0, help="min ramp-rate change [A/s]")
    parser.add_argument("--plot", type=Path, help="save a summary figure (PNG)")
    args = parser.parse_args(argv)

    coupling = circuit_coupling(args.matrix)
    tables = {"H": pd.read_csv(args.r_insert), "B": pd.read_csv(args.r_bitters)}
    resist = {tap: ElementResistance(tables[c], col) for tap, (_lab, c, col) in TAPS.items()}

    with TdmsFile.open(args.archive) as tdms:
        cur = {"H": _channel(tdms, "Courants_Alimentations", "Courant GR1"),
               "B": _channel(tdms, "Courants_Alimentations", "Courant GR2")}
        volt = {name: _channel(tdms, "Tensions_Aimant", name) for name in list(TAPS) + list(SUMS.values())}
    n = min(len(v) for v in list(cur.values()) + list(volt.values()))
    cur = {c: v[:n] for c, v in cur.items()}
    volt = {k: v[:n] for k, v in volt.items()}
    t = np.arange(n) / FS
    tin = {"H": _tin(args.tin_h, args.tin, t), "B": _tin(args.tin_b, args.tin, t)}
    lag = int(round(args.lag * FS))
    deriv = {c: np.roll(savgol_filter(v, 31, 3, deriv=1) * FS, lag) for c, v in cur.items()}

    print(f"== {args.archive.name}: {n / FS:.0f} s, I_H max {cur['H'].max():.0f} A, I_B max {cur['B'].max():.0f} A")
    print(f"   matrix {args.matrix.name}: M[k, circuit] [H] = row sums over the circuit labels")

    # 1. wiring
    for c, name in SUMS.items():
        taps = [tap for tap, (_l, cc, _r) in TAPS.items() if cc == c]
        diff = np.max(np.abs(sum(volt[tap] for tap in taps) - volt[name]))
        print(f"   1. Σ {'+'.join(taps)} − {name}: max |Δ| = {diff:.3e} V")

    # 2. resistive part on plateaus
    plats = plateaus(cur["H"], cur["B"], hold=120.0, keep=30.0, flat=15.0)
    print(f"   2. resistive part, {len(plats)} plateaus (120 s steady, last 30 s): "
          "measured U_k vs R_k(I, Tin)·I")
    rows = []
    for tap, (label, c, _col) in TAPS.items():
        errs = []
        for sl in plats:
            i_mean = cur[c][sl].mean()
            if i_mean < 1000:
                continue
            u_r = resist[tap](cur[c][sl], tin[c][sl]) * cur[c][sl]
            errs.append(volt[tap][sl].mean() / u_r.mean() - 1)
        rows.append((tap, label, np.mean(errs) if errs else np.nan, np.std(errs) if errs else np.nan, len(errs)))
        print(f"      {tap:9s} {label:7s} U/(R·I) − 1 = {rows[-1][2]:+7.2%} ± {rows[-1][3]:.2%} ({len(errs)} plateaus)")

    # 3. inductive part at the corners
    points = change_points(deriv["H"], deriv["B"], args.threshold, args.window)
    print(f"   3. inductive part, {len(points)} corners, lag {args.lag * 1e3:.0f} ms: "
          "U_k = quadratic + α·(M[k,H]·dI_H/dt + M[k,B]·dI_B/dt)")
    gains = []
    for tap, (label, _c, _col) in TAPS.items():
        u_pred = coupling.loc[label, "H"] * deriv["H"] + coupling.loc[label, "B"] * deriv["B"]
        alpha, err, nw = fit_gain(volt[tap], u_pred, points, args.window)
        step = np.percentile(np.abs(u_pred), 99)
        gains.append((tap, label, alpha, err))
        print(f"      {tap:9s} {label:7s} M[k,H] = {coupling.loc[label, 'H']:.3e}, M[k,B] = "
              f"{coupling.loc[label, 'B']:.3e} H, |U_L| ≲ {step:.2f} V: α = {alpha:.3f} ± {err:.3f}")

    if args.plot:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        x = np.arange(len(TAPS))
        labels = [f"{tap}\n{lab}" for tap, (lab, _c, _r) in TAPS.items()]
        ax1.bar(x, [100 * r[2] for r in rows], yerr=[100 * r[3] for r in rows], color="C0")
        ax1.axhline(0, color="k", lw=0.8)
        ax1.set_xticks(x, labels, fontsize=8)
        ax1.set_ylabel("U / (R·I) − 1 [%]")
        ax1.set_title("Resistive part (plateaus)")
        ax2.errorbar(x, [g[2] for g in gains], yerr=[g[3] for g in gains], fmt="o", color="C1")
        ax2.axhline(1, color="k", lw=0.8)
        ax2.set_xticks(x, labels, fontsize=8)
        ax2.set_ylabel("α (1 = matrix row confirmed)")
        ax2.set_title("Inductive part (ramp corners)")
        fig.suptitle(f"{args.archive.name}: voltage taps vs element R tables and inductance matrix")
        fig.savefig(args.plot, dpi=120)
        print(f"   figure: {args.plot}")


if __name__ == "__main__":
    main()
