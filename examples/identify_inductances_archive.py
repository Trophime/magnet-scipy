"""Identify L_H, L_B and M_HB from pigbrother Archive files (120 Hz).

Voltage-step method. Around each change of ramp rate t0 (window ±W s), the
magnet voltage of each circuit is fitted as

    U(t) = a + b·τ + c·τ² + L·dI/dt(t − lag) + M·dI'/dt(t − lag),   τ = t − t0

- a, b, c are fitted per window: they absorb R(T)·I, which is continuous and
  varies slowly across a corner;
- L and M are shared by all the windows of a file;
- dI/dt is a Savitzky–Golay derivative of the measured current;
- the lag between the voltage and current channels is scanned, and the lag
  with the lowest residual is kept (or fixed with ``--lag``).

Two fits are reported per file:

- per circuit: U_H gives (L_H, M), U_B gives (L_B, M) separately;
- joint: both voltages stacked, with one shared M and one lag.

Channels (circuit 1 = insert H, 2 = Bitters B): ``Courant GR1``,
``Courant GR2`` (group ``Courants_Alimentations``), ``ALL internes``,
``ALL externes`` (group ``Tensions_Aimant``). 2024 files use underscores
(``Courant_GR1``, ``ALL_internes``); both spellings are accepted. Archive
values are already in A and V, despite the ``Volts`` unit string.

Limits (M9_A230801_00, 2026-11-24):

- L_B is well determined (1.7–1.95e-2 H over 8 files; magnettools 1.858e-2 H);
- L_H and M are not: both circuits change ramp rate at the same instants, so
  L_H and M are nearly collinear in U_H, and the result moves with the lag
  (0–300 ms). Long-plateau runs (C4) add no inductive information: dI/dt = 0
  on a plateau.

Requires ``nptdms``, ``numpy``, ``scipy`` (e.g. the magnetdb-duckdb-demo
venv). Archive files: ``~/LNCMIG-Data/records/pbsurv/M9/Fichiers_Archive``.

Example
-------
::

    ../magnetdb-duckdb-demo/.venv/bin/python examples/identify_inductances_archive.py \\
        ~/LNCMIG-Data/records/pbsurv/M9/Fichiers_Archive/M9_Archive_231017-1224.tdms \\
        --reference 2.3199e-3 1.8581e-2 2.6920e-3
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nptdms import TdmsFile
from scipy.signal import savgol_filter

FS = 120.0  # Archive sampling rate [Hz]


@dataclass
class Fit:
    """Result of one least-squares fit."""

    values: np.ndarray  # fitted inductances [H]
    errors: np.ndarray  # standard errors [H]
    rms: float  # residual rms [V]
    n_windows: int
    lag: int  # [samples]


def _channel(tdms: TdmsFile, group: str, name: str) -> np.ndarray:
    """Read a channel, accepting spaces or underscores in its name."""
    names = [c.name for c in tdms[group].channels()]
    return tdms[group][name if name in names else name.replace(" ", "_")][:]


def load_archive(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the insert and Bitters currents and voltages of an Archive file.

    Parameters
    ----------
    path : Path
        Pigbrother Archive ``.tdms`` file (120 Hz).

    Returns
    -------
    tuple of numpy.ndarray
        ``(I_H, I_B, U_H, U_B)`` in [A] and [V], cut to a common length.
    """
    with TdmsFile.open(path) as tdms:
        i_h = _channel(tdms, "Courants_Alimentations", "Courant GR1")
        i_b = _channel(tdms, "Courants_Alimentations", "Courant GR2")
        u_h = _channel(tdms, "Tensions_Aimant", "ALL internes")
        u_b = _channel(tdms, "Tensions_Aimant", "ALL externes")
    n = min(map(len, (i_h, i_b, u_h, u_b)))
    return i_h[:n], i_b[:n], u_h[:n], u_b[:n]


def change_points(di_h: np.ndarray, di_b: np.ndarray, threshold: float, window: float) -> list[int]:
    """Find the changes of ramp rate of either circuit.

    Parameters
    ----------
    di_h, di_b : numpy.ndarray
        Current derivatives of the insert and the Bitters [A/s].
    threshold : float
        Minimum change of the 1 s mean ramp rate over 1 s [A/s].
    window : float
        Half window of the fit [s]; change points closer than two windows are merged.

    Returns
    -------
    list of int
        Sample indices of the change points.
    """
    k = int(FS)
    kernel = np.ones(k) / k
    s_h = np.convolve(di_h, kernel, mode="same")
    s_b = np.convolve(di_b, kernel, mode="same")
    jump = np.maximum(np.abs(s_h[k:] - s_h[:-k]), np.abs(s_b[k:] - s_b[:-k]))
    candidates = np.where(jump > threshold)[0] + k // 2
    points, last = [], -(10**9)
    for i in candidates:
        if i - last > 2 * window * FS:
            lo, hi = max(i - k // 2 - k, 0), min(i - k // 2 + k, len(jump) - 1)
            points.append(lo + int(np.argmax(jump[lo:hi])) + k // 2)
            last = i
    return points


def _windows(n: int, points: list[int], window: float, lag: int, decimation: int) -> list[np.ndarray]:
    """Sample indices of each fit window that fits in the record."""
    half = int(window * FS)
    return [
        np.arange(c - half, c + half + 1, decimation)
        for c in points
        if c - half - abs(lag) >= 0 and c + half + abs(lag) < n
    ]


def _solve(a: np.ndarray, y: np.ndarray, n_params: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Least squares; returns the first n_params values, their standard errors and the rms."""
    x, *_ = np.linalg.lstsq(a, y, rcond=None)
    res = y - a @ x
    cov = np.linalg.pinv(a.T @ a) * (res @ res) / max(len(y) - a.shape[1], 1)
    return x[:n_params], np.sqrt(np.diag(cov)[:n_params]), float(np.sqrt(np.mean(res**2)))


def fit_circuit(
    u: np.ndarray, di_self: np.ndarray, di_other: np.ndarray, points: list[int],
    lag: int, window: float, decimation: int,
) -> Fit:
    """Fit one circuit voltage: U = poly(τ) + L·dI/dt + M·dI'/dt.

    Parameters
    ----------
    u : numpy.ndarray
        Magnet voltage of the circuit [V].
    di_self, di_other : numpy.ndarray
        Current derivatives of this circuit and of the other one [A/s].
    points : list of int
        Change points (sample indices).
    lag : int
        Current delay relative to the voltage [samples].
    window : float
        Half window [s].
    decimation : int
        Use one sample out of ``decimation`` in each window.

    Returns
    -------
    Fit
        ``values = [L, M]`` [H].
    """
    blocks = _windows(len(u), points, window, lag, decimation)
    rows = sum(len(b) for b in blocks)
    a = np.zeros((rows, 2 + 3 * len(blocks)))
    y = np.zeros(rows)
    r = 0
    for k, idx in enumerate(blocks):
        tau = (idx - idx.mean()) / FS
        sl = slice(r, r + len(idx))
        a[sl, 0], a[sl, 1] = di_self[idx - lag], di_other[idx - lag]
        a[sl, 2 + 3 * k], a[sl, 3 + 3 * k], a[sl, 4 + 3 * k] = 1.0, tau, tau**2
        y[sl] = u[idx]
        r += len(idx)
    values, errors, rms = _solve(a, y, 2)
    return Fit(values, errors, rms, len(blocks), lag)


def fit_joint(
    u_h: np.ndarray, u_b: np.ndarray, di_h: np.ndarray, di_b: np.ndarray, points: list[int],
    lag: int, window: float, decimation: int,
) -> Fit:
    """Fit both voltages with one shared mutual inductance.

    U_H = poly_H(τ) + L_H·dI_H/dt + M·dI_B/dt and
    U_B = poly_B(τ) + L_B·dI_B/dt + M·dI_H/dt, stacked.

    Parameters
    ----------
    u_h, u_b : numpy.ndarray
        Insert and Bitters voltages [V].
    di_h, di_b : numpy.ndarray
        Insert and Bitters current derivatives [A/s].
    points, lag, window, decimation
        As in :func:`fit_circuit`.

    Returns
    -------
    Fit
        ``values = [L_H, L_B, M]`` [H].
    """
    blocks = _windows(len(u_h), points, window, lag, decimation)
    m = sum(len(b) for b in blocks)
    a = np.zeros((2 * m, 3 + 6 * len(blocks)))
    y = np.zeros(2 * m)
    r = 0
    for k, idx in enumerate(blocks):
        tau = (idx - idx.mean()) / FS
        for c, (u, d_self, d_other) in enumerate(((u_h, di_h, di_b), (u_b, di_b, di_h))):
            sl = slice(r + c * m, r + c * m + len(idx))
            a[sl, c], a[sl, 2] = d_self[idx - lag], d_other[idx - lag]
            base = 3 + 6 * k + 3 * c
            a[sl, base], a[sl, base + 1], a[sl, base + 2] = 1.0, tau, tau**2
            y[sl] = u[idx]
        r += len(idx)
    values, errors, rms = _solve(a, y, 3)
    return Fit(values, errors, rms, len(blocks), lag)


def _best(fits: list[Fit]) -> Fit:
    """Fit with the lowest residual."""
    return min(fits, key=lambda f: f.rms)


def _fmt(value: float, ref: float | None) -> str:
    """Value [H], with its deviation from the reference when given."""
    return f"{value:.4e}" + (f" ({value / ref - 1:+.1%})" if ref else "")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, help="pigbrother Archive .tdms files (120 Hz)")
    parser.add_argument("--window", type=float, default=3.0, help="half window around a change point [s]")
    parser.add_argument("--threshold", type=float, default=20.0, help="min ramp-rate change [A/s]")
    parser.add_argument("--savgol", type=int, default=31, help="Savitzky-Golay window [samples]")
    parser.add_argument("--decimation", type=int, default=4, help="samples kept per window: one out of N")
    parser.add_argument("--lag-max", type=float, default=0.5, help="lag scan range ±[s]")
    parser.add_argument("--lag-step", type=float, default=0.05, help="lag scan step [s]")
    parser.add_argument("--lag", type=float, default=None, help="fixed lag [s] instead of the scan")
    parser.add_argument("--reference", type=float, nargs=3, metavar=("L_H", "L_B", "M"),
                        help="reference values [H], e.g. magnettools, to print the deviations")
    args = parser.parse_args(argv)

    if args.lag is not None:
        lags = [int(round(args.lag * FS))]
    else:
        n, step = int(round(args.lag_max * FS)), max(int(round(args.lag_step * FS)), 1)
        lags = list(range(-n, n + 1, step))
    ref_h, ref_b, ref_m = args.reference if args.reference else (None, None, None)

    for path in args.files:
        i_h, i_b, u_h, u_b = load_archive(path)
        di_h = savgol_filter(i_h, args.savgol, 3, deriv=1) * FS
        di_b = savgol_filter(i_b, args.savgol, 3, deriv=1) * FS
        points = change_points(di_h, di_b, args.threshold, args.window)
        print(f"== {path.name}: {len(i_h) / FS:.0f} s, {len(points)} change points, "
              f"I_H max {i_h.max():.0f} A, I_B max {i_b.max():.0f} A")
        if not points:
            print("   no change of ramp rate: nothing to fit")
            continue

        for label, u, d_self, d_other, ref in (("insert U_H", u_h, di_h, di_b, ref_h),
                                               ("Bitters U_B", u_b, di_b, di_h, ref_b)):
            f = _best([fit_circuit(u, d_self, d_other, points, lag, args.window, args.decimation)
                       for lag in lags])
            print(f"   {label:12s} lag {f.lag / FS * 1e3:+5.0f} ms, {f.n_windows} windows, rms {f.rms:.3f} V: "
                  f"L = {_fmt(f.values[0], ref)} ± {f.errors[0]:.1e}, "
                  f"M = {_fmt(f.values[1], ref_m)} ± {f.errors[1]:.1e}")

        f = _best([fit_joint(u_h, u_b, di_h, di_b, points, lag, args.window, args.decimation) for lag in lags])
        edge = " (at scan edge)" if len(lags) > 1 and abs(f.lag) == max(abs(lags[0]), abs(lags[-1])) else ""
        print(f"   joint, shared M  lag {f.lag / FS * 1e3:+5.0f} ms{edge}, rms {f.rms:.3f} V: "
              f"L_H = {_fmt(f.values[0], ref_h)} ± {f.errors[0]:.1e}, "
              f"L_B = {_fmt(f.values[1], ref_b)} ± {f.errors[1]:.1e}, "
              f"M = {_fmt(f.values[2], ref_m)} ± {f.errors[2]:.1e}")


if __name__ == "__main__":
    main()
