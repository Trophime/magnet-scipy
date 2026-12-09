"""Figures of the weekly findings deck (30 November - 4 December 2026).

Reads the tables written by the ``benchmarks/clock_alignment`` scripts and by
``examples/magnet_hydraulics.py``; no raw record is loaded. Writes, in
``benchmarks/results/weekly_deck/`` (or ``--out``):

- ``clock_drift.png``: pigbrother - Cirrus time within one file, for the longest
  clean file of M9 and of M10;
- ``clock_history.png``: drift within each pigbrother file, 2019-2026;
- ``m9bitters.png``: ΔP and flow of M9Bitters at 2800 rpm, daily medians;
- ``inserts.png``: the same for the inserts M23072801 and M25032101.

Example
-------
::

    python slides/weekly_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
CLOCK = REPO_ROOT / "benchmarks" / "results" / "clock_alignment"
HYDRAULICS = REPO_ROOT / "examples" / "magnet_hydraulics"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#1b1b19", "#4a4f57"
GRID, BAND, SURFACE = "#e4e2da", "#ecebe5", "#fdfdfb"
HOUSINGS = (("M9", BLUE, "o"), ("M10", ORANGE, "s"))
DRIFT = 6.23  # pigbrother drift within a file [s/h]
QUANTITIES = (("dp", "ΔP at 2800 rpm [bar]", BLUE), ("flow", "Flow at 2800 rpm [l/s]", ORANGE))
STYLE = {
    "font.size": 17, "axes.titlesize": 18,
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "Liberation Sans", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
}


def _save(fig: plt.Figure, path: Path) -> None:
    """Write the figure and close it."""
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(path)


def plot_clock_drift(out: Path) -> None:
    """Plot pigbrother - Cirrus against the time since the file start, longest clean file per housing.

    Parameters
    ----------
    out : :class:`~pathlib.Path`
        Output directory.
    """
    ramps, fits = pd.read_csv(CLOCK / "ramps.csv"), pd.read_csv(CLOCK / "fits.csv")
    clean = fits[(fits.n_kept >= 20) & (fits.rms_s < 0.15) & (fits.n_kept / fits.n > 0.9)]
    fig, ax = plt.subplots(figsize=(9.6, 6.4), layout="constrained")
    for housing, color, marker in HOUSINGS:
        fit = clean[clean.housing == housing].sort_values("span_h").iloc[-1]
        s = ramps[ramps.file == fit.file]
        offset = s.offset_s - fit.a_s
        keep = (offset - fit.b_s_per_h * s.elapsed_h).abs() < 0.5  # mismatched ramps
        day = pd.to_datetime(fit.t0).date()
        ax.scatter(s.elapsed_h[keep], offset[keep], s=46, color=color, marker=marker, edgecolor=SURFACE, lw=1, zorder=3,
                   label=f"{housing}, file of {day}")
    end = ax.get_xlim()[1]
    ax.plot([0, end], [0, DRIFT * end], color=INK, lw=1.5, ls="--", zorder=2, label=f"+{DRIFT} s per hour")
    ax.set(xlim=(0, end), ylim=(0, None), xlabel="Time since the start of the file [h]",
           ylabel="pigbrother − Cirrus, start offset removed [s]")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, out / "clock_drift.png")


def plot_clock_history(out: Path) -> None:
    """Plot the drift within each pigbrother file, against the pupitre clock, then Cirrus from 2025.

    Files with at least 10 matched ramps over at least 1 h and a fit rms under 0.3 s.

    Parameters
    ----------
    out : :class:`~pathlib.Path`
        Output directory.
    """
    pupitre = [pd.read_csv(CLOCK / f"pupitre_fits_{p}.csv").rename(columns={"t0_utc": "t0"})
               for p in ("2019-01-01_2023-12-31", "2024-01-01_2024-12-31")]
    fits = pd.concat([*pupitre, pd.read_csv(CLOCK / "fits.csv")])
    fits = fits[(fits.n_kept >= 10) & (fits.span_h >= 1) & (fits.rms_s < 0.3)]
    fig, ax = plt.subplots(figsize=(9.6, 6.4), layout="constrained")
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"), color=BAND, zorder=0, lw=0)
    ax.text(pd.Timestamp("2021-12-10"), 5.5, "2022: pupitre\nclock faults", ha="right", va="top", color=MUTED, fontsize=16)
    for housing, color, marker in HOUSINGS:
        s = fits[fits.housing == housing]
        ax.scatter(pd.to_datetime(s.t0, format="mixed"), s.b_s_per_h, s=30, color=color, marker=marker, alpha=0.75, lw=0,
                   zorder=3, label=housing)
    ax.axhline(DRIFT, color=INK, lw=1.3, ls="--", zorder=2)
    ax.axvline(pd.Timestamp("2025-01-15"), color=MUTED, lw=1)
    ax.text(pd.Timestamp("2025-01-01"), 4.87, "vs pupitre ", ha="right", color=MUTED, fontsize=16)
    ax.text(pd.Timestamp("2025-02-01"), 4.87, " vs Cirrus", color=MUTED, fontsize=16)
    ax.set(ylim=(4.8, 7.4), ylabel="Drift within a file [s/h]")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2)
    _save(fig, out / "clock_history.png")


def load_daily(magnet: str) -> pd.DataFrame:
    """Return the daily medians of ΔP and flow of one magnet at 2800 ± 10 rpm.

    Parameters
    ----------
    magnet : str
        Magnet name, e.g. ``"M9Bitters"``; ``examples/magnet_hydraulics.py`` must have been run for it.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Per assembly and day: ``dp`` [bar] and ``flow`` [l/s] (corrected to
        Tin = 20 °C, plateaus with a repaired flow left out).
    """
    d = pd.read_csv(HYDRAULICS / magnet / f"{magnet}_indicators.csv", parse_dates=["start"])
    d = d[d.rpm.between(2790, 2810)]
    d = d.assign(day=d.start.dt.normalize(), flow=d.flow.where(d.repaired == 0))
    return d.groupby(["assembly", "day"])[["dp", "flow"]].median().reset_index()


def _plot_daily(ax: plt.Axes, d: pd.DataFrame, col: str, color: str, title: str) -> None:
    """Plot one daily quantity, every other assembly shaded."""
    spans = d.groupby("assembly").day.agg(["min", "max"]).sort_values("min")
    for first, last in spans.iloc[1::2].itertuples(index=False):
        ax.axvspan(first, last + pd.Timedelta(days=1), color=BAND, lw=0, zorder=0)
    ax.scatter(d.day, d[col], s=36, color=color, edgecolor=SURFACE, lw=0.6, zorder=3)
    ax.set_title(title, loc="left", color=INK)


def plot_m9bitters(out: Path) -> None:
    """Plot ΔP and flow of M9Bitters at 2800 rpm.

    Parameters
    ----------
    out : :class:`~pathlib.Path`
        Output directory.
    """
    d = load_daily("M9Bitters")
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 7), sharex=True, layout="constrained")
    for ax, (col, label, color), ylim in zip(axes, QUANTITIES, ((16.5, 19.1), (137, 147))):
        _plot_daily(ax, d, col, color, label)
        ax.set_ylim(ylim)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save(fig, out / "m9bitters.png")


def plot_inserts(out: Path) -> None:
    """Plot ΔP and flow of the inserts M23072801 and M25032101 at 2800 rpm.

    Parameters
    ----------
    out : :class:`~pathlib.Path`
        Output directory.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16.64, 4.7), sharey="row", layout="constrained")
    for column, magnet in zip(axes.T, ("M23072801", "M25032101")):
        d = load_daily(magnet)
        for ax, (col, label, color) in zip(column, QUANTITIES):
            _plot_daily(ax, d, col, color, f"{magnet}: {label}")
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes[0, 0].set_ylim(17.3, 21.9)
    axes[1, 0].set_ylim(119, 141)
    _save(fig, out / "inserts.png")


def main() -> None:
    """Write the four figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks" / "results" / "weekly_deck", help="output directory")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    plot_clock_drift(args.out)
    plot_clock_history(args.out)
    plot_m9bitters(args.out)
    plot_inserts(args.out)


if __name__ == "__main__":
    main()
