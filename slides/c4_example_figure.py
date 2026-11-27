"""Figures of one C4 run for the magnet-scipy status deck: voltage per magnet and Tout.

From the saved LSODA run (rtol 1e-6) of the campaign benchmark; nothing is solved again.
Writes, in ``benchmarks/results/campaign/presentation/``:

- ``<case>_voltage.png``: measured vs simulated voltage of the insert and of the
  Bitters, with the residual (simulated - measured) under each;
- ``<case>_tout.png``: measured Tout vs the calorimetric estimate from the
  simulated U·I, after the lag/gain fit of ``plot_campaign_cooling.py``.

Needs python_magnetcooling on the path, e.g.::

    PYTHONPATH=~/github/python_magnetcooling python slides/c4_example_figure.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
import plot_campaign_cooling as pcc  # noqa: E402
import plot_results  # noqa: E402

RESULTS = REPO_ROOT / "benchmarks" / "results" / "campaign"
LABELS = {"M23072801": "Insert (M23072801)", "M9Bitters_18MW": "Bitters (M9Bitters_18MW)"}
FIGSIZE = (8.1, 5.6)  # half a 16:9 slide at dpi 100 [in]


def _hours(t: np.ndarray) -> np.ndarray:
    """Seconds to hours."""
    return np.asarray(t) / 3600.0


def plot_voltage(case: str, inp: dict, out: Path) -> Path:
    """Write the measured vs simulated voltage of each magnet.

    Parameters
    ----------
    case : str
        Case name, e.g. ``"C4_230915-200701"``.
    inp : dict
        Output of :func:`plot_campaign_cooling.case_inputs`.
    out : Path
        Output directory.

    Returns
    -------
    Path
        PNG written.
    """
    circuits = inp["run"]["circuits"]
    fig, axes = plt.subplots(2 * len(circuits), 1, figsize=FIGSIZE, sharex=True,
                             gridspec_kw={"height_ratios": [2, 1] * len(circuits)})
    for n, c in enumerate(circuits):
        ax, ax_e = axes[2 * n], axes[2 * n + 1]
        t, sim, meas = pcc._exp(c, "voltage")
        res = sim - meas
        nrmse = np.sqrt(np.mean(res**2)) / np.max(np.abs(meas))
        ax.plot(_hours(t), meas, color=plot_results.MEAS, lw=1.4, label="measured" if n == 0 else None)
        ax.plot(_hours(t), sim, color=plot_results.SIM, lw=1.0, label="LSODA" if n == 0 else None)
        ax.set_ylabel("U [V]")
        ax.set_title(f"{LABELS.get(c['id'], c['id'])}: RMSE {100 * nrmse:.1f} % of full scale, "
                     f"bias {np.mean(res):+.1f} V", loc="left", fontsize=13)
        ax_e.plot(_hours(t), res, color=plot_results.SIM, lw=0.8)
        ax_e.axhline(0, color=plot_results.AUX, lw=0.8)
        ax_e.set_ylabel("sim − meas [V]", fontsize=11)
        for a in (ax, ax_e):
            plot_results._style(a)
        if n == 0:  # in the idle stretch between the second and third cycles
            ax.legend(loc="lower left", bbox_to_anchor=(0.66, 0.1), fontsize=11, frameon=False)
    axes[-1].set_xlabel("time [h]")
    fig.tight_layout()
    path = out / f"{case}_voltage.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def plot_tout(case: str, inp: dict, out: Path) -> tuple[Path, dict]:
    """Write measured Tout vs the fitted estimate from the simulated U·I.

    Parameters
    ----------
    case : str
        Case name.
    inp : dict
        Output of :func:`plot_campaign_cooling.case_inputs`.
    out : Path
        Output directory.

    Returns
    -------
    tuple of (Path, dict)
        PNG written, and the fit of :func:`plot_campaign_cooling.fit_tout_lag`.
    """
    df = pcc.calorimetric_tout(inp, "simulated")
    fit = pcc.fit_tout_lag(df)
    t = _hours(df["time"])
    fig, (ax, ax_e) = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax.plot(t, df["tout"], color=plot_results.MEAS, lw=1.4, label="Tout measured")
    ax.plot(t, fit["model"], color=plot_results.SIM, lw=1.0, label="Tout from simulated U·I")
    ax.plot(t, df["tin_mix"], color=plot_results.AUX, lw=1.0, ls="--", label="Tin (mixed)")
    ax.set_ylabel("T [°C]")
    ax.set_title(f"Tout: RMSE {fit['rmse_raw']:.2f} K raw, {fit['rmse_fit']:.2f} K with gain "
                 f"k = {fit['k']:.2f}", loc="left", fontsize=13)
    ax.legend(loc="upper left", fontsize=11, frameon=False)
    ax_e.plot(t, fit["model"] - df["tout"], color=plot_results.SIM, lw=0.8)
    ax_e.axhline(0, color=plot_results.AUX, lw=0.8)
    ax_e.set_ylabel("est − meas [K]", fontsize=11)
    ax_e.set_xlabel("time [h]")
    for a in (ax, ax_e):
        plot_results._style(a)
    fig.tight_layout()
    path = out / f"{case}_tout.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path, fit


def main(argv: list[str] | None = None) -> int:
    """Write both figures for one case.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", default="C4_230915-200701")
    args = parser.parse_args(argv)
    plt.rcParams.update({"font.size": 12})
    info = json.loads((RESULTS / "cases.json").read_text())[args.case]
    inp = pcc.case_inputs(args.case, info, RESULTS, "LSODA", 1e-6)
    if inp is None:
        print(f"no LSODA run for {args.case}", file=sys.stderr)
        return 1
    out = RESULTS / "presentation"
    out.mkdir(parents=True, exist_ok=True)
    print(plot_voltage(args.case, inp, out))
    path, fit = plot_tout(args.case, inp, out)
    print(path, {k: round(float(v), 3) for k, v in fit.items() if k != "model"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
