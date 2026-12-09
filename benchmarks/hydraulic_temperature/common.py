"""Paths, plateau selection and the fixed-effect fit shared by the hydraulic temperature/load scripts."""

from pathlib import Path

import numpy as np
import pandas as pd

PUPITRE = Path.home() / "LNCMIG-Data/records/srv-data-install"
REPO = Path(__file__).resolve().parents[2]
PLATEAUS = REPO / "examples" / "magnet_hydraulics"  # <magnet>/<magnet>_plateaus.csv from magnet_hydraulics.py
OUT = REPO / "benchmarks" / "results" / "hydraulic_temperature"
N_MIN = 2000.0  # [rpm] smallest pump speed used in the fits


def plateaus_file(housing: str) -> Path:
    """Return the extracted plateau table of one housing.

    Parameters
    ----------
    housing : str
        Housing name, e.g. ``"M9"``.

    Returns
    -------
    :class:`~pathlib.Path`
        ``benchmarks/results/hydraulic_temperature/plateaus_<housing>.csv``
        written by ``extract.py``.
    """
    return OUT / f"plateaus_{housing}.csv"


def loop_plateaus(d: pd.DataFrame, loop: str, min_per_assembly: int = 30) -> pd.DataFrame:
    """Select the plateaus usable for one loop and add the derived columns.

    Parameters
    ----------
    d : :class:`~pandas.DataFrame`
        Plateau table from ``extract.py``.
    loop : str
        ``"H"`` (insert) or ``"B"`` (Bitters).
    min_per_assembly : int
        Assemblies with fewer plateaus are dropped.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Plateaus with ``Rpm<loop> >= N_MIN``, ``HP<loop> - BP > 0.5`` [bar],
        ``Flow<loop> > 10`` [l/s], plus ``date``, ``month`` and ``day``
        (assembly × period labels), ``Tin`` [°C], ``approach = Tin - teb``
        [K], ``heat`` (heating along the magnet [K]) and the speed terms.
    """
    other = "B" if loop == "H" else "H"
    d = d[(d[f"Rpm{loop}"] >= N_MIN) & (d[f"HP{loop}"] - d.BP > 0.5) & (d[f"Flow{loop}"] > 10)].copy()
    d["Tin"] = d[f"Tin{loop}"]
    d["approach"] = d.Tin - d.teb
    d["heat"] = d[f"U{loop}"] * d[f"I{loop}"] / (4.18e6 * d[f"Flow{loop}"] * 1e-3)
    d = d.dropna(subset=["Tin", "teb", "heat"])
    d = d[d.assembly.map(d.assembly.value_counts()) >= min_per_assembly].copy()
    d["date"] = pd.to_datetime(d.file.str[:10], format="%Y.%m.%d")
    d["month"] = d.assembly + "_" + d.date.dt.to_period("M").astype(str)
    d["day"] = d.assembly + "_" + d.date.dt.strftime("%Y%m%d")
    lr = np.log(d[f"Rpm{loop}"] / 2500)
    d["lr"], d["lr2"], d["lr3"] = lr, lr ** 2, lr ** 3
    d["ratio2"] = (d[f"Rpm{other}"] / d[f"Rpm{loop}"]) ** 2
    d.attrs["loop"] = loop
    return d


def clean_flow(d: pd.DataFrame, k_tol: float = 0.2) -> tuple[pd.DataFrame, dict]:
    """Drop the plateaus whose loop flow is not a trusted meter reading.

    Same rule as ``examples/magnet_hydraulics.py``: plateaus with any sample
    flagged as repaired by :func:`~magnet_scipy.flow_probe.check_flow_probe`,
    then plateaus whose ``Q/n`` is off the assembly median by more than
    *k_tol* (undetected flow sensor faults).

    Parameters
    ----------
    d : :class:`~pandas.DataFrame`
        Plateaus from :func:`loop_plateaus`, with ``Flow<loop>_repaired``.
    k_tol : float
        Allowed relative deviation of ``Q/n`` from the assembly median.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Kept plateaus (attributes preserved).
    dict
        Counts: ``repaired`` and ``off_median`` plateaus dropped.
    """
    loop = d.attrs["loop"]
    rep = d[f"Flow{loop}_repaired"] > 0
    k = d[f"Flow{loop}"] / d[f"Rpm{loop}"]
    med = k[~rep].groupby(d.assembly[~rep]).median().reindex(d.assembly).to_numpy()
    off = ~rep & ((k / med - 1).abs() > k_tol)
    kept = d[~rep & ~off].copy()
    kept = kept[kept.assembly.map(kept.assembly.value_counts()) >= 30].copy()
    kept.attrs = d.attrs
    return kept, {"repaired": int(rep.sum()), "off_median": int(off.sum())}


def responses(d: pd.DataFrame) -> dict[str, pd.Series]:
    """Return the two responses of a loop: ``psi`` = log(HP - BP) and ``Q/n`` = log(Flow / Rpm)."""
    loop = d.attrs["loop"]
    return {"psi": np.log(d[f"HP{loop}"] - d.BP), "Q/n": np.log(d[f"Flow{loop}"] / d[f"Rpm{loop}"])}


def fit(d: pd.DataFrame, y: pd.Series, xs: list[str], group: str = "assembly") -> tuple[dict, float]:
    """Fit ``y = alpha[group] + cubic(log n) + kappa*(n_other/n)^2 + sum beta_k X_k`` by least squares.

    Parameters
    ----------
    d : :class:`~pandas.DataFrame`
        Plateaus from :func:`loop_plateaus`.
    y : :class:`~pandas.Series`
        Response (log), aligned on ``d``.
    xs : list of str
        Columns of ``d`` used as extra regressors.
    group : str
        Fixed-effect column: ``"assembly"``, ``"month"`` or ``"day"``.

    Returns
    -------
    dict
        ``{x: (100*beta, 100*sigma)}``: % of ``y`` per unit of ``x`` and its
        standard error.
    float
        Residual rms (log units).
    """
    X = pd.concat([pd.get_dummies(d[group], dtype=float), d[["lr", "lr2", "lr3", "ratio2"] + xs]], axis=1).to_numpy()
    b, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
    r = y.to_numpy() - X @ b
    cov = (r @ r / (len(r) - np.linalg.matrix_rank(X))) * np.linalg.pinv(X.T @ X)
    k = X.shape[1] - len(xs)
    return {x: (100 * b[k + i], 100 * np.sqrt(cov[k + i, k + i])) for i, x in enumerate(xs)}, float(np.std(r))


def show(co: dict, rms: float) -> str:
    """Format a fit result on one line."""
    return f"rms {100 * rms:.3f} %  " + "  ".join(f"{x} {v:+.3f}±{e:.3f}" for x, (v, e) in co.items())
