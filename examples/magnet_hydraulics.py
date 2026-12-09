"""Hydraulic history of one magnet (or one part) from its MagnetDB experiments.

The experiments attached to the magnet (through the assemblies it belongs
to) are read from MagnetDB; with ``--part``, those of every magnet that
holds the part (e.g. the outer Bitter coil ``M9Be``, shared by every M9
Bitter set; the assembly labels then name the set). Their pupitre ``.txt`` files are loaded with
``python_magnetrun``. Only the cooling loop of the magnet is used: the
insert channels (``FlowH``, ``RpmH``, ``HPH``, ``IH``, ``UH``, ``TinH``) or
the Bitter ones (``...B``), chosen from the magnet type and the housing
configuration at the date of each run. ``ΔP = HP - BP``.

Flow-probe faults are detected and filled first, run by run, with
:func:`magnet_scipy.flow_probe.check_flow_probe` (flow checked against the
pump set point and the pump head ``HP - BP``; ``dropout`` = flow 0 while the
head says water flows, ``stuck`` = meter held at a value, ``probe`` = off both
witnesses). Repaired samples take the head witness shifted to the measured
flow at the gap edges.

Steady plateaus: pump speed within ``--tol`` rpm over the previous
``--window`` s (covers the 10-30 s flow lag), at least ``--min-len`` s long,
flow (filled) > 1 l/s; one row per plateau with the medians, the raw flow
and the fraction of repaired samples. A repaired flow comes from the head,
so it would make ``ΔP`` agree with itself: plateaus with any repaired
sample are kept for ``ψ`` (pressure only) but left out of every flow-based
quantity (fits, ``φ``, ``R``, maps). Remaining plateaus whose ``Q/n`` is off
the assembly median by more than ``--k-tol`` are taken as undetected flow
sensor faults, listed and excluded.

Pressure-drop models fitted per assembly (reported, not used downstream
except ``ΔP0``):

- (A) ``ΔP = ΔP0 + R*Q**2``, quadratic law plus an offset;
- (C) ``ΔP = C * Q**m * mu(T_m)**(2-m)``, Reynolds scaling of a friction
  law ``f ∝ Re**(m-2)``, with ``T_m = Tin + U*I/(2*rho*cp*Q)`` the mean
  water temperature in the magnet.

Indicators per plateau (``ΔP0`` of the assembly removed):

- ``φ = Q/n`` [l/s per 1000 rpm], uses the flowmeter;
- ``ψ = (ΔP - ΔP0)/n**2`` [bar per (1000 rpm)**2], pressure taps only;
- ``R = (ΔP - ΔP0)/Q**2`` [bar per (100 l/s)**2], both.

With the pumps unchanged, the direction in which the operating point moves
in the ``(φ, ψ)`` plane tells what changed: magnet resistance (along the
pump curve, ψ up and φ down), pumps (along ``ψ = R φ**2``), flowmeter
(horizontal) or pressure sensors (vertical). ``ψ`` at high speed is the
flowmeter-free indicator of the magnet resistance; its sensitivity to the
inlet temperature is printed next to that of ``φ``.

Indicator fix (prompts/magnet_hydraulics_indicator_fix.md), on the plateaus
at ``n >= --n-min``, per housing:

- flowmeter temperature term: the meters read low as the loop's inlet water
  warms (``ψ`` does not move, so not the flow). ``log(Q/n)`` is fitted on
  ``Tin`` within each assembly × day (speed and other-loop terms included),
  and every flow-based quantity uses ``Q_corr = Q * exp(-β (Tin - 20 °C))``;
- cross-loop model: ``ΔP = c[assembly] + R[assembly] Q**2 + R_c (Q + Q_other)**2``,
  with the shared-section coefficient ``R_c`` fixed per housing and loop
  (:data:`R_C`, fitted housing-wide; ``--r-c`` overrides): within one magnet
  the other loop's flow barely varies, so ``R_c`` is not identifiable there;
- flowmeter-free pair: ``ΔP − R_c ((k̄n + Q_other)**2 − (k̄n)**2) = c'[assembly] + a[assembly] n**2 + g n**3``
  (the loop's own flow enters the small cross term only as the scale ``k̄n``,
  ``k̄`` the assembly median of ``Q/n``; ``g`` per housing absorbs the
  departure from ``n**2``) and ``log(Q_corr/n) = log b[assembly] + speed terms``
  (the speed terms of the within-day flowmeter fit: within a day ``Tin``
  follows the pump speed, so a plain ``Q = b n`` keeps a Tin-like bias);
- indicators, % residuals of these fits: ``pressure`` (``ΔP`` at the same
  ``Q`` and ``Q_other``), ``ΔP(n)`` (no flowmeter) and ``Q(n)`` (flowmeter);
  trends are reported per assembly, never across reassemblies. No viscosity
  and no load term (not supported by the data).

Needs ``python_magnetrun`` and ``duckdb`` (e.g. the magnetdb-duckdb-demo
venv with ``PYTHONPATH=~/github/python_magnetrun``); ``magnet_scipy.flow_probe``
is imported from this repository::

    python examples/magnet_hydraulics.py --magnet M9Bitters
    python examples/magnet_hydraulics.py --part M9Be
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # magnet_scipy from this repository
from magnet_scipy.flow_probe import REPAIRED, check_flow_probe  # noqa: E402

RHO = 1000.0  # [kg/m3]
CP = 4180.0  # [J/kg/K]
T_REF = 20.0  # [°C] reference inlet temperature of the flowmeter correction
# shared-section coefficient R_c [bar per (100 l/s)^2] per (housing, magnet type), fitted housing-wide
# (prompts/magnet_hydraulics_indicator_fix.md): within one magnet the other loop's flow barely varies,
# so R_c cannot be separated from c and R there
R_C = {("M9", "insert"): 0.216, ("M9", "bitters"): 0.072, ("M10", "insert"): 0.092, ("M10", "bitters"): 0.023}
LOCAL_TZ = ZoneInfo("Europe/Paris")
DEFAULT_DB = Path.home() / "github/magnetdb-duckdb-demo/to_duckdb/magnetdb-2026-11-16-m8hybrid.duckdb"
INK, MUTED, GRID, BLUE, BLUE_DARK, ORANGE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0", "#0e3d7e", "#f47230"
# time colour scale: plasma without its pale-yellow end, oldest dark indigo -> newest orange
TIME_CMAP = LinearSegmentedColormap.from_list("time", plt.get_cmap("plasma")(np.linspace(0.0, 0.88, 256)))


def water_viscosity(t_c: np.ndarray | float) -> np.ndarray | float:
    """Return the dynamic viscosity of water (Vogel equation).

    Parameters
    ----------
    t_c : float or :class:`~numpy.ndarray`
        Temperature [°C], valid 0-100 °C.

    Returns
    -------
    float or :class:`~numpy.ndarray`
        Viscosity [Pa.s].
    """
    return 2.414e-5 * 10 ** (247.8 / (np.asarray(t_c) + 133.15))


def magnet_experiments(db: Path, magnet: str) -> pd.DataFrame:
    """Return the experiments attached to a magnet in MagnetDB.

    Parameters
    ----------
    db : :class:`~pathlib.Path`
        MagnetDB DuckDB file.
    magnet : str
        Magnet name, e.g. ``"M9Bitters"``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        One row per experiment: ``file``, ``housing``, ``assembly``,
        ``commissioned``, ``partners`` (other magnets of the assembly) and
        ``type`` (``"insert"`` or ``"bitters"``).

    Raises
    ------
    ValueError
        If the magnet is unknown or has no experiment.
    """
    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(
        """
        select e.file, a.housing, a.name as assembly, a.commissioned_at as commissioned,
               (select string_agg(m2.magnet_name, ', ') from assembly_magnets m2
                 where m2.assembly_name = a.name and m2.magnet_name <> m.magnet_name) as partners,
               mg.type
        from experiments e
        join assemblies a on a.name = e.assembly_name
        join assembly_magnets m on m.assembly_name = a.name
        join magnets mg on mg.name = m.magnet_name
        where m.magnet_name = ?
        order by e.file
        """,
        [magnet],
    ).df()
    if df.empty:
        raise ValueError(f"no experiment attached to magnet {magnet!r} in {db}")
    return df


def part_experiments(db: Path, part: str) -> pd.DataFrame:
    """Return the experiments of every magnet (set) that contains a part.

    A part can belong to several magnets over time, e.g. the outer Bitter
    coil ``M9Be`` in M9Bitters, M9Bitters-newBi08, -newBi09 and -newBi10.

    Parameters
    ----------
    db : :class:`~pathlib.Path`
        MagnetDB DuckDB file.
    part : str
        Part name, e.g. ``"M9Be"``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Same columns as :func:`magnet_experiments`; ``partners`` reads
        ``"<magnet holding the part> | <other magnets of the assembly>"`` so
        the plots show which set the part was in.

    Raises
    ------
    ValueError
        If the part is unknown or has no experiment.
    """
    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(
        """
        select e.file, a.housing, a.name as assembly, a.commissioned_at as commissioned,
               m.magnet_name || ' | ' || coalesce(
                   (select string_agg(m2.magnet_name, ', ') from assembly_magnets m2
                     where m2.assembly_name = a.name and m2.magnet_name <> m.magnet_name), '-') as partners,
               mg.type
        from experiments e
        join assemblies a on a.name = e.assembly_name
        join assembly_magnets m on m.assembly_name = a.name
        join magnet_parts mp on mp.magnet_name = m.magnet_name
        join magnets mg on mg.name = m.magnet_name
        where mp.part_name = ?
        order by e.file
        """,
        [part],
    ).df()
    if df.empty:
        raise ValueError(f"no experiment attached to part {part!r} in {db}")
    return df.drop_duplicates("file")


def side_channels(housing: str, when: datetime, magnet_type: str) -> dict[str, str]:
    """Return the pupitre channels of the magnet's cooling loop.

    Parameters
    ----------
    housing : str
        Housing name, e.g. ``"M9"``.
    when : datetime
        Run start, timezone aware.
    magnet_type : str
        ``"insert"`` or ``"bitters"``.

    Returns
    -------
    dict
        Keys ``rpm``, ``flow``, ``hp``, ``current``, ``voltage``, ``tin``.
    """
    from python_magnetrun.housing_config import get_housing_config

    cfg = get_housing_config(housing).at(when)
    current = "IH" if magnet_type == "insert" else "IB"
    gr = next(g for g in ("gr1", "gr2") if getattr(cfg, f"reference_{g}_current") == current)
    return {
        "rpm": getattr(cfg, f"reference_{gr}_rpm"),
        "flow": getattr(cfg, f"reference_{gr}_flow"),
        "hp": getattr(cfg, f"reference_{gr}_pin"),
        "current": current,
        "voltage": getattr(cfg, f"reference_{gr}_voltage"),
        "tin": "Tin" + current[-1],
    }


def other_channels(housing: str, when: datetime, magnet_type: str) -> dict[str, str] | None:
    """Return the pupitre channels of the other cooling loop, None if the housing has none.

    Parameters
    ----------
    housing : str
        Housing name, e.g. ``"M9"``.
    when : datetime
        Run start, timezone aware.
    magnet_type : str
        Type of the analysed magnet, ``"insert"`` or ``"bitters"``.

    Returns
    -------
    dict or None
        Same keys as :func:`side_channels`, for the other magnet type.
    """
    try:
        return side_channels(housing, when, "bitters" if magnet_type == "insert" else "insert")
    except StopIteration:
        return None


def _column(df, name: str, n: int) -> np.ndarray:
    """Return a column as float array, NaN if missing."""
    return df[name].to_numpy().astype(float) if name in df.columns else np.full(n, np.nan)


def extract_plateaus(job: tuple) -> tuple[list[dict], str | None]:
    """Return the steady plateaus of one pupitre run.

    Parameters
    ----------
    job : tuple
        ``(path, start, channels, other, window, tol, min_len)``: file path,
        local start time, channel maps of the magnet's loop and of the other
        loop (:func:`side_channels`, :func:`other_channels`, may be None),
        window [s], tolerance [rpm], minimum length [s].

    Returns
    -------
    list of dict
        One dict per plateau: medians, with ``flow`` the probe-checked flow
        (faults filled), ``flow_raw`` the recorded one, ``repaired`` the
        fraction of filled samples and ``repair_kind`` their main flag;
        ``bp`` [bar], and the other loop's ``rpm_other`` [rpm] and
        ``flow_other`` [l/s] (probe-checked, faults filled).
    str or None
        Error message when the file cannot be read.
    """
    path, start, ch, other, window, tol, min_len = job
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    from python_magnetrun.MagnetRun import load_mrun

    try:
        df = load_mrun(str(path), housing=path.parent.name).getMData().Data
    except Exception as e:  # noqa: BLE001 - report and skip unreadable files
        return [], f"{path.name}: {type(e).__name__}: {e}"
    n = df.height
    if n < window + min_len:
        return [], None
    rpm, flow, hp, bp = (_column(df, k, n) for k in (ch["rpm"], ch["flow"], ch["hp"], "BP"))
    cur, volt, tin = (_column(df, k, n) for k in (ch["current"], ch["voltage"], ch["tin"]))
    t = _column(df, "t", n)
    if not np.isfinite(t).all():
        t = np.arange(n, dtype=float)
    probe, _ = check_flow_probe(t, flow, rpm, hp, bp)
    used = probe.flow_filled.to_numpy(dtype=float)
    flag = probe.flag.to_numpy()
    repaired = np.isin(flag, REPAIRED)
    rpm_o = flow_o = np.full(n, np.nan)
    if other is not None:
        rpm_o, flow_o, hp_o = (_column(df, k, n) for k in (other["rpm"], other["flow"], other["hp"]))
        if np.isfinite(flow_o).any():
            flow_o = check_flow_probe(t, flow_o, rpm_o, hp_o, bp)[0].flow_filled.to_numpy(dtype=float)
    s = pd.Series(rpm)
    spread = s.rolling(window).max() - s.rolling(window).min()
    steady = np.flatnonzero((spread <= tol).to_numpy() & (rpm > 0) & (used > 1.0))
    rows = []
    for seg in np.split(steady, np.flatnonzero(np.diff(steady) > 1) + 1):
        if seg.size < min_len:
            continue
        kinds = pd.Series(flag[seg][repaired[seg]]).value_counts()
        rows.append(
            {
                "file": path.name,
                "start": start,
                "t0": float(seg[0]),
                "duration": int(seg.size),
                "rpm": np.median(rpm[seg]),
                "flow": np.median(used[seg]),
                "flow_raw": np.median(flow[seg]),
                "repaired": float(repaired[seg].mean()),
                "repair_kind": kinds.index[0] if len(kinds) else "",
                "dp": np.nanmedian(hp[seg] - bp[seg]),
                "bp": np.nanmedian(bp[seg]),
                "rpm_other": np.nanmedian(rpm_o[seg]) if np.isfinite(rpm_o[seg]).any() else np.nan,
                "flow_other": np.nanmedian(flow_o[seg]) if np.isfinite(flow_o[seg]).any() else np.nan,
                "current": np.nanmedian(cur[seg]),
                "power": np.nanmedian(volt[seg] * cur[seg]),
                "tin": np.nanmedian(tin[seg]),
            }
        )
    return rows, None


def load_plateaus(exps: pd.DataFrame, datadir: Path, args: argparse.Namespace, cache: Path) -> pd.DataFrame:
    """Extract (or reload from *cache*) the plateaus of all experiments.

    Parameters
    ----------
    exps : :class:`~pandas.DataFrame`
        Experiments from :func:`magnet_experiments`.
    datadir : :class:`~pathlib.Path`
        Pupitre root directory (files in ``<datadir>/<housing>/``).
    args : :class:`argparse.Namespace`
        Command-line options (``window``, ``tol``, ``min_len``, ``jobs``, ``refresh``).
    cache : :class:`~pathlib.Path`
        CSV cache of the plateaus.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Plateaus with the experiment columns (``housing``, ``assembly``, ...).
    """
    if cache.exists() and not args.refresh:
        d = pd.read_csv(cache, parse_dates=["start", "commissioned"])
        if "flow_other" in d.columns:
            return d
        print(f"{cache.name} predates the other-loop columns: re-extracting")
    jobs, missing = [], []
    for e in exps.itertuples():
        path = datadir / e.housing / e.file
        if not path.exists():
            missing.append(str(path))
            continue
        start = datetime.strptime(e.file[:-4], "%Y.%m.%d - %H:%M:%S")
        when = start.replace(tzinfo=LOCAL_TZ)
        ch = side_channels(e.housing, when, e.type)
        jobs.append((path, start, ch, other_channels(e.housing, when, e.type), args.window, args.tol, args.min_len))
    rows, errors = [], []
    with Pool(args.jobs) as pool:
        for r, err in pool.imap_unordered(extract_plateaus, jobs, chunksize=4):
            rows += r
            if err:
                errors.append(err)
    print(f"{len(jobs)} files read, {len(missing)} missing, {len(errors)} unreadable, {len(rows)} plateaus")
    for msg in (missing + errors)[:10]:
        print("  ", msg)
    d = pd.DataFrame(rows).merge(exps, on="file").sort_values(["start", "t0"])
    d.to_csv(cache, index=False)
    return d


def fit_models(d: pd.DataFrame) -> pd.DataFrame:
    """Fit models (A) and (C) per assembly.

    Parameters
    ----------
    d : :class:`~pandas.DataFrame`
        Plateaus with ``dp`` [bar], ``flow`` [l/s], ``mu`` [Pa.s].

    Returns
    -------
    :class:`~pandas.DataFrame`
        Per assembly: ``dp0`` [bar], ``R`` [bar/(100 l/s)^2] and rms of (A)
        [bar]; exponent ``m`` and rms of (C) [bar]; median ``k``.
    """
    rows = []
    for (h, a), s in d.groupby(["housing", "assembly"], sort=False):
        if len(s) < 10:
            continue
        q = s.flow.to_numpy() / 100
        A = np.column_stack([np.ones(len(s)), q**2])
        (dp0, r), *_ = np.linalg.lstsq(A, s.dp.to_numpy(), rcond=None)
        m, logc = np.polyfit(np.log(s.flow / s.mu), np.log(s.dp / s.mu**2), 1)
        dp_c = np.exp(logc + m * np.log(s.flow / s.mu)) * s.mu**2
        rows.append(
            {
                "housing": h,
                "assembly": a,
                "partners": s.partners.iloc[0],
                "first": s.start.min(),
                "last": s.start.max(),
                "n_plateaus": len(s),
                "dp0 [bar]": dp0,
                "R [bar/(100 l/s)^2]": r,
                "rms A [bar]": np.sqrt(np.mean((s.dp - A @ np.array([dp0, r])) ** 2)),
                "m": m,
                "rms C [bar]": np.sqrt(np.mean((s.dp - dp_c) ** 2)),
                "k [l/s/1000rpm]": np.median(1000 * s.flow / s.rpm),
            }
        )
    return pd.DataFrame(rows)


def temperature_sensitivity(hi: pd.DataFrame) -> dict[str, float]:
    """Return d(φ)/dTin and d(ψ)/dTin [%/K], assembly and speed effects removed.

    Parameters
    ----------
    hi : :class:`~pandas.DataFrame`
        High-speed plateaus with ``phi``, ``psi``, ``tin``, ``rpm``, ``assembly``.

    Returns
    -------
    dict
        ``{"phi": ..., "psi": ...}`` relative slopes [%/K].
    """
    X = np.column_stack([pd.get_dummies(hi.assembly, dtype=float).values, hi.tin, hi.rpm / 1000])
    out = {}
    for y in ("phi", "psi"):
        b, *_ = np.linalg.lstsq(X, hi[y].to_numpy(), rcond=None)
        out[y] = 100 * b[-2] / hi[y].median()
    return out


INDICATORS = {
    "res_pressure": "pressure residual: ΔP at the same Q and Q_other [%]",
    "res_dp_n": "ΔP(n) residual, no flowmeter [%]",
    "res_q_n": "Q(n) residual, flowmeter [%]",
}


def _speed_terms(s: pd.DataFrame) -> np.ndarray:
    """Return the speed regressors: cubic in log(n / 2500 rpm) and (n_other / n)**2."""
    lr = np.log(s.rpm.to_numpy() / 2500)
    return np.column_stack([lr, lr**2, lr**3, (s.rpm_other.clip(lower=0).to_numpy() / s.rpm.to_numpy()) ** 2])


def flowmeter_beta(s: pd.DataFrame) -> tuple[float, float, int, np.ndarray | None]:
    """Fit the flowmeter temperature coefficient from the variation within a day.

    ``log(Q/n) = α[assembly × day] + speed terms + β Tin``, solved by
    demeaning within each assembly × day (only groups with >= 2 plateaus).

    Parameters
    ----------
    s : :class:`~pandas.DataFrame`
        Plateaus of one housing with a measured flow: ``flow`` [l/s],
        ``rpm``, ``rpm_other`` [rpm], ``tin`` [°C], ``assembly``, ``start``.

    Returns
    -------
    float
        β [1/K]; 0 when fewer than 10 groups or no Tin variation within them.
    float
        Standard error of β [1/K], NaN when not determined.
    int
        Number of assembly × day groups used.
    :class:`~numpy.ndarray` or None
        Coefficients of the speed terms (:func:`_speed_terms`) fitted with β,
        None when β is not determined.
    """
    s = s.dropna(subset=["tin", "rpm_other"])
    g = (s.assembly.astype(str) + s.start.dt.strftime("%Y%m%d")).to_numpy()
    keep = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy() >= 2
    s, g = s[keep], g[keep]
    n_groups = len(set(g))
    if n_groups < 10:
        return 0.0, np.nan, n_groups, None
    X = np.column_stack([_speed_terms(s), s.tin.to_numpy()])
    y = np.log(s.flow / s.rpm).to_numpy()
    Xd = X - pd.DataFrame(X).groupby(g).transform("mean").to_numpy()
    yd = y - pd.Series(y).groupby(g).transform("mean").to_numpy()
    if np.std(Xd[:, -1]) < 0.05:
        return 0.0, np.nan, n_groups, None
    b, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    r = yd - Xd @ b
    cov = (r @ r / (len(yd) - n_groups - X.shape[1])) * np.linalg.pinv(Xd.T @ Xd)
    return float(b[-1]), float(np.sqrt(cov[-1, -1])), n_groups, b[:-1]


def _lstsq(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares: coefficients, their standard errors and the fitted values."""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    cov = (r @ r / max(len(y) - np.linalg.matrix_rank(X), 1)) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov)), X @ b


def fit_indicator_models(
    hi: pd.DataFrame, r_c: dict[str, float], q_speed: dict[str, np.ndarray | None]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit the cross-loop and flowmeter-free models per housing and return the residual indicators.

    Per housing (one loop), with the shared-section coefficient ``R_c`` given:

    - pressure: ``ΔP − R_c (Q + Q_other)**2 = c[a] + R[a] Q**2`` on the
      plateaus with a measured flow;
    - flowmeter-free: ``ΔP − R_c ((k̄n + Q_other)**2 − (k̄n)**2) = c'[a] + a[a] n**2 + g n**3``
      on all plateaus (``k̄`` the assembly median of ``Q/n``, a scale only;
      ``g`` shared by the housing's assemblies: ``ΔP`` is not exactly
      quadratic in ``n``), and ``log(Q/n) = log b[a] + speed terms`` on those
      with a measured flow, the speed terms (:func:`_speed_terms`) taken from
      the within-day flowmeter fit when available, so that the residual is
      free of the within-day Tin dependence.

    Parameters
    ----------
    hi : :class:`~pandas.DataFrame`
        Plateaus at ``n >= --n-min``: ``dp`` [bar], ``flow`` (corrected) and
        ``flow_other`` [l/s], ``rpm`` [rpm], ``repaired``, ``housing``,
        ``assembly``.
    r_c : dict
        Housing → ``R_c`` [bar per (100 l/s)^2].
    q_speed : dict
        Housing → speed-term coefficients from :func:`flowmeter_beta`, or
        None to fit them here (at assembly level).

    Returns
    -------
    :class:`~pandas.DataFrame`
        *hi* with ``res_pressure``, ``res_dp_n``, ``res_q_n`` [%]
        (100 × (measured / fitted − 1); NaN where not defined).
    :class:`~pandas.DataFrame`
        Per housing: ``R_c`` used, shape coefficient ``g``, plateau counts.
    :class:`~pandas.DataFrame`
        Per assembly: ``c (cross)``, ``R (cross)`` (pressure model), ``c'``,
        ``a``, ``b``.
    """
    hi = hi.copy()
    for col in INDICATORS:
        hi[col] = np.nan
    houses, assemblies = [], []
    for h, s in hi.groupby("housing"):
        s = s[s.flow_other.notna()]
        if s.empty:
            continue
        rc = r_c.get(h, 0.0)
        A = pd.get_dummies(s.assembly, dtype=float)
        D, k = A.to_numpy(), A.shape[1]
        q, qo, n = s.flow.to_numpy(), s.flow_other.clip(lower=0).to_numpy(), s.rpm.to_numpy()
        dp = s.dp.to_numpy()
        m = (s.repaired == 0).to_numpy()
        houses.append({"housing": h, "R_c [bar/(100 l/s)^2]": rc, "n_plateaus": len(s), "n_measured_flow": int(m.sum())})
        coef = {a: {"housing": h, "assembly": a} for a in A.columns}
        if m.sum() > 2 * k:
            y = dp - rc * ((q + qo) / 100) ** 2
            b, _, fitted = _lstsq(np.column_stack([D, D * ((q / 100) ** 2)[:, None]])[m], y[m])
            pred = fitted + (rc * ((q + qo) / 100) ** 2)[m]
            hi.loc[s.index[m], "res_pressure"] = 100 * (dp[m] / pred - 1)
            for i, a in enumerate(A.columns):
                if D[m, i].sum() > 0:
                    coef[a] |= {"c (cross) [bar]": b[i], "R (cross) [bar/(100 l/s)^2]": b[k + i]}
        kbar = pd.Series(q / n).where(m).groupby(s.assembly.to_numpy()).transform("median").fillna(np.nanmedian(q / n)).to_numpy()
        cross = rc * (((kbar * n + qo) / 100) ** 2 - ((kbar * n) / 100) ** 2)
        b, _, fitted = _lstsq(np.column_stack([D, D * ((n / 1000) ** 2)[:, None], (n / 1000) ** 3]), dp - cross)
        hi.loc[s.index, "res_dp_n"] = 100 * (dp / (fitted + cross) - 1)
        houses[-1]["g [bar/(1000 rpm)^3]"] = b[-1]
        for i, a in enumerate(A.columns):
            coef[a] |= {"c' [bar]": b[i], "a [bar/(1000 rpm)^2]": b[k + i]}
        mq = m & s.rpm_other.notna().to_numpy()
        if mq.any():
            sq = s[mq]
            y = np.log(sq.flow / sq.rpm).to_numpy()
            if q_speed.get(h) is not None:  # speed shape from the within-day flowmeter fit
                y = y - _speed_terms(sq) @ q_speed[h]
                X = D[mq]
            else:
                X = np.column_stack([D[mq], _speed_terms(sq)])
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            hi.loc[sq.index, "res_q_n"] = 100 * (np.exp(y - X @ b) - 1)
            for i, a in enumerate(A.columns):
                if D[mq, i].sum() > 0:
                    coef[a]["b [l/s/1000rpm]"] = 1000 * np.exp(b[i])  # Q/n at 2500 rpm, other loop stopped
        assemblies += list(coef.values())
    return hi, pd.DataFrame(houses), pd.DataFrame(assemblies)


def assembly_trends(hi: pd.DataFrame) -> pd.DataFrame:
    """Return the linear trend of each indicator within each assembly [% per year].

    Parameters
    ----------
    hi : :class:`~pandas.DataFrame`
        Output of :func:`fit_indicator_models`.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Per housing and assembly: ``trend <indicator> [%/yr]``; NaN with
        fewer than 10 values or a span under 30 days.
    """
    rows = []
    for (h, a), s in hi.groupby(["housing", "assembly"], sort=False):
        row = {"housing": h, "assembly": a}
        for col in INDICATORS:
            v = s.dropna(subset=[col])
            span = (v.start.max() - v.start.min()).days if len(v) else 0
            years = (v.start - v.start.min()).dt.total_seconds() / (365.25 * 86400)
            row[f"trend {col} [%/yr]"] = np.polyfit(years, v[col], 1)[0] if len(v) >= 10 and span >= 30 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _assembly_bands(ax, d: pd.DataFrame) -> None:
    """Shade every other assembly."""
    spans = d.groupby("assembly", sort=False).start.agg(["min", "max"])
    for i, (_, r) in enumerate(spans.iterrows()):
        if i % 2:
            ax.axvspan(r["min"], r["max"], color="#f2f2f2", zorder=0, lw=0)


def plot_timeline(d: pd.DataFrame, hi: pd.DataFrame, fits: pd.DataFrame, magnet: str, n_min: float, out: Path) -> None:
    """Plot φ, ψ, R and Tin over time."""
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True, layout="constrained")
    panels = (
        ("phi", "φ = Q/n\n[l/s per 1000 rpm]", f"flowmeter + pumps (Q corrected to Tin = {T_REF:.0f} °C)"),
        ("psi", "ψ = (ΔP−ΔP₀)/n²\n[bar per (1000 rpm)²]", "pressure taps + pumps, no flowmeter: magnet resistance indicator"),
        ("R", "R = (ΔP−ΔP₀)/Q²\n[bar per (100 l/s)²]", "flowmeter + pressure taps"),
        ("tin", "Tin [°C]", "inlet water temperature"),
    )
    for ax, (col, ylab, ttl) in zip(axes, panels):
        _assembly_bands(ax, d)
        ax.scatter(hi.start, hi[col], s=4, lw=0, alpha=0.35, color=BLUE)
        rep = hi[hi.repaired > 0]
        if col == "psi" and len(rep):
            ax.scatter(rep.start, rep.psi, s=8, lw=0, alpha=0.8, color=ORANGE, label=f"flow repaired ({len(rep)} plateaus, ψ only)")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        med = hi.set_index("start")[col].sort_index().rolling("30D", min_periods=10).median()
        ax.plot(med.index, med.values, color=BLUE_DARK, lw=1.5)
        lo_q, hi_q = hi[col].quantile([0.005, 0.995])
        pad = 0.1 * (hi_q - lo_q)
        ax.set(ylabel=ylab, ylim=(lo_q - pad, hi_q + pad))
        ax.set_title(f"{ttl}  (n ≥ {n_min:.0f} rpm)", color=INK, fontsize=9, loc="left")
    for f in fits.itertuples():
        axes[0].annotate(
            f"{f.partners}", (f.first, axes[0].get_ylim()[1]), xytext=(2, -2), textcoords="offset points",
            fontsize=7, color=MUTED, rotation=90, va="top",
        )
    locator = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.suptitle(f"{magnet}: hydraulic history (shaded: assemblies, labels: other magnets; line: 30-day rolling median)", color=INK)
    fig.savefig(out / f"{magnet}_timeline.png", dpi=150)


def plot_indicators(d: pd.DataFrame, hi: pd.DataFrame, magnet: str, n_min: float, out: Path) -> None:
    """Plot the residual indicators and Tin over time, with a 30-day rolling median per assembly.

    Parameters
    ----------
    d : :class:`~pandas.DataFrame`
        All plateaus (for the assembly bands).
    hi : :class:`~pandas.DataFrame`
        Output of :func:`fit_indicator_models`.
    magnet : str
        Magnet or part name, for the title and file name.
    n_min : float
        Speed threshold [rpm], for the titles.
    out : :class:`~pathlib.Path`
        Output directory.
    """
    panels = [(col, lab) for col, lab in INDICATORS.items()] + [("tin", "Tin [°C]")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 11), sharex=True, layout="constrained")
    for ax, (col, ylab) in zip(axes, panels):
        _assembly_bands(ax, d)
        v = hi.dropna(subset=[col])
        if v.empty:
            ax.set(ylabel=ylab)
            continue
        ax.scatter(v.start, v[col], s=4, lw=0, alpha=0.35, color=BLUE)
        rep = v[v.repaired > 0]
        if col == "res_dp_n" and len(rep):
            ax.scatter(rep.start, rep[col], s=8, lw=0, alpha=0.8, color=ORANGE, label=f"flow repaired ({len(rep)} plateaus)")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        for _, s in v.groupby("assembly", sort=False):  # rolling median within each assembly, not across reassemblies
            med = s.set_index("start")[col].sort_index().rolling("30D", min_periods=10).median()
            ax.plot(med.index, med.values, color=BLUE_DARK, lw=1.5)
        lo_q, hi_q = v[col].quantile([0.005, 0.995])
        pad = 0.1 * (hi_q - lo_q)
        ax.set(ylabel=ylab, ylim=(lo_q - pad, hi_q + pad))
        if col in INDICATORS:
            ax.axhline(0, color=MUTED, lw=0.8)
    axes[0].set_title(
        f"residuals of the per-assembly fits, n ≥ {n_min:.0f} rpm (flow corrected to Tin = {T_REF:.0f} °C)",
        color=INK, fontsize=9, loc="left",
    )
    locator = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.suptitle(f"{magnet}: hydraulic indicators (shaded: assemblies; line: 30-day rolling median per assembly)", color=INK)
    fig.savefig(out / f"{magnet}_indicators.png", dpi=150)


def plot_diagnostic(hi: pd.DataFrame, magnet: str, n_min: float, out: Path) -> None:
    """Plot monthly medians in the (φ, ψ) plane with iso-R lines and the four drift directions."""
    mon = hi.set_index("start")[["phi", "psi"]].resample("MS").median().dropna()
    cnt = hi.set_index("start").phi.resample("MS").size()
    mon = mon[cnt.reindex(mon.index) >= 5]
    t = mdates.date2num(mon.index.to_pydatetime())
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    phi_lim = (mon.phi.min() - 0.6, mon.phi.max() + 0.6)
    psi_lim = (mon.psi.min() - 0.04, mon.psi.max() + 0.04)
    x = np.linspace(*phi_lim, 50)
    for r in np.linspace(mon.psi.min() / mon.phi.max() ** 2, mon.psi.max() / mon.phi.min() ** 2, 6):
        ax.plot(x, r * x**2, color=GRID, lw=1, zorder=0)
        ax.annotate(f"R={1e4 * r:.2f}", (x[-1], r * x[-1] ** 2), fontsize=7, color=MUTED, ha="right", va="bottom")
    ax.plot(mon.phi, mon.psi, color="#c8c8c8", lw=0.8, zorder=1)
    sc = ax.scatter(mon.phi, mon.psi, c=t, cmap=TIME_CMAP, s=40, edgecolor="white", lw=1, zorder=2)
    for i in (0, len(mon) - 1):
        ax.annotate(f"{mon.index[i]:%Y-%m}", (mon.phi.iloc[i], mon.psi.iloc[i]), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.ax.yaxis.set_major_locator(mdates.AutoDateLocator())
    cb.ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    cb.outline.set_visible(False)
    ax.text(
        0.02, 0.02,
        "drift directions:\n  magnet R ↑ : along the pump curve (φ ↓, ψ ↑)\n  pump wear : along an iso-R line\n"
        "  flowmeter : horizontal\n  pressure sensors : vertical",
        transform=ax.transAxes, fontsize=8, color=INK, va="bottom",
    )
    ax.set(xlim=phi_lim, ylim=psi_lim, xlabel="φ = Q/n [l/s per 1000 rpm]", ylabel="ψ = (ΔP−ΔP₀)/n² [bar per (1000 rpm)²]")
    ax.set_title(f"{magnet}: monthly medians, n ≥ {n_min:.0f} rpm (gray curves: iso-R, R in bar per (100 l/s)²)", color=INK, fontsize=10)
    fig.savefig(out / f"{magnet}_diagnostic.png", dpi=150)


def plot_maps(d: pd.DataFrame, magnet: str, out: Path) -> None:
    """Plot the operating maps (Q, k, ΔP, ψ, R against speed or flow), coloured by date, newest on top."""
    s = d.sort_values(["start", "t0"])
    c = mdates.date2num(s.start.to_numpy())
    panels = (
        (s.rpm, s.flow, "pump speed n [rpm]", "Q [l/s]", "flow vs speed"),
        (s.rpm, s.phi, "pump speed n [rpm]", "k = Q/n [l/s per 1000 rpm]", "linearity: k vs speed"),
        ((s.rpm / 1000) ** 2, s.dp, "(n / 1000 rpm)²", "ΔP = HP − BP [bar]", "ΔP vs n²"),
        ((s.flow / 100) ** 2, s.dp, "(Q / 100 l/s)²", "ΔP = HP − BP [bar]", "ΔP vs Q²"),
        (s.phi, 1e6 * s.dp / s.rpm**2, "φ = Q/n [l/s per 1000 rpm]", "ΔP/n² [bar per (1000 rpm)²]", "pump curve: ΔP/n² vs Q/n"),
        (s.rpm, s.R, "pump speed n [rpm]", "R = (ΔP−ΔP₀)/Q² [bar per (100 l/s)²]", "R vs speed (speed bias of the indicator)"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), layout="constrained")
    for ax, (x, y, xl, yl, ttl) in zip(axes.flat, panels):
        sc = ax.scatter(x, y, c=c, cmap=TIME_CMAP, s=3, lw=0, alpha=0.6)
        lo, hi = np.nanquantile(y, [0.005, 0.995])
        pad = 0.08 * (hi - lo)
        ax.set(xlabel=xl, ylabel=yl, ylim=(lo - pad, hi + pad))
        ax.set_title(ttl, color=INK, fontsize=9, loc="left")
    k = np.median(d.flow / d.rpm)
    n = np.array([0, d.rpm.max()])
    axes[0, 0].plot(n, k * n, color=ORANGE, lw=1.2, ls="--", label=f"Q = {1000 * k:.1f}·n/1000 (median k)")
    axes[0, 0].set(xlim=(0, None), ylim=(0, None))
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1, 0].set(xlim=(0, None), ylim=(0, None))
    axes[0, 2].set(xlim=(0, None), ylim=(0, None))
    cb = fig.colorbar(sc, ax=axes, pad=0.01, aspect=50)
    cb.solids.set_alpha(1)
    locator = mdates.AutoDateLocator()
    cb.ax.yaxis.set_major_locator(locator)
    cb.ax.yaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    cb.outline.set_visible(False)
    fig.suptitle(f"{magnet}: operating maps, all steady plateaus (colour: date)", color=INK)
    fig.savefig(out / f"{magnet}_maps.png", dpi=150)


def overview_events(db: Path, files: list[str], housings: list[str]) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Return the overview records attached to the given pupitre files, with event counts.

    Parameters
    ----------
    db : :class:`~pathlib.Path`
        MagnetDB DuckDB file.
    files : list of str
        Pupitre file names of the magnet's experiments.
    housings : list of str
        Housings of the magnet's experiments.

    Returns
    -------
    :class:`~pandas.DataFrame`
        One row per overview (records merged into another are skipped):
        ``filename``, ``t0``, ``n_spike`` (spike files), ``n_default``
        (default files) and ``files`` (the experiments it covers).
    :class:`~pandas.Timestamp` or None
        First overview with a spike file in these housings: spike files are
        not recorded before it (None if never).
    """
    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    o = con.execute(
        """
        select filename, t0, len(sources_spike) as n_spike, len(sources_default) as n_default,
               list_intersect(sources_pupitre, ?) as files
        from overview_records
        where merged_into is null and list_has_any(sources_pupitre, ?)
        order by t0
        """,
        [files, files],
    ).df()
    first = con.execute(
        "select min(t0) from overview_records where len(sources_spike) > 0 and list_contains(?, housing)",
        [housings],
    ).fetchone()[0]
    return o, (pd.Timestamp(first) if first is not None else None)


def _stairs_runs(ax, values: np.ndarray, edges: np.ndarray, **kw) -> None:
    """Draw horizontal stairs for each run of finite values, leaving gaps at NaN."""
    ok = np.isfinite(values)
    idx = np.flatnonzero(ok)
    label = kw.pop("label", None)
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if idx.size else []:
        ax.stairs(values[run], edges[run[0] : run[-1] + 2], orientation="horizontal", baseline=None, label=label, **kw)
        label = None


def plot_flow_events(
    d: pd.DataFrame, events: pd.DataFrame, spike_start: pd.Timestamp | None, n_exp: int, magnet: str, out: Path
) -> None:
    """Plot Q vs n coloured by date, with spikes and defaults per month next to the colour bar.

    Parameters
    ----------
    d : :class:`~pandas.DataFrame`
        Plateaus (``start``, ``rpm``, ``flow``, ``file``).
    events : :class:`~pandas.DataFrame`
        Overviews from :func:`overview_events`.
    spike_start : :class:`~pandas.Timestamp` or None
        Start of spike-file recording; spike counts before it are not shown.
    n_exp : int
        Number of experiments attached to the magnet.
    magnet : str
        Magnet name, for the title and file name.
    out : :class:`~pathlib.Path`
        Output directory.
    """
    s = d.sort_values(["start", "t0"])
    c = mdates.date2num(s.start.to_numpy())
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.03, 0.28], wspace=0.06, left=0.07, right=0.97, top=0.9, bottom=0.09)
    ax, cax, eax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    sc = ax.scatter(s.rpm, s.flow, c=c, cmap=TIME_CMAP, s=3, lw=0, alpha=0.6)
    k = np.median(d.flow / d.rpm)
    n = np.array([0, d.rpm.max()])
    ax.plot(n, k * n, color=MUTED, lw=1.2, ls="--", label=f"Q = {1000 * k:.1f}·n/1000 (median k)")
    ax.set(xlabel="pump speed n [rpm]", ylabel="Q [l/s]", xlim=(0, None), ylim=(0, None))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("flow vs speed (colour: date, newest on top)", color=INK, fontsize=9, loc="left")
    cb = fig.colorbar(sc, cax=cax)
    cb.solids.set_alpha(1)
    cb.outline.set_visible(False)
    cax.yaxis.set_ticks_position("left")
    locator = mdates.AutoDateLocator()
    cax.yaxis.set_major_locator(locator)
    cax.yaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    # monthly counts on the same time axis as the colour bar
    t_lo, t_hi = c.min(), c.max()
    months = pd.date_range(s.start.min().to_period("M").to_timestamp(), s.start.max() + pd.offsets.MonthBegin(1), freq="MS")
    edges = mdates.date2num(months.to_pydatetime())
    ev = events.set_index("t0")[["n_spike", "n_default"]].resample("MS").sum().reindex(months[:-1], fill_value=0)
    exp_months = set(s.start.dt.to_period("M"))
    cov_months = set(events.t0.dt.to_period("M"))
    for m0, m1, p in zip(edges[:-1], edges[1:], months[:-1].to_period("M")):
        if p in exp_months and p not in cov_months:
            eax.axhspan(m0, m1, color="#e6e6e6", lw=0, zorder=0)
    ev = ev.astype(float)
    ev[~months[:-1].to_period("M").isin(list(exp_months))] = np.nan  # no run that month: gap, not zero
    before = months[:-1] < (spike_start.to_period("M").to_timestamp() if spike_start is not None else months[-1])
    ev.loc[before, "n_spike"] = np.nan  # spike files not recorded yet
    _stairs_runs(eax, ev.n_spike.to_numpy(), edges, color="#00b894", lw=1.4, label="spike files")
    _stairs_runs(eax, ev.n_default.to_numpy(), edges, color=INK, lw=1.4, label="default files")
    if spike_start is not None and mdates.date2num(spike_start) > t_lo:
        eax.axhline(mdates.date2num(spike_start), color="#00b894", lw=0.8, ls=":")
        eax.annotate(f"spike files from {spike_start:%Y-%m-%d}", (1, mdates.date2num(spike_start)), xycoords=("axes fraction", "data"),
                     xytext=(-2, 3), textcoords="offset points", ha="right", fontsize=7, color="#00b894")
    eax.set_xscale("symlog", linthresh=1)
    eax.set(ylim=(t_lo, t_hi), xlabel="files per month")
    eax.set_xlim(left=0)
    eax.yaxis.set_major_locator(locator)
    eax.tick_params(axis="y", labelleft=False)
    eax.grid(True, axis="y")
    eax.legend(frameon=False, fontsize=8, loc="lower right")
    covered = events.files.explode().nunique() if len(events) else 0
    eax.set_title(
        f"overview events ({len(events)} overviews,\n{covered} of {n_exp} experiments covered;\ngray: runs but no overview, gap: no run)",
        color=INK, fontsize=8, loc="left",
    )
    fig.suptitle(f"{magnet}: flow vs speed with spikes and defaults over time", color=INK)
    fig.savefig(out / f"{magnet}_flow_events.png", dpi=150)


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--magnet", help="magnet name in MagnetDB, e.g. M9Bitters")
    which.add_argument("--part", help="part name in MagnetDB, e.g. M9Be: experiments of every magnet holding it")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="MagnetDB DuckDB file")
    ap.add_argument("--datadir", type=Path, help="pupitre root dir (default: python_magnetrun PUPITRE_DATA_DIR)")
    ap.add_argument("--out", type=Path, help="output dir (default: examples/magnet_hydraulics/<magnet or part>)")
    ap.add_argument("--window", type=int, default=60, help="steady window [s]")
    ap.add_argument("--tol", type=float, default=10.0, help="pump speed tolerance over the window [rpm]")
    ap.add_argument("--min-len", type=int, default=20, help="minimum plateau length [s]")
    ap.add_argument("--n-min", type=float, default=2000.0, help="pump speed above which indicators are fitted and tracked [rpm]")
    ap.add_argument("--r-c", type=float, help="shared-section coefficient R_c [bar per (100 l/s)^2] for every housing (default: R_C table)")
    ap.add_argument("--k-tol", type=float, default=0.2, help="exclude plateaus with Q/n off the assembly median by more than this fraction")
    ap.add_argument("--jobs", type=int, default=20, help="parallel workers")
    ap.add_argument("--refresh", action="store_true", help="re-extract plateaus even if cached")
    args = ap.parse_args()
    name = args.magnet or args.part

    if args.datadir is None:
        from python_magnetrun.data_dirs import PUPITRE_DATA_DIR

        args.datadir = Path(PUPITRE_DATA_DIR)
    out = args.out or Path(__file__).parent / "magnet_hydraulics" / name
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
            "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
            "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
        }
    )

    exps = magnet_experiments(args.db, args.magnet) if args.magnet else part_experiments(args.db, args.part)
    sets = f", magnets {sorted(exps.partners.str.split(' | ').str[0].unique())}" if args.part else ""
    print(f"{name} ({exps.type.iloc[0]}): {len(exps)} experiments in {exps.assembly.nunique()} assemblies{sets}, housings {sorted(exps.housing.unique())}")
    d = load_plateaus(exps, args.datadir, args, out / f"{name}_plateaus.csv")
    d = d[(d.rpm >= 900) & (d.flow > 1) & (d.flow <= 160) & (d.dp > 0)].copy()
    d["repaired"] = d.repaired.fillna(0.0)
    d["power"] = d.power.fillna(0).clip(lower=0)
    d["tm"] = d.tin + d.power / (2 * RHO * CP * d.flow / 1000)
    d = d[d.tm.between(0, 100)]
    d["mu"] = water_viscosity(d.tm)
    rep = d.repaired > 0
    if rep.any():
        days = d[rep].start.dt.date.nunique()
        kinds = d[rep].repair_kind.value_counts().to_dict()
        print(f"{rep.sum()} plateaus with a repaired flow (flow-probe faults {kinds}) on {days} days: kept for ψ only")
    k = d.flow / d.rpm
    off = ~rep & ((k / k[~rep].groupby(d.assembly[~rep]).median().reindex(d.assembly).to_numpy() - 1).abs() > args.k_tol)
    if off.any():
        days = d[off].start.dt.date.value_counts().sort_index()
        print(f"{off.sum()} plateaus with Q/n off the assembly median by > {100 * args.k_tol:.0f} % (undetected flow sensor faults) excluded, on {len(days)} days:")
        print("   " + ", ".join(f"{t} ({c})" for t, c in days.items()))
    d = d[~off].copy()
    meas = d.repaired == 0  # flow measured on the whole plateau

    # flowmeter temperature term, per housing, from the variation within a day
    d["flow_meas"] = d.flow
    d["beta"] = 0.0
    model_h, q_speed = [], {}
    for h, s in d[meas & (d.rpm >= args.n_min)].groupby("housing"):
        beta, err, groups, q_speed[h] = flowmeter_beta(s)
        d.loc[d.housing == h, "beta"] = beta
        model_h.append({"housing": h, "beta [%/K]": 100 * beta, "beta err [%/K]": 100 * err, "beta groups": groups})
    d["flow"] = d.flow_meas * np.exp(-d.beta * (d.tin - T_REF)).where(d.tin.notna(), 1.0)
    for r in model_h:
        print(f"{r['housing']}: flowmeter {r['beta [%/K]']:+.3f} ± {r['beta err [%/K]']:.3f} %/K of Tin "
              f"({r['beta groups']} assembly × day groups); flows corrected to Tin = {T_REF:.0f} °C")

    fits = fit_models(d[meas])
    d = d.merge(fits[["assembly", "dp0 [bar]"]], on="assembly").rename(columns={"dp0 [bar]": "dp0"})
    meas = d.repaired == 0
    d["phi"] = (1000 * d.flow / d.rpm).where(meas)
    d["psi"] = 1e6 * (d.dp - d.dp0) / d.rpm**2
    d["R"] = (1e4 * (d.dp - d.dp0) / d.flow**2).where(meas)
    hi = d[d.rpm >= args.n_min].copy()

    mtype = exps.type.iloc[0]
    r_c = {h: args.r_c if args.r_c is not None else R_C.get((h, mtype), 0.0) for h in hi.housing.unique()}
    for h in sorted(r_c):
        if args.r_c is None and (h, mtype) not in R_C:
            print(f"warning: no R_c for {h} {mtype} loop, cross-loop term set to 0 (use --r-c)")
    hi, houses, asm = fit_indicator_models(hi, r_c, q_speed)
    model_h = pd.DataFrame(model_h).merge(houses, on="housing", how="outer") if len(houses) else pd.DataFrame(model_h)
    model_h.round(5).to_csv(out / f"{name}_model_per_housing.csv", index=False)
    if len(asm):
        fits = fits.merge(asm, on=["housing", "assembly"], how="left")
    fits = fits.merge(assembly_trends(hi), on=["housing", "assembly"], how="left")
    fits.round(4).to_csv(out / f"{name}_fits_per_assembly.csv", index=False)
    cols = ["file", "start", "t0", "housing", "assembly", "partners", "rpm", "rpm_other", "flow_meas", "flow", "flow_other",
            "dp", "tin", "repaired"] + list(INDICATORS)
    hi[cols].round(4).to_csv(out / f"{name}_indicators.csv", index=False)

    pd.set_option("display.width", 220)
    print(fits.drop(columns=["first", "last"]).round(3).to_string(index=False))
    print(model_h.round(4).to_string(index=False))
    sens = temperature_sensitivity(hi[hi.repaired == 0])
    print(f"inlet temperature sensitivity after the flowmeter correction (n ≥ {args.n_min:.0f} rpm, assembly level): "
          f"φ {sens['phi']:+.2f} %/K, ψ {sens['psi']:+.2f} %/K")
    plot_timeline(d, hi, fits, name, args.n_min, out)
    plot_indicators(d, hi, name, args.n_min, out)
    plot_diagnostic(hi[hi.repaired == 0], name, args.n_min, out)
    plot_maps(d[d.repaired == 0], name, out)
    events, spike_start = overview_events(args.db, sorted(exps.file.unique()), sorted(exps.housing.unique()))
    events.drop(columns="files").to_csv(out / f"{name}_overview_events.csv", index=False)
    plot_flow_events(d[d.repaired == 0], events, spike_start, exps.file.nunique(), name, out)
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
