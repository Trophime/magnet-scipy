"""Energy balance of one magnet run from pupitre and pigbrother records.

Power data come from pigbrother (Overview 1 Hz or Archive 120 Hz ``.tdms``),
cooling data from the pupitre (``.txt``). Both are put on the pupitre 1 s UTC
grid. Pigbrother time stamps are the file start plus the sample count times
the nominal step, and they drift from the wall clock: on run 2024.07.15
(Overview and Archive alike) the lag behind the pupitre grows from 0-1 s at
the 09:17 ramp-up to 50 s at the 17:12 ramp-down (1.8e-3 s/s). Offset and
drift are fitted from the local lag between the pupitre ``Pmagnet`` and the
pigbrother magnet power in 20 min windows around power changes; pigbrother is
then moved onto the pupitre clock, which SUPERVISION shares.

Terms, per steady plateau and integrated over the run:

- magnets: magnet voltage times the current of the supply group feeding it,
  ``ALL_internes`` (insert taps) and ``ALL_externes`` (Bitter taps) paired
  with ``Courant_GR1``/``Courant_GR2`` according to the housing wiring
  (M9: insert on GR1; M8, M10: insert on GR2), the pigbrother equivalent of
  the pupitre ``Pmagnet``;
- busbars: converter DC output ``Tension_A * Courant_A`` of the group minus
  the power of the magnet it feeds; lost to the hall air (natural convection
  and radiation), so left out of every water balance;
- converters: conduction losses of the Graetz bridges from ``Courants_ponts``,
  ``2 * (V_T0 * I + r_T * I**2)`` per bridge (two thyristors always conduct
  in series). ``V_T0`` and ``r_T`` are model parameters, not measurements;
- pumps: hydraulic power dissipated between the HP and BP taps,
  ``sum (HP_i - BP) * Flow_i`` (measured), and an electrical estimate
  ``c * (Rpm1**3 + Rpm2**3)``; ``c`` ≈ 0.023 MW per pump per (1000 rpm)**3
  from pump-speed steps at constant current (M9 2026.09.04: Rpm2
  2247 -> 2780 -> 1535 moves ``Ptot - Pmagnet`` by +0.25 / -0.16 MW);
- power supplies (transformers + converters) from the pupitre ``Ptot``,
  which includes the magnet pumps (same pump-speed steps):
  ``P_alim = Ptot - P_magnets - P_busbars - P_pumps``
  (``--no-ptot-includes-pumps`` drops the pump term). ``Ptot`` is only
  computed while the supplies run (0 at rest, whatever the pump speed) and
  is sample-and-hold (new value every ~5 s, interpolated between updates);
  ``P_alim`` is NaN while ``Ptot`` is 0 or where it would be negative
  (``Ptot`` reads below the magnet power under ~2 MW at power-on).

Temperatures:

- ``Tout`` estimate: ``Tin + (P_magnets + P_hyd) / (rho*cp*(Flow1 + Flow2))``
  with ``Tin = (Tin1 + Tin2) / 2`` (both sensors see the same exchanger
  outlet water; their ~0.5 K difference is a sensor offset, so they are not
  flow-weighted), optionally delayed and low-pass filtered (``--delay``,
  ``--tau``; ``--fit-tout`` fits them with a common flowmeter gain ``k``
  applied to both magnet flows, and uses them);
- ``TAlimout`` estimate: ``dT0 + Tin + P_alim / (rho*cp*Flow_conv)`` with
  the transformer + converter losses ``P_alim`` (0 while ``Ptot`` is 0),
  optionally delayed and low-pass filtered (``--talim-offset``,
  ``--talim-delay``, ``--talim-tau``); ``--fit-talim`` (when the pupitre
  records ``TAlimout``) fits them with ``Flow_conv`` on powered periods and
  uses them. The flow that closes the balance with the measured ``P_alim``,
  ``P_alim / (rho*cp*(TAlimout - dT0 - Tin))``, is also reported.

``Flow_conv`` is the total flow of the power-supply cooling circuits (own
pumps PA1-PA3, two parallel circuits A1/A2 and A3/A4, no flowmeter): drawn
at the main heat exchanger cold outlet and returned upstream of its hot
inlet. Default 30 l/s: the implied flow is 26-35 l/s on M9 plateaus, and
python_magnetcooling's ``debit_alim`` is 60 m3/h per circuit (2 x 60 m3/h =
33 l/s).

Heat exchanger:

- hot (primary) side, from the pupitre: inlet is ``Tout`` mixed with the
  power-supply return ``TAlimout`` (weight ``Flow_conv``), outlet is
  ``Tin``; ``Q_hot = rho*cp*(Flow1 + Flow2 + Flow_conv)*(T_in - T_out)``,
  with ``TAlimout`` less the ``--talim-offset`` (fitted ``dT0``), taken as
  a sensor offset;
- hot side, from SUPERVISION (``--bdd``): same formula with ``ted`` in place
  of ``Tout`` and ``tsd`` in place of ``Tin`` (same measurement points, other
  sensors); ``ted - Tout`` and ``tsd - Tin`` are reported as sensor checks;
- cold (secondary, river water) side: ``Q_cold = rho*cp*debitbrut*(tsb - teb)``,
  ``debitbrut`` [m3/h] from the pupitre, ``teb``/``tsb`` from SUPERVISION
  when given (finer resolution), from the pupitre otherwise.

The figure (``--plot``) compares both sides with the heat put into the
water, ``P_magnet + P_hyd + P_alim`` (``P_alim`` taken as 0 while ``Ptot``
is 0); with ``--raw`` it shows the recorded signals only.

Flowmeter faults of the magnet loops (zero readings while the pump runs,
stuck or wrong values) are detected by ``magnet_scipy.flow_probe`` against
the pump set point and the pump head, and replaced by a flow rebuilt from
the head ``HP - BP`` (``--no-repair-flows`` keeps the measured flow); fits
leave those samples out.

Flowmeters: ``--flow-gain`` divides a measured flow by its meter gain
``k = Q_meter / Q_true``, per magnet loop (``H`` insert, ``B`` Bitters, mapped
to ``Flow1``/``Flow2`` with the housing configuration) and for the heat
exchanger cold side (``HX``: ``debitbrut``), e.g.
``--flow-gain H=0.903 B=0.876``. Every term using that flow follows.
``--hx-temp-offset`` subtracts sensor offsets from ``teb``/``tsb`` (pupitre
and SUPERVISION). ``--fit-hx`` fits the ``debitbrut`` gain and the
``tsb - teb`` offset (put on ``tsb``: only the difference is identifiable)
so that the cold side takes ``P_magnet + P_hyd + P_alim``, and uses them.

SUPERVISION ``bdd.csv`` timestamps are naive UTC: magnetdb-duckdb-demo's
``build_from_scratch.sh`` exports it with ``mysql_connect.py --utc`` (checked
on M9 runs 2026.10.02 and 2026.10.28: ``teb``/``tsb`` agree with the pupitre
within 0.05 K once the pupitre's local time is converted to UTC). Exports
made before that option (e.g. a ``bdd.csv`` dated 2026-11-08) are in local
time and give a 1-2 h shift.

Example
-------
::

    python examples/energy_balance.py \\
        "~/LNCMIG-Data/records/srv-data-install/M9/2024.07.15 - 09:07:12.txt" \\
        ~/LNCMIG-Data/records/pbsurv/M9/Overview/M9_Overview_240715-0907.tdms \\
        --delay 22 --tau 19 --csv balance.csv --plot balance.png

    python examples/energy_balance.py \\
        "~/LNCMIG-Data/records/srv-data-install/M9/2026.10.02 - 09:10:07.txt" \\
        ~/LNCMIG-Data/records/pbsurv/M9/Overview/M9_Overview_261002-0909.tdms \\
        --bdd ~/github/magnetdb-duckdb-demo/Data/bdd.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from nptdms import TdmsFile
from scipy.signal import lfilter

from magnet_scipy.flow_probe import REPAIRED, check_flow_probe

SITE_TZ = "Europe/Paris"  # pupitre timestamps are local time; pigbrother is UTC
RHO_CP = 4.17e6  # [J/(m3 K)] water at ~20 C (flowmeters are on the cold side)
ACTIVE_CURRENT_A = 100.0  # a group below this pupitre current is off
CONVERTERS = {"GR1": ("A1", "A2"), "GR2": ("A3", "A4")}
PUPITRE_CURRENT = {"GR1": ("Idcct1", "Idcct2"), "GR2": ("Idcct3", "Idcct4")}
BRIDGES = range(1, 5)
MAGNET_TAPS = {"IH": "ALL_internes", "IB": "ALL_externes"}  # insert / Bitter taps
# Base wiring (supply group -> pupitre current) of python_magnetrun's housing
# configs; used only when python_magnetrun is not installed (no wiring versions).
HOUSING_BASE = {
    "M5": {"GR1": "IB"},
    "M7": {"GR1": "IH"},
    "M8": {"GR1": "IB", "GR2": "IH"},
    "M9": {"GR1": "IH", "GR2": "IB"},
    "M10": {"GR1": "IB", "GR2": "IH"},
}
# Magnet loop (H insert, B Bitters) measured by Flow1, same fallback role
HOUSING_FLOW1 = {"M5": "B", "M7": "H", "M8": "B", "M9": "H", "M10": "B"}
FLOW_GAIN_KEYS = ("H", "B", "HX")  # HX: heat exchanger cold side (debitbrut)
HX_TEMP_KEYS = ("teb", "tsb")  # river water at the heat exchanger inlet / outlet
CLOCK_WINDOW_S = 1200  # window of one local pupitre/pigbrother lag [s]
CLOCK_MIN_SWING_MW = 1.0  # power change a window needs to fix the lag [MW]
CLOCK_MIN_SPAN_S = 3600  # time span of the windows needed to fit a drift [s]
FIT_MAX_DELAY_S = 120  # Tout/TAlimout fits: delay search range [s]
FIT_MAX_TAU_S = 300  # Tout/TAlimout fits: time constant search range [s]
DROPOUT_FLOW = 10.0  # a flow below this [l/s] with its pump running is a dropout
DROPOUT_RPM = 500.0  # pump speed [rpm] above which the pump is running


def _group_channels(gr: str, tap: str | None = None) -> list[tuple[str, str]]:
    """Return the ``(group, channel)`` pigbrother pairs needed for one GR."""
    chans = [("Courants_Alimentations", f"Courant_{gr}")]
    if tap:
        chans.append(("Tensions_Aimant", tap))
    for a in CONVERTERS[gr]:
        chans += [
            ("Courants_Alimentations", f"Courant_{a}"),
            ("Tensions_Alimentations", f"Tension_{a}"),
        ]
        chans += [("Courants_ponts", f"{a}_p{p}") for p in BRIDGES]
    return chans


def read_pupitre(path: Path) -> pd.DataFrame:
    """Read a pupitre file on a naive UTC time index.

    Parameters
    ----------
    path : :class:`~pathlib.Path`
        Pupitre ``.txt`` file (tab separated, ``Date`` and ``Time`` columns,
        site local time).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Numeric pupitre columns indexed by UTC time [1 s], duplicated or
        invalid timestamps dropped.
    """
    df = pd.read_csv(path, sep="\t", skiprows=1)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    local = pd.to_datetime(df["Date"] + " " + df["Time"], format="%Y.%m.%d %H:%M:%S")
    utc = local.dt.tz_localize(SITE_TZ, ambiguous="NaT", nonexistent="shift_forward")
    df.index = pd.DatetimeIndex(
        utc.dt.tz_convert("UTC").dt.tz_localize(None), name="utc"
    )
    df = df[df.index.notna()]
    return df[~df.index.duplicated()].select_dtypes("number")


def read_pigbrother(paths: list[Path]) -> pd.DataFrame:
    """Read the power channels of pigbrother files, averaged on a 1 s grid.

    Group and channel names are normalised (spaces replaced by ``_``, as in
    the 2023 files). Channels missing from a file are NaN for that file.

    Parameters
    ----------
    paths : list of :class:`~pathlib.Path`
        Overview (1 Hz) or Archive (120 Hz) ``.tdms`` files of the run.

    Returns
    -------
    :class:`~pandas.DataFrame`
        One column per channel [A] or [V], indexed by UTC time floored to
        the second.

    Raises
    ------
    ValueError
        If none of the files holds any of the channels.
    """
    wanted = [gc for gr in CONVERTERS for gc in _group_channels(gr)]
    wanted += [("Tensions_Aimant", tap) for tap in MAGNET_TAPS.values()]
    frames = []
    for path in paths:
        cols = {}
        with TdmsFile.open(path) as tdms:  # streaming: one channel in memory at a time
            groups = {g.name.replace(" ", "_"): g for g in tdms.groups()}
            for grp, ch in wanted:
                if grp not in groups:
                    continue
                chans = {c.name.replace(" ", "_"): c for c in groups[grp].channels()}
                if ch not in chans or len(chans[ch]) == 0:
                    continue
                c = chans[ch]
                t0 = pd.Timestamp(c.properties["wf_start_time"])
                t = t0 + pd.to_timedelta(
                    np.arange(len(c)) * float(c.properties["wf_increment"]), unit="s"
                )
                cols[ch] = (
                    pd.Series(np.asarray(c[:], dtype=float), index=t)
                    .resample("1s")
                    .mean()
                )
        if cols:
            frames.append(pd.DataFrame(cols))
    if not frames:
        raise ValueError("no power channel found in the pigbrother files")
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated()]


def read_supervision(
    path: Path, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Read the SUPERVISION exchanger temperatures for one time window.

    The multi-GB ``bdd.csv`` export is filtered on read with DuckDB.

    Parameters
    ----------
    path : :class:`~pathlib.Path`
        SUPERVISION ``bdd.csv`` export (``timestamp`` in naive UTC, about
        5 s sampling).
    start, end : :class:`~pandas.Timestamp`
        Naive UTC window.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Columns ``bdd_teb``, ``bdd_tsb`` (river water in/out) and ``bdd_ted``,
        ``bdd_tsd`` (primary water at the ``Tout`` and ``Tin`` measurement
        points) [°C], naive UTC index; empty
        if the export does not cover the window.
    """
    import duckdb

    with duckdb.connect() as con:
        df = con.execute(
            "SELECT timestamp, teb, tsb, ted, tsd FROM read_csv_auto(?) "
            "WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp",
            [str(path), start - pd.Timedelta("1min"), end + pd.Timedelta("1min")],
        ).df()
    df.index = pd.DatetimeIndex(df.pop("timestamp"))
    return df[~df.index.duplicated()].add_prefix("bdd_")


def housing_wiring(housing: str, when: pd.Timestamp) -> tuple[dict[str, str], str]:
    """Return the magnet voltage channel paired with each supply group.

    Uses ``python_magnetrun``'s housing configuration (with the wiring
    version in force at *when*) when installed, else :data:`HOUSING_BASE`.

    Parameters
    ----------
    housing : str
        Housing name, e.g. ``"M9"``.
    when : :class:`~pandas.Timestamp`
        Naive UTC start of the run.

    Returns
    -------
    dict
        ``{"GR1": "ALL_internes", ...}``; a group feeding no magnet is absent.
    str
        Where the wiring comes from, for the report.
    """
    try:
        from python_magnetrun.housing_config import get_housing_config
    except ImportError:
        currents = HOUSING_BASE[housing]
        source = "built-in base wiring (python_magnetrun not installed, versions not applied)"
    else:
        cfg = get_housing_config(housing).at(when.tz_localize("UTC").to_pydatetime())
        currents = {gr: cfg.get_pupitre_channel(f"Référence_{gr}") for gr in CONVERTERS}
        source = f"python_magnetrun housing config, version {cfg.version or 'base'}"
    wiring = {gr: MAGNET_TAPS[c] for gr, c in currents.items() if c in MAGNET_TAPS}
    return wiring, source


def flow_probes(housing: str, when: pd.Timestamp) -> dict[str, str]:
    """Return the pupitre flow column of each magnet loop.

    Uses ``python_magnetrun``'s housing configuration (version in force at
    *when*) when installed, else :data:`HOUSING_FLOW1`.

    Parameters
    ----------
    housing : str
        Housing name, e.g. ``"M9"``.
    when : :class:`~pandas.Timestamp`
        Naive UTC start of the run.

    Returns
    -------
    dict
        ``{"H": "Flow1", "B": "Flow2"}`` on M9, the reverse on M8/M10.
    """
    first = HOUSING_FLOW1[housing]
    try:
        from python_magnetrun.housing_config import get_housing_config
    except ImportError:
        pass
    else:
        cfg = get_housing_config(housing).at(when.tz_localize("UTC").to_pydatetime())
        first = cfg.get_pupitre_rename_map().get("Flow1", f"Flow{first}")[-1]
    second = "B" if first == "H" else "H"
    return {first: "Flow1", second: "Flow2"}


def parse_flow_gain(text: str) -> tuple[str, float]:
    """Parse one ``KEY=K`` flowmeter gain of the command line.

    Parameters
    ----------
    text : str
        ``H=0.903``, ``B=0.876`` or ``HX=1.09`` (key case ignored).

    Returns
    -------
    tuple
        Key in :data:`FLOW_GAIN_KEYS` and gain ``k = Q_meter / Q_true`` [-].

    Raises
    ------
    argparse.ArgumentTypeError
        If the key is unknown or the gain is not a positive number.
    """
    key, _, value = text.partition("=")
    key = key.strip().upper()
    try:
        gain = float(value)
    except ValueError:
        gain = 0.0
    if key not in FLOW_GAIN_KEYS or not gain > 0:
        raise argparse.ArgumentTypeError(
            f"expected KEY=K with KEY in {', '.join(FLOW_GAIN_KEYS)} and K > 0, "
            f"got {text!r}"
        )
    return key, gain


def correct_flows(
    df: pd.DataFrame, gains: dict[str, float], probes: dict[str, str]
) -> pd.DataFrame:
    """Divide measured flows by their meter gain.

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        Pupitre columns, with ``Flow1``, ``Flow2`` [l/s] and ``debitbrut``
        [m3/h].
    gains : dict
        Meter gain ``k = Q_meter / Q_true`` [-] per key of
        :data:`FLOW_GAIN_KEYS`; a missing key leaves its flow as measured.
    probes : dict
        Flow column of each magnet loop, from :func:`flow_probes`.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Copy of *df* with corrected flows.
    """
    out = df.copy()
    for key, gain in gains.items():
        col = "debitbrut" if key == "HX" else probes[key]
        out[col] = out[col] / gain
    return out


def repair_flows(pup: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Replace flow-probe faults of the magnet loops by a reconstructed flow.

    Each loop is checked with :func:`magnet_scipy.flow_probe.check_flow_probe`
    (measured flow against the pump set point ``Rpm`` and the pump head
    ``HP - BP``); samples flagged ``dropout``, ``stuck`` or ``probe`` are
    replaced by the head witness shifted to the measured flow at the gap
    edges.

    Parameters
    ----------
    pup : :class:`~pandas.DataFrame`
        Pupitre columns ``Flow1``, ``Flow2`` [l/s], ``Rpm1``, ``Rpm2``
        [rpm], ``HP1``, ``HP2``, ``BP`` [bar] on a time index.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Copy of *pup* with repaired flows; the measured flow of a repaired
        loop is kept as ``Flow{g}_measured``.
    dict
        Seconds repaired per fault flag, per flow column (empty when none).
    """
    out = pup.copy()
    t = (pup.index - pup.index[0]).total_seconds().to_numpy()
    repaired = {}
    for g in (1, 2):
        frame, _ = check_flow_probe(
            t, pup[f"Flow{g}"], pup[f"Rpm{g}"], pup[f"HP{g}"], pup["BP"]
        )
        bad = frame.flag.isin(REPAIRED).to_numpy()
        repaired[f"Flow{g}"] = frame.flag[bad].value_counts().to_dict()
        if bad.any():
            out[f"Flow{g}_measured"] = pup[f"Flow{g}"]
            out[f"Flow{g}"] = frame.flow_filled.to_numpy()
    return out, repaired


def parse_temp_offset(text: str) -> tuple[str, float]:
    """Parse one ``KEY=DT`` heat exchanger cold-side sensor offset.

    Parameters
    ----------
    text : str
        ``tsb=0.8`` or ``teb=-0.1`` (key case ignored).

    Returns
    -------
    tuple
        Key in :data:`HX_TEMP_KEYS` and offset ``T_sensor - T_true`` [K].

    Raises
    ------
    argparse.ArgumentTypeError
        If the key is unknown or the offset is not a number.
    """
    key, _, value = text.partition("=")
    key = key.strip().lower()
    try:
        offset = float(value)
    except ValueError:
        key = ""
    if key not in HX_TEMP_KEYS:
        raise argparse.ArgumentTypeError(
            f"expected KEY=DT with KEY in {', '.join(HX_TEMP_KEYS)}, got {text!r}"
        )
    return key, offset


def correct_temperatures(df: pd.DataFrame, offsets: dict[str, float]) -> pd.DataFrame:
    """Subtract sensor offsets from the river water temperatures.

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        Pupitre ``teb``, ``tsb`` [°C] and, with ``--bdd``, SUPERVISION
        ``bdd_teb``, ``bdd_tsb`` [°C].
    offsets : dict
        Offset ``T_sensor - T_true`` [K] per key of :data:`HX_TEMP_KEYS`,
        applied to the pupitre and SUPERVISION columns alike.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Copy of *df* with corrected temperatures.
    """
    out = df.copy()
    for key, offset in offsets.items():
        for col in (key, f"bdd_{key}"):
            if col in out:
                out[col] = out[col] - offset
    return out


def estimate_lag(p_ref: pd.Series, p_pupitre: pd.Series, max_lag: int = 120) -> int:
    """Return the shift to add to pupitre times to match pigbrother.

    Parameters
    ----------
    p_ref : :class:`~pandas.Series`
        Pigbrother magnet power [MW] on a 1 s UTC grid.
    p_pupitre : :class:`~pandas.Series`
        Pupitre ``Pmagnet`` [MW] on a 1 s UTC grid.
    max_lag : int, optional
        Search range [s], both directions.

    Returns
    -------
    int
        Shift [s] minimising the rms difference; 0 when fewer than 60
        common samples are available.
    """
    best = (np.inf, 0)
    for lag in range(-max_lag, max_lag + 1):
        d = (
            p_ref - p_pupitre.set_axis(p_pupitre.index + pd.Timedelta(seconds=lag))
        ).dropna()
        if len(d) >= 60:
            best = min(best, (float(np.mean(d**2)), lag))
    return best[1]


def estimate_clock(
    p_ref: pd.Series, p_pupitre: pd.Series, max_lag: int = 120
) -> tuple[float, float]:
    """Fit the pigbrother clock against the pupitre clock.

    The lag of :func:`estimate_lag` is taken in windows of
    :data:`CLOCK_WINDOW_S` where the power changes, then fitted as
    ``lag = offset + drift * (t - t0)``, ``t`` pupitre time and ``t0`` its
    first sample. With windows spanning less than :data:`CLOCK_MIN_SPAN_S`,
    the drift is 0 and the offset the lag over the whole run.

    Parameters
    ----------
    p_ref : :class:`~pandas.Series`
        Pigbrother magnet power [MW] on a 1 s UTC grid.
    p_pupitre : :class:`~pandas.Series`
        Pupitre ``Pmagnet`` [MW] on a 1 s UTC grid.
    max_lag : int, optional
        Search range of each lag [s], both directions.

    Returns
    -------
    float
        Offset [s]: pigbrother time minus pupitre time at ``t0``.
    float
        Drift [s/s] of the pigbrother time against the pupitre time.
    """
    t0 = p_pupitre.index[0]
    margin = pd.Timedelta(seconds=max_lag + 60)
    points = []
    for start in pd.date_range(p_ref.index[0], p_ref.index[-1], freq="600s"):
        ref = p_ref.loc[start : start + pd.Timedelta(seconds=CLOCK_WINDOW_S)]
        if len(ref) < CLOCK_WINDOW_S // 2 or np.ptp(ref) < CLOCK_MIN_SWING_MW:
            continue
        pup = p_pupitre.loc[ref.index[0] - margin : ref.index[-1] + margin]
        lag = estimate_lag(ref, pup, max_lag)
        centre = (
            ref.index[0] + (ref.index[-1] - ref.index[0]) / 2 - t0
        ).total_seconds()
        points.append((centre - lag, lag))
    t = np.array([p[0] for p in points])
    if len(points) < 2 or np.ptp(t) < CLOCK_MIN_SPAN_S:
        return float(estimate_lag(p_ref, p_pupitre, max_lag)), 0.0
    drift, offset = np.polyfit(t, [p[1] for p in points], 1)
    return float(offset), float(drift)


def to_pupitre_clock(
    df: pd.DataFrame, offset: float, drift: float, t0: pd.Timestamp
) -> pd.DataFrame:
    """Move pigbrother samples onto the pupitre 1 s grid.

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        Pigbrother channels on their own 1 s UTC grid.
    offset, drift : float
        Clock fit of :func:`estimate_clock` [s], [s/s].
    t0 : :class:`~pandas.Timestamp`
        Pupitre time the fit refers to (first pupitre sample).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Same channels, linearly interpolated on whole pupitre seconds; NaN
        runs longer than 2 samples are not filled.
    """
    s = (df.index - t0).total_seconds().to_numpy()
    moved = df.set_axis(t0 + pd.to_timedelta((s - offset) / (1.0 + drift), unit="s"))
    grid = pd.date_range(
        moved.index[0].ceil("1s"), moved.index[-1].floor("1s"), freq="1s", name="utc"
    )
    return (
        moved.reindex(moved.index.union(grid))
        .interpolate(method="time", limit=2, limit_area="inside")
        .reindex(grid)
    )


def low_pass(x: pd.Series, delay: float, tau: float) -> pd.Series:
    """Delay then first-order filter a series on a regular 1 s grid.

    Parameters
    ----------
    x : :class:`~pandas.Series`
        Input on a 1 s grid; NaN samples hold the filter state.
    delay : float
        Pure transport delay [s], rounded to the second.
    tau : float
        Time constant [s]; 0 disables the filter.

    Returns
    -------
    :class:`~pandas.Series`
        Filtered series, same index.
    """
    x = x.shift(int(round(delay)))
    if tau <= 0:
        return x
    a = 1.0 - np.exp(-1.0 / tau)
    v = x.to_numpy()
    y = np.full_like(v, np.nan)
    state = np.nan
    for k, xk in enumerate(v):
        if not np.isnan(xk):
            state = xk if np.isnan(state) else state + a * (xk - state)
        y[k] = state
    return pd.Series(y, index=x.index)


def _shift_filter(x: np.ndarray, delay: int, tau: float) -> np.ndarray:
    """Delay by whole samples (holding the first value), then first-order low-pass."""
    x = np.asarray(x, dtype=float)
    if delay:
        x = np.concatenate([np.full(delay, x[0]), x[:-delay]])
    if tau <= 0:
        return x
    a = 1.0 - np.exp(-1.0 / tau)
    return lfilter([a], [1.0, a - 1.0], x, zi=[(1.0 - a) * x[0]])[0]


def _filled(s: pd.Series) -> np.ndarray:
    """Series with NaN gaps held at the neighbouring value, as an array."""
    return s.ffill().bfill().to_numpy(dtype=float)


def _alim_heat(p_alim: pd.Series, ptot: pd.Series) -> pd.Series:
    """``P_alim`` as heat into the water: 0 while ``Ptot`` is 0, gaps interpolated."""
    return p_alim.where(ptot > 0, 0.0).interpolate(method="time")


def fit_lag_filter(
    y: np.ndarray,
    fixed: np.ndarray,
    linear: list[np.ndarray],
    valid: np.ndarray,
    offset: bool = False,
    max_delay: int = FIT_MAX_DELAY_S,
    max_tau: int = FIT_MAX_TAU_S,
) -> dict:
    """Fit ``y = D_L F_tau[fixed + sum_j theta_j * linear_j] (+ c)``.

    ``D_L`` is a delay of ``L`` samples and ``F_tau`` a first-order low-pass
    of time constant ``tau`` samples, as :func:`low_pass` on a 1 s grid.
    ``L`` and ``tau`` are scanned on whole seconds (coarse grid, then refined
    around its best point); for each pair the model is linear in ``theta``
    (and ``c``), solved by least squares. The first
    *max_delay* samples are left out of the fit.

    Parameters
    ----------
    y : :class:`~numpy.ndarray`
        Measured signal on a 1 s grid.
    fixed : :class:`~numpy.ndarray`
        Model input with a fixed coefficient of 1, no NaN.
    linear : list of :class:`~numpy.ndarray`
        Model inputs with a fitted coefficient each, no NaN.
    valid : :class:`~numpy.ndarray`
        Boolean mask of the samples entering the fit.
    offset : bool, optional
        Also fit a constant ``c`` added after the filter.
    max_delay, max_tau : int, optional
        Search ranges of ``L`` and ``tau`` [s], from 0.

    Returns
    -------
    dict
        ``delay`` [s], ``tau`` [s], ``theta`` (:class:`~numpy.ndarray`),
        ``offset`` (``c``, 0 if not fitted), ``rmse`` on the fitted samples
        and ``model`` (:class:`~numpy.ndarray`, whole grid).
    """
    n = len(y)
    w = (np.asarray(valid, dtype=bool) & np.isfinite(y))[max_delay:].astype(float)
    yw = np.where(w > 0, np.asarray(y, dtype=float)[max_delay:], 0.0)
    ones = [np.ones(n - max_delay)] if offset else []

    def scan(taus: range, delays: range) -> tuple:
        """Best ``(sse, delay, tau, theta)`` over a grid."""
        best = (np.inf, 0, 0, None)
        for tau in taus:
            ff = _shift_filter(fixed, 0, tau)
            fl = [_shift_filter(x, 0, tau) for x in linear]
            for delay in delays:
                sl = slice(max_delay - delay, n - delay)
                r = yw - ff[sl]
                x = np.stack([v[sl] for v in fl] + ones)
                xw = x * w
                b = xw @ r
                theta = np.linalg.lstsq(xw @ x.T, b, rcond=None)[0]
                sse = w @ (r * r) - theta @ b
                if sse < best[0]:
                    best = (sse, delay, tau, theta)
        return best

    # coarse grid (5 s on tau, 2 s on the delay), then every second around it
    _, d0, t0, _ = scan(range(0, max_tau + 1, 5), range(0, max_delay + 1, 2))
    sse, delay, tau, theta = scan(
        range(max(t0 - 5, 0), min(t0 + 5, max_tau) + 1),
        range(max(d0 - 2, 0), min(d0 + 2, max_delay) + 1),
    )
    c = theta[-1] if offset else 0.0
    drive = fixed + sum(t * x for t, x in zip(theta, linear))
    return {
        "delay": delay,
        "tau": float(tau),
        "theta": theta[: len(linear)],
        "offset": float(c),
        "rmse": float(np.sqrt(max(sse, 0.0) / w.sum())),
        "model": _shift_filter(drive, delay, tau) + c,
    }


def flow_dropouts(df: pd.DataFrame) -> pd.Series:
    """Flag flowmeter dropouts: a magnet flow near 0 while its pump runs.

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        Pupitre ``Flow1``, ``Flow2`` [l/s] and ``Rpm1``, ``Rpm2`` [rpm].

    Returns
    -------
    :class:`~pandas.Series`
        True where ``Flow_i`` is below :data:`DROPOUT_FLOW` while ``Rpm_i``
        is above :data:`DROPOUT_RPM` (e.g. the M10 ``Flow2`` zero readings);
        a stopped branch (pump off) is not a dropout.
    """
    return sum(
        (df[f"Flow{i}"] < DROPOUT_FLOW) & (df[f"Rpm{i}"] > DROPOUT_RPM) for i in (1, 2)
    ).astype(bool)


def fit_tout(bal: pd.DataFrame, flow: pd.Series, keep: pd.Series | None = None) -> dict:
    """Fit the common flowmeter gain, delay and time constant of ``Tout``.

    Model: ``Tout = D_L F_tau[Tin + (k * P_magnet + P_hyd) / (rho*cp*flow)]``,
    the ``Tout_est`` of :func:`energy_balance` with both magnet flows (and so
    ``P_hyd``) divided by ``k``: rerunning with ``--flow-gain H=k B=k
    --delay L --tau tau`` gives the fitted curve.

    Parameters
    ----------
    bal : :class:`~pandas.DataFrame`
        Output of :func:`energy_balance` (``Tin``, ``Tout``, ``Tout_est``
        [°C], ``P_magnet``, ``P_hyd`` [MW]).
    flow : :class:`~pandas.Series`
        ``Flow1 + Flow2`` used for *bal* [l/s]; samples below 10 l/s (pumps
        off) are left out.
    keep : :class:`~pandas.Series`, optional
        Boolean mask of the samples allowed in the fit, e.g. without the
        :func:`flow_dropouts`; all by default.

    Returns
    -------
    dict
        ``k`` [-] (relative to *flow*), ``delay`` [s], ``tau`` [s], ``rmse``
        and ``rmse_given`` (``Tout_est`` of *bal*) [K] on the fitted samples.
    """
    ok = flow > 10
    if keep is not None:
        ok &= keep
    # the flow is held across left-out samples to drive the filter
    q = RHO_CP * flow.where(ok).ffill().bfill() / 1e3  # [W/K]
    a = bal.P_magnet * 1e6 / q
    b = bal.Tin + bal.P_hyd * 1e6 / q
    valid = (ok & a.notna() & b.notna() & bal.Tout.notna()).to_numpy()
    fit = fit_lag_filter(bal.Tout.to_numpy(), _filled(b), [_filled(a)], valid)
    used = valid.copy()
    used[:FIT_MAX_DELAY_S] = False
    given = (bal.Tout - bal.Tout_est)[used]
    return {
        "k": float(fit["theta"][0]),
        "delay": fit["delay"],
        "tau": fit["tau"],
        "rmse": fit["rmse"],
        "rmse_given": float(np.sqrt(np.nanmean(given**2))),
    }


def fit_talim(bal: pd.DataFrame) -> dict | None:
    """Fit the power-supply cooling flow and dynamics of ``TAlimout``.

    Model: ``TAlimout = dT0 + D_L F_tau[Tin + P_alim / (rho*cp*F_conv)]``,
    the ``TAlim_est`` of :func:`energy_balance`, fitted where ``P_alim`` is
    computed (supplies on); ``P_alim`` is taken as 0 while ``Ptot`` is 0 and
    interpolated across the power-on gaps to drive the filter.

    Parameters
    ----------
    bal : :class:`~pandas.DataFrame`
        Output of :func:`energy_balance` (``Tin``, ``TAlimout`` [°C],
        ``P_alim``, ``Ptot_pupitre`` [MW]).

    Returns
    -------
    dict or None
        ``conv_flow`` (``F_conv``) [l/s], ``dT0`` [K], ``delay`` [s], ``tau``
        [s] and ``rmse`` [K]; None without ``TAlimout`` or ``P_alim`` data.
    """
    if "TAlimout" not in bal or bal.TAlimout.isna().all() or bal.P_alim.isna().all():
        return None
    heat = _alim_heat(bal.P_alim, bal.Ptot_pupitre)
    valid = (bal.P_alim.notna() & bal.TAlimout.notna() & bal.Tin.notna()).to_numpy()
    fit = fit_lag_filter(
        bal.TAlimout.to_numpy(),
        _filled(bal.Tin),
        [_filled(heat * 1e6 / RHO_CP)],
        valid,
        offset=True,
    )
    return {
        "conv_flow": 1e3 / float(fit["theta"][0]),
        "dT0": fit["offset"],
        "delay": fit["delay"],
        "tau": fit["tau"],
        "rmse": fit["rmse"],
    }


def fit_hx(
    bal: pd.DataFrame, debitbrut: pd.Series, keep: pd.Series | None = None
) -> dict | None:
    """Fit the ``debitbrut`` meter gain and the ``tsb - teb`` sensor offset.

    The heat exchanger cold side has to take the heat put into the primary
    water, ``P_ref = P_magnet + P_hyd + P_alim`` (``P_alim`` 0 while ``Ptot``
    is 0, interpolated across the power-on gaps), which uses no flowmeter.
    Model: ``tsb - teb = dT0 + D_L F_tau[k * P_ref / (rho*cp*debitbrut)]``,
    fitted on every sample with ``debitbrut`` above 100 m3/h (rest periods
    fix ``dT0``).

    Parameters
    ----------
    bal : :class:`~pandas.DataFrame`
        Output of :func:`energy_balance` (``P_magnet``, ``P_hyd``,
        ``P_alim``, ``Ptot_pupitre``, ``Q_hx_cold`` [MW]).
    debitbrut : :class:`~pandas.Series`
        River water flow used for *bal* [m3/h].
    keep : :class:`~pandas.Series`, optional
        Boolean mask of the samples allowed in the fit (``P_hyd`` uses the
        magnet flows, so :func:`flow_dropouts` are left out); all by default.

    Returns
    -------
    dict or None
        ``k`` (``debitbrut`` gain ``Q_meter / Q_true``, relative to
        *debitbrut*) [-], ``dT0`` (``tsb - teb`` offset) [K], ``delay`` [s],
        ``tau`` [s], ``rmse`` [K]; None without cold-side data.
    """
    deb = debitbrut.where(debitbrut > 100) / 3600  # [m3/s]
    dt = bal.Q_hx_cold * 1e6 / (RHO_CP * deb)  # tsb - teb as used [K]
    p_ref = bal.P_magnet + bal.P_hyd + _alim_heat(bal.P_alim, bal.Ptot_pupitre)
    x = p_ref * 1e6 / (RHO_CP * deb)
    computed = bal.P_alim.notna() | (bal.Ptot_pupitre <= 0)  # not a power-on gap
    valid = dt.notna() & x.notna() & computed
    if keep is not None:
        valid &= keep
    valid = valid.to_numpy()
    if valid.sum() < 2 * FIT_MAX_DELAY_S:
        return None
    fit = fit_lag_filter(
        dt.to_numpy(), np.zeros(len(dt)), [_filled(x)], valid, offset=True
    )
    return {
        "k": float(fit["theta"][0]),
        "dT0": fit["offset"],
        "delay": fit["delay"],
        "tau": fit["tau"],
        "rmse": fit["rmse"],
    }


def energy_balance(
    df: pd.DataFrame,
    wiring: dict[str, str],
    vt0: float,
    rt: float,
    pump_coef: float,
    conv_flow: float | None,
    delay: float,
    tau: float,
    talim_tau: float,
    ptot_pumps: bool = True,
    talim_delay: float = 0.0,
    talim_offset: float = 0.0,
) -> pd.DataFrame:
    """Compute power terms and temperature estimates on the merged 1 s grid.

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        Merged pigbrother channels and pupitre columns, regular 1 s grid.
    wiring : dict
        Magnet voltage channel fed by each supply group, from
        :func:`housing_wiring`; a group absent from it feeds no magnet.
    vt0 : float
        Thyristor threshold voltage [V].
    rt : float
        Thyristor slope resistance [Ohm].
    pump_coef : float
        Pump electrical power per pump at 1000 rpm [MW]; scaled as rpm**3.
    conv_flow : float or None
        Total cooling flow of the converter circuits [l/s]; None if unknown.
    delay : float
        Transport delay applied to the ``Tout`` estimate [s].
    tau : float
        Time constant of the ``Tout`` estimate [s].
    talim_tau : float
        Time constant of the ``TAlimout`` estimate [s].
    ptot_pumps : bool, optional
        Whether the pupitre ``Ptot`` includes the magnet pumps (default:
        True); if so, ``P_pump_el`` is subtracted from it to get ``P_alim``.
    talim_delay : float, optional
        Transport delay of the ``TAlimout`` estimate [s] (default: 0).
    talim_offset : float, optional
        Constant added to the ``TAlimout`` estimate [K] (default: 0), taken
        as an offset of the ``TAlimout`` reading: it is subtracted from
        ``TAlimout`` in ``F_alim_implied`` and the heat exchanger hot side.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Powers [MW] (``P_magnet``, ``P_busbar``, ``P_conv``, ``P_hyd``,
        ``P_pump_el``, per group where relevant), the power-supply losses
        from the interpolated ``Ptot`` ``P_alim`` (NaN while ``Ptot`` is 0 or
        where it would be negative), ``Pmagnet_pupitre`` and
        ``Ptot_pupitre`` [MW], temperatures [°C] (``Tin``, ``Tout``,
        ``Tout_est``, ``TAlimout``, ``TAlim_est``), calorimetric ratio
        ``k_cal`` [-], the power-supply cooling flow closing the ``TAlimout``
        balance (less ``talim_offset``) with ``P_alim`` ``F_alim_implied``
        [l/s], and the heat
        exchanger terms [MW]
        ``Q_hx_hot`` (pupitre), ``Q_hx_hot_bdd`` (SUPERVISION ``ted``/``tsd``,
        NaN without ``bdd_*`` columns) and ``Q_hx_cold``, with the sensor
        checks ``dT_ted`` = ``ted - Tout`` and ``dT_tsd`` = ``tsd - Tin`` [K].
    """
    out = pd.DataFrame(index=df.index)
    for gr, convs in CONVERTERS.items():
        p_mag = (
            df[wiring[gr]] * df[f"Courant_{gr}"]
            if gr in wiring
            else pd.Series(0.0, index=df.index)
        )
        p_dc = sum(df[f"Tension_{a}"] * df[f"Courant_{a}"] for a in convs)
        bridges = [df[f"{a}_p{p}"] for a in convs for p in BRIDGES]
        out[f"P_magnet_{gr}"] = p_mag / 1e6
        out[f"P_busbar_{gr}"] = (p_dc - p_mag) / 1e6
        out[f"P_conv_{gr}"] = (
            sum(2 * (vt0 * b.abs() + rt * b**2) for b in bridges) / 1e6
        )
    for term in ("P_magnet", "P_busbar", "P_conv"):
        out[term] = out[f"{term}_GR1"] + out[f"{term}_GR2"]
    out["Pmagnet_pupitre"] = df["Pmagnet"]
    out["P_hyd"] = (
        (df.HP1 - df.BP) * df.Flow1 + (df.HP2 - df.BP) * df.Flow2
    ) * 1e-4  # bar*l/s -> MW
    out["P_pump_el"] = pump_coef * ((df.Rpm1 / 1e3) ** 3 + (df.Rpm2 / 1e3) ** 3)
    # Ptot is sample-and-hold (a new value every ~5 s): interpolate between
    # updates so it does not trail the 1 s loads on ramps
    ptot = (
        df.Ptot.where(df.Ptot.diff() != 0)
        .interpolate(method="time", limit_area="inside")
        .fillna(df.Ptot)
    )
    p_alim = ptot - out.P_magnet - out.P_busbar - (out.P_pump_el if ptot_pumps else 0.0)
    # not computed while the supplies are off (Ptot 0) or where Ptot reads
    # below the loads it includes (below ~2 MW at power-on)
    out["P_alim"] = p_alim.where((df.Ptot > 0) & (p_alim >= 0))

    flow = (df.Flow1 + df.Flow2) / 1e3  # [m3/s]
    tin = (df.Tin1 + df.Tin2) / 2
    heat = out.P_magnet + out.P_hyd
    out["Tin"], out["Tout"], out["TAlimout"] = tin, df.Tout, df.TAlimout
    out["Tout_est"] = low_pass(tin + heat * 1e6 / (RHO_CP * flow), delay, tau)
    out["k_cal"] = RHO_CP * flow * (df.Tout - tin) / (heat * 1e6)
    talim = df.TAlimout - talim_offset  # TAlimout reading less its offset
    out["F_alim_implied"] = 1e3 * out.P_alim * 1e6 / (RHO_CP * (talim - tin))
    # power-supply circuit: transformer + converter losses (P_alim, 0 at rest)
    alim_rise = (
        _alim_heat(out.P_alim, df.Ptot) * 1e6 / (RHO_CP * conv_flow / 1e3)
        if conv_flow
        else np.nan
    )
    out["TAlim_est"] = (
        talim_offset + low_pass(tin + alim_rise, talim_delay, talim_tau)
        if conv_flow
        else np.nan
    )

    # heat exchanger: hot side = magnet branches (Tout) + power-supply return
    # (TAlimout less the offset of its estimate), both cooled down to Tin
    f_conv = (conv_flow or 0.0) / 1e3  # [m3/s]
    out["Ptot_pupitre"] = df["Ptot"]
    out["Q_hx_hot"] = RHO_CP * (flow * (df.Tout - tin) + f_conv * (talim - tin)) / 1e6
    bdd = "bdd_ted" in df
    if bdd:  # SUPERVISION ted/tsd: same points as Tout/Tin, other sensors
        out["Q_hx_hot_bdd"] = (
            RHO_CP
            * (flow * (df.bdd_ted - df.bdd_tsd) + f_conv * (talim - df.bdd_tsd))
            / 1e6
        )
    else:
        out["Q_hx_hot_bdd"] = np.nan
    out["dT_ted"] = df.bdd_ted - df.Tout if bdd else np.nan
    out["dT_tsd"] = df.bdd_tsd - tin if bdd else np.nan
    teb = df.bdd_teb.fillna(df.teb) if bdd else df.teb
    tsb = df.bdd_tsb.fillna(df.tsb) if bdd else df.tsb
    out["Q_hx_cold"] = RHO_CP * df.debitbrut / 3600 * (tsb - teb) / 1e6
    return out


def steady_segments(
    p: pd.Series, p_min: float = 1.0, tol: float = 0.2, min_len: int = 300
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return the steady plateaus of a power series.

    Parameters
    ----------
    p : :class:`~pandas.Series`
        Magnet power [MW] on a 1 s grid.
    p_min : float, optional
        Minimum power of a plateau [MW].
    tol : float, optional
        Maximum standard deviation over 5 min [MW].
    min_len : int, optional
        Minimum plateau length [s].

    Returns
    -------
    list of tuple
        ``(start, end)`` UTC timestamps of each plateau.
    """
    ok = (p.rolling(120, center=True, min_periods=60).median() > p_min) & (
        p.rolling(300, center=True, min_periods=150).std() < tol
    )
    seg = (ok != ok.shift()).cumsum()
    return [
        (s.index[0], s.index[-1])
        for _, s in ok[ok].groupby(seg[ok])
        if len(s) >= min_len
    ]


def _heat_in(bal: pd.DataFrame) -> pd.Series:
    """Heat put into the water ``P_magnet + P_hyd + P_alim`` [MW], ``P_alim`` 0 at rest."""
    return bal.P_magnet + bal.P_hyd + bal.P_alim.mask(bal.Ptot_pupitre <= 0, 0.0)


def _power_terms(s: pd.Series) -> dict:
    """Power split and heat exchanger terms from medians or energies of a balance."""
    total = s.P_magnet + s.P_busbar_GR1 + s.P_busbar_GR2 + s.P_pump_el + s.P_conv
    return {
        "P_mag": s.P_magnet,
        "P_bus_GR1": s.P_busbar_GR1,
        "P_bus_GR2": s.P_busbar_GR2,
        "P_pump_el": s.P_pump_el,
        "P_hyd": s.P_hyd,
        "P_alim": s.P_alim,
        "P_conv": s.P_conv,
        "Σ": total,
        "Ptot": s.Ptot_pupitre,
        "Ptot-Σ": s.Ptot_pupitre - total,
        "Q_hot": s.Q_hx_hot,
        "Q_cold": s.Q_hx_cold,
        "P_in": s.P_in,
        "hot/in": s.Q_hx_hot / s.P_in,
        "cold/in": s.Q_hx_cold / s.P_in,
        "Q_hot_bdd": s.Q_hx_hot_bdd,
    }


def summarize(bal: pd.DataFrame, settle: int = 120) -> pd.DataFrame:
    """Return the median of each term over every steady plateau.

    Parameters
    ----------
    bal : :class:`~pandas.DataFrame`
        Output of :func:`energy_balance`.
    settle : int, optional
        Seconds skipped at the start of each plateau [s].

    Returns
    -------
    :class:`~pandas.DataFrame`
        One row per plateau, indexed by its local start time: duration, power
        split with ``Σ = P_mag + P_bus_GR1 + P_bus_GR2 + P_pump_el + P_conv``
        compared with ``Ptot``, heat exchanger sides against the heat put into
        the water ``P_in = P_mag + P_hyd + P_alim`` [MW], temperatures [°C]
        and sensor checks [K].
    """
    bal = bal.assign(P_in=_heat_in(bal))
    rows = {}
    for t0, t1 in steady_segments(bal.P_magnet.fillna(bal.Pmagnet_pupitre)):
        s = bal.loc[t0 + pd.Timedelta(seconds=settle) : t1].median()
        start = t0.tz_localize("UTC").tz_convert(SITE_TZ).strftime("%H:%M:%S")
        rows[start] = {
            "dur[min]": (t1 - t0).total_seconds() / 60,
            **_power_terms(s),
            "Tin": s.Tin,
            "Tout": s.Tout,
            "Tout_est": s.Tout_est,
            "dTout": s.Tout - s.Tout_est,
            "k_cal": s.k_cal,
            "TAlim": s.TAlimout,
            "TAlim_est": s.TAlim_est,
            "F_alim_impl[l/s]": s.F_alim_implied,
            "ted-Tout": s.dT_ted,
            "tsd-Tin": s.dT_tsd,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def run_energy(bal: pd.DataFrame) -> pd.DataFrame:
    """Return the whole-run energy of each power term.

    Parameters
    ----------
    bal : :class:`~pandas.DataFrame`
        Output of :func:`energy_balance` on a 1 s grid.

    Returns
    -------
    :class:`~pandas.DataFrame`
        One row ``"run"`` with the power split and heat exchanger terms of
        :func:`summarize` as energies [MWh] (ratios of energies).
    """
    e = bal.assign(P_in=_heat_in(bal)).sum(min_count=1) / 3600
    return pd.DataFrame([_power_terms(e)], index=["run"])


def format_tables(terms: pd.DataFrame, bdd: bool) -> dict[str, pd.DataFrame]:
    """Lay out the power split and heat exchanger tables.

    Parameters
    ----------
    terms : :class:`~pandas.DataFrame`
        Output of :func:`summarize` or :func:`run_energy`.
    bdd : bool
        Whether SUPERVISION data are available: adds ``Q_hot_bdd`` and the
        ``ted - Tout``, ``tsd - Tin`` sensor checks.

    Returns
    -------
    dict
        ``"power split [MW]"`` (``P_pump_el (P_hyd)`` and ``P_alim (P_conv)``
        as text, ``Σ``, ``Ptot``, ``Ptot-Σ``) and ``"heat exchanger [MW]"``
        (``Q_hot``, ``Q_cold``, ``P_in``, ``hot/in``, ``cold/in``), values
        rounded to 3 decimals.
    """
    t = terms.round(3)

    def pair(a: str, b: str) -> pd.Series:
        return terms[a].map("{:.3f}".format) + terms[b].map(" ({:.3f})".format)

    power = t.reindex(columns=["dur[min]", "P_mag", "P_bus_GR1", "P_bus_GR2"])
    power = power.dropna(axis=1, how="all")
    power["P_pump_el (P_hyd)"] = pair("P_pump_el", "P_hyd")
    power["P_alim (P_conv)"] = pair("P_alim", "P_conv")
    power[["Σ", "Ptot", "Ptot-Σ"]] = t[["Σ", "Ptot", "Ptot-Σ"]]
    hx_cols = ["Q_hot", "Q_cold", "P_in", "hot/in", "cold/in"]
    if bdd:
        hx_cols += [c for c in ("Q_hot_bdd", "ted-Tout", "tsd-Tin") if c in t]
    return {"power split [MW]": power, "heat exchanger [MW]": t[hx_cols]}


def plot(bal: pd.DataFrame, path: Path, title: str) -> None:
    """Save powers, ``Tout``, ``TAlimout`` and heat exchanger balance to an image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = bal.index.tz_localize("UTC").tz_convert(SITE_TZ)
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 12))
    for col in ("P_magnet", "P_busbar", "P_conv", "P_hyd", "P_pump_el", "P_alim"):
        ax[0].plot(t, bal[col], label=col)
    ax[0].set_ylabel("power [MW]")
    ax[0].set_yscale("symlog", linthresh=0.1)
    ax[1].plot(t, bal.Tout, label="Tout measured")
    ax[1].plot(t, bal.Tout_est, label="Tout estimated")
    ax[1].plot(t, bal.Tin, label="Tin = (Tin1 + Tin2)/2")
    ax[1].set_ylabel("[°C]")
    ax[2].plot(t, bal.TAlimout, label="TAlimout measured")
    if bal.TAlim_est.notna().any():
        ax[2].plot(t, bal.TAlim_est, label="TAlimout estimated (P_alim)")
    ax[2].plot(t, bal.Tin, label="Tin = (Tin1 + Tin2)/2")
    ax[2].set_ylabel("[°C]")
    for series, label in (
        (bal.Q_hx_hot, "HX hot side (pupitre Tout/Tin)"),
        (bal.Q_hx_hot_bdd, "HX hot side (SUPERVISION ted/tsd)"),
        (bal.Q_hx_cold, "HX cold side (debitbrut, tsb - teb)"),
        (bal.P_magnet, "P_magnet"),
        (_heat_in(bal), "P_magnet + P_hyd + P_alim"),
        (bal.Ptot_pupitre, "Ptot (pupitre)"),
    ):
        if series.notna().any():
            ax[3].plot(t, series, label=label)
    ax[3].set_ylabel("power [MW]")
    for a in ax:
        a.legend(loc="upper right", fontsize=8)
        a.grid(alpha=0.3)
    ax[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def plot_raw(
    df: pd.DataFrame,
    wiring: dict[str, str],
    probes: dict[str, str],
    path: Path,
    title: str,
) -> None:
    """Save the recorded signals only (no estimate, no flow gain) to an image.

    A magnet flow repaired by :func:`repair_flows` is drawn as measured, with
    the rebuilt flow dashed.

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        Merged pigbrother, pupitre (and ``bdd_*`` SUPERVISION) columns on the
        pupitre 1 s UTC grid, flows before any gain (``Flow{g}_measured``
        where repaired).
    wiring : dict
        Magnet voltage channel fed by each supply group, from
        :func:`housing_wiring`.
    probes : dict
        Flow column of each magnet loop, from :func:`flow_probes`.
    path : :class:`~pathlib.Path`
        Image file to write.
    title : str
        Figure title.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = df.index.tz_localize("UTC").tz_convert(SITE_TZ)
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 12))
    ax[0].plot(t, df.Pmagnet, label="Pmagnet (pupitre)")
    ax[0].plot(t, df.Ptot, label="Ptot (pupitre)")
    for gr, tap in wiring.items():
        ax[0].plot(t, df[tap] * df[f"Courant_{gr}"] / 1e6, label=f"{tap} x I_{gr}")
    ax[0].set_ylabel("power [MW]")
    temps = ["Tin1", "Tin2", "Tout", "TAlimout", "teb", "tsb"]
    temps += [c for c in ("bdd_ted", "bdd_tsd", "bdd_teb", "bdd_tsb") if c in df]
    for col in temps:
        if col in df and df[col].notna().any():
            ax[1].plot(t, df[col], label=col)
    ax[1].set_ylabel("[°C]")
    for magnet, col in sorted(probes.items(), key=lambda p: p[1]):
        if f"{col}_measured" in df:  # repaired: show both
            ax[2].plot(t, df[f"{col}_measured"], label=f"{col} ({magnet})")
            rebuilt = df[col].where(df[col] != df[f"{col}_measured"])
            ax[2].plot(t, rebuilt, "k--", label=f"{col} ({magnet}) rebuilt")
        else:
            ax[2].plot(t, df[col], label=f"{col} ({magnet})")
    ax[2].set_ylabel("flow [l/s]")
    ax[3].plot(t, df.debitbrut, label="debitbrut (heat exchanger cold side)")
    ax[3].set_ylabel("flow [m3/h]")
    for a in ax:
        a.legend(loc="upper right", fontsize=8)
        a.grid(alpha=0.3)
    ax[2].legend(loc="lower center", fontsize=8)  # flows sit near the top
    ax[0].set_title(f"{title} (measured)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pupitre", type=Path, help="pupitre .txt file of the run")
    ap.add_argument(
        "pigbrother",
        type=Path,
        nargs="+",
        help="pigbrother Overview/Archive .tdms files",
    )
    ap.add_argument(
        "--vt0",
        type=float,
        default=1.0,
        help="thyristor threshold voltage [V] (default: 1.0)",
    )
    ap.add_argument(
        "--rt",
        type=float,
        default=1e-4,
        help="thyristor slope resistance [Ohm] (default: 1e-4)",
    )
    ap.add_argument(
        "--pump-coef",
        type=float,
        default=0.023,
        help="pump electrical power at 1000 rpm, per pump [MW] (default: 0.023)",
    )
    ap.add_argument(
        "--conv-flow",
        type=float,
        default=30.0,
        help="total power-supply cooling flow [l/s] (default: 30); 0 leaves the "
        "branch out of the heat exchanger balance and disables the TAlimout estimate",
    )
    ap.add_argument(
        "--delay", type=float, default=0.0, help="Tout transport delay [s] (default: 0)"
    )
    ap.add_argument(
        "--tau", type=float, default=0.0, help="Tout time constant [s] (default: 0)"
    )
    ap.add_argument(
        "--talim-tau",
        type=float,
        default=0.0,
        help="TAlimout time constant [s] (default: 0)",
    )
    ap.add_argument(
        "--talim-delay",
        type=float,
        default=0.0,
        help="TAlimout transport delay [s] (default: 0)",
    )
    ap.add_argument(
        "--talim-offset",
        type=float,
        default=0.0,
        help="TAlimout sensor offset [K]: added to the TAlimout estimate, "
        "subtracted from TAlimout in the implied supply flow and the heat "
        "exchanger hot side (default: 0)",
    )
    ap.add_argument(
        "--max-lag",
        type=int,
        default=120,
        help="pupitre/pigbrother time offset search range [s]",
    )
    ap.add_argument(
        "--bdd",
        type=Path,
        help="SUPERVISION bdd.csv export (teb, tsb, ted, tsd); needs duckdb",
    )
    ap.add_argument(
        "--housing",
        default="M9",
        choices=sorted(HOUSING_BASE),
        help="housing, for the supply group -> magnet wiring (default: M9)",
    )
    ap.add_argument(
        "--ptot-includes-pumps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ptot includes the magnet pumps: subtract the pump estimate to get "
        "P_alim (default: on)",
    )
    ap.add_argument(
        "--flow-gain",
        type=parse_flow_gain,
        nargs="+",
        default=[],
        metavar="KEY=K",
        help="flowmeter gain k = Q_meter/Q_true, the measured flow is divided by "
        "k; KEY: H (insert loop) or B (Bitters loop), mapped to Flow1/Flow2 by "
        "housing, HX (debitbrut, heat exchanger cold side); e.g. H=0.903 B=0.876",
    )
    ap.add_argument(
        "--repair-flows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="replace magnet flowmeter faults (dropouts, stuck or wrong values) "
        "by a flow rebuilt from the pump head HP - BP (default: on)",
    )
    ap.add_argument(
        "--hx-temp-offset",
        type=parse_temp_offset,
        nargs="+",
        default=[],
        metavar="KEY=DT",
        help="sensor offset T_sensor - T_true [K] subtracted from the river water "
        "temperatures (pupitre and SUPERVISION); KEY: teb or tsb; e.g. tsb=0.8",
    )
    ap.add_argument(
        "--fit-hx",
        action="store_true",
        help="fit the debitbrut gain and the tsb - teb offset so that the cold "
        "side takes P_magnet + P_hyd + P_alim, and use them (as HX=k and tsb=dT0, "
        "on top of --flow-gain and --hx-temp-offset)",
    )
    ap.add_argument(
        "--fit-tout",
        action="store_true",
        help="fit a common flowmeter gain k (H=B), the delay and time constant of "
        "the Tout estimate, and use them (on top of --flow-gain)",
    )
    ap.add_argument(
        "--fit-talim",
        action="store_true",
        help="fit the power-supply cooling flow, a constant offset, the delay and "
        "time constant of TAlimout from P_alim (when TAlimout is recorded), and "
        "use the flow as --conv-flow",
    )
    ap.add_argument("--csv", type=Path, help="write the 1 s balance to this CSV")
    ap.add_argument("--plot", type=Path, help="save a figure to this file")
    ap.add_argument(
        "--raw",
        action="store_true",
        help="the --plot figure shows recorded signals only (no estimate, flows "
        "as measured)",
    )
    args = ap.parse_args()
    if args.raw and not args.plot:
        ap.error("--raw needs --plot")

    pup = read_pupitre(args.pupitre)
    repaired = {}
    if args.repair_flows:
        pup, repaired = repair_flows(pup)
    pb = read_pigbrother(args.pigbrother)
    wiring, wiring_source = housing_wiring(args.housing, pup.index[0])
    for gr in CONVERTERS:  # a group missing from the files is fine only if it is off
        cols = [ch for _, ch in _group_channels(gr, wiring.get(gr))]
        pb = pb.reindex(columns=pb.columns.union(cols))
    p_ref = sum((pb[tap] * pb[f"Courant_{gr}"]).fillna(0) for gr, tap in wiring.items())
    offset, drift = estimate_clock(p_ref / 1e6, pup.Pmagnet, args.max_lag)
    pb = to_pupitre_clock(pb, offset, drift, pup.index[0])
    probes = flow_probes(args.housing, pup.index[0])

    raw = pb.join(pup, how="inner").asfreq("1s")
    for gr in CONVERTERS:
        off = raw[list(PUPITRE_CURRENT[gr])].abs().sum(axis=1) < ACTIVE_CURRENT_A
        cols = [ch for _, ch in _group_channels(gr, wiring.get(gr))]
        raw.loc[off, cols] = raw.loc[off, cols].fillna(0.0)
    if "TAlimout" not in raw:  # not recorded in every pupitre file
        raw["TAlimout"] = np.nan
    if args.bdd:  # same clock as the pupitre
        sup = read_supervision(args.bdd, raw.index[0], raw.index[-1])
        if sup.empty:
            print(f"warning: {args.bdd} has no data for this run")
        else:  # ~5 s samples -> 1 s grid, no interpolation across gaps > 15 s
            grid = sup.reindex(sup.index.union(raw.index)).interpolate(
                method="time", limit=15, limit_area="inside"
            )
            raw = raw.join(grid.reindex(raw.index))

    gains = dict(args.flow_gain)
    temp_offsets = dict(args.hx_temp_offset)
    delay, tau, conv_flow = args.delay, args.tau, args.conv_flow
    talim = {
        "delay": args.talim_delay,
        "tau": args.talim_tau,
        "offset": args.talim_offset,
    }

    def balance() -> tuple[pd.DataFrame, pd.DataFrame]:
        """Corrected inputs and balance with the current gains and parameters."""
        df = correct_temperatures(correct_flows(raw, gains, probes), temp_offsets)
        return df, energy_balance(
            df,
            wiring,
            args.vt0,
            args.rt,
            args.pump_coef,
            conv_flow,
            delay,
            tau,
            talim["tau"],
            args.ptot_includes_pumps,
            talim["delay"],
            talim["offset"],
        )

    df, bal = balance()
    # fits leave out flowmeter faults, detected on the measured flows
    keep = pd.Series(True, index=raw.index)
    measured = raw.copy()
    for col in ("Flow1", "Flow2"):
        if f"{col}_measured" in raw:
            measured[col] = raw[f"{col}_measured"]
            keep &= ~(raw[col] != raw[f"{col}_measured"]).where(raw[col].notna(), False)
    keep &= ~flow_dropouts(measured)
    fit_t = fit_tout(bal, df.Flow1 + df.Flow2, keep) if args.fit_tout else None
    fit_a = fit_talim(bal) if args.fit_talim else None
    if fit_t:
        gains = {
            **gains,
            "H": gains.get("H", 1.0) * fit_t["k"],
            "B": gains.get("B", 1.0) * fit_t["k"],
        }
        delay, tau = fit_t["delay"], fit_t["tau"]
    if fit_a:
        conv_flow = fit_a["conv_flow"]
        talim = {"delay": fit_a["delay"], "tau": fit_a["tau"], "offset": fit_a["dT0"]}
    if fit_t or fit_a:
        df, bal = balance()
    # after the Tout fit: P_hyd in the reference heat uses the corrected flows
    fit_h = fit_hx(bal, df.debitbrut, keep) if args.fit_hx else None
    if fit_h:
        gains["HX"] = gains.get("HX", 1.0) * fit_h["k"]
        temp_offsets["tsb"] = temp_offsets.get("tsb", 0.0) + fit_h["dT0"]
        df, bal = balance()

    print(f"run: {args.pupitre.name}")
    print(
        f"pigbrother clock: {offset:+.1f} s at pupitre start, drift "
        f"{drift * 3600:+.2f} s/h; moved onto the pupitre clock"
    )
    print(
        "flowmeter gains k = Q_meter/Q_true: "
        + (
            ", ".join(
                f"{k} ({'debitbrut' if k == 'HX' else probes[k]}) {g:.4g}"
                for k, g in gains.items()
            )
            or "none"
        )
    )
    if args.repair_flows:
        magnet = {col: key for key, col in probes.items()}
        done = [
            f"{col} ({magnet[col]}) {sum(n.values())} s "
            f"({', '.join(f'{flag} {k}' for flag, k in n.items())})"
            for col, n in repaired.items()
            if n
        ]
        print(
            "flowmeter faults repaired from the pump head: "
            + ("; ".join(done) or "none")
        )
    if (fit_t or fit_h) and not keep.all():
        print(
            f"fits: {int((~keep).sum())} s of magnet flowmeter faults left out "
            f"(repaired, or below {DROPOUT_FLOW:g} l/s while the pump runs)"
        )
    if fit_t:
        print(
            f"Tout fit: k = {fit_t['k']:.4f}, delay {fit_t['delay']} s, "
            f"tau {fit_t['tau']:.0f} s, rmse {fit_t['rmse']:.3f} K "
            f"(given parameters: {fit_t['rmse_given']:.3f} K) -> "
            f"--flow-gain H={gains['H']:.4g} B={gains['B']:.4g} "
            f"--delay {fit_t['delay']} --tau {fit_t['tau']:.0f}"
        )
        if fit_t["delay"] == FIT_MAX_DELAY_S or fit_t["tau"] == FIT_MAX_TAU_S:
            print("warning: Tout fit at the edge of its search range")
    if args.fit_talim and not fit_a:
        print("TAlimout fit skipped: no TAlimout or P_alim data")
    if fit_a:
        print(
            f"TAlimout fit: F_conv = {fit_a['conv_flow']:.1f} l/s, "
            f"dT0 = {fit_a['dT0']:+.2f} K, delay {fit_a['delay']} s, "
            f"tau {fit_a['tau']:.0f} s, rmse {fit_a['rmse']:.3f} K "
            f"-> --conv-flow {fit_a['conv_flow']:.1f} --talim-delay "
            f"{fit_a['delay']} --talim-tau {fit_a['tau']:.0f} "
            f"--talim-offset {fit_a['dT0']:.2f}"
        )
        if fit_a["delay"] == FIT_MAX_DELAY_S or fit_a["tau"] == FIT_MAX_TAU_S:
            print("warning: TAlimout fit at the edge of its search range")
    if args.fit_hx and not fit_h:
        print("heat exchanger fit skipped: no debitbrut/teb/tsb data")
    if fit_h:
        print(
            f"heat exchanger fit (reference P_magnet + P_hyd + P_alim): debitbrut "
            f"k = {fit_h['k']:.4f}, tsb - teb offset {fit_h['dT0']:+.3f} K, "
            f"delay {fit_h['delay']} s, tau {fit_h['tau']:.0f} s, "
            f"rmse {fit_h['rmse']:.3f} K -> --flow-gain HX={gains['HX']:.4g} "
            f"--hx-temp-offset tsb={temp_offsets['tsb']:.3g}"
        )
        if fit_h["delay"] == FIT_MAX_DELAY_S or fit_h["tau"] == FIT_MAX_TAU_S:
            print("warning: heat exchanger fit at the edge of its search range")
    if temp_offsets:
        print(
            "river water sensor offsets: "
            + ", ".join(f"{k} {v:+.3g} K" for k, v in temp_offsets.items())
        )
    print(
        f"wiring ({wiring_source}): "
        + ", ".join(f"{gr} -> {tap}" for gr, tap in wiring.items())
    )
    print(
        f"model: V_T0={args.vt0} V, r_T={args.rt} Ohm, pump {args.pump_coef} MW/krpm^3, "
        f"rho*cp={RHO_CP:.3g} J/(m3 K), Tout delay={delay} s tau={tau} s, "
        f"converter flow={conv_flow:.4g} l/s, TAlimout delay={talim['delay']} s "
        f"tau={talim['tau']} s offset={talim['offset']:+.3g} K, "
        f"Ptot {'includes' if args.ptot_includes_pumps else 'excludes'} pumps"
    )
    n_off = int((df.Ptot <= 0).sum())
    print(
        f"P_alim not computed: {n_off} s with Ptot = 0, "
        f"{int(bal.P_alim.isna().sum()) - n_off} s with Ptot below magnet + "
        "busbar + pumps"
    )
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    summary = summarize(bal)
    bdd = bool(bal.Q_hx_hot_bdd.notna().any())  # SUPERVISION data for this run
    tables = format_tables(summary, bdd)
    tables["temperatures [°C]"] = summary.reindex(
        columns=[
            "Tin",
            "Tout",
            "Tout_est",
            "dTout",
            "k_cal",
            "TAlim",
            "TAlim_est",
            "F_alim_impl[l/s]",
        ]
    ).round(3)
    notes = {
        "power split [MW]": "Σ = P_mag + P_bus_GR1 + P_bus_GR2 + P_pump_el + P_conv",
        "heat exchanger [MW]": "P_in = P_mag + P_hyd + P_alim",
    }
    for title, table in tables.items():
        note = f"; {notes[title]}" if title in notes else ""
        print(f"\nsteady plateaus, {title} (medians{note}):")
        print(table.to_string())
    for title, table in format_tables(run_energy(bal), bdd).items():
        print(f"\nwhole run, {title.replace('[MW]', '[MWh]')}:")
        print(table.to_string())

    if args.csv:
        bal.to_csv(args.csv, float_format="%.6g")
    if args.plot and args.raw:
        plot_raw(raw, wiring, probes, args.plot, args.pupitre.name)
    elif args.plot:
        plot(bal, args.plot, args.pupitre.name)


if __name__ == "__main__":
    main()
