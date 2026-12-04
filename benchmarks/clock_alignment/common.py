"""Paths and small readers shared by the clock-alignment scripts."""

from pathlib import Path

import pandas as pd

RECORDS = Path.home() / "LNCMIG-Data/records"
PUPITRE = RECORDS / "srv-data-install"
PIGBROTHER = RECORDS / "pbsurv"
DEMO = Path.home() / "github/magnetdb-duckdb-demo"
CIRRUS_CSV = DEMO / "python_magnetrun/examples/runlogs/cirrus"  # server CSV exports, A1-A4/<day>_cirrus_out.csv
CIRRUS_MIRROR = Path.home() / "LNCMIG-Data/cirrus-test/cirrus"  # raw mirror, A1-A4/<day>_cirrus_out.log
CIRRUS_RAW_TOOLS = DEMO / "local_analysis/cirrus_raw_validation"  # rawlog.py + out/sessions.csv (git-ignored there)
OUT = Path(__file__).resolve().parents[1] / "results" / "clock_alignment"
TZ = "Europe/Paris"


def load_cirrus_csv(feed: str, day: str) -> pd.DataFrame:
    """Load one Cirrus CSV export, deduplicated.

    Parameters
    ----------
    feed : str
        Rectifier, ``"A1"`` to ``"A4"``.
    day : str
        Day as ``"YYYY-MM-DD"``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Rows with a ``Time`` (first copy only, repeated downloads removed),
        ``Date`` as naive local (Europe/Paris) datetime and ``T`` the
        controller clock [s].
    """
    df = pd.read_csv(CIRRUS_CSV / feed / f"{day}_cirrus_out.csv", dtype=str)
    df = df.dropna(subset=["Time"]).drop_duplicates(subset=["Time", "Message", "Type"])
    df["Date"] = pd.to_datetime(df.Date)
    df["T"] = df.Time.astype(float)
    return df


def setpoints(feed: str, day: str) -> pd.DataFrame:
    """Return the setpoint commands of one feed and day from the Cirrus CSV export.

    Parameters
    ----------
    feed : str
        Rectifier, ``"A1"`` to ``"A4"``.
    day : str
        Day as ``"YYYY-MM-DD"``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        ``Date`` (naive local), ``utc`` (naive UTC), ``target`` [A] and
        ``prev`` (previous target) [A], sorted by time.
    """
    c = load_cirrus_csv(feed, day)
    s = c[c.Message.str.contains("A depuis RS485")].copy()
    s["target"] = s.Message.str.extract(r"de ([\d.]+) A")[0].astype(float)
    s = s.sort_values("Date")
    s["prev"] = s.target.shift()
    s["utc"] = s.Date.dt.tz_localize(TZ).dt.tz_convert("UTC").dt.tz_localize(None)
    return s[["Date", "utc", "target", "prev"]].reset_index(drop=True)
