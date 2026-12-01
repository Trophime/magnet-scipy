"""Energy balance, magnet and heat exchanger sides, for the runs of campaign cases.

Runs ``examples/energy_balance.py`` on every run listed in a case's
``provenance.json`` (pupitre file and pigbrother Overview), and stores, per run,
in ``<output-dir>``:

- ``<case>_<tag>_energy.csv``: the 1 s balance (powers, Tout/TAlimout estimates,
  ``Q_hx_hot``, ``Q_hx_cold``);
- ``<case>_<tag>_energy.png``: the figure of ``energy_balance.py``;
- ``<case>_<tag>_energy.txt``: its report (plateau tables, whole-run energies).

Example
-------
::

    python benchmarks/energy_balance_campaign.py examples/M9_M23072801_C4_long_plateaus
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path.home() / "LNCMIG-Data/records"


def run_case(case_dir: Path, out: Path, extra: list[str]) -> list[Path]:
    """Run the energy balance on every run of one case.

    Parameters
    ----------
    case_dir : :class:`~pathlib.Path`
        Case directory, e.g. ``examples/M9_M23072801_C4_long_plateaus``.
    out : :class:`~pathlib.Path`
        Output directory.
    extra : list of str
        Options passed to ``energy_balance.py``.

    Returns
    -------
    list of :class:`~pathlib.Path`
        Report files written.
    """
    case = case_dir.name.split("_")[2]  # M9_M23072801_C4_long_plateaus -> C4
    runs = json.loads((case_dir / "provenance.json").read_text())["runs"]
    reports = []
    for run in runs.values():
        stem = out / f"{case}_{run['tag']}_energy"
        cmd = [sys.executable, str(REPO / "examples/energy_balance.py"), str(ROOT / run["pupitre"]),
               *(str(ROOT / f) for f in run["overview"]), *extra,
               "--csv", f"{stem}.csv", "--plot", f"{stem}.png"]
        print(f"== {case} {run['tag']}", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        Path(f"{stem}.txt").write_text(res.stdout + res.stderr)
        print(res.stdout if res.returncode == 0 else res.stderr, flush=True)
        reports.append(Path(f"{stem}.txt"))
    return reports


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", type=Path, nargs="+", help="case directories")
    ap.add_argument("--output-dir", type=Path, default=REPO / "benchmarks/results/campaign/cooling/energy")
    ap.add_argument("--delay", default="22", help="Tout transport delay [s] (default: 22)")
    ap.add_argument("--tau", default="19", help="Tout time constant [s] (default: 19)")
    args = ap.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case_dir in args.cases:
        run_case(case_dir, args.output_dir, ["--delay", args.delay, "--tau", args.tau])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
