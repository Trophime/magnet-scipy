"""Numerical commissioning of a magnet or an assembly (Axi models only).

Pipeline, one ``--stages`` entry per step, run in this order:

``select``
    Find the commissioning experiment of each magnet in the magnetdb DuckDB.
    A magnet is commissioned in the first assembly that contains it
    (``assembly_magnets``, ordered by ``assemblies.commissioned_at``). The
    experiments of that assembly are scanned in time order; the signature of
    the magnet current (``IH`` for an insert, ``IB`` for Bitters) is computed
    with :class:`python_magnetrun.signature.Signature`, and an experiment is a
    commissioning when it holds a descending staircase ``PDPD…PDP`` of at
    least ``--min-plateaux`` plateaux, each ``--min-plateau-s`` long and
    ``--min-step`` below the previous one. With ``--magnet``, only that
    magnet is searched; with ``--assembly`` alone, each of its magnets is;
    with neither, every insert and Bitters magnet of the DuckDB is (other
    types are listed as skipped). Writes ``<wd>/commissioning_runs.json``
    and prints a summary table.
``flow``
    Fit the water flow params of each magnet on its commissioning
    experiments: python_magnetrun loads the pupitre files (housing of the
    first assembly) and :mod:`python_magnetcooling.fitting` fits pump speed,
    flow, inlet pressure and back pressure. Writes
    ``<wd>/<magnet>-flow_params.json``.
``setup``
    Feel++ cfg/json and geometry YAMLs from the magnetdb DuckDB, via
    ``setup_simulation()`` of ``magnetdb-duckdb-demo/to_duckdb`` (which calls
    ``python_magnetsetup.setup.setup()``). Writes ``<wd>/setup/``.
``venv``
    One-off: an overlay venv on the Python of the Feel++ image, with system
    site-packages (Feel++), holding the local python_magnetcooling,
    python_magnetworkflows, python_magnetgeo and python_magnetgmsh (editable).
``mesh``
    In the Feel++ image: CAD and mesh with ``python_magnetgmsh.cli`` (air box
    for magnetic models; ``--thickslit`` when the target holds a Bitters
    magnet, so the cooling slits are channels with both walls in their
    ``Slit`` markers), partition with ``feelpp_mesh_partitioner``, and point
    the cfg ``mesh.filename`` to the partitioned mesh. Also used for the
    setups of ``fem_inductance_matrix.py``.
``run``
    In the Feel++ image: ``mpirun -np NP python -m
    python_magnetworkflows.commissioning`` with the ``--mdata`` built from the
    currents, the flow params and the magnet types. Results
    (``measures.csv``, with an added ``Tw_input[C]`` column, ``*.measures/``)
    and Feel++ fields go to ``<wd>/setup/feelppdb/<cfg directory>/np_<NP>/``.
    With ``--tw-input T …`` [°C], one run per inlet water temperature, each
    in a copy ``<wd>/Tw_input<T>C/setup`` of the (never run) ``<wd>/setup``
    with every ``Tw_*`` input set to T.

Run the host stages (``select``, ``flow``, ``setup``) with a Python that has
python_magnetrun, python_magnetcooling, python_magnetsetup and duckdb, e.g. the
``magnetdb-duckdb-demo`` venv. The image stages need ``singularity`` and
``uv`` (host binary, reached through the home bind). Keep ``--wd`` short: the
Feel++ export paths under it must stay below 256 characters. See
``prompts/numerical_commissioning_M23072801.md``.

Example
-------
::

    PY=~/github/magnetdb-duckdb-demo/.venv/bin/python
    $PY examples/numerical_commissioning.py --stages venv
    $PY examples/numerical_commissioning.py --wd ~/runs/M23072801 \\
        --magnet M23072801 --current M23072801=31000 --step 1000 --nsteps 31 \\
        --model thmag_hcurl --nonlinear --cooling gradHZ --np 4
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HOME = Path.home()
REPOS = HOME / "github"
DUCKDB_DEMO = REPOS / "magnetdb-duckdb-demo" / "to_duckdb"
FEELPP_IMAGE = HOME / "singularity" / "feelpp-v0.112.0-trixie.sif"
# Local repos installed (editable) in the overlay venv of the Feel++ image,
# relative to --repos. python_magnetcooling: the python_magnetworkflows
# submodule, the version the workflow is pinned to (AxialDiscretization).
VENV_REPOS = (
    "python_magnetworkflows/python_magnetcooling",
    "python_magnetworkflows",
    "python_magnetgeo",
    "python_magnetgmsh",
)
STAGES = ("select", "flow", "setup", "venv", "mesh", "run")
AIR = ("8", "6")  # air box (infty_Rratio, infty_Zratio) for magnetic models
GROUP = "Courants_Alimentations"
RUNS_JSON = "commissioning_runs.json"
# Top-level YAML tag of a magnet -> python_magnetworkflows magnet type.
MAGNET_TYPES = {"Insert": "helix", "Bitters": "bitter"}
# magnets.type in DuckDB -> pupitre role suffix (IH, FlowH, … / IB, FlowB, …).
ROLE = {"insert": "H", "bitters": "B"}


def latest_db(directory: Path = DUCKDB_DEMO) -> Path:
    """Return the most recently modified ``magnetdb-*.duckdb`` in *directory*.

    Parameters
    ----------
    directory : :class:`~pathlib.Path`
        Folder holding the DuckDB snapshots.

    Returns
    -------
    :class:`~pathlib.Path`
        Newest snapshot by modification time.

    Raises
    ------
    FileNotFoundError
        If there is no ``magnetdb-*.duckdb`` in *directory*.
    """
    dbs = sorted(directory.glob("magnetdb-*.duckdb"), key=lambda p: p.stat().st_mtime)
    if not dbs:
        raise FileNotFoundError(f"no magnetdb-*.duckdb in {directory}")
    return dbs[-1]


def _name_value(text: str) -> tuple[str, str]:
    """argparse type for ``NAME=VALUE``."""
    name, sep, value = text.partition("=")
    if not sep or not name or not value:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    return name, value


def _run(cmd: list[str], dry_run: bool) -> None:
    """Print *cmd*, then run it unless *dry_run*; raise on failure."""
    print(f"$ {' '.join(cmd)}", flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def _in_image(image: Path, cmd: list[str], cwd: Path) -> list[str]:
    """Wrap *cmd* in ``singularity exec`` of *image*, started in *cwd*."""
    return ["singularity", "exec", "--pwd", str(cwd), str(image), *cmd]


# --------------------------------------------------------------------------
# select: commissioning experiments from DuckDB
# --------------------------------------------------------------------------


def _duckdb_demo_path(duckdb_demo: Path) -> None:
    """Put ``to_duckdb`` and its ``demos`` folder on ``sys.path``."""
    for path in (duckdb_demo, duckdb_demo / "demos"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def first_assembly(con, magnet: str) -> tuple[str, str]:
    """Return the first assembly holding *magnet*, where it was commissioned.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Open connection to the magnetdb DuckDB.
    magnet : str
        Magnet name.

    Returns
    -------
    tuple of str
        ``(assembly, housing)`` with the earliest ``commissioned_at``.

    Raises
    ------
    SystemExit
        If no assembly contains *magnet*.
    """
    row = con.execute(
        """SELECT a.name, a.housing FROM assembly_magnets am
           JOIN assemblies a ON a.name = am.assembly_name
           WHERE am.magnet_name = ?
           ORDER BY a.commissioned_at NULLS LAST, a.name LIMIT 1""",
        [magnet],
    ).fetchone()
    if row is None:
        raise SystemExit(f"select: no assembly contains {magnet}")
    return row


def descending_staircase(
    regimes: list[str],
    changes: list[int],
    t: np.ndarray,
    current: np.ndarray,
    min_plateau: float,
    min_step: float,
) -> list[tuple[float, float]]:
    """Return the longest descending staircase ``P D P D … P`` of a signature.

    Parameters
    ----------
    regimes : list of str
        Compacted signature regimes (``"U"``, ``"P"``, ``"D"``).
    changes : list of int
        Positional index of the start of each regime.
    t : :class:`~numpy.ndarray`
        Time [s].
    current : :class:`~numpy.ndarray`
        |I| of the magnet [A].
    min_plateau : float
        Shortest plateau kept [s].
    min_step : float
        Smallest current drop between two plateaux [A].

    Returns
    -------
    list of tuple of float
        ``(mean current [A], duration [s])`` of each plateau of the longest
        staircase, in time order; empty if there is none.
    """
    bounds = list(changes) + [len(t) - 1]
    best: list[tuple[float, float]] = []
    run: list[tuple[float, float]] = []
    last = -2  # regime index of the last plateau in run
    for k, regime in enumerate(regimes):
        if regime != "P":
            continue
        start, end = bounds[k], bounds[k + 1]
        plateau = (float(current[start : end + 1].mean()), float(t[end] - t[start]))
        if plateau[1] < min_plateau:
            run = []
        elif (
            run
            and last == k - 2
            and regimes[k - 1] == "D"
            and run[-1][0] - plateau[0] >= min_step
        ):
            run.append(plateau)
        else:
            run = [plateau]
        last = k
        if len(run) > len(best):
            best = list(run)
    return best


def find_commissioning(
    con, magnet: str, role: str, a: argparse.Namespace
) -> tuple[str, str, list[dict]]:
    """Scan the first assembly of *magnet* for its commissioning experiments.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Open connection to the magnetdb DuckDB.
    magnet : str
        Magnet name.
    role : str
        Pupitre role suffix, ``"H"`` (insert) or ``"B"`` (Bitters).
    a : :class:`argparse.Namespace`
        Parsed command line (staircase criteria, ``records_base``).

    Returns
    -------
    tuple
        ``(assembly, housing, matches)``; each match holds ``name``,
        ``file`` (absolute path), ``users`` (acronyms of the ``users``
        sessions holding the experiment), ``signature`` and ``plateaux``
        (``[mean current [A], duration [s]]`` per step).
    """
    from magnet_first_signatures import _compress
    from populate import _SRV_SUBDIR
    from python_magnetrun.MagnetRun import load_mrun
    from python_magnetrun.signature import Signature
    from python_magnetrun.utils.narwhals_compat import to_pandas

    assembly, housing = first_assembly(con, magnet)
    rows = con.execute(
        "SELECT id, name, file FROM experiments WHERE assembly_name = ? ORDER BY name",
        [assembly],
    ).fetchall()
    key = f"I{role}"
    print(f"{magnet}: first assembly {assembly} ({housing}), {len(rows)} experiments")
    matches = []
    for exp_id, name, file in rows:
        path = Path(file)
        if not path.is_absolute():
            path = a.records_base / _SRV_SUBDIR / housing / file
        try:
            md = load_mrun(str(path), housing=housing).getMData()
            df = to_pandas(md.getData(["t", key]))
            sig = Signature.from_mdata(md, key, "t", a.signature_threshold)
            sig.compact()
        except Exception as exc:  # noqa: BLE001 - malformed files raise many types
            print(f"  skip {name}: {type(exc).__name__}: {exc}")
            continue
        steps = descending_staircase(
            list(sig.regimes),
            list(sig.changes),
            df["t"].to_numpy(float),
            df[key].abs().to_numpy(float),
            a.min_plateau_s,
            a.min_step,
        )
        if len(steps) < a.min_plateaux:
            continue
        signature = _compress("".join(sig.regimes))
        users = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT acronym FROM users "
                "WHERE list_contains(experiments_ids, ?) ORDER BY acronym",
                [exp_id],
            ).fetchall()
        ]
        print(
            f"  {name}: {signature[:60]}, {len(steps)} plateaux "
            f"{steps[0][0]:.0f} -> {steps[-1][0]:.0f} A, "
            f"user {', '.join(users) or '?'}"
        )
        matches.append(
            {
                "name": name,
                "file": str(path),
                "users": users,
                "signature": signature,
                "plateaux": [[round(i, 1), round(d, 1)] for i, d in steps],
            }
        )
        if len(matches) >= a.max_matches:
            break
    return assembly, housing, matches


def stage_select(a: argparse.Namespace) -> None:
    """Write ``<wd>/commissioning_runs.json`` for the magnets of the target."""
    import duckdb

    _duckdb_demo_path(a.duckdb_demo)
    if a.records_base is None:
        from populate import _RECORDS_BASE

        a.records_base = Path(_RECORDS_BASE)
    con = duckdb.connect(str(a.db), read_only=True)
    print(f"select from {a.db}")
    every = not (a.magnet or a.assembly)
    try:
        if a.magnet:
            magnets = [a.magnet]
        elif a.assembly:
            magnets = [
                r[0]
                for r in con.execute(
                    "SELECT magnet_name FROM assembly_magnets WHERE assembly_name = ?",
                    [a.assembly],
                ).fetchall()
            ]
        else:
            magnets = [
                r[0]
                for r in con.execute(
                    "SELECT name FROM magnets ORDER BY type, name"
                ).fetchall()
            ]
        types = dict(
            con.execute(
                "SELECT name, type FROM magnets WHERE list_contains(?, name)",
                [magnets],
            ).fetchall()
        )
        runs = {}
        for magnet in magnets:
            mtype = types.get(magnet)
            if mtype not in ROLE:
                if every:
                    print(f"{magnet}: type {mtype!r} has no pupitre role, skipped")
                    runs[magnet] = {"type": mtype, "experiments": []}
                    continue
                raise SystemExit(f"select: {magnet} has unsupported type {mtype!r}")
            assembly, housing, matches = find_commissioning(con, magnet, ROLE[mtype], a)
            if not matches:
                print(f"  no commissioning experiment found for {magnet}")
            runs[magnet] = {
                "type": mtype,
                "assembly": assembly,
                "housing": housing,
                "experiments": matches,
            }
    finally:
        con.close()
    out = a.wd / RUNS_JSON
    out.write_text(json.dumps(runs, indent=2) + "\n")
    print(f"-> {out}\n")
    print(_runs_table(runs))


def _runs_table(runs: dict) -> str:
    """Return the commissioning experiments of *runs* as a Markdown table.

    The experiment is given as ``<housing>/<file>``, its path under the
    pupitre records folder (``srv-data-install``).
    """
    lines = [
        "| magnet | type | first assembly | housing "
        "| commissioning file (srv-data-install/) | user | plateaux | I [A] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for magnet, run in runs.items():
        head = f"| {magnet} | {run['type']} | {run.get('assembly', '—')} "
        head += f"| {run.get('housing', '—')} "
        if not run["experiments"]:
            reason = "skipped (type)" if "assembly" not in run else "none found"
            lines.append(head + f"| {reason} | | | |")
        for exp in run["experiments"]:
            steps = exp["plateaux"]
            users = ", ".join(exp.get("users", [])) or "—"
            lines.append(
                head + f"| {run['housing']}/{Path(exp['file']).name} | {users} "
                f"| {len(steps)} | {steps[0][0]:.0f} → {steps[-1][0]:.0f} |"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# flow: water flow params from the commissioning experiments
# --------------------------------------------------------------------------


def load_hydraulics(files: list[str], housing: str, role: str) -> dict[str, np.ndarray]:
    """Load the hydraulics of one magnet from pupitre files.

    Parameters
    ----------
    files : list of str
        Pupitre files (any format python_magnetrun reads).
    housing : str
        Housing name, e.g. ``"M9"``; selects the wiring of the supplies.
    role : str
        Pupitre role suffix, ``"H"`` (insert) or ``"B"`` (Bitters).

    Returns
    -------
    dict of str to :class:`~numpy.ndarray`
        ``current`` (|I|) [A], ``pump_speed`` [rpm], ``flow_rate`` [l/s],
        ``pressure`` and ``back_pressure`` [bar], ``tin`` (inlet water
        temperature) [°C], NaN rows dropped.
    """
    from python_magnetrun.analysis.loaders import load_files_data

    # Role names of the housing config (IH = Idcct1 + Idcct2 on M9, FlowH, …).
    keys = {
        "current": f"I{role}",
        "pump_speed": f"Rpm{role}",
        "flow_rate": f"Flow{role}",
        "pressure": f"HP{role}",
        "back_pressure": "BP",
        "tin": f"Tin{role}",
    }
    df = load_files_data(files, housing, GROUP, list(keys.values()))
    df = df[list(keys.values())].dropna()
    data = {k: df[c].to_numpy(float) for k, c in keys.items()}
    data["current"] = np.abs(data["current"])
    return data


def fit_flow_params(
    data: dict[str, np.ndarray], imax: float | None = None, threshold: float = 300.0
) -> dict:
    """Fit the WaterFlow params of one magnet.

    Parameters
    ----------
    data : dict of str to :class:`~numpy.ndarray`
        Output of :func:`load_hydraulics`.
    imax : float, optional
        Current at full pump speed [A]; default: detected from the pump speed
        saturation (``detect_imax`` of ``fit_M23072801_flow_params.py``).
    threshold : float
        Samples with |I| below are dropped [A].

    Returns
    -------
    dict
        Flow params in the format of
        :func:`python_magnetcooling.waterflow_factory.from_flow_params`.
    """
    from fit_M23072801_flow_params import detect_imax
    from python_magnetcooling.fitting import (
        compute_back_pressure_stats,
        fit_flow_rate,
        fit_pressure,
        fit_pump_speed_simple,
    )

    keep = data["current"] > threshold
    i, vp, flow, hp, bp = (
        data[k][keep]
        for k in ("current", "pump_speed", "flow_rate", "pressure", "back_pressure")
    )
    if imax is None:
        imax = detect_imax(i, vp)
    pump = fit_pump_speed_simple(i, vp, imax)
    flow_fit = fit_flow_rate(i, flow, pump)
    hp_fit = fit_pressure(i, hp, pump)
    bp_mean, bp_std = compute_back_pressure_stats(bp)
    print(f"  {keep.sum()} samples above {threshold:g} A, Imax = {imax:.0f} A")
    for name, fit in (("pump", pump.fit_result), ("flow", flow_fit), ("HP", hp_fit)):
        print(f"  {name:5s} R2 = {fit.r_squared:.5f}")
    print(
        f"  BP = {bp_mean:.3f} ± {bp_std:.3f} bar, Tin = {data['tin'][keep].mean():.2f} °C"
    )
    return {
        "Vp0": {"value": pump.vp0, "unit": "rpm"},
        "Vpmax": {"value": pump.vpmax, "unit": "rpm"},
        "F0": {"value": float(flow_fit.parameters[0]), "unit": "l/s"},
        "Fmax": {"value": float(flow_fit.parameters[1]), "unit": "l/s"},
        "Pmax": {"value": float(hp_fit.parameters[1]), "unit": "bar"},
        "Pmin": {"value": float(hp_fit.parameters[0]), "unit": "bar"},
        "BP": {"value": bp_mean, "unit": "bar"},
        "Imax": {"value": float(imax), "unit": "A"},
    }


def stage_flow(a: argparse.Namespace) -> None:
    """Write ``<wd>/<magnet>-flow_params.json`` from ``commissioning_runs.json``."""
    runs = json.loads((a.wd / RUNS_JSON).read_text())
    for name, run in runs.items():
        files = [e["file"] for e in run["experiments"]]
        if not files:
            print(f"flow params of {name}: no commissioning experiment, skipped")
            continue
        print(f"flow params of {name} ({run['assembly']}, {len(files)} experiments):")
        data = load_hydraulics(files, run["housing"], ROLE[run["type"]])
        try:
            params = fit_flow_params(data, a.imax.get(name), a.threshold)
        except RuntimeError as exc:  # detect_imax: no pump saturation in the data
            print(
                f"  skipped: {exc} (max |I| = {data['current'].max():.0f} A); "
                f"use --imax {name}=I or more experiments (--max-matches)"
            )
            continue
        out = a.wd / f"{name}-flow_params.json"
        out.write_text(json.dumps(params, indent=4) + "\n")
        print(f"  -> {out}")


# --------------------------------------------------------------------------
# setup: Feel++ files from DuckDB
# --------------------------------------------------------------------------


def stage_setup(a: argparse.Namespace) -> None:
    """Write the Feel++ setup of the target in ``<wd>/setup`` from DuckDB."""
    _duckdb_demo_path(a.duckdb_demo)
    from setup_simulation import setup_simulation

    if a.assembly is None:
        import duckdb

        with duckdb.connect(str(a.db), read_only=True) as con:
            a.assembly, _ = first_assembly(con, a.magnet)
    print(f"setup of {a.magnet or a.assembly} in {a.assembly} from {a.db}")
    setup_simulation(
        a.assembly,
        a.setup_dir,
        {name: float(value) for name, value in a.current.items()},
        model=a.model,
        magnet=a.magnet,
        db_path=a.db,
        geom="Axi",
        cooling=a.cooling,
        nonlinear=a.nonlinear,
        force=a.force,
    )


def setup_state(setup_dir: Path) -> dict:
    """Return the ``setup.json`` record written by the ``setup`` stage.

    Parameters
    ----------
    setup_dir : :class:`~pathlib.Path`
        Output folder of the ``setup`` stage.

    Returns
    -------
    dict
        The record; ``setup_state`` holds ``cfgfile``, ``yamlfile``,
        ``meshfile``, … relative to *setup_dir*.
    """
    return json.loads((setup_dir / "setup.json").read_text())


class _TagLoader(yaml.SafeLoader):
    """SafeLoader that keeps unknown tags (``!<Insert>`` …) as ``__tag__``."""


def _tagged(loader, tag, node):
    """Construct a tagged node as a plain mapping, sequence or scalar."""
    name = tag.lstrip("!").strip("<>")
    if isinstance(node, yaml.MappingNode):
        data = loader.construct_mapping(node, deep=True)
        data["__tag__"] = name
        return data
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_TagLoader.add_multi_constructor("", _tagged)


def load_geometry(path: Path) -> dict:
    """Load a python_magnetgeo YAML file without python_magnetgeo.

    Parameters
    ----------
    path : :class:`~pathlib.Path`
        Geometry YAML (``!<Insert>``, ``!<Bitters>``, ``!<Supras>``,
        ``!<Assembly>``).

    Returns
    -------
    dict
        The mapping, with the top-level tag under ``"__tag__"``.
    """
    return yaml.load(path.read_text(), Loader=_TagLoader)  # noqa: S506 - SafeLoader subclass


def _name(item) -> str:
    """Name of an inline YAML object or of a file reference."""
    return item["name"] if isinstance(item, dict) else str(item)


def _magnets(geom: dict, geometries: Path) -> list[dict]:
    """Magnets of a geometry: itself, or the members of an Assembly."""
    if geom.get("__tag__") != "Assembly":
        return [geom]
    return [
        item if isinstance(item, dict) else load_geometry(geometries / f"{item}.yaml")
        for item in geom["magnets"]
    ]


def has_bitters(setup_dir: Path) -> bool:
    """Tell whether the target of a setup is, or holds, a Bitters magnet.

    Parameters
    ----------
    setup_dir : :class:`~pathlib.Path`
        Output folder of the ``setup`` stage.

    Returns
    -------
    bool
        True if the target YAML is a ``Bitters`` magnet or an ``Assembly``
        with a ``Bitters`` member.
    """
    geometries = setup_dir / "geometries"
    target = load_geometry(geometries / setup_state(setup_dir)["setup_state"]["yamlfile"])
    return any(
        MAGNET_TYPES.get(magnet.get("__tag__")) == "bitter"
        for magnet in _magnets(target, geometries)
    )


# --------------------------------------------------------------------------
# venv: overlay venv for the Feel++ image
# --------------------------------------------------------------------------


def stage_venv(a: argparse.Namespace) -> None:
    """Create the overlay venv of the Feel++ image and install the local repos."""
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("venv: uv not found on PATH")
    py = a.venv / "bin" / "python"
    if not py.exists():
        _run(
            _in_image(
                a.image,
                [
                    uv,
                    "venv",
                    "--python",
                    "/usr/bin/python3",
                    "--system-site-packages",
                    str(a.venv),
                ],
                a.repos,
            ),
            a.dry_run,
        )
    # --no-sources: use the local repos, not the git pins of [tool.uv.sources];
    # editable_mode=compat: a .pth, so a repo folder never shadows its package.
    install = [uv, "pip", "install", "--no-sources", "--python", str(py)]
    install += ["--config-settings", "editable_mode=compat"]
    for repo in VENV_REPOS:
        install += ["-e", str(a.repos / repo)]
    _run(_in_image(a.image, install, a.repos), a.dry_run)
    check = "import feelpp.core, gmsh, python_magnetgmsh, python_magnetworkflows.commissioning"
    _run(_in_image(a.image, [str(py), "-c", check], a.repos), a.dry_run)


# --------------------------------------------------------------------------
# mesh: CAD + mesh (python_magnetgmsh), partition, cfg update
# --------------------------------------------------------------------------


def stage_mesh(a: argparse.Namespace) -> None:
    """Mesh the target with python_magnetgmsh, partition it, update the cfg."""
    state = setup_state(a.setup_dir)["setup_state"]
    geometries = a.setup_dir / "geometries"
    py = str(a.venv / "bin" / "python")

    mesh = [py, "-m", "python_magnetgmsh.cli", state["yamlfile"], "--mesh"]
    if "mag" in a.model or "mqs" in a.model:
        mesh += ["--air", *AIR]
    if has_bitters(a.setup_dir):
        # cracks keep one side of each internal slit in its Slit marker: the
        # slit flux then misses part of the Joule power (energy check fails)
        mesh.append("--thickslit")
    _run(_in_image(a.image, mesh, geometries), a.dry_run)

    msh = geometries / state["meshfile"]
    partition = [
        "feelpp_mesh_partitioner",
        "--ifile",
        str(msh),
        "--odir",
        str(geometries),
    ]
    partition += ["--part", str(a.np), "--dim", "2", "--mesh.scale=0.001"]
    _run(_in_image(a.image, partition, a.setup_dir), a.dry_run)

    cfg = a.setup_dir / state["cfgfile"]
    line = f"mesh.filename=$cfgdir/geometries/{msh.stem}_p{a.np}.json"
    print(f"{cfg.name}: {line}")
    if not a.dry_run:
        text = re.sub(r"^mesh\.filename=.*$", line, cfg.read_text(), flags=re.M)
        cfg.write_text(text)


# --------------------------------------------------------------------------
# run: commissioning
# --------------------------------------------------------------------------


def magnet_type(yamlfile: Path) -> str:
    """Return the python_magnetworkflows type of a magnet from its YAML tag.

    Parameters
    ----------
    yamlfile : :class:`~pathlib.Path`
        Magnet geometry YAML written by the ``setup`` stage.

    Returns
    -------
    str
        ``"helix"`` for an ``Insert``, ``"bitter"`` for ``Bitters``.

    Raises
    ------
    ValueError
        For any other top-level tag (Supras are not handled by the workflow).
    """
    first = yamlfile.read_text().splitlines()[0]
    tag = re.match(r"!<(\w+)>", first)
    if tag is None or tag.group(1) not in MAGNET_TYPES:
        raise ValueError(f"{yamlfile}: unsupported magnet {first!r}")
    return MAGNET_TYPES[tag.group(1)]


def build_mdata(a: argparse.Namespace, record: dict) -> dict:
    """Build the ``--mdata`` of python_magnetworkflows.commissioning.

    Parameters
    ----------
    a : :class:`argparse.Namespace`
        Parsed command line (currents, steps, flow files, inductances,
        fuzzy factors).
    record : dict
        ``setup.json`` of the target.

    Returns
    -------
    dict
        ``{magnet: {"value", "steplist", "type", "filter", "flow"[,
        "inductance", "heatCorrelationFuzzyFactor"]}}``; currents [A],
        inductance [H].
    """
    single = record["target_type"] == "magnet"
    mdata = {}
    for name, value in a.current.items():
        i0 = float(value)
        steps = [i0 - k * a.step for k in range(a.nsteps)] if a.step else [i0]
        steps = [i for i in steps if i > 0]
        flow = Path(a.flow.get(name, a.wd / f"{name}-flow_params.json")).resolve()
        if not flow.exists():
            raise SystemExit(
                f"run: no flow params for {name}: {flow} (stage flow or --flow)"
            )
        entry = {
            "value": steps[0],
            "steplist": steps,
            "type": magnet_type(a.setup_dir / "geometries" / f"{name}.yaml"),
            # single magnet setup: no prefix on the json parameters
            "filter": "" if single else f"{name}_",
            "flow": str(flow),
        }
        if name in a.inductance:
            entry["inductance"] = float(a.inductance[name])
        if name in a.fuzzy:
            entry["heatCorrelationFuzzyFactor"] = float(a.fuzzy[name])
        mdata[name] = entry
    return mdata


def set_tw_input(setup_dir: Path, jsonfile: str, tw_input: float) -> None:
    """Set the inlet water temperature of a setup, in place.

    Every ``Tw_*`` parameter of the json model is set to *tw_input*: a value
    (``mean``, ``grad``, ``meanH``, ``gradH``), or the inlet (first row) of
    the ``Tw_*.csv`` table it points to (``gradHZ``, ``gradHZH``). The table
    is shifted, so its rise along Z (the initial dTw written by
    python_magnetsetup) is kept.

    Parameters
    ----------
    setup_dir : :class:`~pathlib.Path`
        Setup folder.
    jsonfile : str
        Json model, relative to *setup_dir*.
    tw_input : float
        Inlet water temperature [°C].
    """
    tk = tw_input + 273.15
    path = setup_dir / jsonfile
    model = json.loads(path.read_text())
    params = model["Parameters"]
    for name, value in params.items():
        if not name.startswith("Tw_"):
            continue
        if isinstance(value, dict):
            table = Path(value["filename"].replace("$cfgdir", str(setup_dir)))
            with table.open(newline="") as f:
                rows = list(csv.DictReader(f))
            shift = tk - float(rows[0]["Tw"])
            for row in rows:
                row["Tw"] = float(row["Tw"]) + shift
            with table.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            params[name] = tk
    path.write_text(json.dumps(model, indent=4) + "\n")


def get_tw_input(setup_dir: Path, jsonfile: str) -> float:
    """Return the inlet water temperature of a setup.

    Reads the first ``Tw_*`` parameter of the json model: its value, or the
    first row (inlet) of the ``Tw_*.csv`` table it points to. The workflow
    updates ``dTw`` and ``hw`` but never the inlet value.

    Parameters
    ----------
    setup_dir : :class:`~pathlib.Path`
        Setup folder.
    jsonfile : str
        Json model, relative to *setup_dir*.

    Returns
    -------
    float
        Inlet water temperature [°C], rounded to 1 mK.
    """
    params = json.loads((setup_dir / jsonfile).read_text())["Parameters"]
    value = next(v for k, v in params.items() if k.startswith("Tw_"))
    if isinstance(value, dict):
        table = Path(value["filename"].replace("$cfgdir", str(setup_dir)))
        with table.open(newline="") as f:
            value = next(csv.DictReader(f))["Tw"]
    return round(float(value) - 273.15, 3)


def _commissioning(
    a: argparse.Namespace, setup_dir: Path, record: dict, mdata: dict
) -> None:
    """Run python_magnetworkflows.commissioning on *setup_dir* in the image.

    Then add a ``Tw_input[C]`` column to the ``measures.csv`` it wrote in
    ``<setup_dir>/feelppdb/<cfg directory>/np_<NP>/``.
    """
    cfg = setup_dir / record["setup_state"]["cfgfile"]
    # --bind-to none: Open MPI binds each rank to a core by default, and
    # independent runs started side by side (Tw_input, sweeps) would all be
    # bound to the same first core
    cmd = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        str(a.np),
        str(a.venv / "bin" / "python"),
    ]
    cmd += ["-m", "python_magnetworkflows.commissioning", str(cfg)]
    cmd += ["--wd", str(setup_dir), "--mdata", json.dumps(mdata)]
    cmd += ["--cooling", a.cooling, "--heatcorrelation", a.heatcorrelation]
    cmd += ["--friction", a.friction, "--eps", str(a.eps), "--itermax", str(a.itermax)]
    _run(_in_image(a.image, cmd, setup_dir), a.dry_run)
    if a.dry_run:
        return
    directory = re.search(r"^directory=(.*)$", cfg.read_text(), flags=re.M)[1].strip()
    measures = setup_dir / "feelppdb" / directory / f"np_{a.np}" / "measures.csv"
    tw = get_tw_input(setup_dir, record["setup_state"]["jsonfile"])
    with measures.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["Tw_input[C]"] = f"{tw:g}"
    with measures.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"results: {measures} (Tw_input = {tw:g} °C)")


def stage_run(a: argparse.Namespace) -> None:
    """Run the commissioning in the Feel++ image, once per ``--tw-input`` if given.

    Without ``--tw-input``, the run is done in ``<wd>/setup`` with the inlet
    water temperature of the setup. With ``--tw-input``, ``<wd>/setup`` is a
    template that is never run: each temperature runs in its own copy
    ``<wd>/Tw_input<T>C/setup``, since the workflow refuses a setup that was
    already run (``<json>.init`` present).
    """
    record = setup_state(a.setup_dir)
    mdata = build_mdata(a, record)
    print(f"mdata: {json.dumps(mdata, indent=2)}")
    if a.tw_input is None:
        _commissioning(a, a.setup_dir, record, mdata)
        return

    jsonfile = record["setup_state"]["jsonfile"]
    if (a.setup_dir / f"{jsonfile}.init").exists():
        raise SystemExit(
            f"run: {a.setup_dir} was already run; --tw-input needs a fresh setup "
            "(stages setup,mesh with --force)"
        )
    for tw in a.tw_input:
        setup_dir = a.wd / f"Tw_input{tw:g}C" / "setup"
        print(f"=== Tw_input = {tw:g} °C: {setup_dir}", flush=True)
        if not a.dry_run:
            if setup_dir.exists():
                if not a.force:
                    raise SystemExit(f"run: {setup_dir} exists (--force replaces it)")
                shutil.rmtree(setup_dir)
            shutil.copytree(a.setup_dir, setup_dir, symlinks=True)
            set_tw_input(setup_dir, jsonfile, tw)
        _commissioning(a, setup_dir, record, mdata)


# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line; ``NAME=VALUE`` options become dicts."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--stages",
        default="select,flow,setup,mesh,run",
        help=f"comma-separated, from {','.join(STAGES)} (default: %(default)s)",
    )
    p.add_argument(
        "--wd",
        type=Path,
        default=Path.cwd(),
        help="output folder: flow params here, setup in <wd>/setup",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="print the image commands only"
    )

    g = p.add_argument_group("target")
    g.add_argument(
        "--assembly",
        help="assembly name in DuckDB; with --magnet, the setup assembly "
        "(default: the first assembly of the magnet)",
    )
    g.add_argument("--magnet", help="commission this magnet only")
    g.add_argument(
        "--current",
        type=_name_value,
        action="append",
        default=[],
        metavar="NAME=I",
        help="first current step [A], one per magnet",
    )
    g.add_argument(
        "--step",
        type=float,
        default=0.0,
        help="current decrement between steps [A] (default: one step)",
    )
    g.add_argument("--nsteps", type=int, default=1, help="number of steps (default: 1)")
    g.add_argument(
        "--inductance",
        type=_name_value,
        action="append",
        default=[],
        metavar="NAME=L",
        help="self inductance [H], needed for the mutual M",
    )
    g.add_argument(
        "--fuzzy",
        type=_name_value,
        action="append",
        default=[],
        metavar="NAME=F",
        help="heat correlation fuzzy factor (default: 1.0 helix, 1.7 Bitters)",
    )

    g = p.add_argument_group("select")
    g.add_argument(
        "--records-base",
        type=Path,
        default=None,
        help="root of the records tree (default: populate._RECORDS_BASE)",
    )
    g.add_argument(
        "--signature-threshold",
        type=float,
        default=50.0,
        help="current change per sample seen as a ramp [A] (default: 50)",
    )
    g.add_argument(
        "--min-plateaux",
        type=int,
        default=10,
        help="plateaux in the descending staircase (default: 10)",
    )
    g.add_argument(
        "--min-plateau-s",
        type=float,
        default=3.0,
        help="shortest staircase plateau [s] (default: 3)",
    )
    g.add_argument(
        "--min-step",
        type=float,
        default=200.0,
        help="smallest current drop between plateaux [A] (default: 200)",
    )
    g.add_argument(
        "--max-matches",
        type=int,
        default=1,
        help="commissioning experiments kept per magnet (default: 1)",
    )

    g = p.add_argument_group("flow")
    g.add_argument(
        "--imax",
        type=_name_value,
        action="append",
        default=[],
        metavar="NAME=I",
        help="force Imax [A] (default: detected)",
    )
    g.add_argument(
        "--threshold",
        type=float,
        default=300.0,
        help="ignore samples with |I| below [A] (default: 300)",
    )
    g.add_argument(
        "--flow",
        type=_name_value,
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="use this flow params file in the run stage",
    )

    g = p.add_argument_group("setup")
    g.add_argument(
        "--db", type=Path, help="DuckDB file (default: newest in --duckdb-demo)"
    )
    g.add_argument(
        "--duckdb-demo",
        type=Path,
        default=DUCKDB_DEMO,
        help="magnetdb-duckdb-demo/to_duckdb folder",
    )
    g.add_argument("--model", default="thmag_hcurl", help="python_magnetsetup model")
    g.add_argument(
        "--cooling",
        default="gradHZ",
        choices=["mean", "grad", "meanH", "gradH", "gradHZ", "gradHZH"],
    )
    g.add_argument(
        "--nonlinear",
        action="store_true",
        help="temperature-dependent materials, e.g. sigma(T) (default: linear)",
    )
    g.add_argument(
        "--force",
        action="store_true",
        help="write into a non-empty setup folder; replace existing Tw_input<T>C folders",
    )

    g = p.add_argument_group("image")
    g.add_argument(
        "--image", type=Path, default=FEELPP_IMAGE, help="Feel++ Singularity image"
    )
    g.add_argument(
        "--venv", type=Path, help="overlay venv (default: ~/.venvs/<image stem>)"
    )
    g.add_argument(
        "--repos", type=Path, default=REPOS, help="folder of the local repos"
    )
    g.add_argument("--np", type=int, default=4, help="MPI ranks = mesh partitions")

    g = p.add_argument_group("commissioning")
    g.add_argument(
        "--heatcorrelation",
        default="Montgomery",
        choices=["Montgomery", "Dittus", "Colburn", "Silverberg"],
    )
    g.add_argument(
        "--friction",
        default="Constant",
        choices=["Constant", "Blasius", "Filonenko", "Colebrook", "Swamee"],
    )
    g.add_argument(
        "--tw-input",
        type=float,
        nargs="+",
        metavar="T",
        help="inlet water temperatures [°C], one run each in <wd>/Tw_input<T>C "
        "(default: one run in <wd>/setup at the setup's 290.671 K)",
    )
    g.add_argument("--eps", type=float, default=1e-3, help="tolerance (default: 1e-3)")
    g.add_argument(
        "--itermax", type=int, default=20, help="max iterations (default: 20)"
    )

    a = p.parse_args(argv)
    a.stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    unknown = set(a.stages) - set(STAGES)
    if unknown:
        p.error(f"unknown stages: {', '.join(sorted(unknown))}")
    for key in ("current", "inductance", "fuzzy", "imax", "flow"):
        setattr(a, key, dict(getattr(a, key)))
    a.imax = {k: float(v) for k, v in a.imax.items()}
    a.wd = a.wd.expanduser().resolve()
    a.setup_dir = a.wd / "setup"
    a.image = a.image.expanduser().resolve()
    a.repos = a.repos.expanduser().resolve()
    a.venv = (a.venv or HOME / ".venvs" / a.image.stem).expanduser().resolve()
    if a.records_base is not None:
        a.records_base = a.records_base.expanduser().resolve()
    if a.db is None and {"select", "setup"} & set(a.stages):
        a.db = latest_db(a.duckdb_demo)
    if "setup" in a.stages and not (a.magnet or a.assembly):
        p.error("give --magnet and/or --assembly")
    if {"setup", "run"} & set(a.stages) and not a.current:
        p.error("give --current NAME=I for each magnet of the target")
    return a


def main(argv: list[str] | None = None) -> None:
    """Run the requested stages in pipeline order."""
    a = parse_args(argv)
    a.wd.mkdir(parents=True, exist_ok=True)
    stages = {
        "select": stage_select,
        "flow": stage_flow,
        "setup": stage_setup,
        "venv": stage_venv,
        "mesh": stage_mesh,
        "run": stage_run,
    }
    for name in STAGES:
        if name in a.stages:
            print(f"=== {name} ===", flush=True)
            stages[name](a)


if __name__ == "__main__":
    main()
