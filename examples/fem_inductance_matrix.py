"""Inductance matrix of a magnet or an assembly from Feel++ (Axi models).

Flux-linkage method (see ``prompts/inductance_matrix_fem_script.md``): for
elements a, b (helices, Bitter coils)

    Λ_ab = ∫_Ωb A⁽ᵃ⁾ J_b 2πr dr dz        M_ab = Λ_ab / (I_a I_b)

where A⁽ᵃ⁾ is the field of element a alone and J_b the current density of
element b with every source on. Each element gets one run in which only its
magnetic source is on (``f = materials_on * f``, a per-material switch); J
itself is never switched, so every ``Linkage_<b>`` statistic is weighted by
the full J_b and one run gives a whole column of M. The magnetostatic
problem is linear (μ = μ0), so a linear setup is required.

Subcommands
-----------
``run SETUP``
    On the host: list the elements of the setup written by
    ``numerical_commissioning.py --stages setup,mesh`` (never run), copy it
    to ``<wd>/L_<label>/setup`` with the switch and the linkage statistics,
    solve each copy in the Feel++ image, then ``assemble``. The first run is
    solved alone: it compiles the Feel++ expressions, which the other runs
    then take from ``--exprs-cache`` (default ``<wd>/exprs-cache``, kept
    between invocations) instead of compiling them again.
``assemble SETUP``
    Read the statistics of the runs and write, in ``<wd>``:
    ``<name>_inductances.csv`` (elements), ``<name>_labels.csv``,
    ``<name>_pairs.csv`` (helix pairs, Bitter coils), ``<name>_circuits.csv``
    (one circuit per magnet) and ``<name>_circuits.json`` (``inductances``
    and packed ``mutual_inductances`` for magnet-scipy), all in [H].
``solve CFG``
    In the Feel++ image (overlay venv of ``numerical_commissioning.py``):
    one linear solve of the cfg and its export.

Supras are not handled: python_magnetsetup does not write their ``Js`` yet.

Example
-------
::

    PY=~/github/magnetdb-duckdb-demo/.venv/bin/python
    $PY examples/numerical_commissioning.py --stages setup,mesh --wd ~/runs/M23_L \\
        --magnet M23072801 --current M23072801=31000 --cooling mean --np 1
    $PY examples/fem_inductance_matrix.py run ~/runs/M23_L/setup --np 1 --jobs 7
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numerical_commissioning import FEELPP_IMAGE, HOME, _in_image, setup_state

# Linkage density per unit dr dz for each Axi unknown: A_θ J_θ 2πr, with
# A_θ = φ / r for the φ = r·A_θ formulation (mag, thmag).
LINKAGE_EXPR = {
    "Atheta": "2*pi*x*magnetic_Atheta*materials_j_th:x:magnetic_Atheta:materials_j_th",
    "phi": "2*pi*magnetic_phi*materials_j_th:magnetic_phi:materials_j_th",
}


@dataclass
class Element:
    """One switchable conductor of the setup.

    Attributes
    ----------
    label : str
        ``H<n>`` (helix) or ``B<n>`` (Bitter coil), numbered over the target.
    magnet : str
        Magnet (circuit) holding the element.
    part : str
        Helix or Bitter coil name in the geometry YAML.
    kind : str
        ``"helix"`` or ``"bitter"``.
    material : str
        Conductor material of the json model.
    markers : list of str
        Mesh markers of the material.
    current : float
        Current of the magnet in the setup [A].
    """

    label: str
    magnet: str
    part: str
    kind: str
    material: str
    markers: list[str]
    current: float


@dataclass
class Assembly:
    """Inductance matrix of the elements and its checks.

    Attributes
    ----------
    matrix : :class:`~numpy.ndarray`
        Symmetrized element matrix [H].
    raw : :class:`~numpy.ndarray`
        ``Λ_ab / (I_a I_b)`` before symmetrization [H].
    max_asymmetry : float
        ``max |M_ab − M_ba| / sqrt(M_aa M_bb)``.
    max_energy_error : float
        ``max_a |Σ_b Λ_ab − 2 W_a| / |2 W_a|`` (W_a: ``MagneticEnergy`` of run a).
    min_eigenvalue : float
        Smallest eigenvalue of ``matrix`` [H].
    max_coupling : float
        Largest ``|M_ab| / sqrt(M_aa M_bb)`` for a ≠ b.
    """

    matrix: np.ndarray
    raw: np.ndarray
    max_asymmetry: float
    max_energy_error: float
    min_eigenvalue: float
    max_coupling: float


# --------------------------------------------------------------------------
# elements
# --------------------------------------------------------------------------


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


def list_elements(setup_dir: Path) -> list[Element]:
    """List the switchable elements of a setup, from its geometry YAMLs.

    Each Insert contributes one element per helix (material
    ``Conductor_<prefix>H<i>``), each Bitters one per Bitter coil
    (``Conductor_<prefix><coil>``); ``<prefix>`` is ``<magnet>_`` in an
    assembly and empty for a single magnet. The list must cover exactly the
    ``Conductor_*`` materials of the json model.

    Parameters
    ----------
    setup_dir : :class:`~pathlib.Path`
        Folder written by the ``setup`` stage (``setup.json``,
        ``geometries/``, json model).

    Returns
    -------
    list of Element
        Helices then Bitter coils of each magnet, in YAML order.

    Raises
    ------
    NotImplementedError
        For Supras (no ``Js`` in the setup yet).
    ValueError
        If the YAML and the json conductor materials do not match.
    """
    record = setup_state(setup_dir)
    state = record["setup_state"]
    model = json.loads((setup_dir / state["jsonfile"]).read_text())
    materials = model["Materials"]
    geometries = setup_dir / "geometries"
    single = record["target_type"] == "magnet"

    elements: list[Element] = []
    counters = {"helix": 0, "bitter": 0}
    for magnet in _magnets(load_geometry(geometries / state["yamlfile"]), geometries):
        mname, tag = magnet["name"], magnet.get("__tag__")
        prefix = "" if single else f"{mname}_"
        if tag == "Insert":
            parts = [
                ("helix", f"H{i}", _name(h)) for i, h in enumerate(magnet["helices"], 1)
            ]
        elif tag == "Bitters":
            parts = [("bitter", _name(b), _name(b)) for b in magnet["magnets"]]
        elif tag == "Supras":
            raise NotImplementedError(
                f"{mname}: Supras are not handled, the setup does not write their Js yet"
            )
        else:
            raise ValueError(f"{mname}: unsupported magnet type {tag!r}")
        for kind, suffix, part in parts:
            counters[kind] += 1
            label = f"{'H' if kind == 'helix' else 'B'}{counters[kind]}"
            material = f"Conductor_{prefix}{suffix}"
            if material not in materials:
                raise ValueError(
                    f"{label}: no material {material} in {state['jsonfile']}"
                )
            elements.append(
                Element(
                    label=label,
                    magnet=mname,
                    part=part,
                    kind=kind,
                    material=material,
                    markers=list(materials[material]["markers"]),
                    current=float(record["currents"][mname]),
                )
            )

    extra = sorted(
        {m for m in materials if m.startswith("Conductor_")}
        - {e.material for e in elements}
    )
    if extra:
        raise ValueError(
            f"conductor materials not in the geometry YAMLs: {', '.join(extra)}"
        )
    return elements


# --------------------------------------------------------------------------
# json edits
# --------------------------------------------------------------------------


def switch_model(model: dict, elements: list[Element], active: str) -> dict:
    """Return the json model of the run where only *active* is a source.

    Adds a parameter ``on_<label>`` per element (1 for *active*, 0 otherwise),
    the material property ``on`` of each conductor, the factor
    ``materials_on`` on the source term ``f`` of the magnetic conductor
    models, and one ``Linkage_<label>`` statistic per element (expression of
    :data:`LINKAGE_EXPR` for the model's unknown). J (``materials_j_th``) is
    left unchanged, so the linkages are weighted by every element's J.

    Parameters
    ----------
    model : dict
        cfpdes json model of the setup (not modified).
    elements : list of Element
        Elements of :func:`list_elements`.
    active : str
        Label of the element whose source is on.

    Returns
    -------
    dict
        The edited copy.
    """
    out = copy.deepcopy(model)
    unknown = out["Models"]["magnetic"]["common"]["setup"]["unknown"]["name"]
    if unknown not in LINKAGE_EXPR:
        raise ValueError(
            f"unknown magnetic unknown {unknown!r}, expected one of {sorted(LINKAGE_EXPR)}"
        )
    conductors = {e.material for e in elements}

    for e in elements:
        out["Parameters"][f"on_{e.label}"] = 1 if e.label == active else 0
        out["Materials"][e.material]["on"] = f"on_{e.label}:on_{e.label}"

    for m in out["Models"]["magnetic"]["models"]:
        mats = m["materials"] if isinstance(m["materials"], list) else [m["materials"]]
        coeffs = m["setup"]["coefficients"]
        if "f" in coeffs and set(mats) <= conductors:
            expr, _, symbols = coeffs["f"].partition(":")
            coeffs["f"] = f"materials_on*({expr}):materials_on:{symbols}"

    stats = out["PostProcess"]["magnetic"]["Measures"]["Statistics"]
    for e in elements:
        stats[f"Linkage_{e.label}"] = {
            "type": "integrate",
            "expr": LINKAGE_EXPR[unknown],
            "markers": e.markers,
        }
    return out


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def assemble(
    labels: list[str],
    currents: np.ndarray,
    linkage: dict[str, dict[str, float]],
    energy: dict[str, float],
) -> Assembly:
    """Build the inductance matrix from the linkages of the runs.

    Parameters
    ----------
    labels : list of str
        Element labels, matrix order.
    currents : :class:`~numpy.ndarray`
        Current of each element [A].
    linkage : dict
        ``linkage[a][b]`` = Λ_ab, the ``Linkage_<b>`` statistic of run a [J].
    energy : dict
        ``energy[a]`` = ``MagneticEnergy`` of run a [J].

    Returns
    -------
    Assembly
        Symmetrized matrix and checks.
    """
    lam = np.array([[linkage[a][b] for b in labels] for a in labels])
    raw = lam / np.outer(currents, currents)
    diag = np.sqrt(np.abs(np.outer(np.diag(raw), np.diag(raw))))
    matrix = 0.5 * (raw + raw.T)
    two_w = 2.0 * np.array([energy[a] for a in labels])
    coupling = np.abs(matrix) / diag
    np.fill_diagonal(coupling, 0.0)
    return Assembly(
        matrix=matrix,
        raw=raw,
        max_asymmetry=float(np.max(np.abs(raw - raw.T) / diag)),
        max_energy_error=float(np.max(np.abs(lam.sum(axis=1) - two_w) / np.abs(two_w))),
        min_eigenvalue=float(np.linalg.eigvalsh(matrix).min()),
        max_coupling=float(coupling.max()) if len(labels) > 1 else 0.0,
    )


def pair_groups(elements: list[Element]) -> dict[str, list[int]]:
    """Group consecutive helices of each Insert in pairs (H1H2, H3H4, …).

    Bitter coils stay alone; an odd last helix stays alone too.

    Parameters
    ----------
    elements : list of Element
        Elements of :func:`list_elements`.

    Returns
    -------
    dict
        Group label -> element indices, in element order.
    """
    groups: dict[str, list[int]] = {}
    pending: list[int] = []
    for i, e in enumerate(elements):
        if e.kind == "helix":
            pending.append(i)
            if (
                len(pending) == 2
                or i + 1 == len(elements)
                or elements[i + 1].magnet != e.magnet
            ):
                groups["".join(elements[k].label for k in pending)] = pending
                pending = []
        else:
            groups[e.label] = [i]
    return groups


def circuit_groups(elements: list[Element]) -> dict[str, list[int]]:
    """Group the elements per magnet (one power supply, one circuit each).

    Parameters
    ----------
    elements : list of Element
        Elements of :func:`list_elements`.

    Returns
    -------
    dict
        Magnet name -> element indices.
    """
    groups: dict[str, list[int]] = {}
    for i, e in enumerate(elements):
        groups.setdefault(e.magnet, []).append(i)
    return groups


def block_sum(matrix: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """Sum the blocks of *matrix* over *groups* (elements in series).

    Parameters
    ----------
    matrix : :class:`~numpy.ndarray`
        Element matrix [H].
    groups : list of list of int
        Element indices of each group.

    Returns
    -------
    :class:`~numpy.ndarray`
        ``S M Sᵀ`` with S the group incidence matrix [H].
    """
    s = np.zeros((len(groups), matrix.shape[0]))
    for g, idx in enumerate(groups):
        s[g, idx] = 1.0
    return s @ matrix @ s.T


def pack_upper(matrix: np.ndarray) -> np.ndarray:
    """Return the strict upper triangle in ``numpy.triu_indices(N, k=1)`` order."""
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


# --------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------


def _cfg_value(cfg: Path, key: str) -> str:
    """Value of ``key=`` in a Feel++ cfg file."""
    match = re.search(rf"^{re.escape(key)}=(.*)$", cfg.read_text(), flags=re.M)
    if match is None:
        raise ValueError(f"{cfg}: no {key}=")
    return match[1].strip()


def _measures(run_setup: Path, nproc: int) -> dict[str, float]:
    """Last row of ``magnetic.measures/values.csv`` of a run."""
    import pandas as pd

    cfg = run_setup / setup_state(run_setup)["setup_state"]["cfgfile"]
    directory = _cfg_value(cfg, "directory")
    path = (
        run_setup
        / "feelppdb"
        / directory
        / f"np_{nproc}"
        / "magnetic.measures"
        / "values.csv"
    )
    return pd.read_csv(path).iloc[-1].to_dict()


def seed_exprs(src: Path, dst: Path) -> int:
    """Copy the compiled Feel++ expressions of *src* missing from *dst*.

    Feel++ compiles every symbolic expression into a shared library in
    ``feelppdb/<directory>/exprs`` on first use, which takes minutes per
    run; the libraries only depend on the expression, so runs of the same
    setup can share them.

    Parameters
    ----------
    src : :class:`~pathlib.Path`
        Folder of compiled expressions (may not exist).
    dst : :class:`~pathlib.Path`
        Folder to complete (created if needed).

    Returns
    -------
    int
        Number of files copied; empty files (interrupted compilations) and
        ``*.lock`` files (compilation locks) are skipped.
    """
    if not src.is_dir():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.iterdir():
        if (
            f.is_file()
            and f.suffix != ".lock"
            and f.stat().st_size > 0
            and not (dst / f.name).exists()
        ):
            shutil.copy2(f, dst / f.name)
            n += 1
    return n


def _check_template(setup_dir: Path) -> dict:
    """Refuse a setup that is nonlinear or was already run."""
    record = setup_state(setup_dir)
    if record.get("non_linear"):
        raise SystemExit(
            f"{setup_dir}: nonlinear setup; the inductance runs need a linear one"
        )
    jsonfile = record["setup_state"]["jsonfile"]
    if (setup_dir / f"{jsonfile}.init").exists():
        raise SystemExit(
            f"{setup_dir} was already run; use a fresh setup (stages setup,mesh)"
        )
    if record.get("geometry") != "Axi":
        raise SystemExit(
            f"{setup_dir}: geometry {record.get('geometry')!r}, only Axi is handled"
        )
    return record


def stage_run(a: argparse.Namespace) -> None:
    """Prepare and solve one run per element, then assemble."""
    record = _check_template(a.setup)
    elements = list_elements(a.setup)
    jsonfile = record["setup_state"]["jsonfile"]
    cfgfile = record["setup_state"]["cfgfile"]
    model = json.loads((a.setup / jsonfile).read_text())
    print(
        f"{record['target_name']} ({record['geometry']}): {len(elements)} elements "
        f"({', '.join(e.label for e in elements)}) -> {len(elements)} runs, {a.jobs} at a time"
    )

    exprs = Path("feelppdb") / _cfg_value(a.setup / cfgfile, "directory") / "exprs"
    a.exprs_cache.mkdir(parents=True, exist_ok=True)
    cache_lock = threading.Lock()

    jobs = []
    for e in elements:
        run_setup = a.wd / f"L_{e.label}" / "setup"
        if run_setup.exists():
            if not a.force:
                raise SystemExit(f"{run_setup} exists (--force replaces it)")
            shutil.rmtree(run_setup)
        shutil.copytree(a.setup, run_setup, symlinks=True)
        (run_setup / jsonfile).write_text(
            json.dumps(switch_model(model, elements, e.label), indent=4) + "\n"
        )
        # --bind-to none: with Open MPI's default core binding, runs started
        # side by side (--jobs) would all be bound to the same first core
        cmd = [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(a.np),
            str(a.venv / "bin" / "python"),
            str(Path(__file__).resolve()),
        ]
        cmd += ["solve", str(run_setup / cfgfile)]
        jobs.append(
            (
                e.label,
                _in_image(a.image, cmd, run_setup),
                run_setup.parent / "solve.log",
            )
        )

    def _solve(job):
        label, cmd, log = job
        print(f"$ {' '.join(cmd)}", flush=True)
        if a.dry_run:
            return
        run_exprs = log.parent / "setup" / exprs
        with cache_lock:
            n = seed_exprs(a.exprs_cache, run_exprs)
        print(f"{label}: {n} compiled expressions from {a.exprs_cache}", flush=True)
        with log.open("w") as out:
            subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
        with cache_lock:
            n = seed_exprs(run_exprs, a.exprs_cache)
        print(f"{label}: done, {n} new compiled expressions cached", flush=True)

    # The first run alone compiles the Feel++ expressions (minutes per run);
    # the others start from its libraries, through the cache
    _solve(jobs[0])
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(_solve, jobs[1:]))
    if not a.dry_run:
        stage_assemble(a)


def stage_assemble(a: argparse.Namespace) -> None:
    """Read the run statistics and write the matrices."""
    import pandas as pd

    record = setup_state(a.setup)
    elements = list_elements(a.setup)
    labels = [e.label for e in elements]
    linkage, energy = {}, {}
    for e in elements:
        values = _measures(a.wd / f"L_{e.label}" / "setup", a.np)
        linkage[e.label] = {
            b: values[f"Statistics_Linkage_{b}_integrate"] for b in labels
        }
        energy[e.label] = values["Statistics_MagneticEnergy_integrate"]
    result = assemble(labels, np.array([e.current for e in elements]), linkage, energy)

    name = record["target_name"]
    out = a.wd / name

    def _write(suffix: str, matrix: np.ndarray, index: list[str]) -> None:
        pd.DataFrame(matrix, index=index, columns=index).to_csv(
            f"{out}_{suffix}.csv", float_format="%.6e"
        )

    _write("inductances", result.matrix, labels)
    pd.DataFrame(
        {
            "label": labels,
            "magnet": [e.magnet for e in elements],
            "part": [e.part for e in elements],
        }
    ).to_csv(f"{out}_labels.csv", index=False)
    pairs = pair_groups(elements)
    _write("pairs", block_sum(result.matrix, list(pairs.values())), list(pairs))
    circuits = circuit_groups(elements)
    cmatrix = block_sum(result.matrix, list(circuits.values()))
    _write("circuits", cmatrix, list(circuits))
    summary = {
        "circuits": list(circuits),
        "inductances": np.diag(cmatrix).tolist(),
        "mutual_inductances": pack_upper(cmatrix).tolist(),
        "checks": {
            "max_asymmetry": result.max_asymmetry,
            "max_energy_error": result.max_energy_error,
            "min_eigenvalue": result.min_eigenvalue,
            "max_coupling": result.max_coupling,
        },
    }
    Path(f"{out}_circuits.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"circuits [H]: {dict(zip(circuits, np.diag(cmatrix)))}")
    print(f"mutual_inductances [H]: {pack_upper(cmatrix).tolist()}")
    print(json.dumps(summary["checks"], indent=2))
    print(f"-> {out}_{{inductances,labels,pairs,circuits}}.csv, {out}_circuits.json")


def stage_solve(cfgfile: Path) -> None:
    """One linear solve and export of *cfgfile*, inside the Feel++ image."""
    import configparser
    import gc
    import os
    from types import SimpleNamespace

    from python_magnetworkflows.solver import init

    cfgfile = cfgfile.resolve()
    base = cfgfile.parent
    cfg = configparser.ConfigParser()
    cfg.read_string("[DEFAULT]\n[main]\n" + cfgfile.read_text())
    dim = (
        int(cfg["case"]["dimension"])
        if "case" in cfg
        else int(cfg["main"]["case.dimension"])
    )
    jsonmodel = cfg["cfpdes"]["filename"].replace("$cfgdir", str(base))
    meshmodel = cfg["cfpdes"]["mesh.filename"].replace("$cfgdir", str(base))
    os.chdir(base)
    args = SimpleNamespace(cfgfile=str(cfgfile), wd=str(base))
    e, f, _ = init(
        "inductance",
        None,
        args,
        str(base),
        jsonmodel,
        meshmodel,
        directory=cfg["main"]["directory"],
        dimension=dim,
    )
    f.solve()
    f.exportResults()
    if e.isMasterRank():
        print(f"solve: {cfgfile} done", flush=True)
    # free the toolbox while the Environment exists (see commissioning.py)
    del f
    gc.collect()


# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "assemble"):
        s = sub.add_parser(name)
        s.add_argument("setup", type=Path, help="linear setup folder, never run")
        s.add_argument(
            "--wd", type=Path, help="runs and outputs (default: <setup>/../inductance)"
        )
        s.add_argument(
            "--np", type=int, default=1, help="MPI ranks per run (mesh partitions)"
        )
        if name == "run":
            s.add_argument("--jobs", type=int, default=1, help="runs at a time")
            s.add_argument(
                "--image",
                type=Path,
                default=FEELPP_IMAGE,
                help="Feel++ Singularity image",
            )
            s.add_argument(
                "--venv",
                type=Path,
                help="overlay venv (default: ~/.venvs/<image stem>)",
            )
            s.add_argument("--force", action="store_true", help="replace existing runs")
            s.add_argument(
                "--exprs-cache",
                type=Path,
                help="compiled Feel++ expressions shared by the runs (default: <wd>/exprs-cache)",
            )
            s.add_argument(
                "--dry-run",
                action="store_true",
                help="prepare the runs, print the commands",
            )
    s = sub.add_parser("solve", help="(in the image) one solve of a cfg")
    s.add_argument("cfg", type=Path)

    a = p.parse_args(argv)
    if a.command == "solve":
        return a
    a.setup = a.setup.expanduser().resolve()
    a.wd = (a.wd or a.setup.parent / "inductance").expanduser().resolve()
    a.wd.mkdir(parents=True, exist_ok=True)
    if a.command == "run":
        a.image = a.image.expanduser().resolve()
        a.venv = (a.venv or HOME / ".venvs" / a.image.stem).expanduser().resolve()
        a.exprs_cache = (a.exprs_cache or a.wd / "exprs-cache").expanduser().resolve()
    return a


def main(argv: list[str] | None = None) -> None:
    """Dispatch the subcommand."""
    a = parse_args(argv)
    if a.command == "solve":
        stage_solve(a.cfg)
    elif a.command == "run":
        stage_run(a)
    else:
        stage_assemble(a)


if __name__ == "__main__":
    main()
