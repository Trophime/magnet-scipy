"""Stages of examples/numerical_commissioning.py that use the magnetdb_duckdb package.

Skipped without magnetdb_duckdb; run them with the magnetdb-duckdb-demo venv.
"""

import inspect
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("magnetdb_duckdb")
duckdb = pytest.importorskip("duckdb")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

import numerical_commissioning as nc  # noqa: E402

EXPERIMENT = "2023.09.11 - 13:42:44"


@pytest.fixture
def db(tmp_path):
    """DuckDB file with one insert, its assembly and one experiment."""
    from magnetdb_duckdb.schema import ensure_schema

    path = tmp_path / "magnetdb-test.duckdb"
    with duckdb.connect(str(path)) as con:
        ensure_schema(con)
        con.execute("INSERT INTO housing_config (name) VALUES ('M9') ON CONFLICT DO NOTHING")
        con.execute("INSERT INTO magnets (name, type) VALUES ('M1', 'insert')")
        con.execute("INSERT INTO assemblies (name, housing) VALUES ('A1', 'M9')")
        con.execute("INSERT INTO assembly_magnets (assembly_name, magnet_name) VALUES ('A1', 'M1')")
        con.execute(
            "INSERT INTO experiments (id, name, file, assembly_name) VALUES (1, ?, ?, 'A1')",
            [EXPERIMENT, f"{EXPERIMENT}.txt"],
        )
    return path


def _write_staircase(path: Path) -> None:
    """Write a pupitre file whose IH goes down from 12 kA to 0 in 12 steps of 10 s."""
    levels = np.repeat(np.arange(12000.0, -1.0, -1000.0), 10)
    start = datetime.strptime(EXPERIMENT, "%Y.%m.%d - %H:%M:%S")
    lines = ["M9", "Date\tTime\tIdcct1\tIdcct2\tIdcct3\tIdcct4\tField"]
    for k, current in enumerate(levels):
        stamp = (start + timedelta(seconds=k)).strftime("%Y.%m.%d\t%H:%M:%S")
        lines.append(f"{stamp}\t{current / 2}\t{current / 2}\t0.0\t0.0\t{current / 1000}")
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(lines) + "\n")


def test_select_finds_the_staircase(db, tmp_path, monkeypatch):
    """The records tree defaults to the package's one and the signature is compressed."""
    from magnetdb_duckdb import populate

    records = tmp_path / "records"
    monkeypatch.setattr(populate, "_RECORDS_BASE", records)
    file = records / "srv-data-install" / "M9" / f"{EXPERIMENT}.txt"
    _write_staircase(file)

    wd = tmp_path / "wd"
    nc.main(["--stages", "select", "--magnet", "M1", "--db", str(db), "--wd", str(wd)])

    run = json.loads((wd / nc.RUNS_JSON).read_text())["M1"]
    assert (run["assembly"], run["housing"]) == ("A1", "M9")
    (match,) = run["experiments"]
    assert match["file"] == str(file)
    assert "(PD)" in match["signature"]
    assert len(match["plateaux"]) >= 10


def test_setup_calls_the_package(db, tmp_path, monkeypatch):
    """The setup stage calls setup_simulation() with arguments it accepts."""
    from magnetdb_duckdb import setup_simulation as module

    signature = inspect.signature(module.setup_simulation)
    calls = []
    monkeypatch.setattr(
        module, "setup_simulation", lambda *args, **kw: calls.append(signature.bind(*args, **kw))
    )

    nc.main(
        ["--stages", "setup", "--magnet", "M1", "--current", "M1=31000"]
        + ["--db", str(db), "--wd", str(tmp_path / "wd")]
    )

    (call,) = calls
    assert call.arguments["assembly_name"] == "A1"
    assert call.arguments["magnet"] == "M1"
    assert call.arguments["currents"] == {"M1": 31000.0}
    assert call.arguments["db_path"] == db
