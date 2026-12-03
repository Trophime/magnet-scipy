"""Inlet water temperature of a numerical commissioning setup (examples/numerical_commissioning.py)."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from numerical_commissioning import get_tw_input, set_tw_input  # noqa: E402


def _setup(tmp_path, tw_table):
    """Setup folder with one Tw value parameter and one Tw table (Z [m], Tw [K])."""
    with (tmp_path / "Tw_Channel0.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Z", "Tw"])
        writer.writerows(tw_table)
    params = {
        "Tw_Channel1": 290.671,
        "Tw_Channel0": {"type": "fit", "filename": "$cfgdir/Tw_Channel0.csv"},
    }
    (tmp_path / "sim.json").write_text(json.dumps({"Parameters": params}))


def _table(path):
    with path.open(newline="") as f:
        return [float(row["Tw"]) for row in csv.DictReader(f)]


def test_table_profile_is_shifted_to_the_inlet(tmp_path):
    """gradHZ tables start with a rise along Z: the new inlet keeps it."""
    _setup(tmp_path, [(-0.1, 290.671), (0.0, 297.041), (0.1, 303.411)])

    set_tw_input(tmp_path, "sim.json", 4.0)

    assert _table(tmp_path / "Tw_Channel0.csv") == pytest.approx([277.15, 283.52, 289.89])
    params = json.loads((tmp_path / "sim.json").read_text())["Parameters"]
    assert params["Tw_Channel1"] == pytest.approx(277.15)
    assert get_tw_input(tmp_path, "sim.json") == pytest.approx(4.0)


def test_uniform_table_stays_uniform(tmp_path):
    _setup(tmp_path, [(-0.1, 290.671), (0.1, 290.671)])

    set_tw_input(tmp_path, "sim.json", 10.0)

    assert _table(tmp_path / "Tw_Channel0.csv") == pytest.approx([283.15, 283.15])
