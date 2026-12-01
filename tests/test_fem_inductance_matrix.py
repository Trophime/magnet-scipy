"""Tests for examples/fem_inductance_matrix.py (no Feel++ needed)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
import fem_inductance_matrix as fim  # noqa: E402

INSERT_YAML = """!<Insert>
name: M1
helices:
- !<Helix>
  name: HA
  r: [10.0, 12.0]
- !<Helix>
  name: HB
  r: [13.0, 15.0]
- !<Helix>
  name: HC
  r: [16.0, 18.0]
rings: []
"""

BITTERS_YAML = """!<Bitters>
name: B9
magnets:
- !<Bitter>
  name: Bi
- !<Bitter>
  name: Be
"""

ASSEMBLY_YAML = """!<Assembly>
name: A1
magnets:
- !<Insert>
  name: M1
  helices:
  - !<Helix>
    name: HA
  - !<Helix>
    name: HB
- B9
"""


def _model(conductors: dict[str, list[str]], unknown: str = "Atheta") -> dict:
    """Minimal cfpdes json model with one conductor model over *conductors*."""
    f = (
        "materials_j_th*x:materials_j_th:x"
        if unknown == "Atheta"
        else "materials_j_th*x*x:materials_j_th:x"
    )
    return {
        "Parameters": {"mu0": 1.0},
        "Models": {
            "magnetic": {
                "common": {"setup": {"unknown": {"name": unknown, "symbol": unknown}}},
                "models": [
                    {
                        "name": "magnetic_Air",
                        "materials": "Air",
                        "setup": {"coefficients": {"c": "x"}},
                    },
                    {
                        "name": "magnetic_Conductor_X",
                        "materials": list(conductors),
                        "setup": {"coefficients": {"c": "x", "f": f}},
                    },
                ],
            }
        },
        "Materials": {
            "Air": {"markers": ["Air"]},
            **{
                m: {"markers": markers, "j_th": "-sigma*U/2/pi/x:sigma:U:x"}
                for m, markers in conductors.items()
            },
        },
        "PostProcess": {
            "magnetic": {
                "Measures": {"Statistics": {"MagneticEnergy": {"type": "integrate"}}}
            }
        },
    }


def _setup(
    tmp_path: Path,
    target_type: str,
    name: str,
    yamls: dict[str, str],
    currents: dict,
    conductors,
) -> Path:
    """Write a fake setup folder (setup.json, geometries/*.yaml, json model)."""
    d = tmp_path / "setup"
    (d / "geometries").mkdir(parents=True)
    for fname, text in yamls.items():
        (d / "geometries" / fname).write_text(text)
    (d / "model.json").write_text(json.dumps(_model(conductors)))
    state = {
        "yamlfile": f"{name}.yaml",
        "jsonfile": "model.json",
        "cfgfile": "model.cfg",
    }
    (d / "setup.json").write_text(
        json.dumps(
            {
                "target_type": target_type,
                "target_name": name,
                "geometry": "Axi",
                "currents": currents,
                "setup_state": state,
            }
        )
    )
    return d


@pytest.fixture
def insert_setup(tmp_path):
    conductors = {f"Conductor_H{i}": [f"H{i}_Cu1", f"H{i}_Cu2"] for i in (1, 2, 3)}
    return _setup(
        tmp_path, "magnet", "M1", {"M1.yaml": INSERT_YAML}, {"M1": 100.0}, conductors
    )


@pytest.fixture
def assembly_setup(tmp_path):
    conductors = {
        "Conductor_M1_H1": ["M1_H1_Cu1"],
        "Conductor_M1_H2": ["M1_H2_Cu1"],
        "Conductor_B9_Bi": ["B9_Bi_B1", "B9_Bi_B2"],
        "Conductor_B9_Be": ["B9_Be_B1"],
    }
    return _setup(
        tmp_path,
        "assembly",
        "A1",
        {"A1.yaml": ASSEMBLY_YAML, "B9.yaml": BITTERS_YAML},
        {"M1": 100.0, "B9": 200.0},
        conductors,
    )


# --------------------------------------------------------------------------- elements


def test_elements_single_insert(insert_setup):
    elements = fim.list_elements(insert_setup)
    assert [e.label for e in elements] == ["H1", "H2", "H3"]
    assert [e.part for e in elements] == ["HA", "HB", "HC"]
    assert {e.magnet for e in elements} == {"M1"}
    assert elements[1].material == "Conductor_H2"
    assert elements[1].markers == ["H2_Cu1", "H2_Cu2"]
    assert all(e.current == 100.0 for e in elements)


def test_elements_assembly(assembly_setup):
    elements = fim.list_elements(assembly_setup)
    assert [(e.label, e.magnet, e.part, e.material) for e in elements] == [
        ("H1", "M1", "HA", "Conductor_M1_H1"),
        ("H2", "M1", "HB", "Conductor_M1_H2"),
        ("B1", "B9", "Bi", "Conductor_B9_Bi"),
        ("B2", "B9", "Be", "Conductor_B9_Be"),
    ]
    assert [e.current for e in elements] == [100.0, 100.0, 200.0, 200.0]


def test_elements_must_match_json_conductors(insert_setup):
    model = json.loads((insert_setup / "model.json").read_text())
    model["Materials"]["Conductor_H9"] = {"markers": ["H9_Cu1"]}
    (insert_setup / "model.json").write_text(json.dumps(model))
    with pytest.raises(ValueError, match="Conductor_H9"):
        fim.list_elements(insert_setup)


def test_supras_rejected(tmp_path):
    d = _setup(
        tmp_path,
        "magnet",
        "S1",
        {"S1.yaml": "!<Supras>\nname: S1\nmagnets: []\n"},
        {"S1": 1.0},
        {},
    )
    with pytest.raises(NotImplementedError, match="Js"):
        fim.list_elements(d)


# --------------------------------------------------------------------------- json edits


@pytest.mark.parametrize(
    ("unknown", "expr"),
    [
        (
            "Atheta",
            "2*pi*x*magnetic_Atheta*materials_j_th:x:magnetic_Atheta:materials_j_th",
        ),
        ("phi", "2*pi*magnetic_phi*materials_j_th:magnetic_phi:materials_j_th"),
    ],
)
def test_switch_model(insert_setup, unknown, expr):
    elements = fim.list_elements(insert_setup)
    model = _model({e.material: e.markers for e in elements}, unknown)
    out = fim.switch_model(model, elements, active="H2")

    assert {k: out["Parameters"][k] for k in ("on_H1", "on_H2", "on_H3")} == {
        "on_H1": 0,
        "on_H2": 1,
        "on_H3": 0,
    }
    assert out["Materials"]["Conductor_H2"]["on"] == "on_H2:on_H2"
    assert "on" not in out["Materials"]["Air"]
    models = {m["name"]: m for m in out["Models"]["magnetic"]["models"]}
    f = models["magnetic_Conductor_X"]["setup"]["coefficients"]["f"]
    assert f.startswith("materials_on*(materials_j_th*x")
    assert f.endswith(":materials_on:materials_j_th:x")
    assert "f" not in models["magnetic_Air"]["setup"]["coefficients"]
    stats = out["PostProcess"]["magnetic"]["Measures"]["Statistics"]
    assert stats["Linkage_H2"] == {
        "type": "integrate",
        "expr": expr,
        "markers": ["H2_Cu1", "H2_Cu2"],
    }
    assert "MagneticEnergy" in stats
    assert "on_H1" not in model["Parameters"]  # input left untouched


# --------------------------------------------------------------------------- assembly


def _synthetic(m: np.ndarray, currents: np.ndarray):
    """Linkages and energies of each single-element run for a known matrix."""
    labels = [f"E{i}" for i in range(len(currents))]
    linkage = {
        a: {b: m[i, j] * currents[i] * currents[j] for j, b in enumerate(labels)}
        for i, a in enumerate(labels)
    }
    energy = {a: 0.5 * sum(linkage[a].values()) for a in labels}
    return labels, linkage, energy


def test_assemble_recovers_matrix():
    m = np.array([[2.0, 0.5, 0.2], [0.5, 3.0, 0.4], [0.2, 0.4, 4.0]]) * 1e-6
    currents = np.array([100.0, 100.0, 300.0])
    labels, linkage, energy = _synthetic(m, currents)
    result = fim.assemble(labels, currents, linkage, energy)
    np.testing.assert_allclose(result.matrix, m, rtol=1e-12)
    assert result.max_asymmetry == pytest.approx(0.0, abs=1e-12)
    assert result.max_energy_error == pytest.approx(0.0, abs=1e-12)
    assert result.min_eigenvalue > 0


def test_assemble_symmetrizes_and_reports_asymmetry():
    m = np.array([[2.0, 0.5], [0.6, 3.0]])
    labels, linkage, energy = _synthetic(m, np.array([1.0, 1.0]))
    result = fim.assemble(labels, np.array([1.0, 1.0]), linkage, energy)
    np.testing.assert_allclose(result.matrix, [[2.0, 0.55], [0.55, 3.0]])
    assert result.max_asymmetry == pytest.approx(0.1 / np.sqrt(6.0))


def test_groups_pairs_and_circuits(assembly_setup):
    elements = fim.list_elements(assembly_setup)
    pairs = fim.pair_groups(elements)
    assert pairs == {"H1H2": [0, 1], "B1": [2], "B2": [3]}
    assert fim.circuit_groups(elements) == {"M1": [0, 1], "B9": [2, 3]}

    m = np.arange(16, dtype=float).reshape(4, 4)
    m = m + m.T
    block = fim.block_sum(m, list(pairs.values()))
    assert block[0, 0] == m[0, 0] + m[0, 1] + m[1, 0] + m[1, 1]
    assert block[0, 1] == m[0, 2] + m[1, 2]


def test_pair_groups_odd_helix_count(insert_setup):
    assert fim.pair_groups(fim.list_elements(insert_setup)) == {
        "H1H2": [0, 1],
        "H3": [2],
    }


def test_seed_exprs(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    assert fim.seed_exprs(src, dst) == 0  # no source yet
    src.mkdir()
    (src / "a.so").write_bytes(b"lib")
    (src / "b.so").write_bytes(b"")  # interrupted compilation
    (src / "a.lock").write_bytes(b"pid")  # compilation lock
    assert fim.seed_exprs(src, dst) == 1
    assert sorted(p.name for p in dst.iterdir()) == ["a.so"]
    (dst / "a.so").write_bytes(b"keep")
    assert fim.seed_exprs(src, dst) == 0  # existing files are not replaced
    assert (dst / "a.so").read_bytes() == b"keep"


def test_pack_upper():
    m = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]])
    assert fim.pack_upper(m).tolist() == [2.0, 3.0, 5.0]
