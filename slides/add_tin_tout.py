"""Add tin/tout columns to the existing campaign hydraulics CSVs, as the builder now writes them.

Rows are the pupitre rows after the builder's read_pupitre; a CSV is updated only when its
row count, current and rpm columns match the re-read pupitre exactly.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples"))
from build_M23072801_campaign import (  # noqa: E402
    PUPITRE_CURRENT,
    PUPITRE_HYDRAULICS,
    PUPITRE_TIN,
    read_pupitre,
)

DATA = Path.home() / "LNCMIG-Data/records"
updated = 0
for prov in sorted((REPO / "examples").glob("M9_M23072801_C*/provenance.json")):
    for run in json.loads(prov.read_text())["runs"].values():
        pup = read_pupitre(DATA / run["pupitre"])
        for gr in ("GR1", "GR2"):
            f = prov.parent / f"{run['tag']}_hydraulics_{gr}.csv"
            if not f.exists():
                continue
            h = pd.read_csv(f)
            cur = pup[list(PUPITRE_CURRENT[gr])].sum(axis=1).to_numpy()
            rpm = pup[PUPITRE_HYDRAULICS[gr]["rpm"]].to_numpy()
            ok = len(h) == len(pup) and np.allclose(h["current"], cur) and np.allclose(
                h["rpm"], rpm, equal_nan=True)
            if not ok:
                print(f"MISMATCH, skipped: {f.relative_to(REPO)}")
                continue
            h["tin"] = pup[PUPITRE_TIN[gr]].to_numpy()
            h["tout"] = pup["Tout"].to_numpy()
            h.to_csv(f, index=False)
            updated += 1
print(f"{updated} hydraulics CSVs updated")
