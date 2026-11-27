"""Write the idle group's hydraulics CSV for single-circuit campaign runs, as the builder now does.

The time column is taken from the active group's CSV, written by the builder from the same
pupitre rows; the active CSV is checked against the re-read pupitre first.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples"))
from build_M23072801_campaign import (  # noqa: E402
    GROUPS,
    PUPITRE_CURRENT,
    PUPITRE_HYDRAULICS,
    PUPITRE_TIN,
    read_pupitre,
)

DATA = Path.home() / "LNCMIG-Data/records"
written = 0
for prov in sorted((REPO / "examples").glob("M9_M23072801_C*/provenance.json")):
    for run in json.loads(prov.read_text())["runs"].values():
        files = {gr: prov.parent / f"{run['tag']}_hydraulics_{gr}.csv" for gr in GROUPS}
        missing = [gr for gr, f in files.items() if not f.exists()]
        if not missing:
            continue
        active = next(gr for gr in GROUPS if gr not in missing)
        h = pd.read_csv(files[active])
        pup = read_pupitre(DATA / run["pupitre"])
        cur = pup[list(PUPITRE_CURRENT[active])].sum(axis=1).to_numpy()
        if len(h) != len(pup) or not np.allclose(h["current"], cur):
            print(f"MISMATCH, skipped: {run['tag']}")
            continue
        for gr in missing:
            pd.DataFrame({
                "time": h["time"].to_numpy(),
                "current": pup[list(PUPITRE_CURRENT[gr])].sum(axis=1).to_numpy(),
                **{k: pup[c].to_numpy() for k, c in PUPITRE_HYDRAULICS[gr].items()},
                "ih": pup[list(PUPITRE_CURRENT["GR1"])].sum(axis=1).to_numpy(),
                "ib": pup[list(PUPITRE_CURRENT["GR2"])].sum(axis=1).to_numpy(),
                "tin": pup[PUPITRE_TIN[gr]].to_numpy(),
                "tout": pup["Tout"].to_numpy(),
            }).to_csv(files[gr], index=False)
            print(f"wrote {files[gr].relative_to(REPO)}")
            written += 1
print(f"{written} idle-group hydraulics CSVs written")
