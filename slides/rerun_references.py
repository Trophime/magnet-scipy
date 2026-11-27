"""Compute the campaign references that failed at rtol=atol=1e-10, with looser tolerances.

Tries Radau rtol=1e-9 atol=1e-6, then LSODA with the same tolerances. Results are
cached by bench_solvers._reference_samples in benchmarks/results/campaign/references/
under a name that includes the tolerances. Solves only the references.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))
import bench_solvers  # noqa: E402

OUT = REPO / "benchmarks/results/campaign"
CASES = [
    "C4_230915-200701", "C4_240510-144107", "C4_240715-090712", "C5_240725-104414",
    "C6_230914-214307", "C6_240726-112211", "C7_230919-190811", "C7_240719-171041",
]
ATTEMPTS = [("Radau", 1e-9, 1e-6), ("LSODA", 1e-9, 1e-6)]
all_cases = json.loads((OUT / "cases.json").read_text())


def one(name: str) -> str:
    for method, rtol, atol in ATTEMPTS:
        args = argparse.Namespace(reference_method=method, reference_rtol=rtol,
                                  reference_atol=atol, timeout=10800.0, output_dir=OUT)
        t0 = time.time()
        if bench_solvers._reference_samples(name, all_cases[name], args) is not None:
            return f"{name}: {method} rtol={rtol:g} atol={atol:g} ok in {time.time() - t0:.0f} s"
    return f"{name}: FAILED with every attempt"


# Guard: run_isolated starts its worker with the "spawn" method, which
# re-imports this script in every child.
if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=len(CASES)) as pool:
        for line in pool.map(one, CASES):
            print(line, flush=True)
