"""Rebuild performance.csv, accuracy.csv and summary.md of an interrupted bench_campaign run.

Uses only campaign.log, runs/*.npz and the cached references/*.json; solves nothing.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))
import bench_campaign  # noqa: E402
import bench_solvers  # noqa: E402

OUT = REPO / "benchmarks/results/campaign"
args = bench_solvers.parse_args(["--cases-file", str(OUT / "cases.json"), "--output-dir", str(OUT)])
all_cases = json.loads((OUT / "cases.json").read_text())

# --- parse the log -----------------------------------------------------------
head = re.compile(r"^=== (\S+): t=\[")
line = re.compile(
    r"^\s+(\w+)\s+rtol=(\S+)\s+([\d.]+) s\s+nfev=(\d+)\s+steps=(\d+)\s+dRSS=\s*([-\d.]+) MB"
)
fail = re.compile(r"^\s+(\w+)\s+rtol=(\S+)\s+(\w+): (.*)$")
logged: dict[str, list[dict]] = {}
case = None
for text in (OUT / "campaign.log").read_text().splitlines():
    if m := head.match(text):
        case = m.group(1)
        logged[case] = []
    elif case and (m := line.match(text)):
        logged[case].append(dict(method=m[1], rtol=float(m[2]), wall=float(m[3]),
                                 nfev=int(m[4]), steps=int(m[5]), drss=float(m[6]), status="ok"))
    elif case and (m := fail.match(text)) and m[1] in bench_solvers.ALL_METHODS:
        logged[case].append(dict(method=m[1], rtol=float(m[2]), status=m[3], message=m[4]))

# Keep the cases whose three methods all reported.
done = {c: rows for c, rows in logged.items() if len(rows) == len(bench_campaign.DEFAULT_METHODS)}
print(f"{len(done)} complete cases; dropped: {sorted(set(logged) - set(done))}")


# Reference settings tried in order: the default, then the looser reruns.
REFERENCE_SETTINGS = [
    (args.reference_method, args.reference_rtol, args.reference_atol),
    ("Radau", 1e-9, 1e-6),
    ("LSODA", 1e-9, 1e-6),
]
reference_used: dict[str, str] = {}


def reference(name: str, case: dict) -> list[dict] | None:
    """Cached reference samples, with the same key as bench_solvers._reference_samples."""
    config_bytes = (REPO / case["wd"] / case["config"]).read_bytes()
    for method, rtol, atol in REFERENCE_SETTINGS:
        key = json.dumps([case, method, rtol, atol], sort_keys=True).encode() + config_bytes
        cache = OUT / "references" / f"{name}-{hashlib.sha1(key).hexdigest()[:12]}.json"
        if cache.exists():
            reference_used[name] = f"{method} rtol={rtol:g} atol={atol:g}"
            return json.loads(cache.read_text())
    reference_used[name] = "none"
    return None


def samples(npz: Path) -> list[dict]:
    """Experiment samples saved by bench_solvers._save_run."""
    z = np.load(npz)
    out = []
    for k in z.files:
        if k.endswith("_time") and "/exp_" in k:
            circuit, rest = k.split("/exp_")
            q = rest[: -len("_time")]
            p = f"{circuit}/exp_{q}"
            out.append({"circuit": circuit, "quantity": q, "time": z[f"{p}_time"],
                        "simulated": z[f"{p}_simulated"], "measured": z[f"{p}_measured"]})
    return out


perf_rows, acc_rows, n_ref = [], [], 0
for name, rows in done.items():
    case = all_cases[name]
    ref = reference(name, case)
    n_ref += ref is not None
    for r in rows:
        setting = {"case": name, "method": r["method"], "rtol": r["rtol"], "atol": args.atol,
                   "max_step": case["max_step"], "t_start": case["t_start"], "t_end": case["t_end"]}
        row = {**setting, "status": r["status"], "message": r.get("message", "")}
        if r["status"] == "ok":
            npz = OUT / "runs" / f"{bench_solvers.plot_results.run_file_name(name, r['method'], r['rtol'])}.npz"
            row.update({"strategy": str(np.load(npz)["strategy"]), "repeats": 1,
                        "wall_s_median": r["wall"], "wall_s_min": r["wall"], "cpu_s_median": np.nan,
                        "nfev": r["nfev"], "njev": np.nan, "nlu": np.nan, "n_steps": r["steps"],
                        "rss_delta_mb": r["drss"], "tracemalloc_peak_mb": np.nan})
            for acc in bench_solvers._accuracy_rows(samples(npz), ref):
                acc_rows.append({**setting, **acc})
        perf_rows.append(row)

perf = pd.DataFrame(perf_rows)
acc = pd.DataFrame(acc_rows)
cases_out = {k: all_cases[k] for k in done}

# Merge the separate C9 run (rtol 1e-6 and 1e-8, own reference at 1e-10).
C9 = REPO / "benchmarks/results/campaign_C9"
if (C9 / "performance.csv").exists():
    perf = pd.concat([perf, pd.read_csv(C9 / "performance.csv")], ignore_index=True)
    acc = pd.concat([acc, pd.read_csv(C9 / "accuracy.csv")], ignore_index=True)
    cases_out.update(json.loads((C9 / "cases.json").read_text()))
    for name in json.loads((C9 / "cases.json").read_text()):
        reference_used[name] = "Radau rtol=1e-10 atol=1e-10 (campaign_C9)"

perf.to_csv(OUT / "performance.csv", index=False)
acc.to_csv(OUT / "accuracy.csv", index=False)
summary = bench_campaign.write_summary(OUT, cases_out)
with open(summary, "a") as f:
    f.write("\n## Reference solution per case\n\n| case | reference |\n|---|---|\n")
    f.writelines(f"| {k} | {v} |\n" for k, v in reference_used.items())
print(f"{len(perf)} runs, {len(acc)} accuracy rows, references for {n_ref}/{len(done)} cases")
print(f"-> {summary}")
