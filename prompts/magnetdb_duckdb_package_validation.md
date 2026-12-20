# Validate magnet-scipy with the magnetdb_duckdb package before merging

Status: proposed 2026-12-09, not approved. Branch `magnetdb-duckdb-package`
(worktree `~/github/magnet-scipy-duckdb-package`), on top of the import fix
described in [magnetdb_duckdb_package.md](magnetdb_duckdb_package.md).
The branch is merged into `claude_cleanup` only once this plan is done (user,
2026-12-09).

## Goal

On this branch, magnet-scipy runs with the magnetdb-duckdb-demo `.venv`
(`magnetdb_duckdb` package of branch `package-layout`, python_magnetrun
submodule) without `PYTHONPATH`, and reproduces its committed results.

## Findings (2026-12-09)

- **Two python_magnetrun checkouts.** Several scripts and READMEs say to run
  with `PYTHONPATH=~/github/python_magnetrun`. That checkout (`4806e83`,
  `msite_to_assembly`) is 7 commits behind the submodule installed in the
  demo `.venv` (`5b3c6ff`). It lacks the drift-corrected lag (`38075ff`), the
  absolute-field check (`c966b4c`) and the fast Signal Stats reader. Every
  DB-facing script imports with either checkout, so nothing fails: with
  `PYTHONPATH` set, the scripts silently run older code next to a package
  built for the newer one.
- **Uncommitted work is not on the branch.** The hydraulics work in
  `~/github/magnet-scipy` (`examples/magnet_hydraulics.py`,
  `benchmarks/hydraulic_temperature/`, …) and the untracked files
  (`benchmarks/pyod_archive_spikes/`, …) exist only in that working tree.
- **The campaign builder has its own readers.** `build_M23072801_campaign.py`
  reads TDMS with `nptdms` (`read_pigbrother`) and pupitre files with
  `pd.read_csv` (`read_pupitre`), not through python_magnetrun's loaders.
  It writes C0–C9 into `examples/` of the tree it runs from, so a rebuild
  in the worktree is compared with `git diff`.

## Files affected

| File | Action |
|---|---|
| `prompts/magnetdb_duckdb_package_validation.md` | create: this plan, results per step |
| `benchmarks/clock_alignment/common.py`, `survey.py`, `pupitre_survey.py`, `README.md` | edit: demo `.venv`, no `PYTHONPATH` |
| `benchmarks/hydraulic_temperature/extract.py`, `README.md`, `examples/magnet_hydraulics.py` (docstring) | edit: same, only after the prerequisite |
| `examples/build_M23072801_campaign.py` | edit (step 3c): python_magnetrun loaders |
| `tests/test_campaign_readers.py` | create (step 3c) |
| `examples/M9_M23072801_C*/` | regenerated in steps 3a–3c; committed only in 3c and with the user's OK |
| `prompts/test_campaign_M23072801.md` | edit (3c, if C0–C9 change): reason of each difference |
| `prompts/magnetdb_duckdb_package.md` | edit: link to this plan, final status |

## Prerequisite (user)

Commit the hydraulics work on `claude_cleanup`, so the branch can be rebased
onto it (recommended). Otherwise step 2 leaves the three hydraulics files out,
and step 4 tests their committed versions.

## Steps

1. **Rebase** onto `claude_cleanup` (only after the prerequisite).
   → verify: no conflict; tests pass in both venvs (demo `.venv`:
   134 passed; magnet-scipy `.venv`: 127 passed, 6 skipped).
2. **Drop `PYTHONPATH=~/github/python_magnetrun`** from the files above: run
   with the demo `.venv`, which has the submodule installed.
   → verify: no `PYTHONPATH=~/github/python_magnetrun` left; each script
   imports python_magnetrun from the submodule.
3. **Reproduce the M23072801 test campaign (C0–C9).**
   - **3a.** `build_M23072801_campaign.py --db magnetdb-2026-11-05.duckdb`
     (the DB of the committed `provenance.json`), builder unchanged.
     → verify: `git diff examples/` empty. Any difference is a change of
     behaviour of the package layout or of the newer python_magnetrun; it
     is explained before going on.
   - **3b.** Same with the latest DB (`magnetdb-2026-11-16-m8hybrid.duckdb`,
     3 341 overview records against 1 952).
     → verify: differences (record lists, sources) reported here, then
     reverted with `git checkout -- examples/`; nothing committed.
   - **3c.** Switch `read_pupitre` and `read_pigbrother` to python_magnetrun
     loaders (`load_mrun(..., auto_resolve=False)`, so the raw pupitre names
     `Idcct1`, `Flow1`, `Tin1`, … are kept). Tests first, on a small Overview
     and pupitre pair. Then rerun 3a.
     → verify: every difference explained. Expected:
     - Overview series shifted by 0.5 s (python_magnetrun adds the group's
       `wf_start_offset`: 0.5 s Overview, 1/240 s Archive; the builder uses
       `wf_start_time + i·dt`);
     - pupitre rows on a clock-change day or with repeated seconds (the
       builder drops the ambiguous October hour and keeps the first of two
       equal seconds);
     - no change for the pigbrother drift: neither reader corrects it (the
       correction belongs to the lag step, user decision 2026-12-07).

     Regenerated C0–C9 are committed only if all differences are explained,
     with the user's OK, and with the reason in
     `prompts/test_campaign_M23072801.md`.

   3a and 3c are separate on purpose: 3a sets the baseline, so the
   differences of 3c come from the loaders only.
4. **Other DB-facing scripts, once, on the latest DB**, output in `/var/tmp`
   (never in the repository):
   - `magnet_hydraulics.py --magnet M23072801 --out …`, against the results in
     `~/github/magnet-scipy/examples/magnet_hydraulics/M23072801`;
   - `numerical_commissioning.py --stages select,setup` for
     M9Bitters-newBi08 (M23072801 done 2026-12-07);
   - one `benchmarks/clock_alignment` script, against its results of
     2026-12-04.

   → verify: same numbers, or each difference explained by the newer
   python_magnetrun.
5. **Optional: Feel++ end to end** (`mesh`, `run`, linear, M23072801, 1 rank,
   Feel++ image). → verify: L_H = 2.3169 mH as in
   [numerical_commissioning_M23072801.md](numerical_commissioning_M23072801.md).
6. **Results** in this file, status in
   [magnetdb_duckdb_package.md](magnetdb_duckdb_package.md); commits on the
   branch, not pushed. Then the user merges into `claude_cleanup`.

## Open questions

1. Other changes wanted on this branch before the merge?
2. Prerequisite: commit the hydraulics work on `claude_cleanup` first
   (recommended), or validate without it?
3. Step 5 (Feel++ run): include it?
4. C0–C9 and the latest DB: keep the campaign on the 11-05 DB (recommended:
   they are the reference cases), or rebuild and commit it from the latest
   DB?
5. Step 3c: commit regenerated C0–C9 when all differences are explained
   (recommended), or keep the files of the original readers?

## Related

- magnetdb-duckdb-demo: [PLAN_overview_record_checks.md](../../magnetdb-duckdb-demo/plans/PLAN_overview_record_checks.md)
  (lag method, drift); the broader checks and labels plan (clock lags, five
  new checks, Spike/Default labels, failure classes) is not written as a file
  yet.
- [test_campaign_M23072801.md](test_campaign_M23072801.md), [ode_config_from_magnetdb.md](ode_config_from_magnetdb.md).
