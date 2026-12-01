# Commissioning experiments per magnet (pupitre)

Generated 2026-12-01 from `magnetdb-2026-11-16-m8hybrid.duckdb` (latest
snapshot in `magnetdb-duckdb-demo/to_duckdb`) with:

```bash
PY=~/github/magnetdb-duckdb-demo/.venv/bin/python
$PY examples/numerical_commissioning.py --stages select --max-matches 3 \
    --wd ~/runs/commissioning_select3
```

Full output: `~/runs/commissioning_select3/commissioning_runs.json`
(signatures, plateaux) and `select.log` (12 min).

## Selection rule

- A magnet is commissioned in its first assembly (`assembly_magnets`,
  earliest `assemblies.commissioned_at`). Its experiments are scanned in
  time order.
- An experiment matches when the magnet current (`IH` insert, `IB`
  Bitters) holds a descending staircase `PDPD…PDP` of at least 10
  plateaux, each ≥ 3 s long and ≥ 200 A below the previous one
  (defaults of `--min-plateaux`, `--min-plateau-s`, `--min-step`).
- The first 3 matches are kept (`--max-matches 3`). Supras have no pupitre
  role and are skipped.
- Files are under `~/LNCMIG-Data/records/srv-data-install/`; the table
  gives `<housing>/<file>`. Two M5 files (2014.03.28, 2016.01.20) could not
  be read (missing `Date`/`Time` header).
- "I [A]": mean current of the first → last plateau; the last one is the
  rest plateau (~0 A) when the staircase goes down to zero.

## Table

| magnet | housing/commissioning experiment | plateaux | I [A] |
|---|---|---|---|
| M10Bitters | M10/2018.03.01 - 15:09:39.txt | 31 | 29122 → 3 |
| M10Bitters | M10/2018.03.01 - 20:34:34.txt | 30 | 29122 → 8 |
| M10Bitters | M10/2018.03.01 - 22:06:42.txt | 30 | 29121 → 11 |
| M5Bitters | M5/2017.05.04 - 14:01:43.txt | 19 | 4797 → 12 |
| M8Bitters | none found | | |
| M9Bitters | M9/2018.11.09 - 09:41:49.txt | 21 | 14004 → 11 |
| M9Bitters | M9/2018.11.09 - 11:15:10.txt | 21 | 19845 → 17 |
| M9Bitters-newBi08 | M9/2023.06.09 - 13:48:53.txt | 21 | 20619 → 28 |
| M9Bitters-newBi08_01 | M9/2026.05.05 - 14:58:06.txt | 21 | 26006 → 26 |
| M9Bitters-newBi09 | M9/2025.07.30 - 13:34:23.txt | 21 | 5535 → 14 |
| M9Bitters-newBi09 | M9/2025.07.30 - 14:15:29.txt | 21 | 5536 → 12 |
| M9Bitters-newBi09 | M9/2025.07.31 - 14:29:22.txt | 21 | 18323 → 13 |
| M9Bitters-newBi10 | M9/2026.07.07 - 13:02:15.txt | 21 | 19292 → 14 |
| M9Bitters-newBi10 | M9/2026.09.20 - 22:20:16.txt | 12 | 23639 → 8928 |
| M09052601 | M9/2019.01.29 - 16:26:36.txt | 21 | 5601 → 35 |
| M09052601 | M9/2019.03.12 - 21:04:47.txt | 15 | 22810 → 16897 |
| M09052601 | M9/2019.03.18 - 16:39:08.txt | 21 | 16054 → 39 |
| M12082401 | M7/2014.03.17 - 15:16:53.txt | 21 | 27705 → 2 |
| M12082401 | M7/2014.03.18 - 11:26:55.txt | 21 | 27704 → 2 |
| M12082401 | M7/2014.03.21 - 10:13:47.txt | 21 | 27704 → 2 |
| M15061601 | M10/2018.03.01 - 15:09:39.txt | 31 | 26053 → 3 |
| M15061601 | M10/2018.03.01 - 20:34:34.txt | 30 | 26053 → 8 |
| M15061601 | M10/2018.03.01 - 22:06:42.txt | 30 | 26053 → 12 |
| M18110501 | M9/2018.11.09 - 09:41:49.txt | 21 | 13995 → 11 |
| M18110501 | M9/2018.11.09 - 11:15:10.txt | 21 | 19817 → 17 |
| M19020601 | M10/2019.02.18 - 17:01:17.txt | 21 | 20006 → 13 |
| M19061901 | M9/2019.06.19 - 17:08:29.txt | 21 | 5700 → 45 |
| M19061901 | M9/2019.06.20 - 14:36:30.txt | 21 | 13804 → 44 |
| M19061901 | M9/2019.10.16 - 00:14:29.txt | 19 | 27200 → 11 |
| M19071101 | M10/2019.03.08 - 11:36:44.txt | 16 | 22374 → 10 |
| M19071101 | M10/2019.03.09 - 13:15:19.txt | 21 | 23307 → 10 |
| M19071101 | M10/2019.03.09 - 20:47:36.txt | 15 | 22374 → 9322 |
| M20022001 | M9/2020.02.21 - 15:48:47.txt | 21 | 25505 → 24 |
| M20022001 | M9/2020.06.09 - 09:21:39.txt | 11 | 19616 → 17135 |
| M20022001 | M9/2020.12.04 - 15:52:57.txt | 21 | 28586 → 28 |
| M20092801 | none found | | |
| M22011801 | M9/2022.02.02 - 15:32:36.txt | 21 | 27659 → 18 |
| M22011801 | M9/2022.07.30 - 15:13:36.txt | 10 | 23266 → 12 |
| M22011801 | M9/2022.09.05 - 17:37:33.txt | 25 | 23266 → 10 |
| M23012001 | M9/2023.01.30 - 16:19:39.txt | 21 | 5445 → 24 |
| M23012001 | M9/2023.02.13 - 09:47:25.txt | 21 | 17956 → 11 |
| M23012001 | M9/2023.03.08 - 19:04:23.txt | 12 | 11890 → 8238 |
| M23072801 | M9/2023.09.11 - 13:42:44.txt | 21 | 26982 → 15 |
| M23072801 | M9/2024.04.29 - 11:34:42.txt | 10 | 23585 → 11 |
| M25012001 | M9/2025.01.24 - 11:53:55.txt | 21 | 5797 → 11 |
| M25012001 | M9/2025.01.24 - 12:09:07.txt | 21 | 5794 → 11 |
| M25012001 | M9/2025.01.24 - 13:45:00.txt | 21 | 5796 → 13 |
| M25032101 | M9/2025.04.03 - 13:18:55.txt | 21 | 21128 → 14 |
| M25032101 | M9/2025.06.05 - 17:41:10.txt | 11 | 23413 → 10 |
| M25032101 | M9/2025.07.11 - 22:13:46.txt | 13 | 22438 → 10 |
| Hybrid | skipped (supras) | | |

## Observations

- **Shared experiments**: M10Bitters and M15061601 (M10, 2018.03.01), M9Bitters
  and M18110501 (M9, 2018.11.09): both magnets of the site staircased in the
  same run.
- **Partial staircases** that don't return to ~0 A are steps inside user
  runs, not calibrations: 22810 → 16897 (M09052601), 19616 → 17135
  (M20022001), 23639 → 8928 (M9Bitters-newBi10), 22374 → 9322
  (M19071101), 11890 → 8238 (M23012001). A "last plateau near 0 A"
  condition would remove them.
- **Low-current staircases** (4.8–5.8 kA): M5Bitters, M9Bitters-newBi09,
  M09052601, M19061901, M23012001, M25012001. With the commissioning
  procedure as described (calibration staircase "up to a few kA" first,
  repeated calibration at the end), these may be the step-1 calibrations,
  and the 14–28 kA staircases the later ones. Not confirmed against the
  logbook.
- **No match**: M8Bitters (M8_A211225_00, 17 experiments) and M20092801
  (M10_A201116_00, 16 experiments).

## Open question

Which staircase defines "the" commissioning for the `flow` stage and the
R tables: the first few-kA calibration, the full-current one, or both,
tagged by step?
