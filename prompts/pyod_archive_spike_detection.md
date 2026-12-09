# Spike detection in pigbrother Archive files with pyod

Status: exploration done 2026-12-04; scripts in
[benchmarks/pyod_archive_spikes/](../benchmarks/pyod_archive_spikes/README.md).

Goal: find anomalies similar to the Spike captures using only the pigbrother
**Overview** (1 Hz) and **Archive** (120 Hz) files, with the
[pyod](https://github.com/yzhao062/pyod) package. The Spike files listed in
MagnetDB `overview_records.sources_spike` are used only to validate.
Part of the offline anomaly-detection goal
([anomaly_detection_review.md](anomaly_detection_review.md),
[event_root_cause_classification.md](event_root_cause_classification.md)).

## Conclusion

- **The Archive cannot recover individual spikes.** On C9 (240804-0912,
  936 Spike files, 156 bursts) the best score finds **185 spikes (20 %) and
  83 bursts (53 %) at 1 false alarm per hour**. That threshold was chosen
  knowing the spikes, so it is an upper bound.
- **The limit is physical, not the detector.** Spikes on Interne7 last a
  median 1.5 samples at 4.8 kHz (0.3 ms) with a peak of about 2 V. Each
  Archive value is the mean of 40 samples, so the spike becomes about
  0.14 V. That is the size of normal tap noise: Interne7 σ ≈ 20 mV, 1 s
  maxima up to about 0.15 V.
- **Realistic use: flag that a run has spike bursts, and roughly when.**
  Counting or characterising spikes needs the 4.8 kHz Spike, Default or
  Trig files.
- **Of the pyod detectors, only `SpectralResidual` adds anything** over a
  plain statistic. Generic tabular detectors on 1 s window features
  (IForest, ECOD, COPOD, HBOS, KNN, LOF, PCA, LODA, INNE) do no better than
  the Interne7 window kurtosis. `MatrixProfile` (pure numpy STOMP, O(n²))
  cannot process a full run, and reaches only AUC 0.59 on 200 s segments.
- **Score the tap that spikes, not all taps.** The maximum over the 9 taps
  ranks spikes worse than Interne7 alone, because 8 quiet taps add noise.
- **The U/P/D regime does not change the noise level; current does.** At the
  same current, U, P and D windows have the same σ. Normalising scores by
  regime, or by regime × current bin, did not improve the ranking.

## Data

| Record (Overview) | Archives | Spike files (tap) | GR1 regime of spike windows |
|---|---|---|---|
| 240804-0912 (C9) | 1 | 936 (Interne7 935) | P 892, D 33, U 7 |
| 240725-1044 | 3 | 545 (Interne7 544) | U 321, D 206, P 17 |
| 240719-1710 | 2 | 659 (Interne7 507, Externe1 151) | U 350, D 202, P 100 |
| 240726-1334 (+ 1335 merged) | 4 | 188 (Interne7 185) | U 123, D 48, P 17 |
| 240716-2039 (control) | 1 | 0 (65 Default files) | – |

- **Records:** live rows (`merged_into` NULL) of `overview_records` in
  magnetdb-duckdb-demo `to_duckdb/magnetdb-2026-11-16.duckdb`. A record can
  span several Overview files: 240726-1334 holds only 24 s, and the rest is
  in 240726-1335. Use all of `sources_overview`.
- **Taps:** every `Tensions_Aimant` channel except `ALL_internes`,
  `ALL_externes`, `t`, `timestamp`. Build the list from each file:
  230130-1616 has no `Interne1`.
- **Supply of each tap:** Interne* taps are on GR1, Externe* taps on GR2.
- **C9 spikes come on the 27.4 kA plateau.** In the cycling runs they come
  mostly during ramps.
- **Bursts:** captures arrive back to back during bursts (636 of 935 gaps
  are 1 s), so the trigger has no significant dead time.

## Timing of Spike files

- **The filename time is wrong.** On 240719 it is 6.9 s before the data at
  18:24 UTC and 35.9 s before at 23:04 (median 16.9 s; one file +6.1 s),
  growing in whole-second steps. The "≈ 6.8 s" noted elsewhere is only the
  start-of-run value.
- **Group start times differ by fixed offsets.** On 240719, relative to
  `Courants_Alimentations`, the `wf_start_time` is: `Tensions_Aimant`
  −0.557 s, `HT_default` −0.565 s, `Tensions_MC2` −0.595 s, `HTC_default`
  −0.598 s. The value is identical in all 659 files: one offset per
  acquisition module. The C9 (240804) Spike files and all Archive files
  examined have consistent groups.
- **python_magnetrun falls back to the filename time** when groups
  disagree. That swaps a fixed 0.6 s offset for a 7–36 s error. Time each
  group by its own `wf_start_time`, taken from `getMData().Groups`.
  Possible python_magnetrun change, not done.
- **Check:** spike windows timed by `Tensions_Aimant` `wf_start_time` align
  with the Archive at lag 0 (C9 lag scan: AUC 0.65 at lag 0, ≤ 0.57 at
  ±1…8 s).

## Method

1. **Windows:** 1 s windows (120 samples) of the Archive, loaded with
   python_magnetrun. Per tap:
   - high-pass residual: x − 0.25 s rolling median;
   - its max |·|, std, kurtosis, max step;
   - pyod `SpectralResidual(score_window=21)` saliency, max per window.

   Also |I_GR1|, |I_GR2| and their change within the window.
2. **Regimes:** U/P/D per supply from python_magnetrun
   `Signature.from_df` on the Overview `Référence_GR1`/`GR2`, threshold
   0.5 A/s, `window=1`, then `compact()`. Reference rates: plateaus
   0.02–0.06 A/s; ramps about 120–150 A/s in C9 and 14–25 A/s in 240719.
   The resulting segments are correct, e.g. C9 0 → 19.9 → 23.6 → 25.4 →
   27.4 kA.
3. **Labels:** a spike window is the window holding a capture peak. Windows
   within ±3 s of a capture are excluded from the negatives.

## Results

### Noise per tap (median high-pass σ per 1 s window)

| Tap | 0 A | > 2 kA (U, P and D alike) | 99.9 % of 1 s max, U/D, control |
|---|---|---|---|
| Interne1 | 1.6 mV | 2.8 mV | 13 mV |
| Interne2 | 1.6 | 5.6 | 28 |
| Interne3 | 1.6 | 10.4 | 50 |
| Interne4 | 1.7 | 18.3 | 85 |
| Interne5 | 2.0 | 26.6 | 125 |
| Interne6 | 2.1 | 29.8 | 150 |
| Interne7 | 1.9 | 20.5 | 115 |
| Externe1 | 1.6 | 31–38 | 210 |
| Externe2 | 1.6 | 19–22 | 122 |

- **Insert taps** jump to a flat level at 1–2 kA and stay there up to
  28 kA.
- **Bitter taps** rise gradually up to about 7 kA.
- **Tails are heavier in ramps.** C9 Externe1, 99.9 % of the 1 s max: P
  171 mV, U 368, D 302.
- **Values are quantised in ADC steps.** 4.59, 7.87 and 15.75 mV recur. In
  quiet groups the MAD collapses, so per-group robust z-scores blow up
  (control-calibrated thresholds z = 24–32).

### Detectors on C9 alone (AUC; current-stratified AUC in brackets)

| Score | AUC | Spike windows detected at 0.1 % false windows |
|---|---|---|
| Interne7 high-pass max | 0.65 (0.72) | 17 % |
| Interne7 kurtosis | 0.77 (0.77) | 24 % |
| pyod `SpectralResidual` on Interne7, high-pass, q = 21 | 0.82 (0.86) | 22 % |
| pyod `SpectralResidual` on Interne7, raw, q = 3 | 0.86 (0.86) | 20 % |
| pyod KNN / INNE, Interne7 features | 0.77 / 0.76 (0.70) | 9 / 18 % |
| pyod IForest / ECOD / COPOD / HBOS / LOF / PCA / LODA | 0.54–0.77 (0.61–0.71) | 0.1–13 % |
| Same detectors on all-tap features ± currents | ≤ 0.77 (≤ 0.70) | ≤ 15 % |
| pyod `MatrixProfile`, window 6 / 24, 3 × 200 s at 27 kA | 0.59 / 0.43 (kurtosis 0.72) | – |

### C9 count at a fixed false-alarm rate (upper bound)

False alarms are counted on C9's own windows more than 3 s from any Spike
file (3.75 h).

| Score | 10 false alarms/h | 1 false alarm/h | ~0 (0.1/h) |
|---|---|---|---|
| Interne7 `SpectralResidual` | 413 spikes, 107 bursts | **185, 83** | 139, 75 |
| Interne7 kurtosis | 433, 98 | 209, 75 | 134, 60 |
| Interne7 high-pass max | 326, 97 | 151, 74 | 90, 60 |
| All 9 taps, max of z (`SpectralResidual`) | 348, 96 | 100, 63 | 4, 4 |

Of 936 spikes and 156 bursts.

### Across records (AUC, threshold-free)

| Score | 240719 | 240725 | 240726 | C9 |
|---|---|---|---|---|
| high-pass max, global z | 0.69 | 0.76 | 0.89 | 0.73 |
| high-pass max, regime z | 0.71 | 0.68 | 0.84 | 0.74 |
| `SpectralResidual`, global z | 0.61 | 0.79 | 0.85 | 0.75 |
| `SpectralResidual`, regime z | 0.66 | 0.73 | 0.81 | 0.76 |
| `SpectralResidual`, regime × 2 kA z | 0.62 | 0.78 | 0.79 | 0.77 |

All scores are the max over the 9 taps.

**Control-calibrated thresholds (spike-free 240716, 99.95 %) do not transfer
with per-run z-scores.**
- **Global z:** 50–90 % of bursts found, but 20–300 alarms/h away from
  spikes.
- **Regime z:** about 0 % found.

Two causes: the run composition (the control is 50 % at 0 A, C9 92 % at
current), and the MAD collapse from quantisation.

### Alarms away from any Spike file (`SpectralResidual`, regime × current)

- **240716-2039, 19:11–19:15 UTC:** 6 alarms on Externe1, Bitter plateau at
  0.99 kA, in the "spike-free" control. To check against its 65 Default
  files.
- **240716-2039, 20:19:38:** Interne7, ramp at 17 kA, 1 s.
- **240726-1334, 11:34:29:** Externe1, 21 s at 5 kA during a ramp, at the
  start of the record; probably a start-up transient.

## Next steps (not done)

1. **Replace per-run z-scores with a reference noise model.** Take the
   quantiles of high-pass max and `SpectralResidual` per tap × regime ×
   current bin (finer below 2 kA) from spike-free records. Those are live
   M9 rows with an empty `sources_spike`; pool several. Score =
   value / reference quantile, with a floor of a few ADC steps; above the
   reference range reuse the last bin.
2. **Score Interne7 and Externe1 separately** (the spiking taps), and
   report at burst level.
3. **Check the 240716 Externe1 alarms** against the Default files.
4. **python_magnetrun:** keep per-group `wf_start_time` when groups
   disagree, instead of the filename time.

## Scripts

In [benchmarks/pyod_archive_spikes/](../benchmarks/pyod_archive_spikes/README.md).
The README lists requirements (pyod is not a magnet-scipy dependency), run
order and run times. Outputs go to `benchmarks/results/pyod_archive_spikes/`
(git-ignored).

- `archive_features.py`: 1 s window features per Archive file.
- `regime_noise.py`: Overview signature (U/P/D), noise tables and figures
  `noise_<record>.png`.
- `validate.py`: validation against `sources_spike`.
- `c9_counts.py`: C9 spikes and bursts found at fixed false-alarm rates.
- `pyod_eval.py`: tabular pyod detectors on C9.
- `ts_eval.py`: `SpectralResidual`, `MatrixProfile` and spike width.
- `groups_start.py`: per-group `wf_start_time` of a day's Spike files.

`pyod_eval.py` and `ts_eval.py` take their C9 labels from `sources_spike`.
That reproduces the tables above within 0.001, except LODA, which has no
seed (AUC 0.705 → 0.725).
