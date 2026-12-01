# Review: magnet-scipy as a normal-behaviour model for anomaly detection

Status: review written 2026-11-29. Nothing is implemented. This is a discussion document.

Context: this is part of the digital-twin plan of magnetdb-duckdb-demo. Offline, magnet-scipy predicts the normal
behaviour of a magnet, and a deviation of the measurements from that prediction flags a problem. The goal is to
tell, after the fact, whether the problem came from a power supply, from the regulation or from the magnet, using
the pupitre, pigbrother, dmesg and Cirrus records.

Related: [archive_deviation_detection.md](archive_deviation_detection.md) (residual floor on the 120 Hz Archive),
[signal_residual_analysis.md](signal_residual_analysis.md) (ROADMAP V4, residual signatures),
[dmesg_reference.md](dmesg_reference.md) (dmesg and Cirrus as references and event logs),
[parameter_identification.md](parameter_identification.md) (V5), [cooling_model.md](cooling_model.md) (M5),
[ode_config_from_magnetdb.md](ode_config_from_magnetdb.md).

## Verdict

The approach is sound. It is model-based fault detection and isolation (analytical redundancy), the standard
method for this problem. There are three narrower reservations, each with a concrete fix:

1. **One prediction can't isolate.** A closed-loop simulation driven by the reference gives a single residual that
   mixes the supply, the regulation, the magnet and the sensors. It can say that something went wrong, not where.
2. **The model's slow-band error is larger than slow magnet faults.** It is good enough for abrupt faults now, but
   not yet for drift.
3. **Validating a model for detection is a different test from validating it for prediction.** The data needed
   for that test is not available yet: labelled faults and synchronised clocks.

## 1. Detection vs isolation

The chain is: console → PSCR (dmesg `PSCR_DAC_RAMP_REF`) → Cirrus setpoint per converter → regulator (PI with gain
sets) → converter (bridges, `Tension_A`) → busbar → magnet taps → DCCT → back to the regulator.

**Regulator structure (user, 2026-11-29).** Each power supply has its own PID. A2's PID runs as a slave of A1's,
and A4's as a slave of A3's. GR1 current = A1 + A2, GR2 current = A3 + A4. Which magnet each GR feeds depends on
the housing configuration (python_magnetrun housing configs). The first model deliberately uses **one PID per GR**,
standing for the master and its slave together. That is adequate for the magnet residuals. It means that faults in
how the current is shared between master and slave are not in the model, so they have to come from the measured
residual r3 below.

The closed loop hides faults inside itself:

- **DCCT gain error.** The real regulator regulates the *measured* current onto the reference, so the measured I
  tracks perfectly while the true I is wrong. The taps then show R·ΔI, which looks exactly like a ΔR in the magnet.
- **ΔR in the magnet.** In closed loop I doesn't change and only U moves. The simulated U comes from the model's
  PI, which differs from the real regulator: hand-set gains, 60/800 A thresholds without hysteresis, no voltage
  limit. (One PID per GR instead of a master/slave pair is a deliberate simplification of the first model.)
- **Regulation fault.** It shows up as a tracking error or an oscillation in U. Because the modelled regulator
  differs from the real one, the simulation can't say whether the real one misbehaved.

### Fix: a bank of residuals instead of one prediction

Each residual covers one block and is built from that block's *measured* inputs. Each fault class then produces
its own pattern (**X** = primary sensitivity, X = also sensitive):

| Residual | Built from | Console / command | Regulation | Converter | Busbar | Magnet, local | Magnet, global / cooling | I sensor | Tap sensor | T / flow sensor |
|---|---|---|---|---|---|---|---|---|---|---|
| r1 command: dmesg REF ↔ Cirrus ↔ pigbrother `Référence_A*` | logs | **X** | | | | | | | | |
| r2 regulator law: U_conv vs PI(ref − I_meas) per master (A1, A3), Cirrus gains | measured e, U | | **X** | X (saturation) | | | | | | |
| r3 converter: slave vs master (A2 vs A1, A4 vs A3), bridge sharing, Σ`Courants_ponts` vs DCCT | measured | | | **X** | | | | X | | |
| r4 busbar: `Tension_A` − Σtaps − R_bus·I | measured | | | | **X** | | | | X | |
| r5 per tap: U_k − R_k(I,T)·I − ΣM·dI/dt | **magnet-scipy**, measured I | | | | | X (one tap) | X (all taps) | X (all taps, ∝ R) | X (one tap) | X (all taps) |
| r6 tap ratios U_k/ΣU at the same operating point | measured | | | | | **X** | weak | — (cancels) | X | — (cancels) |
| r7 calorimetry, flow/Rpm, pupitre vs pigbrother | measured | | | | | | **X** | X | X | **X** |

Most of these residuals don't need magnet-scipy. The model's job is r5, plus one thing nothing else provides:
**explaining propagated effects.**

- In the C7 230919 trip, GR1 dropped, mutual coupling pushed I_B up by 0.9 kA, and GR2 then tripped on `I_MAX`.
  Without the model this is logged as two independent supply faults. With M, the GR2 trip is explained as a
  consequence, and the root cause is GR1.
- That use is where the closed-loop simulation belongs: as the counterfactual "what should have happened", run
  after an event. It is not the right detector.

### Two pairs that stay ambiguous

They need hardware redundancy to separate:

- **Tap sensor vs a local magnet fault.** Both affect only one tap. The signature helps: an offset is constant in
  V, a ΔR scales with I. A truly independent end-to-end voltage measurement would settle it.
- **DCCT vs a global magnet change.** The bridge current sums and the tap ratios separate them: a DCCT error leaves
  U_k/U_j unchanged.

## 2. Is the model accurate enough? It depends on the timescale of the fault

Figures from the C0 measurement against the 120 Hz Archive data, after calibration per tap
([archive_deviation_detection.md](archive_deviation_detection.md)):

| Tap | Calibrated floor [V] | Rough share of tap voltage | Sensor noise at 120 Hz [V] |
|---|---|---|---|
| Inner taps (Interne1–6) | 0.05–0.45 | ~0.3–1 % | 0.002–0.036 |
| Interne7 (H13H14) | 0.27–1.0 | ~0.5–1.5 % | ~0.02 |
| Externe1 (Bi) | 0.5–1.9 | ~0.5–1 % | 0.03–0.05 |

The tap voltages are inferred from the raw bias and the known R-table errors (Interne7 −14 %, Bitters −3 %), so the
percentages are rough. With α ≈ 0.3–0.4 %/K for copper alloys, the floor equals about 1–4 K of mean conductor
temperature in the tap section. Three regimes follow:

- **Abrupt faults** (trip, converter loss, frozen sensor, turn-to-turn short, a contact breaking) are *changes*. A
  step detector (CUSUM/GLR) only needs the model error to be smooth in the operating point, not small. The C9
  240804 Interne7 step of +0.10 V was found although that tap's absolute floor is 0.27–1.0 V. **The current model
  is good enough here.**
- **Slow faults** (ageing, R drift over the insert's life, cooling degradation, a partly blocked channel) evolve on
  the same timescale as the model error, so the floor applies. The calibrated plateau bias already moves by about
  ±1 V from run to run on Bi, so these can't be detected today.
- **Millisecond spikes** are below what 120 Hz can see. They need the 4.8 kHz Default/Spike captures, and only L, M
  and the channel lag matter there.

Two things would help the slow band:

- **Better physics:** a conductor temperature state per element, driven by R·I² and the flow. The missing state is
  the likely cause of the run-to-run drift (M5 tier 1, or a cheaper first-order model per element).
- **A relative baseline instead of an absolute one:** compare the magnet with its own history at the same
  (I, Tin, flow, regime), and tap with tap. For ageing this probably beats any FE model. The FE table becomes the
  prior and the insert's own history becomes the reference. Trending R_k at reference conditions over hundreds of
  runs of one insert is a cheap health indicator.

**Deciding test (can be run now):** within one run, look at the calibrated residual just after a plateau change. If
it relaxes with τ ≈ tens of seconds, a thermal state is missing. If it is a static function of (I, Tin), a
regression fitted on normal runs absorbs it.

## 3. Validating the model for anomaly detection

A small RMSE is not the criterion. The criteria are:

1. **False alarms under normal operation.** Run the residuals on *many* normal runs of the same assembly, across the
   operating space and over time; three C0 runs is not enough. This sets the thresholds as alarms per hour of
   operation.
2. **Sensitivity, by fault injection on real normal data.** Use the model to synthesise each fault signature and add
   it to the measured signals:
   - a ΔR step on one tap;
   - a turn short (ΔR, ΔL and ΔM together);
   - a DCCT gain error;
   - a tap offset;
   - a converter trip, including the coupling into the other circuit.

   Then run the detectors. The output is the smallest detectable fault per class at a fixed false-alarm rate, and
   the detection delay. This is what actually validates a simplified model for this purpose.
3. **Real events.**
   - Actuator events from Cirrus and dmesg: there are many trips in 2025–2026, which give labels cheaply.
   - Sensor faults already found: the frozen DCCT on 230919, the flow-probe dropouts.
   - Magnet events are rare and the most convincing (see question 3 below).
4. **Isolation.** A confusion matrix over the fault classes, not only a detected / not-detected rate.

A guard is also needed for the reverse case: a deviation can mean the *model* is wrong rather than the plant. The
config L_B was 33 % off until 2026-11-24, and a new insert or an operating range not seen before can do the same.
Every alarm needs a "model valid here?" check on how the config was produced and whether the operating point is
covered by the baseline runs.

## 4. Practical blockers

- **Clocks.** The sources are offset from each other by 5 to 40 s. Isolating a fault means ordering events at the
  millisecond level: on 2026-09-19, `ERR COILS` fires 30 ms before `pret 2` drops. Only the Cirrus anchors give that
  precision, and Cirrus starts in 2025-03.
- **The M23072801 campaign** has no Cirrus data, dmesg on only 9 of 24 runs, and an unknown GR split law. It is fine
  for the magnet residuals (r5, r6) but not for isolating supply or regulation faults. M9 2026-09-19 should become
  the main demonstrator. It needs a magnet-scipy config for M9_A260707_00.
- **One config per assembly.** Generating it from magnetdb has to be routine, or the twin falls behind the hardware.
- **Instrumentation faults dominate what has been seen so far:** the frozen DCCT, the flow probes, the 0.5 K Tin2
  offset, the Ptot zeros, k ≈ 0.90 in calorimetry. Expect the first alarms to be mostly instrumentation. That is
  useful, but only if the detector classifies them.

## 5. Prerequisites: numerical commissioning per assembly

The per-tap magnet residual (r5), the coupling explanations and the synthetic fault signatures used for fault
injection all need R(I, Tin) per element and the inductances of the assembly. For each new assembly, numerical
commissioning ([numerical_commissioning_M23072801.md](numerical_commissioning_M23072801.md)) therefore comes first.

### Benchmark cases and what they need

| Priority | Case | Tests | Needs new commissioning |
|---|---|---|---|
| 1 | More normal runs of M23072801: 242 M9 Archive files in 2023-09 → 2024-08, of which the campaign uses 24. Match them against magnetdb first, since not all are M23072801 or powered runs | false-alarm statistics, run-to-run drift, plateau-relaxation test | no, the existing R tables and magnettools L/M apply |
| 2 | M9_A260707_00, 2026-09-19 (Cirrus, dmesg, Archive, Default/Spike, pupitre) | isolating supply and regulation faults (r1–r3), ordering events at the ms level | yes |
| 3 | Runs before a known insert or Bitter failure, any housing | detection of real magnet faults | yes, for that assembly |
| 4 | A second housing, M10 first (5 563 Archive files, 12 589 Spike captures; M8 next with 1 017) | GR→magnet mapping (M10 insert on GR2, GR1/GR2 swapped 2021-03-25 → 2021-09-29); whether the R-table bias and drift are generic or specific to this insert; real sensor faults (Flow2 dropouts) for r7 | yes |

The residuals r1–r4, r6 and r7 use no FE data. They can be built while the commissioning pipeline is being
restored.

### Commissioning is necessary but not sufficient

The FE tables are a prior, not the baseline: on M23072801 they are off by −14 % on H13H14, −3 % on the Bitters and
+2–5 % on the other taps. Each assembly needs two stages:

1. **Numerical commissioning**: FE R(I, Tin) per element, and L, M.
2. **Calibration on that assembly's reference runs**: per-tap offset and R scale, channel lag, noise σ, thresholds.
   The reference runs are kept apart from the runs being checked.

### What the commissioning must deliver for detection

- **The flow dependence.** The tables are R(I, Tw_input), computed with the `flow_params` law, i.e. flow as a function
  of current. The real flow follows the pump set points (Rpm, ECO/NORMAL). If the run-to-run drift of the calibrated
  bias comes from conductor temperature, a table that ignores the actual flow can't remove it. Options: flow as a
  third table dimension, or commissioning at the measured flows of the reference runs. This is the link to the slow
  band (section 2). To be decided before the pipeline is restored, since it sets the number of FE runs.
- **The inductances.** The FE workflow gives one L per magnet and one M, with no matrix per element. magnettools stays
  the source for M per tap. The FE values cross-check the circuit level.
- **(Optional) Fault signatures.** The same FE setup could compute the R and L changes of modelled faults (a shorted
  turn, a blocked cooling channel). That would make the fault-injection study physical instead of guessed.

### State of the pipeline (2026-11-24)

It is not a routine step yet:

- the setup from duckdb has never run end to end;
- the CAD image ships python_magnetgeo 0.3.1, while the generated YAMLs are for 1.0.1;
- the mesh image is not on this machine;
- `commissioning_setup` always returns `{}`, and the generated workflow commands are stale;
- the post-processing from `measures.csv` to `R_*.csv` is in no repo;
- the inlet temperature `Tw_input` is the `Tw_*` inputs of the setup (found 2026-11-30).

Before it is used on a new assembly, the restored pipeline must reproduce the existing M23072801 tables
(`R_14Helices.csv` and `R_M9Bitters_18MW.csv` at 31 kA, Tw_input = 4 °C).

### Order

1. Now, in parallel: the M23072801 run inventory (case 1) and the model-free residuals.
2. Restore the commissioning pipeline, and validate it by reproducing the M23072801 R tables.
3. Commission M9_A260707_00, then the chosen M10 assembly.
4. Calibrate each assembly on its own reference runs.

## 6. Revised direction

1. Use magnet-scipy for detection in algebraic form first (option A of archive_deviation_detection.md), then as a
   Kalman filter with R as a slow state (option C). Keep the closed-loop simulation for explaining an event after
   the fact.
2. Build the residual bank. r1–r4 and r6–r7 are mostly consistency checks on the measurements and don't need the
   model.
3. Run the plateau-relaxation test and the fault-injection study on C0–C9 now. Together they decide whether the slow
   band needs the M5 thermal state.
4. Track R_k at reference conditions over each insert's life, as the slow health indicator.

## Questions that change the design

1. Are the pupitre and pigbrother current and voltage channels independent sensors (separate DCCT, taps, ADC), or
   the same signals recorded twice? They agree within 0.03 %, which suggests they are the same.
2. Is `ALL_internes` measured end to end, or computed as the sum of Interne1–7?
3. Which magnet faults have actually happened (insert or Bitter failures), and is there Archive data from before
   them? A retrospective test on those cases would be the strongest validation.
4. Offline, is the goal classification after an event, or catching precursors early? That decides how much effort
   the slow band deserves.
5. What does a slave PID (A2, A4) regulate on: its own share of the GR current (for example half), or does it apply
   its master's output? This decides how r3 is written: as a check on how the current is shared, or as a check that
   the slave follows its master's command.
6. Should the commissioning tables get flow as a third dimension (section 5)? This adds FE runs per assembly, so it
   is better decided before the pipeline is restored.
7. Which M10 assembly should be the second housing?
