# BRIDGE-009 results: the full-scale sweep for a bigger lead over MEL and NeuroBOLT

Started 2026-10-16 by @cc-b9x. Protocol: `experiments/BRIDGE_009_PROTOCOL.md`, registered before any BRIDGE-009 model was
scored, with amendments A1–A5. Code is in `experiments/bridge009/`. All compute ran on Modal.

## 1. Integrity findings (they change the BRIDGE-008 record)

| # | Finding | Effect |
|---|---|---|
| 1 | **CWL motion-sensor contamination.** BRIDGE-008's covariance features (`b8cov*.py`) kept every channel not named EOG/EMG/ECG. In 17 of 29 scans the 4 carbon-wire-loop motion sensors therefore entered the average reference, trace normalisation and matrix log. | Clean 26-channel causal covariance scores .324–.329 in dev vs .366 for the contaminated `cov7`. BRIDGE-008's covariance members carried motion information, so its headline must be re-confirmed (C1). Spectral features are per-channel and clean. |
| 2 | **Zero-phase FIR on raw EEG.** The FIR before spectra/covariance leaks up to ~1.6 s of future EEG (no fMRI). | Replaced by forward-only filters with windows ending at each bin edge (`b9feat2.py`; unit test: zero dependence on later EEG). |
| 3 | **Causal low-pass delay.** BRIDGE-008's strictly causal 0.01–0.15 Hz Butterworth on feature series has a large group delay. | Costs ~.03 r. Replacing it with a 0.002 Hz high-pass and no low-pass recovers it (ensemble .357 → .384 with the old features). |
| 4 | **Whole-scan PCA-score z-scoring.** A mild use of future EEG. | Replaced by running statistics. |
| 5 | **CWL in artifact flags.** BRIDGE-005/008 bin-validity flags also saw CWL amplitudes. | Validity now comes from EEG-only features. |

Verified as correct:
- EEG time 0 equals the first volume trigger in all 29 files (575 R149 triggers, 2.1 s apart).
- Targets reproduce NeuroBOLT's own preprocessing.

## 2. Development sweep

Setup: nested leave-one-subject-out over the 17 development subjects, strictly causal, scored by mean per-scan r over 7
ROIs. Full log: `experiments/bridge009/results/dev_log.jsonl`.

| idea | best dev r | vs reference | verdict |
|---|---|---|---|
| Strictly causal re-baseline (old features, causal low-pass) | single .328–.336; 4-ensemble .357 | — | reference |
| Remove causal low-pass delay (hp 0.002, no lp) | single .360; ensemble .384 | +.03 | **kept** |
| Reduced-rank 64-region readout (rank 3–24) | .334 | +.006 | marginal |
| Per-ROI α | +.002 | | marginal |
| PCA size, lag length, winsorizing sweeps | flat | | variance-limited |
| Clean strictly causal features (b9feat2: cf1/2/4, cb5, cc7_2/4; lag 1 legal) | cf2 .344–.347; cf2+cc7_2 .348; 4-ensemble .378–.383; 10-ensemble .383 | | **frozen candidate** |
| MLP cross-fitted seed ensembles (on the contaminated features) | .359–.370 | +≤.01 | best epoch ≈ 1, i.e. no learnable nonlinearity across subjects |
| LightGBM per ROI | .326–.328; +.003 in ensemble | | marginal |
| Subject bagging | +.004 | | marginal |
| Robust subject weighting | +.002 | | marginal |
| Long-context EMA features (16/48/120 s) | −.01 | | drop |
| Causal running whitening | −.01 | | drop |
| Random channel-subset ensembles | members correlated; ensemble .354 | | drop |
| Causal moving-average smoothing (features/predictions) | ≤0 | | drop |
| EEG-only slow scalp signal (0.03–1 Hz) | alone .18; stacked +.0035 | | small |
| **Physiology track (separate):** ECG HR/HRV/EDR, EOG/EMG | alone .12 / .27; stacked +.011 (.379 → .391) | | separate track only |
| MEL reimplementation (A1), dev | ridge .311, MLP ensemble .324 | | baseline |
| Intra-scan (C2 design, dev scans) | ours pooled .46–.48, own-scan .38–.41 | below NeuroBOLT's published .531 and MEL's .543 | not a win as-is |

**Reading.**
- Linear EEG-only models are saturated at about .35 (single member) and .38 (ensemble) with 16 training subjects.
- Every within-dataset lever beyond the timing fix is ≤ +.01.
- Between-subject shift, not model capacity, is the cap. The MLP's best epoch is about 1, and nonlinear learners add
  only diversity.
- Development margin over the MEL reimplementation: +.06 r (+18%).

## 3. The new lever: causal spatial alignment (development)

Between-subject shift was the cap, so the next step was to align EEG across people with causal operations only.

| member family | dev r | raw counterpart |
|---|---|---|
| ea_cf2: spectra of causally Euclidean-aligned EEG (R^-1/2 x, R = running mean covariance) | .366 | cf2 .347 |
| fa_cf2: frequency-specific alignment, each 2 Hz bin's cross-spectrum whitened by its own running mean | .375 (shrinkage 1e-2: .377) | cf2 .347 |
| fa_cf2 + rc_cc7_2 (per-band causal Riemannian re-centring) | **.386** | cf2+cc7_2 .348 |
| 12-member aligned + raw ensemble (FROZEN, A6) | **.4045** | raw 4-member .378 |
| + the same 12 members trained with ds003768 added (FINAL-2, A9) | .4145 | |

Nulls:
- pooling ds006040 task runs as extra training data: fa+rc .361 vs .386 without; with ds003768 also pooled, .372 vs .394. Task data and different preprocessing pull the mapping away;
- individual-alpha-frequency-relative bins: .345–.367;
- exponential forgetting of the reference: .364–.371;
- full re-centred cross-spectra: .344;
- MLP on aligned features: +.0015 in the ensemble.

All alignment families pass the future-perturbation causality test.

## 4. Confirmation (registered, scored once per frozen method)

### C1: NeuroBOLT data, subject-disjoint

Scored against NeuroBOLT-exact targets, volumes 12–574.

| method | C1b, 20 fresh splits | C1a, 22-fold LOSO |
|---|---|---|
| **ours (A6, EEG-only, data-matched)** | **.410** | **.438** |
| MEL-MLP seed ensemble (reimplemented) | .348 | .372 |
| MEL-Ridge (reimplemented) | .333 | .358 |
| ours + physiology track (A8; separate, not EEG-only) | .416 | .445 |
| FINAL-2 (A9: + ds003768 as extra training data) | .413 | .443 |
| MEL-MLP ensemble + the same extra data | .363 | .387 |
| MEL-Ridge + the same extra data | .337 | .363 |
| NeuroBOLT, unmodified re-run (commit b51b966, val-MSE epoch selection) | .300 | .328 |

**Ours vs MEL-MLP ensemble:**
- C1b: **+.062 (+18%)**, 20/20 splits, exact sign-flip p < 1e-6, 95% CI [.051, .075].
- C1a: **+.066 (+18%)**, 18/22 subjects, p < 1e-4, CI [.040, .092].

**Ours vs MEL-Ridge:** +.077 (C1b) and +.080 (C1a), 20/20 and 22/22.

The registered "substantial vs MEL" bar (≥ +.05) is **met**.

**Ours vs NeuroBOLT (C1b, final, 140/140 jobs):** **+.110 (+37%)**, 20/20 splits, exact sign-flip p < 1e-6,
95% CI [.100, .121]. The registered bar vs NeuroBOLT (≥ +.12) is **not met**; the margin falls just short and the CI
upper bound (.121) does not reach it. The lead is larger than BRIDGE-008's +25%, mainly because NeuroBOLT scores lower on
the fresh splits (.300 here vs .346 on the BRIDGE-008 splits); our own score is similar (.410 vs .433, now strictly
causal and CWL-clean). **C1a (LOSO, final, 154/154 jobs):** **+.110 (+34%)**, 22/22 subjects, sign-flip p < 1e-5, CI [.087, .133].

The MEL paper's self-reported LOSO .499 is not comparable to these numbers. Its target processing and metric aggregation
are unreported, and it attributes NeuroBOLT's exact-split numbers to LOSO. Our reimplementation, run on identical
splits, is the like-for-like baseline.

### C3: untouched external dataset ds003768

33 adults, 64 runs, licence-free preprocessing frozen before any EEG–fMRI quantity; 11-fold subject-grouped CV.

| method | native 30 ch | VU-26 (identical input) |
|---|---|---|
| **ours (A6)** | **.370** | **.369** |
| MEL-MLP ensemble | .327 | .324 |
| MEL-Ridge | .309 | .306 |
| NeuroBOLT (VU-26 export, unmodified re-run, same 11 folds) | — | .280 |
| **ours, zero-shot (trained only on NeuroBOLT data, no ds003768 labels)** | — | **.298** |
| NeuroBOLT, zero-shot (same training data, same 64 test runs) | — | .245 |

Per-subject comparisons:
- vs MEL-MLP ensemble: +.044 native (25/33 subjects, p = .0001, CI [.023, .065]); +.046 VU-26 (28/33).
- vs MEL-Ridge: +.063 (27/33).
- **vs NeuroBOLT: +.093 (+33%)** (VU-26, identical input and folds), 31/33 subjects, p < 1e-5, CI [.073, .112].

**Reading.**
- The lead over MEL replicates on an untouched dataset recorded on a different scanner, cap and site.
- The zero-shot transfer reaches 91% of MEL trained in-dataset (.298 vs .327).
- Zero-shot head-to-head vs NeuroBOLT (both trained on the 29 NeuroBOLT-data scans, of which NeuroBOLT's own protocol
  holds out 5 for validation-MSE epoch selection; ours selects α by inner subject CV. Tested on all 64 ds003768 runs,
  VU-26 channels, volumes ≥ 12): **+.058 (+23%)**, 27/33 subjects, sign-flip p < 1e-4, CI [.032, .085]
  (`results/zeroshot_summary.json`).
- Exploratory: our zero-shot model (never saw ds003768 labels) vs NeuroBOLT trained in-dataset on ds003768: +.021,
  23/33 subjects, one-sided p = .04, CI [−.001, .042]. It at least matches NeuroBOLT trained on the target data.

### C4: second external dataset ds000116 (A12; MEL's named external dataset)

17 adults, auditory and visual oddball, 6 runs of 170 volumes (TR 2.0 s, 5.7 min each), the authors' gradient-cleaned
34-electrode EEG derived from 43 bipolar pairs. 101 runs after QC (sub04-scan02 excluded: mean FD 0.66 mm). 6 subject-grouped
folds; unit of inference = subject.

| method | native 34 ch | VU-26 |
|---|---|---|
| ours (A6) | .200 | .196 |
| MEL-Ridge | .191 | .196 |
| MEL-MLP ensemble | .182 | .185 |
| NeuroBOLT (re-run, identical folds, `--TR 2.0`) | — | .155 |
| ours zero-shot (NeuroBOLT data only) | — | .181 |
| NeuroBOLT zero-shot (NeuroBOLT data only; its default TR 2.1 targets) | — | .159 |

Per subject (n = 17):
- vs MEL-MLP: +.018 native (9/17, p = .07, CI [−.004, .040]); +.012 VU-26 (p = .15).
- vs MEL-Ridge: +.009 native (p = .23, CI [−.013, .031]); +.001 VU-26 (tie).
- vs NeuroBOLT: **+.042 (+27%) VU-26**, 11/17, sign-flip p = .01, CI [.011, .073]; native +.045 (+29%), p = .009
  (`results/c4_summary.json`; 42/42 NeuroBOLT jobs completed).
- Zero-shot (both trained only on the 29 NeuroBOLT-data scans): ours .181 vs NeuroBOLT .159, +.022 (+14%), 12/17,
  p = .09, CI [−.009, .053]: not significant. NeuroBOLT trained in-dataset (.155) does no better than its zero-shot model.

**Reading.** The lead over NeuroBOLT replicates on a second external dataset (+27%, slightly smaller than the +33–37%
elsewhere). The lead over MEL does **not** replicate on ds000116: ours and MEL are both near r = .2. An exploratory check
(not registered; `results/c4_halves_exploratory.json`) rejects the alignment warm-up explanation: the margin over
MEL-Ridge is +.013 in the first half of each run and +.006 in the second, while every method scores higher in the
second half. Untested candidates: the bipolar-derived channel space, task-evoked data, and low overall signal.

### C2: NeuroBOLT intra-scan protocol (29 scans; cuts 80/10/10 with 20 s gaps; 48 test volumes per scan)

| method | OWN (scan's own train part) | POOLED (train parts of all scans) |
|---|---|---|
| **ours (A6)** | .478 | **.551** |
| MEL-MLP ensemble (re-run, identical cuts) | .498 | .501 |
| MEL-Ridge (re-run) | .487 | .420 |
| NeuroBOLT (published, its own run; not re-run, A11) | .531 | — |
| MEL (published, its own run) | .543 | — |

**Reading.**
- Ours POOLED beats every re-run baseline by ≥ +.05 and NeuroBOLT's published number by +.02.
- Trained only on one scan (OWN), ours is slightly below MEL's MLP. Our method's design target is cross-subject
  generalisation, and the population prior is what helps here.


### Exploratory: data efficiency (17 development subjects, not a registered confirmation)

| training subjects | 4 | 8 | 12 | 16 |
|---|---|---|---|---|
| ours (A6) | .312 | .365 | .377 | .392 |
| MEL-Ridge (A1) | .260 | .297 | .305 | .317 |

With 4 training subjects, ours matches MEL-Ridge trained on 16. With 8, ours exceeds it. That is about a 4× gain in data
efficiency. Draws: 3 random subsets per (held-out subject, n); `b9eff.py`.


## 4b. Round 2 after confirmation (development subjects only; the frozen method is unchanged)

| idea | dev r | verdict |
|---|---|---|
| Frozen 12-member equal-weight ensemble (reference) | .4045 | — |
| Second-level ridge on member predictions, same TR, per ROI (`b9tstack.py`) | .4049 | null |
| + causal lags of the predictions (4 or 8 TRs) | .395–.397 | worse |
| + all 7 ROIs' predictions as inputs (cross-ROI) | .386–.396 | worse |
| Frozen LaBraM-base embeddings (the backbone NeuroBOLT fine-tunes), causal 4 s / 8 s windows, raw or Euclidean-aligned EEG (`b9fm.py`; causality test passes) | alone .265–.305; + fa_cf2 .356; + rc_cc7_2 .326 | weaker than our spectra (fa_cf2 .375) |
| + LaBraM members added to the frozen 12-member ensemble | .4064–.4075 | +.002–.003, marginal |
| Aperiodic (1/f) exponent and offset per channel, causal 4 s windows (`b9feat3.py`; causality test passes) | alone .281; with fa_cf2 + rc_cc7_2 .365 | weaker; marginal in the ensemble (+.0017) |
| Amplitude-envelope correlation, 7 bands, raw or Euclidean-aligned EEG | alone .176–.182; with fa_cf2 + rc_cc7_2 .385 | marginal in the ensemble (+.0006) |
| All four new families together added to the frozen ensemble | .4091 | +.0046 |
| Intra-scan calibration, prior-centred ridge (population weights + shrunken own-scan correction; `b9intra.py`, dev scans, 4 configs) | .451–.467 vs POOLED .462–.478 | null (≈ −.01 vs POOLED) |

Diagnostics (`b9shift.py`, `results/shift_diag.json`; oracle bounds that use labels, not methods):
- **Subject spread is the residual.** Per-subject dev r runs from .03 (sub10) to .64 (sub04), SD .15.
  - sub10 is near zero even within its own scan (.04), so there is no recoverable signal there.
  - sub03 (.18 across subjects vs .44–.50 within its own scan) and sub01 (.21 vs .35) are failures of the group mapping.
- **Timing explains a part, not most, of it.** With an oracle per-scan prediction shift, r goes from .4045 to .4255 (+.021);
  with an oracle per-ROI shift, to .4485 (an optimistic bound). The best shifts point both ways (−6 to +1 TR), so no
  fixed correction captures them, and none can be chosen without labels.
- **The EEG window convention matches NeuroBOLT.** NeuroBOLT epochs EEG from 16 s before each volume trigger up to the
  trigger (`get_datasets.py`: `tmin=-16, tmax=0`). Our "before the TR" rule is the same, so the comparison is fair.
  Concurrent EEG (during the 2.1 s acquisition) would favour the most common oracle shift (−1 TR), but it would give us
  input the baseline does not get, so it was not adopted.

**Reading.** More flexibility fitted across subjects overfits the between-subject differences. The remaining headroom
is per-subject mapping and timing. That needs the test person's own labels (calibration, as in the C2 intra-scan
protocol) or many more training subjects; neither is a modelling change inside the registered protocol.

## 5. FINAL METHOD (BRIDGE-009, frozen as amendment A6)

**Input.** 26 scalp EEG channels on an explicit allow-list, matching NeuroBOLT's input; t = 0 at the first volume
trigger.

**Strictly causal by construction.** Every operation is forward-only. Unit test: perturbing EEG after t changes
nothing at or before t.

1. **Raw-signal features.** On a 0.8 s grid, windows end at each bin edge, and a 4th-order forward Butterworth filter is
   used throughout.
   - Log power in 22 × 2 Hz bins (1–45 Hz), from 2 s and 4 s Hann windows.
   - 7-band spatial covariance, trace-normalised, in log-Euclidean coordinates.
2. **Causal alignment features** (the new ingredient).
   - **Euclidean alignment.** x(t) → R^-1/2 x(t), where R is the mean broadband spatial covariance of all complete 8 s
     segments before t. Spectra and covariances are then computed on the aligned virtual channels.
   - **Frequency-specific alignment.** For each 2 Hz bin, the real cross-spectral matrix of the window is whitened by
     the running mean of that bin's cross-spectra from past windows (shrinkage 1e-3 or 1e-2). The feature is
     log diag(R_f^-1/2 S_f R_f^-1/2): per-frequency power of person-recentred virtual channels.
   - **Per-band Riemannian re-centring.** logm(R_b^-1/2 C_b(t) R_b^-1/2), where R_b is the running mean of that band's
     past covariances.
3. **Per member.**
   - Running z-score.
   - Forward high-pass at 0.002 Hz with no low-pass (a causal low-pass's group delay cost .03 r).
   - Equal block energy, then PCA fit on training subjects only.
   - Running-z PCA scores, winsorized at ±3.
   - FIR lags of 1–30 bins (0.8–24 s; lag 1 is strictly before the scored volume's trigger).
   - Ridge, with α chosen by 4-fold inner subject CV.
4. **Ensemble.** The mean of 12 members' per-scan z-scored predictions: 8 aligned and 4 raw (member table in A6).

**Cost.** CPU only, seconds to minutes per fold. No GPU and no pretrained model.

**Why it works.**
- The between-subject shift was the cap: the MLP's best epoch was about 1, and the person-calibration ceiling was
  far higher than the subject-disjoint score.
- Causal re-centring of each person's spatial and cross-spectral structure removes much of that shift: +.02 to +.04
  per member, and +.027 for the ensemble.
- No prior EEG→BOLD work we found uses this alignment. It comes from cross-subject BCI (Zanini 2018 re-centring;
  He & Wu 2020 Euclidean alignment) and is applied here causally and per frequency.
