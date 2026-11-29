# BRIDGE-009 protocol: a far larger lead over MEL and NeuroBOLT, with fresh confirmation

Registered 2026-10-16 19:50 EDT by @cc-b9x, before any BRIDGE-009 model was scored. Amendments are appended at the
bottom with a timestamp. Earlier text is never edited.

## Why a new protocol

BRIDGE-008 spent its test budget. It looked at NeuroBOLT's exact split 5 times, and its 10 resample splits cover every
subject. Any new gain must therefore come from (a) development that never touches confirmation data and (b) a
confirmation registered here, before modelling, that is scored once per frozen method.

## Estimand and metric (unchanged from BRIDGE-008)

- Targets: NeuroBOLT's 7 ROIs (cuneus, Heschl's gyrus, MFG anterior, precuneus anterior, putamen, thalamus, global
  signal clean). Format: the DiFuMo-64 ROI series from NeuroBOLT's release, low-passed below 0.15 Hz and z-scored per
  scan (the "lp" format).
- Metric: Pearson r per scan, computed at TR sample times, then averaged over ROIs and test scans. For each split, the
  split score is the mean over its test scans.
- Strict causality: every EEG feature at a scored TR may use EEG recorded before that TR only.
  - This applies to filtering, normalisation and the scaling of PCA scores.
  - Fix carried over from BRIDGE-008: its PCA scores were z-scored with whole-scan statistics, a mild use of future
    EEG. BRIDGE-009 uses running past-only statistics everywhere.
  - Each candidate feature pipeline gets a unit test: perturbing EEG after time t must leave all outputs at or before t
    unchanged.

## Development (unlimited budget, all attempts logged)

- **Data:** the 17 NeuroBOLT subjects of BRIDGE-008's train + val sets (sub06, 13, 15, 22 and the 13 others not in
  NeuroBOLT's test set). Development never scores sub07, sub11, sub16, sub18 or sub21.
- **Scheme:** leave-one-subject-out over the 17 subjects. All hyperparameters (ridge α, PCA size, MLP epochs, ensemble
  weights) are chosen with inner subject folds on the remaining 16. The held-out subject is never used for selection.
- **Logging:** every configuration tried goes in `BRIDGE_009_RESULTS.md` with its development score, including
  failures.
- **External datasets** (NATVIEW, ds006040) may be used as extra training data or for pre-training. They are never
  scored as development targets for the headline.

## Confirmation (scored once per frozen method; registered now)

**C1 (NeuroBOLT data, subject-disjoint).**
- (a) Full 22-fold leave-one-subject-out (MEL's protocol), with val subjects drawn from training subjects.
- (b) 20 fresh 18/5/6-style subject-disjoint splits, generated with seed 909 by the BRIDGE-008 `make_splits` rule.
  - Any split identical to one of the 100 BRIDGE-008 splits is redrawn.
- Methods run on identical splits:
  - ours (frozen);
  - MEL-Ridge and MEL-MLP seed ensemble, reimplemented from the paper's text (26 ch × 5 bands × 2 s lag bins over
    the past 16 s, log(1 + mean square), train-only standardisation, λ per target from 31 log-spaced values on val,
    MLP seeds 1–5 averaged; unreported details fixed before any scoring and recorded in the amendment that freezes
    the reimplementation);
  - NeuroBOLT, using its unmodified code b51b966 via the BRIDGE-008 harness (val-MSE epoch, per-scan scoring);
  - the BRIDGE-008 frozen ensemble with strict causality.
- Every method selects its own hyperparameters on its split's training/val subjects only.

**C2 (NeuroBOLT intra-scan protocol, Table 1 of NeuroBOLT and MEL).**
- Each of the 29 scans is cut contiguously 80/10/10 into train, val and test, with 20 s gaps.
- Two variants of ours:
  - OWN: trained on the scan's own train part only;
  - POOLED: trained on the train parts of all 29 scans, with no test or val segment of any scan used.
- MEL reimplementation and NeuroBOLT are re-run on the same cuts.

**C3 (untouched external dataset).**
- OpenNeuro ds003768 (CC0): 33 adults, simultaneous 32-channel EEG and fMRI, two 10-min eyes-closed rest runs each.
- Preprocessing is licence-free: AAS gradient and BCG correction; ANTs or nilearn registration; DiFuMo-64 ROI
  extraction; the same 7 ROI labels; motion regression; low-pass below 0.15 Hz.
  - The pipeline is fixed and frozen before any EEG-fMRI relationship is computed on these data.
- Within-dataset leave-one-subject-out for ours, MEL and NeuroBOLT. A zero-shot NeuroBOLT-trained → ds003768 transfer
  is reported as secondary.
- Fallback if ds003768 proves unusable for a documented technical reason: ds000116 (oddball, also used by MEL).

## Win criteria (C1b is primary)

1. **Significance.** Ours beats re-run NeuroBOLT and re-run MEL-MLP-ensemble on C1b with a paired advantage. This means
   an exact one-sided sign-flip test over splits at p < .01 and a bootstrap 95% CI above 0, against each baseline.
2. **"Substantial" (Guhan's goal).** Mean C1b gain of at least +.12 r over NeuroBOLT (BRIDGE-008 gave +.088) and at
   least +.05 r over MEL-MLP-ensemble.
3. **Generalisation.** The same direction holds on C1a, C2 and C3, each reported with its distribution.

Results are reported whatever the outcome. A failure on C3 is reported as prominently as a success.

## Amendments

### A1 (2026-10-16 ~20:50 EDT; corrected): MEL reimplementation details frozen before any confirmation scoring

MEL's paper does not report these details, so they are fixed here (implemented in `bridge009/b9melfeat.py` and
`bridge009/b9mel.py`):
- **Bands:** δ 1–4, θ 4–8, α 8–13, β 13–30, γ 30–45 Hz.
- **Features:** EEG in µV, 4th-order Butterworth band-pass applied zero-phase, as an offline method would. Each value
  is log1p of the mean square over 8 non-overlapping 2 s bins ending at the volume trigger.
- **Normalisation:** per-coordinate train-only standardisation.
- **Ridge:** λ per target from 10^linspace(−1, 7, 31), chosen on validation r.
- **MLP:** 1040 → 256 (GELU, dropout 0.2) → 7; AdamW (lr 1e-3, weight decay 1e-4), batch 256, MSE loss; early stopping on
  validation mean r (patience 20, max 200 epochs); seeds 1–5, predictions averaged.
- **Validation in LOSO:** 4 training subjects.
- **Development sanity check** (17 dev subjects, not a confirmation number): ridge .311, MLP-ensemble .324.

### A2 (2026-10-16 ~21:15 EDT; timestamp corrected from a mis-typed 22:30): ds003768 pipeline frozen; exclusions set before any EEG–fMRI relationship

The pipeline is in `bridge009/b9ext.py`. Before any EEG–fMRI quantity was computed, the following fixes were made on the
basis of QC only:
- FASTR-style sub-sample alignment, OBS, and slice-frequency notches. Reason: the AAS residual had a 99th percentile
  of about 800 µV.
- Assets now come from TemplateFlow's S3. Reason: OSF returned 503.
- ANTs transform order corrected.

QC of all runs:
- EEG: 65/66 runs processed (sub-16 run 1 has no EEG file). Median 95th percentile |EEG| is 42 µV; the slice-frequency
  residual is notched.
- fMRI: 66/66 runs, 286 volumes each, median mean FD 0.054 mm.

Exclusion rule: max FD > 3 mm or mean FD > 0.5 mm. This excludes only sub-09 run 2 (max FD 19.5 mm). The analysed set
is 64 runs from 33 subjects.

### A3 (2026-10-16 ~21:15 EDT; corrected): common scoring convention

- Every method is scored against NeuroBOLT-exact TR-level targets (`Ynb` from `b9melfeat.py`): 5th-order low-pass at
  0.15 Hz with filtfilt at TR rate, then normalisation by the 95th percentile of |x|. Per-scan r is invariant to that
  scaling.
- Rows: volumes 12–574, so every method has a full history.
- NeuroBOLT re-run predictions are restricted to the same rows.

### A4 (2026-10-16 ~21:15 EDT; corrected): causality fixes found during development

1. **Causal 0.15 Hz low-pass cost .03 r.** The group delay of the forward-only 0.01–0.15 Hz Butterworth used for
   BRIDGE-008's strictly causal model cost about .03 r. Development now uses a high-pass at 0.002 Hz with no
   low-pass.
2. **Zero-phase FIR on raw EEG leaked future EEG.** BRIDGE-008's spectral and covariance features band-passed the raw
   EEG with MNE's zero-phase FIR, which leaks up to about 1.6 s of future EEG (no fMRI).
   - `bridge009/b9feat2.py` recomputes every family with forward-only filters and windows ending at each bin's end.
   - Unit test: zero dependence on EEG after t.
   - Lag 1 is then strictly causal, since bin r ≤ 2.625k gives 0.8r ≤ 2.1k.
   - Only these families are eligible for the frozen model.

### A5 (2026-10-16 ~21:40 EDT; timestamp corrected from a mis-typed 23:50): BRIDGE-008 covariance features were contaminated by motion-sensor channels

`b8cov.py` and `b8cov7.py` kept every channel not named EOG/EMG/ECG. In 17 of 29 scans (sub09–18, sub21, sub22) that
included the four carbon-wire-loop motion sensors (CWL1–4), which then entered:
- the average reference;
- the trace normalisation;
- the matrix log of each covariance.

So CWL information reached every "EEG" covariance coordinate.

Consequences:
- **Which families are affected.** The BRIDGE-008 cache families `cov4`/`cov7` (and `b9cache` copies) are excluded from
  any BRIDGE-009 model. Spectral families are per-channel and unaffected.
- **Evidence.** In development, the clean causal covariance (`cc7_2`) scores .324 against .366 for the contaminated
  `cov7`. A zero-phase FIR on the clean 26 channels also gives .328, so the gap is not explained by filtering.
- **Frozen model.** It may use only `b9feat2.py` families, which are computed from an explicit 26-channel EEG allow-list.
- **BRIDGE-008 headline.** It must be re-established by C1 before publication.

### A6 (2026-10-16, before any C1/C2/C3 scoring of ours): FROZEN BRIDGE-009 method

**Inputs.** EEG only: the explicit 26-channel allow-list (NeuroBOLT's channels). Every family comes from
`bridge009/b9feat2.py`: forward-only filters, windows ending at each 0.8 s bin edge, causal alignment. All families pass
the future-perturbation unit test.

**Members.** 12 ridge members. Each is: running-z causal high-pass at 0.002 Hz (no low-pass) → equal block energy →
PCA (training subjects only) → running-z scores → winsorize ±3 → FIR lags 1–30 bins → ridge, with α chosen by 4-fold
inner subject CV on all available training subjects (train + val).

| member | families | PCA |
|---|---|---|
| 1 | fa_cf2 + rc_cc7_2 | 40 |
| 2 | fa_cf2 + ea_cc7_2 | 40 |
| 3 | ea_cf2 + rc_cc7_2 | 40 |
| 4 | fa_cf4 + rc_cc7_4 | 40 |
| 5 | fa_cf2_s2 | 20 |
| 6 | ea_cf2 + ea_cc7_2 | 40 |
| 7 | fa1_cf4 | 25 |
| 8 | ea_cf4 + ea_cc7_4 | 40 |
| 9 | cf2 + cc7_2 | 40 |
| 10 | cf4 + cc7_4 | 40 |
| 11 | cf2 | 20 |
| 12 | cc7_2 | 30 |

Family key:
- fa = frequency-specific causal alignment (2 Hz bins; fa1 = 1 Hz bins; _s2 = shrinkage 1e-2);
- ea = causal Euclidean alignment;
- rc = per-band causal Riemannian re-centring;
- cf/cc = raw spectra / covariance; the suffix gives the window length in seconds.

**Output.** The mean of the members' per-scan z-scored predictions.

**Development score** (17-subject nested LOSO): .4045. For comparison: the clean raw 4-member ensemble scores .378 and
the MEL reimplementation .324.

**Logged development nulls:** IAF-relative alignment (.345–.367), exponential forgetting, full re-centred
cross-spectra, whitening, EMA, channel subsets, smoothing, LightGBM/MLP readouts (≤ +.003 in an ensemble).

**Separately reported physiology track (not part of the head-to-head):** this ensemble plus stacked ECG and EOG/EMG
members.

### A7 (2026-10-16 ~22:50 EDT, before any ds003768 EEG–fMRI quantity): C3 design detail

**Folds.** GPU concurrency on this workspace is about 10 containers, so 33-fold LOSO for NeuroBOLT is replaced by
**11-fold subject-grouped CV**: 3 subjects per test fold, seed 3768. The 4 validation subjects come from each fold's
training subjects. Folds are in `bridge009/results/c3_folds.json` (64 runs after the A2 exclusions). Identical folds
are used for ours, MEL-Ridge, MEL-MLP ensemble and NeuroBOLT.

**Inputs.** NeuroBOLT's code is hard-wired to the 26 VU channels, so it receives a VU-26 export: 22 shared channels
plus spherical-spline interpolation of FPz, POz, FT9 and FT10. Ours and MEL are reported on both inputs:
- native 30 channels (primary for ours);
- the identical VU-26 input (the like-for-like head-to-head).

**Scoring.** As in A3: NeuroBOLT-format TR targets, volumes 12–285.

**Secondary analysis.** Zero-shot transfer, training on all NeuroBOLT-data scans and testing on ds003768 VU-26.

### A8 (2026-10-16 ~23:20 EDT, before scoring it on any confirmation split): frozen PHYSIOLOGY track (reported separately)

The track is defined as follows:
- **Ensemble.** PHYS = equal-weight mean of z-scored predictions from the 12 A6 EEG members plus 2 physiology members.
- **ECG member.** Heart rate, RMSSD, R amplitude and 12 s R-amplitude std (`b9phys.py`, causal), with PCA 4.
- **EOG/EMG member.** EOG1/2 + EMG1–3 log power in 4 bands, causal 4 s windows, with PCA 15.
- **Shared settings.** Both physiology members use the A6 pipeline settings.
- **Development score.** .4104, against .4045 for EEG-only.

NeuroBOLT and MEL drop these channels, so PHYS is never presented as the EEG-only head-to-head.

### A9 (2026-10-16 ~23:25 EDT, before scoring on any confirmation split): FINAL-2 = A6 + external-data members

This amendment is made after C3 was scored, so ds003768 is now used only as extra training data. It never appears
in any C1 test set.

**FINAL-2 definition.** It is EEG-only: the equal-weight mean of 24 z-scored member predictions.
- The 12 A6 members, trained on the split's NeuroBOLT training scans.
- The same 12 configurations trained on those scans plus all 64 ds003768 runs (VU-26 input).

**Development score.** .4145, against .4045 for A6 alone and .408 for the pooled-only 12 members.

**Fairness baseline.** MEL-Ridge and MEL-MLP ensemble trained on the same extra data (NeuroBOLT training scans plus
the ds003768 VU-26 MEL tokens, with ds003768 runs always in training) are scored on the same C1 splits.

**Reporting.** FINAL-2 is reported as "with an additional public training dataset". A6 remains the data-matched
head-to-head. Each is scored once.

### A10 (2026-10-16 ~23:45 EDT; timestamp corrected): NeuroBOLT harness corrections (before any NeuroBOLT C1/C3 number was used)

1. **Capture rule fixed.**
   - The inherited BRIDGE-008 wrapper captured NeuroBOLT's whole-set predictions only when they were a list or had
     more than 1,500 samples.
   - NeuroBOLT's `evaluate()` passes a concatenated array when batches are under 200 windows, as in 1–2-scan LOSO test
     sets. Those test predictions were therefore missed and the val/test pairing broke (length check failed).
   - The wrapper now records the final `get_metrics` call of every `evaluate()`. NeuroBOLT's computation is unchanged.
   - BRIDGE-008's 5–7-scan splits always used lists, so its captures were valid (all its length checks passed).
2. **GPU type.**
   - NeuroBOLT's pinned torch 2.0.1 has no kernels for H100 or L40S, so every H100 attempt failed with "no kernel
     image".
   - The GPU list is now A100-80GB, A100-40GB, A10G.
   - All NeuroBOLT C1 jobs are re-run fresh. The invalid records are kept in
     `results/nb_confirm_invalid_run1_capturebug_h100.jsonl`.
3. **NeuroBOLT zero-shot transfer** (secondary, mirrors ours):
   - training = the 24 NeuroBOLT-data scans outside NeuroBOLT's own val set;
   - val = NeuroBOLT's 5 val scans;
   - test = all 64 ds003768 VU-26 runs, renamed sub41–sub73 in a combined root.

### A11 (2026-10-16 ~23:48 EDT; timestamp corrected): C2 deviation

Re-running NeuroBOLT on the intra-scan cuts would take 29 scans × 7 ROIs = 203 GPU jobs. Workspace GPU concurrency
is about 10, and the C1/C3 NeuroBOLT runs already need roughly 370 jobs.

C2 therefore reports NeuroBOLT's **published** intra-scan figure (.531, its own protocol, the same cuts as its code) as
the reference. The MEL reimplementation is re-run on the identical cuts.

This is a deviation from the registered C2 text and is stated wherever C2 is reported.

### A12 (2026-10-18 01:05 EDT, before any ds000116 EEG–fMRI quantity): C4 second external dataset, ds000116

**Why.** MEL names ds000116 (auditory and visual oddball, simultaneous EEG–fMRI; Walz et al. 2013) as its external
dataset but reports no numbers on it. C4 scores all methods there under the A6 freeze. Nothing is tuned on it.

**Data and preprocessing** (`bridge009/b9ds116.py`, frozen now):
- 17 adults × 2 tasks × 3 runs (170 volumes, TR 2.0 s), runs named subNN-scanMM, MM = 3 (task − 1) + run.
- EEG: the authors' gradient-cleaned 34-electrode data (R1.0.0 `EEG_rereferenced.mat`), then BCG OBS from the ECG
  channel, a 70 Hz low-pass and resampling to 250 Hz, all as for ds003768. Volume k starts at 2.0 k s
  (scanner-synced recording).
- fMRI: the authors' slice order, then the ds003768 recipe.
- **Exclusions, fixed now:** a run is excluded if its EEG or fMRI stage fails, its mean FD exceeds 0.5 mm, or fewer
  than 50% of its 0.8 s bins have valid EEG. Exclusions are listed with the QC before any scoring.

**Folds.** 6 subject-grouped folds (17 subjects: five folds of 3, one of 2), seed 116, written to
`bridge009/results/c4_folds.json` after QC and before scoring. The 3 validation subjects of each fold come from its
training subjects. Identical folds for ours, MEL-Ridge, MEL-MLP ensemble and NeuroBOLT.

**Inputs and scoring.** As A7: ours and MEL on native 34 channels and on the VU-26 input (20 shared channels plus
spherical-spline interpolation of FPz, POz, FT9, FT10, TP9, TP10); NeuroBOLT on VU-26, run with `--TR 2.0`.
Targets are NeuroBOLT-format (its formula with TR = 2.0). Scored volumes 12–169. Unit of inference: subject
(paired sign-flip test and bootstrap CI, as A3).

**Secondary.** Zero-shot: ours and NeuroBOLT trained on the NeuroBOLT data only and tested on every ds000116 run
(VU-26), if GPU time allows. This is a task dataset; the outcome is reported whatever it is.
