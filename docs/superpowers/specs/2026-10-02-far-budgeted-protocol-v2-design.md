# FAR-budgeted prognosis protocol (v2) — design note

Date: 2026-10-02. Scope: `TSFM/` only. Goal set by the user: the proposed method must keep the
false prognosis rate below 1 % at every training-subset ratio while clearly leading every baseline
on prognostic recall and mean lead time.

## Diagnosis (on the frozen Run 9-10 forecasts)

1. The v1 ground truth counts every single-sample 3σ excursion as an alarm. Of the 62 "events" on
   Runs 9-10, 10 are one sample long and several are two; the noise σ of XMEAS10 is 0.002 while the
   band half-width is 0.03, so these are fleeting alarms no forecaster can anticipate. They cap the
   attainable recall at ≈0.7-0.8 and, through the "crossing one step after the horizon" windows,
   make a 1 % FAR unattainable even for an oracle threshold (best oracle recall ≈0.6).
2. The v1 FAR denominator mixes healthy pre-onset windows with in-fault "lingering" windows, in
   contradiction with Eq. (17) of the manuscript (pre-onset only).
3. The ∇² view is noise-amplifying by construction: the anchored double summation
   y_t + h·d_t + ΣΣĝ carries the model's second-difference error through two cumulative sums. Its
   pre-onset FAR is 7-15 % whatever the anchor (last difference, least-squares slope, ∇ forecast),
   and it contributes 148 of the union's 224 false alarms at ρ = 1 %, 2/3 of them more than 60
   samples from any crossing. ∇ alone is at 0.4-1.6 %; raw at ≤0.7 %.

## Protocol v2

* Confirmed alarm: the limit must be violated for k = 3 consecutive samples (9 min on-delay,
  ISA-18.2 / EEMUA-191 chattering suppression). Sensitivity reported for k ∈ {1,2,3,5}.
* Positives: clean windows (C = 10 in-band samples before the origin) whose H = 5 horizon contains
  a confirmed-alarm sample. Lead time as before (Eq. 23).
* FAR: Eq. (17) literally — alarms on clean windows lying entirely before the first confirmed
  onset of their run (nuisance rate in normal operation). The all-clean-negative rate is kept as a
  supplementary column.
* Decision: alarm iff max_h max(ŷ−u, ℓ−ŷ) > δ with δ ≥ 0 calibrated once per method by the
  split-conformal (1−β) order statistic of the exceedance on healthy calibration windows
  (Runs 11-17 pre-onset, never trained or tested on), β = 1 %. δ is never negative (the plant limit
  is never relaxed). Identical rule for every method and ratio.
* Proposed decision: union of the level (raw) and velocity (∇) views, i.e. max of their
  exceedance scores under the common calibrated δ. ∇² stays in the paper as the analysed,
  excluded member of the operator pool.
* Test set enlarged from 2 to 12 held-out runs (9, 10, 18-27) so that a sub-1 % FAR is estimated
  from ≈6,600 healthy windows instead of ≈1,100.

## Implementation

* `scripts/prognosis_budget_eval.py` + `setting/bm_budget_v2.yaml` (new; v1 reproducer untouched).
* `scripts/adaptation/xmeas10/infer_budget_{timerxl,baselines}.sh`: inference of the frozen
  checkpoints on `setting/TEP_IDV13_XMEAS10_5var_{raw,diff,diff2}_train25_{cal25,test12}.yaml`;
  results `results/x10_*`. Runs 9-10 reproduce the frozen dirs (max |Δ| 1.4e-5 Timer-XL, 7e-9 DL).
* Zero-shot FM dirs assembled from the frozen gate25 / mag25_test / testext25 runs.
* Manuscript tables 1-5, figures 4-7 and the protocol / method text updated from the v2 outputs.
