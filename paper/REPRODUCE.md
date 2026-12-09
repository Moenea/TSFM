# Reproducing the XMEAS10 / IDV13 manuscript (protocol v2, 2026-10-02)

Target `XMEAS10 Purge Rate`, disturbance IDV13 at magnitude 25, horizon `H = 5`
(15 min), clean window `C = 10` (30 min), **confirmed alarms** with on-delay `k = 3`
(9 min), **false-alarm budget β = 1 %** calibrated to 0.8β on the healthy windows of
Runs 11-17. Test set = 12 held-out runs (9, 10, 18-27): 21,708 windows, 8,372 clean,
344 positives, 6,101 pre-onset healthy windows, 327 confirmed onsets (127 reachable).

## One command

```bash
PYTHONNOUSERSITE=1 python scripts/prognosis_budget_eval.py --config setting/bm_budget_v2.yaml \
    --out results/budget_v2/main.csv
```

(`PYTHONNOUSERSITE=1` keeps `~/.local` from shadowing the `tsfm` env.) Defaults:
`--score any --alloc search --safety 0.8 --on-delay 3 --budget 0.01 --clean-on raw`.

| Manuscript | Source |
|---|---|
| Table 1 — prognostic recall | `main.csv` `recall` |
| Table 2 — FAR in normal operation (%) | `main.csv` `FAR` ×100 |
| Table 3 — mean lead time | `main.csv` `lead_min` |
| Table 4 — ablation at 1 % / 100 % | `main.csv` rows raw/diff/diff2/union (+ `deltas`) |
| Table 5 — horizon-mean MSE ×10³ | `main.csv` `MSE_H_x1e3` |
| Sec. 4.7 sensitivities | `results/budget_v2/{k1,k2,k5,beta0p5,beta2,C15,C20,delta0,common}.csv` |
| Open pool (Sec. 4.7) | `main.csv` rows `unionFM` |
| Figs. 4-7 | `figures/IDV13_XMEAS10/v2/plot_v2_figures.py` (reads the CSVs) |
| Algorithm 1 | `paper/algorithm1.tex` → `pdflatex` → `pdftoppm -png -r 300 -singlefile` |

Sensitivity runs: `--on-delay 1|2|5`, `--budget 0.005|0.02`, `--C 15|20`, `--delta0`,
`--alloc common` (write each with its own `--out`).

The manuscript edits themselves are scripted: `paper/apply_v2_protocol_edits.py <unpacked-docx-dir>`
applied to the v1 file `manuscript.BACKUP-before-v2protocol-Oct02.docx` (unzip → merge runs →
script → zip). Numbers in the docx are read from `results/budget_v2/main.csv` by that script.

## Inputs (frozen forecasts on the new splits)

The adapted checkpoints are the frozen `train25p5` Timer-XL runs (raw / diff / diff2 ×
6 ratios) and the `train25` DL baselines; they were only *inferred* on two new splits:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/adaptation/xmeas10/infer_budget_timerxl.sh    # -> results/x10_{raw,diff,diff2}_{ratio}_{cal25,test12}
CUDA_VISIBLE_DEVICES=1 bash scripts/adaptation/xmeas10/infer_budget_baselines.sh  # -> results/x10_{model}_{ratio}_{cal25,test12}
```

Splits: `setting/TEP_IDV13_XMEAS10_5var_{raw,diff,diff2}_train25_{cal25,test12}.yaml`
(train/val lists identical to the adaptation split so the scaler is unchanged). Runs 9-10
inside `test12` reproduce the frozen Run 9-10 dirs (max |Δ| 1.4e-5 Timer-XL, 7e-9 DL).
Zero-shot FMs: `results/x10_{timemoe,sundial}_{cal25,test12}` are concatenations of the
frozen `fm_*_gate25` / `fm_*_mag25_test` / `fm_*_testext25` dirs.

## Why the protocol changed (v1 → v2)

v1 (`scripts/reproduce_paper_metrics.py`, `results/XMEAS10 Purge Rate_Summary_paper.csv`,
still reproducible) counted every single-sample 3σ excursion as an onset and mixed
in-fault "lingering" windows into the FAR denominator; the ∇ ∨ ∇² union had FAR 8-16 %.
Diagnosis and design: `docs/superpowers/specs/2026-10-02-far-budgeted-protocol-v2-design.md`.
v2 = confirmed alarms (ISA-18.2 on-delay) + pre-onset FAR (Eq. 17 of the v1 paper taken
literally) + split-conformal alarm margins calibrated to a budget + budget allocation over
the union members, all identical for every method; ∇² is kept as an analysed, excluded member.
