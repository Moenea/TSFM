#!/usr/bin/env bash
# Inference of the frozen train25p5 Timer-XL operator checkpoints (raw / diff / diff2,
# 6 ratios) on two extra mag-25 splits:
#   cal25  = Runs 11-17  (healthy-window calibration set for the FAR-budgeted margin)
#   test12 = Runs 9,10,18-27 (12 held-out test runs; Runs 9-10 reproduce the frozen dirs)
# diff / diff2 outputs are restored to raw units offline with operators.py (same path as
# the frozen op_* dirs). Output dirs: results/x10_{raw,diff,diff2}_{ratio}_{split}
set -uo pipefail
ROOT=/home/aicode/sherwin/TSFM; cd "$ROOT"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=/home/aicode/miniconda3/envs/tsfm/bin/python
DATA=/home/aicode/sherwin/dataset/TEP
TGT="XMEAS10 Purge Rate"
SUF=timer_xl_MultivariateDatasetYAMLSplitFewShot_sl96_it96_ot96_lr5e-06_bt32_wd0_el8_dm1024_dff2048_nh8_cosTrue_test_0
VIEWS=${VIEWS:-"raw diff diff2"}
RATIOS=${RATIOS:-"0.01 0.05 0.1 0.25 0.5 1.0"}
SPLITS=${SPLITS:-"cal25 test12"}
LOG=results/x10_infer_timerxl.log; : > "$LOG"
for view in $VIEWS; do for r in $RATIOS; do for sp in $SPLITS; do
  tag=$(printf 'r%s' "$r" | tr '.' 'p')
  if [ "$tag" = "r1p0" ]; then ck=forecast_TEP_IDV13_XMEAS10_5var_${view}_train25p5_few_r1p0_${SUF}; else ck=forecast_TEP_IDV13_XMEAS10_5var_${view}_train25p5_${tag}_${SUF}; fi
  split=setting/TEP_IDV13_XMEAS10_5var_${view}_train25_${sp}.yaml
  if [ "$view" = "raw" ]; then out=x10_raw_${tag}_${sp}; else out=x10_${view}dom_${tag}_${sp}; fi
  if [ -f results/$out/pred.npy ]; then echo "SKIP $out" | tee -a "$LOG"; else
  echo "=== $out  ckpt=$ck  $(date +%H:%M:%S)" | tee -a "$LOG"
  "$PY" -u run.py --task_name forecast --is_training 0 --root_path "$DATA" --data_path splits.yaml \
    --split_file "$split" --target "$TGT" --model_id "$out" --model timer_xl \
    --data MultivariateDatasetYAMLSplitFewShot --subset_rand_ratio "$r" \
    --features MS --covariate --last_token --enc_in 5 --dec_in 5 --c_out 1 \
    --seq_len 96 --input_token_len 96 --output_token_len 96 --test_seq_len 96 --test_pred_len 96 \
    --e_layers 8 --d_model 1024 --d_ff 2048 --n_heads 8 --batch_size 32 --num_workers 4 \
    --learning_rate 5e-6 --gpu 0 --cosine --use_norm \
    --test_dir "$ck" --test_file_name checkpoint.pth --result_setting "$out" >> "$LOG" 2>&1 \
    && echo "OK   $out" | tee -a "$LOG" || { echo "FAIL $out" | tee -a "$LOG"; continue; }
  fi
  if [ "$view" != "raw" ]; then
    rout=x10_${view}_${tag}_${sp}
    "$PY" scripts/adaptation/xmeas10/operators.py restore-result --op "$view" \
      --pred-dir results/$out --raw-root "$DATA" --raw-split setting/TEP_IDV13_XMEAS10_5var_raw_train25_${sp}.yaml \
      --trans-root "$DATA" --trans-split "$split" --target "$TGT" --seq-len 96 --out-dir results/$rout >> "$LOG" 2>&1 \
      && echo "OK   restore $rout" | tee -a "$LOG" || echo "FAIL restore $rout" | tee -a "$LOG"
  fi
done; done; done
echo "TIMERXL_DONE $(date +%H:%M:%S)" | tee -a "$LOG"
