#!/usr/bin/env bash
# Inference of the frozen train25 DL-baseline checkpoints (5 models x 6 ratios, diff domain,
# restored in-exp to raw) on the cal25 / test12 splits. Output: results/x10_{model}_{ratio}_{split}
set -uo pipefail
ROOT=/home/aicode/sherwin/TSFM; cd "$ROOT"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
PY=/home/aicode/miniconda3/envs/tsfm/bin/python
DATA=/home/aicode/sherwin/dataset/TEP/
TGT="XMEAS10 Purge Rate"
MODELS=${MODELS:-"CNNLSTM DiPCALSTM LSTMGRU STAConvBiLSTM TCNTransformer"}
RATIOS=${RATIOS:-"0.01 0.05 0.1 0.25 0.5 1.0"}
SPLITS=${SPLITS:-"cal25 test12"}
declare -A DM=(  [CNNLSTM]=230 [DiPCALSTM]=472 [LSTMGRU]=316 [STAConvBiLSTM]=268 [TCNTransformer]=128 )
declare -A DFF=( [CNNLSTM]=1408 [DiPCALSTM]=2048 [LSTMGRU]=2048 [STAConvBiLSTM]=2048 [TCNTransformer]=512 )
declare -A EL=(  [CNNLSTM]=2 [DiPCALSTM]=2 [LSTMGRU]=1 [STAConvBiLSTM]=1 [TCNTransformer]=2 )
LOG=results/x10_infer_baselines.log; : > "$LOG"
for m in $MODELS; do for r in $RATIOS; do for sp in $SPLITS; do
  tag=$(printf 'r%s' "$r" | tr '.' 'p')
  ck=long_term_forecast_TEP_IDV13_XMEAS10_5var_diff_${m}_train25_${tag}_${m}_MultivariateDatasetYAMLSplitFewShot_sl96_it96_ot96_lr0.001_bt128_wd0_el${EL[$m]}_dm${DM[$m]}_dff${DFF[$m]}_nh8_cosTrue_${m}-X10-diff_0
  out=x10_${m}_${tag}_${sp}
  if [ -f results/$out/pred.npy ]; then echo "SKIP $out" | tee -a "$LOG"; continue; fi
  echo "=== $out  $(date +%H:%M:%S)" | tee -a "$LOG"
  "$PY" -u run.py --task_name long_term_forecast --is_training 0 --root_path "$DATA" \
    --split_file setting/TEP_IDV13_XMEAS10_5var_diff_train25_${sp}.yaml \
    --data MultivariateDatasetYAMLSplitFewShot --subset_rand_ratio "$r" \
    --model_id "$out" --model "$m" --features MS --covariate --last_token --target "$TGT" \
    --restore_diff_to_raw --raw_split_file setting/TEP_IDV13_XMEAS10_5var_raw_train25_${sp}.yaml --restore_target "$TGT" \
    --seq_len 96 --input_token_len 96 --output_token_len 96 --test_seq_len 96 --test_pred_len 96 --nonautoregressive \
    --enc_in 5 --dec_in 5 --c_out 1 --label_len 48 --pred_len 96 \
    --d_model ${DM[$m]} --d_ff ${DFF[$m]} --e_layers ${EL[$m]} --d_layers 1 --n_heads 8 --dropout 0.2 \
    --batch_size 128 --num_workers 4 --learning_rate 1e-3 --gpu 0 --cosine --tmax 30 --des ${m}-X10-diff \
    --test_dir "$ck" --test_file_name checkpoint.pth --result_setting "$out" >> "$LOG" 2>&1 \
    && echo "OK   $out" | tee -a "$LOG" || echo "FAIL $out" | tee -a "$LOG"
done; done; done
echo "BASELINES_DONE $(date +%H:%M:%S)" | tee -a "$LOG"
