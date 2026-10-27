#!/usr/bin/env bash
# Rerun the October 2026 joint (GNN + OCR) runs with a named OCR recipe revision,
# everything else as in run_ablations_october.sh (Experiment A, 5 manuscripts) and
# run_ablations_october_ext24.sh (Experiment B, 24-page folds): same folds, methods,
# GNN recipe. Only the joint run is repeated: the figures plot its predicted-layout
# curve and its human-layout curve. Specification: OCTOBER_2026_RUN.md, "Improved recipe".
#
# Usage: RECIPE=improved_recipe_1 GPU_A=0 GPU_B=0 \
#   bash experiments/downstream_ocr/scripts/run_improved_recipe_october.sh [a] [b]
set -u
REPO=/mnt/ssd/kartik/gnn_layout_ECCV
PY=/home/kartik/.conda/envs/gnn_layout/bin/python
LOGDIR=$REPO/app/tests/logs/_launch
GNN_RECIPE=experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml
: "${RECIPE:?set RECIPE}" "${GPU_A:?set GPU_A}" "${GPU_B:?set GPU_B}"

A_METHODS="--method-id annotation_tool_e2e --method-id annotation_tool_gt_layout"
for n in 1 2 3; do A_METHODS+=" --method-id annotation_tool_pred_layout_ft_$n --method-id annotation_tool_gt_layout_ft_$n"; done
B_METHODS="--method-id annotation_tool_e2e --method-id annotation_tool_gt_layout"
for n in 1 2 3 4 8 16 24; do B_METHODS+=" --method-id annotation_tool_pred_layout_ft_$n --method-id annotation_tool_gt_layout_ft_$n"; done
A_MANUSCRIPTS=""
for ms in circular_layout dense_layout moderate_layout mahavakyartha dvadasha_mahavakyartha_vicara; do A_MANUSCRIPTS+=" --manuscript-root app/input_manuscripts/$ms"; done

launch () {
  local name=$1 gpu=$2 offset=$3 args=$4
  local log=$LOGDIR/$name.log
  tmux new-session -d -s "$name" bash -c "
    cd $REPO
    echo \"[\$(date -Is)] $name queued, GPU $gpu, starting in ${offset}s\" | tee -a $log
    sleep $offset
    export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    echo \"[\$(date -Is)] $name STARTED on GPU $gpu\" | tee -a $log
    $PY -u -m experiments.downstream_ocr.cli run-methods $args \
      --ocr-recipe $RECIPE --gnn-finetuning-config $GNN_RECIPE 2>&1 | tee -a $log
    status=\${PIPESTATUS[0]}
    echo \"[\$(date -Is)] $name FINISHED exit=\$status\" | tee -a $log
    exec bash
  "
  echo "launched $name (GPU $gpu, +${offset}s)"
}

RUNS=("$@"); [ ${#RUNS[@]} -eq 0 ] && RUNS=(a b)
offset=0
for run in "${RUNS[@]}"; do
  case $run in
    a) launch oct2026_${RECIPE}_joint "$GPU_A" $offset "$A_MANUSCRIPTS --output-root app/tests/logs/oct2026_${RECIPE}_joint_5fold $A_METHODS" ;;
    b) launch oct2026_${RECIPE}_ext24_joint "$GPU_B" $offset "--manuscript-root app/input_manuscripts/dvadasha_mahavakyartha_vicara --output-root app/tests/logs/oct2026_${RECIPE}_ext24_joint_5fold --train-size 24 $B_METHODS" ;;
    *) echo "unknown run: $run" >&2; exit 2 ;;
  esac
  offset=$((offset + 240))
done
