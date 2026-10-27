#!/usr/bin/env bash
# Re-run the joint and GNN-only conditions with deleted-node supervision disabled.
# Identical to run_ablations.sh except for --gnn-finetuning-config and the output
# roots. The OCR-only run is not repeated: with --no-gnn-finetuning the GNN recipe
# is never consulted, so its results are unchanged.
# Usage: bash experiments/downstream_ocr/scripts/run_ablations_no_deleted_nodes.sh
set -u

REPO=/mnt/ssd/kartik/gnn_layout_ECCV
PY=/home/kartik/.conda/envs/gnn_layout/bin/python
LOGDIR=$REPO/app/tests/logs/_launch
RECIPE=experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml
mkdir -p "$LOGDIR"

METHODS=(
  --method-id annotation_tool_e2e
  --method-id annotation_tool_gt_layout
  --method-id annotation_tool_pred_layout_ft_1
  --method-id annotation_tool_gt_layout_ft_1
  --method-id annotation_tool_pred_layout_ft_2
  --method-id annotation_tool_gt_layout_ft_2
  --method-id annotation_tool_pred_layout_ft_3
  --method-id annotation_tool_gt_layout_ft_3
)

MANUSCRIPTS=(
  --manuscript-root app/input_manuscripts/yajn
  --manuscript-root app/input_manuscripts/dense
  --manuscript-root app/input_manuscripts/circle_new
)

launch () {
  local name=$1 gpu=$2 offset=$3 root=$4 flag=$5
  local log=$LOGDIR/$name.log
  tmux new-session -d -s "$name" bash -c "
    cd $REPO
    echo \"[\$(date -Is)] $name queued, GPU $gpu, starting in ${offset}s\" | tee -a $log
    sleep $offset
    export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    echo \"[\$(date -Is)] $name STARTED on GPU $gpu -> $root\" | tee -a $log
    $PY -u -m experiments.downstream_ocr.cli run-methods \
      ${MANUSCRIPTS[*]} \
      --output-root $root \
      ${METHODS[*]} \
      --gnn-finetuning-config $RECIPE \
      $flag 2>&1 | tee -a $log
    status=\${PIPESTATUS[0]}
    echo \"[\$(date -Is)] $name FINISHED exit=\$status\" | tee -a $log
    exec bash
  "
  echo "launched $name (GPU $gpu, +${offset}s) -> $root"
}

launch ft_joint_nodel    0   0 app/tests/logs/ft_joint_gnn_ocr_5fold_no_deleted_nodes ""
launch ft_gnn_only_nodel 1 240 app/tests/logs/ft_gnn_only_5fold_no_deleted_nodes      "--no-ocr-finetuning"

echo
tmux ls
