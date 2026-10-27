#!/usr/bin/env bash
# Launch the three canonical 5-fold downstream-OCR runs in detached tmux sessions.
#
# CANONICAL GNN RECIPE: gnn_finetuning_no_deleted_nodes.yaml. The default
# deleted-node-supervision recipe corrupts fine-tuning on pages where the
# annotator deleted many CRAFT nodes; see GNN_SUPERVISION_FINDINGS.md.
# The recipe is a no-op for the OCR-only run (--no-gnn-finetuning never
# consults it) but is passed anyway so all three manifests record one recipe.
#
# Usage: bash experiments/downstream_ocr/scripts/run_ablations.sh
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

# name | gpu | start offset seconds | output root | ablation flag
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

launch ft_joint    0   0 app/tests/logs/ft_joint_gnn_ocr_5fold_no_deleted_nodes ""
launch ft_gnn_only 1 240 app/tests/logs/ft_gnn_only_5fold_no_deleted_nodes      "--no-ocr-finetuning"
launch ft_ocr_only 2 480 app/tests/logs/ft_ocr_only_5fold                       "--no-gnn-finetuning"

echo
tmux ls
