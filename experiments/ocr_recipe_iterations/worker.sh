#!/usr/bin/env bash
# One queue worker: pops "variant manuscript [extra args]" lines from queue.txt under a lock.
# Usage: worker.sh <queue dir> <gpu> <name>
set -u
cd /mnt/ssd/kartik/gnn_layout_ECCV
Q=$1; GPU=$2; NAME=$3
PY=/home/kartik/.conda/envs/gnn_layout/bin/python
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while true; do
  job=$(flock "$Q/lock" bash -c "head -1 '$Q/queue.txt'; sed -i 1d '$Q/queue.txt'")
  [ -z "$job" ] && break
  set -- $job; variant=$1; ms=$2; shift 2
  log=$Q/logs/${variant}__${ms}.log; mkdir -p $Q/logs
  echo "[$(date -Is)] $NAME GPU$GPU START $job" >> $Q/events.log
  $PY -u experiments/ocr_recipe_iterations/run.py --variant $variant --manuscript $ms "$@" >> $log 2>&1
  status=$?
  echo "[$(date -Is)] $NAME GPU$GPU END exit=$status $job" >> $Q/events.log
  if [ $status -ne 0 ]; then
    if ! grep -qxF "$job" $Q/failed_once.txt 2>/dev/null; then
      echo "$job" >> $Q/failed_once.txt
      flock "$Q/lock" bash -c "echo '$job' >> '$Q/queue.txt'"
    else
      echo "$job" >> $Q/failed.txt
    fi
  fi
done
echo "[$(date -Is)] $NAME done" >> $Q/events.log
