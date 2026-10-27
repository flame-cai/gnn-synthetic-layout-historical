#!/usr/bin/env bash
# Start queued October 2026 runs one per free GPU, as GPUs become free.
# A GPU is free when it runs no compute process other than the MPS server and
# shows < 1000 MiB used and < 5% utilisation, on 3 checks 60 s apart, and this
# queue has not just given it a run. (A run's process holds its CUDA context for
# its whole life, so the process check covers its CPU-bound phases.) One run per card:
# a single run's memory spikes to 34 GB of 48 (measured 2026-10-25), so
# stacking risks OOM. Specification: experiments/downstream_ocr/OCTOBER_2026_RUN.md.
#
# Usage: bash oct2026_gpu_queue.sh <launch-cmd-template> <run> [<run> ...]
#   The template is run with {GPU} and {RUN} substituted, e.g.
#   'GPU_JOINT={GPU} GPU_OCR_ONLY={GPU} GPU_GNN_ONLY={GPU} bash experiments/downstream_ocr/scripts/run_ablations_october.sh {RUN}'
set -u
cd /mnt/ssd/kartik/gnn_layout_ECCV
template=$1; shift
declare -A streak busy_until
log () { echo "[$(date -Is)] $*"; }
log "queue: $*"
for run in "$@"; do
  while true; do
    now=$(date +%s); chosen=""
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,process_name --format=csv,noheader | grep -v nvidia-cuda-mps-server | cut -d, -f1)
    while IFS=, read -r idx uuid mem util; do
      idx=${idx// /}; uuid=${uuid// /}; mem=${mem// /}; util=${util// /}
      if ! grep -q "$uuid" <<<"$apps" && [ "$mem" -lt 1000 ] && [ "$util" -lt 5 ] && [ "${busy_until[$idx]:-0}" -lt "$now" ]; then
        streak[$idx]=$(( ${streak[$idx]:-0} + 1 ))
      else
        streak[$idx]=0
      fi
      if [ -z "$chosen" ] && [ "${streak[$idx]}" -ge 3 ]; then chosen=$idx; fi
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [ -n "$chosen" ]; then
      cmd=${template//\{GPU\}/$chosen}; cmd=${cmd//\{RUN\}/$run}
      log "launching $run on GPU $chosen: $cmd"
      bash -c "$cmd"
      busy_until[$chosen]=$(( now + 900 )); streak[$chosen]=0
      break
    fi
    sleep 60
  done
done
log "queue empty"
