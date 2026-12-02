# benchmark_adapter

Runs this repository's production app as one *method* of the external, method-agnostic benchmark
in `/mnt/ssd/kartik/manuscript_benchmark` (contract: that repository's `BENCHMARK.md`).

`run_method.py --task <task.json> --output <dir> --state <dir> --variant craft_ft|no_craft_ft`
drives the real Flask app in-process (`app.test_client()`) on a scratch manuscript inside the
state folder; it modifies no production code and never touches `app/input_manuscripts`.

* Training pages, in order, as a patient annotator: page open, Layout Mode commit of the corrected
  graph (on the base-CRAFT detection the annotation was made on), wait for the CRAFT/GNN fine-tunes,
  recognition, Read Mode commit of the ground-truth text, wait for the OCR fine-tune.
* Test pages: page open (JIT detection with the active CRAFT, GNN prediction), draft layout save,
  recognition with the active OCR checkpoint; the PAGE-XML is the prediction. The manuscript is then
  restored, so test pages leave no trace in the state used for the next learning-curve point.
* `craft_ft` turns the manuscript's CRAFT active learning on; `no_craft_ft` leaves it off.

The module docstring lists every fidelity decision and the known limitation of the CRAFT-on variant.
Benchmark method configs: `manuscript_benchmark/configs/methods/gnn_layout_app_*.yaml`. They run this
working tree as it is at run time (production v3 since 2026-12-01); each invocation's `app_code`
(commit plus a hash of the uncommitted diff) records which code produced a result.

Since 2026-12-02 this benchmark is how every pipeline change is evaluated; the older harnesses
(`RESEARCH_HARNESS.md`, `experiments/downstream_ocr/`, the recipe-iteration folders) are outdated.

**Comparing code variants.** OCR training runs in spawned processes, so each variant must run from
its own copy of the code: a detached git worktree (`git worktree add --detach <dir> HEAD`, then `git apply` the
variant's patch), with this adapter copied in and the untracked base OCR checkpoints
(`app/recognition/pretrained_model/*.pth`) symlinked. Point a method config's command and `cwd` at the
copy. Check each copy's recorded `app_code` hash before reading results, and remove the worktrees
(`git worktree remove --force`, after unlinking the symlinks) when done. `toy13_5fold_crops` did this
for crops v2 / v3 / v3 + short lines.

**Noise.** OCR fine-tuning is not bit-reproducible, even with CRAFT fine-tuning off: four identical
runs of Vetala fold 1 spanned 1.5 pp Page CER at k = 1. Decide on the 5-fold split `toy13_2train3test_5fold_s20261201` and the
report's paired bootstrap intervals, not on one fold.

**Throughput** (3 GPUs): 4 sessions per GPU with a 15 s launch stagger, about 6 invocations a minute.
At 5 per GPU the CPU saturates (each process sizes its torch and OpenCV thread pools to all cores).
