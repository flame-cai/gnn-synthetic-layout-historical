# benchmark_adapter

Runs this repository's production app as one *method* of the external, method-agnostic benchmark
`manuscript_benchmark`, a separate repository (release planned) checked out beside this one as
`../manuscript_benchmark` (contract: that repository's `BENCHMARK.md`).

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

**One configuration.** The app has one fixed configuration (`PRODUCTION.md`, "One
Configuration"), and the adapter runs whatever code it finds; it sets no recipe or strategy
environment variables. Each invocation's `method_report.json` records the configuration names,
read from the production constants: `text_line_strategy` (`PRODUCTION_STRATEGY_NAME`),
`craft_recipe` (`RUNTIME_CRAFT_RECIPE`) and `ocr_recipe` (`RUNTIME_OCR_RECIPE_NAME`), together with
`app_code` (commit plus a hash of the uncommitted diff under `app/` and `src/`) and `adapter_code`
(a hash of `run_method.py`). The adapter turns pipeline visualizations and layout-effort logging
off, refuses to run with `ACTIVE_LEARNING_PROFILE_CUDA` set (CUDA profiling synchronizes every
timed chunk), and accepts only benchmark seed 1 (production fixes its training seeds).

Benchmark method configs: `manuscript_benchmark/configs/methods/gnn_layout_app_*.yaml`. They run this
working tree as it is at run time; `app_code` records which code produced a result.

This benchmark is how every pipeline change is evaluated. An alternative recipe or text-line
strategy is another candidate method: put it on its own branch and compare it with production as
below.

**Comparing code variants.** OCR training runs in spawned processes, so each variant must run from
its own copy of the code: a detached git worktree (`git worktree add --detach <dir> <commit>`, then
`git apply` the variant's patch if it is uncommitted), with the untracked base OCR checkpoints
(`app/recognition/pretrained_model/*.pth`) symlinked. Write the variants' method configs and an
experiment config outside `../manuscript_benchmark` (for example under `app/tests/logs/`; the
benchmark's own files are never changed): each method config is a copy of a
`gnn_layout_app_*.yaml` with its command and `cwd` pointed at the variant's worktree, and the
experiment config lists them and a `comparisons` entry per pair. Run it with the benchmark's
`scripts/run.py` and `scripts/make_report.py`. Check each run's recorded `app_code` before reading
results, and remove the worktrees (`git worktree remove --force`, after unlinking the symlinks) and
their fine-tuned models when done.

**Noise.** OCR fine-tuning is not bit-reproducible, even with CRAFT fine-tuning off: four identical
runs of `toy_newar_vetala` fold 1 spanned 1.5 pp Page CER at k = 1. GNN fine-tuning on a GPU is not
bit-reproducible either: a borderline edge can flip between identical runs (two runs of the same code on
`toy_dense_layout` fold 1 gave 31 and 32 lines on one page at k = 1), so identical layouts at k >= 1 are no
test of code identity; k = 0 outputs are deterministic. Decide on the 5-fold split
`toy13_2train3test_5fold_s20261201` and the report's paired bootstrap intervals, not on one fold.

**Throughput** (3 GPUs): 4 sessions per GPU with a 15 s launch stagger, about 6 invocations a minute.
At 5 per GPU the CPU saturates (each process sizes its torch and OpenCV thread pools to all cores).
