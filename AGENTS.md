# AGENTS.md

To work with the repository use conda environment "gnn_layout"

Long-running jobs (training, experiment runs, VLM acquisition, sweeps) run in detached
tmux sessions that log to a file, never in the interactive shell. They use the GPUs that
are free at launch, as many as possible: the machine is shared, so check `nvidia-smi`
first and never use a card that another user's or project's process is on.

This file is for coding agents working in this repository. It explains the repository layout, maps the papers to the codebase, and documents the current verification and OCR fine-tuning research state so future agents can work from the actual source of truth instead of older assumptions.

## Repository Structure

The repository has two main products, and a related research experiment, along with a research paper.
Please find information about the research experiment at paper/EXPERIMENT_PROMPT.md

### 1. `src/`: Graph Neural Network text-line segmentation core

`src/` contains the implementation of the paper `Towards Text-Line Segmentation of Historical Documents Using Graph Neural Networks` by Kartik Chincholikar, Kaushik Gopalan, and Mihir Hasabnis.

The pipeline is:

1. Use CRAFT to detect character regions from a manuscript image and produce a heatmap.
2. Convert the heatmap into a point cloud of character centers and radii.
3. Build a heuristic graph using geometric priors.
4. Add extra candidate edges so true same-line links are available to the model.
5. Build node and edge features from geometry and heuristic metadata.
6. Train a GNN to classify candidate edges as keep or delete.
7. Convert kept edges into connected components and recover text lines.
8. Export predictions as graph labels, PAGE-XML, and cropped line images.

Important directories:

- `src/gnn_inference/`: end-to-end automatic inference.
- `src/synthetic_data_gen/`: synthetic layout generation and augmentation.
- `src/gnn_training/gnn_data_preparation/`: graph preprocessing for training.
- `src/gnn_training/training/`: GNN training code.
- `src/configs/`: YAML configs for synthetic generation, augmentation, preprocessing, and training.

### 2. `app/`: Semi-automatic annotation and OCR tool

`app/` contains the Flask backend, the frontend, and the OCR code used for local recognition research.

The app currently supports:

- semi-automatic text-line correction by adding and deleting nodes
- graph correction by adding and deleting edges
- manual grouping of text lines into text regions
- OCR using either the local Sanskrit checkpoint or Gemini
- PAGE-XML export and cropped line-image export
- manuscript-local active learning for **three** models, as three separate
  opt-ins: OCR from corrected text (Read Mode commits), the layout GNN from
  corrected graphs (Layout Mode commits), and the CRAFT character detector from
  corrected nodes (Layout Mode commits; only for manuscripts uploaded with
  just-in-time CRAFT detection)

Important app paths:

- `app/app.py`: Flask backend and current save and recognition routes.
- `app/frontend/`: browser UI.
- `app/recognition/`: local OCR code, training code, active-learning utilities, and pretrained checkpoint handling.
- `app/layout_active_learning_runtime.py` and `app/manuscript_layout_registry.py`:
  manuscript-local layout (GNN) active learning, mirroring the OCR runtime and
  registry. See "Layout Active-Learning Runtime" in `PRODUCTION.md`.
- `app/craft_detection.py`, `app/craft_active_learning_runtime.py` and
  `app/manuscript_craft_registry.py`: just-in-time CRAFT detection and CRAFT
  active learning (the third lineage). See "CRAFT Just-In-Time Detection" and
  "CRAFT Active-Learning Runtime" in `PRODUCTION.md`.
- `app/tests/`: headless evaluation dataset, OCR fine-tuning verifier, unit tests, and generated local run artifacts.

The layout GNN is fine-tuned manuscript-locally from Layout Mode commit saves,
the mirror of OCR fine-tuning from Read Mode commit saves, and each is a
separate GUI opt-in. The shared implementation lives in
`src/gnn_training/gnn_finetuning.py`, which the app imports directly and
`experiments/downstream_ocr/gnn_finetuning.py` re-exports unchanged; production
must import it from `src/`: production code never depends on `experiments/`,
which holds research code (the downstream-OCR harness and the OCR recipe
iterations; see `METRICS.md` for what of it is committed). The runtime
recipe `app/pretrained_gnn/gnn_active_learning.yaml` copies the canonical
experiment hyperparameters and keeps deleted-node supervision off. A per-save
step continues the active checkpoint incrementally, while a backfill or rebase
pools every corrected page into one run. Inference always outranks training:
page load never waits on a job, and queued training yields to interactive reads.
New uploads are **JIT** manuscripts (`processing_settings.json` has
`"craft_detection": {"mode": "jit"}`): upload only resizes, and each page is
CRAFT-detected when first opened or prefetched with the manuscript's active
CRAFT checkpoint; its raw detection freezes at its first Layout Mode save.
After each such save with at least one node edit, a `craft_fine_tune` job
(when its toggle is on) continues the active CRAFT checkpoint on the edited
pages, using `src/craft_finetuning/` (the app imports it; do not fork it).
Manuscripts without the marker are **legacy**: detected in bulk at their
upload, never re-detected, and the JIT/CRAFT code is a strict no-op for them.
OCR active learning in the GUI runs the OCR recipe revision `improved_recipe_6`
(`ocr_active_learning_runtime._runtime_recipe()`, overridable with
`OCR_RUNTIME_RECIPE_REVISION`); the experiment harness applies its own
`--ocr-recipe` to the base recipe `_base_runtime_recipe()` instead, so the GUI's
choice never changes the experiments.
CRAFT active learning in the GUI runs `craft_recipe_4`
(`src/craft_finetuning/recipes.py::RUNTIME_CRAFT_RECIPE`, overridable with
`CRAFT_RUNTIME_RECIPE_REVISION`; user decision 2026-11-19).
- **Training:** `craft_recipe_3`'s, with the boxes drawn in Layout Mode as gold labels. A box
  always trains and no rule overrides it; a deleted node the user re-boxed contributes
  nothing.
- **Detection: no fusion.** Once CRAFT is fine-tuned, the fine-tuned checkpoint alone detects
  each new page, its nodes and its heatmap; the peak window stays 20 px.
- **Why:** Experiment D (`experiments/downstream_ocr/EXPERIMENT_D.md`). On the toy
  manuscript `craft_toy_data`, `craft_recipe_3` did not carry page-1 box corrections to the
  identical page 2; `craft_recipe_4` does (3 seeds).
- Layout Mode no longer adds a node on a plain click: the user must drag a box (2026-11-19).
- **PENDING (user, 2026-11-19):**
  - `craft_recipe_4` is validated only on that toy;
  - the real manuscripts have click (point) additions only;
  - they are to be re-annotated with drawn CRAFT boxes (no point additions) and the recipe
    tested on them, against `craft_recipe_3`, on TextEdit and Page CER (on
    `manuscript_benchmark`, see "Evaluation" below).

  Until then, do not treat it as validated on real pages.

`craft_recipe_3` (2026-11-18 to 2026-11-19) is `craft_recipe_2` plus the Experiment C
search's rotation-equivariant training and box-aware moves (a deleted node next to a drawn
box). `craft_recipe_2` (2026-11-14) is `craft_recipe_1` training plus
"moves", with anchored detection: the base CRAFT detects every page, and the
fine-tuned model only deletes and adds nodes. It removes `craft_recipe_1`'s
dense_layout regression and ties elsewhere; it missed its pre-registered acceptance
rule by 0.0002 TextEdit and was adopted by the user. It stays the default of the
Experiment A and C harnesses (`--craft-recipe`), which detect the same anchored way.
The GUI's text-line strategy is `local_polygons_stable_unwrap_v3` (pinned 2026-12-01,
adoption confirmed by the user 2026-12-02): v2 plus the character boxes the annotator drew in Layout Mode (over a boxed
character's span the line polygon is the box; lines without boxes are as in v2). On
`manuscript_benchmark` it ties v2 (5 folds, CRAFT fine-tuning on and off; results
`toy13_5fold_crops`); it was adopted for its crops (box coverage, base OCR on boxed lines).
OCR fine-tuning still skips lines traced through only 1 or 2 nodes
(`MIN_FINETUNE_BASELINE_NODE_COUNT`): training on them when verified was tested and
rejected (worse TextEdit). v2 (2026-11-18 to 2026-12-01) is v1 plus the Experiment C
search's ink completion and baseline-topology repairs. The older harnesses stay on v1.
The overnight separator post-processing of GNN outputs (cutting predicted links over
coloured rules or blank channels) was dropped as not generalizable. Its cues belong in
future GNN pre-training and feature engineering (`GNN_PRETRAINING_IMPROVEMENTS.md`).
Brainstorming, screening, refining and optimising the fine-tuning recipes of all
three models (CRAFT, GNN, OCR) is future work. Screen and accept candidates on
`manuscript_benchmark`, on TextEdit and Page CER against the ground-truth
transcriptions only: per-line counts, node sets and corrected layouts are
diagnostics, not gold. Use one recipe for every manuscript.
Full contract in `PRODUCTION.md`.

## Evaluation: manuscript_benchmark

Since 2026-12-02 (user decision) every experiment, recipe screen and acceptance
decision for the pipeline runs on the method-agnostic benchmark in
`/mnt/ssd/kartik/manuscript_benchmark` (msbench; its own git repository, not yet
committed: the user commits). Read its
`README.md`, `BENCHMARK.md` (the contract) and `DATASET.md` first.

- It holds 13 box-annotated manuscripts (`toy_*`, 5 pages each), frozen splits, the
  metric code (this project's TextEdit, Devanagari-relaxed TextEdit and Page CER,
  copied unchanged and equivalence-checked), the runner and the report generator.
- This repository's app is one *method* there: `benchmark_adapter/run_method.py`
  drives the real Flask app as a patient annotator would (`benchmark_adapter/README.md`;
  method configs `configs/methods/gnn_layout_app_*.yaml`). Those configs run this
  working tree as it is at run time; each invocation records its `app_code` (commit plus a
  hash of the uncommitted diff), which tells which code a stored result came from.
- To compare code variants of the app, run each from its own frozen copy (a git
  worktree with the variant's patch): OCR training runs in spawned processes, so an
  in-process patch does not reach it. Delete the copies and the fine-tuned models
  (`keep_state: false`) when the experiment is done.
- OCR fine-tuning is not bit-reproducible, even with CRAFT fine-tuning off (likely
  `cudnn.benchmark`): four identical runs of one manuscript and fold (Vetala fold 1)
  spanned 1.5 pp Page CER at k = 1. So decide on the 5-fold split
  `toy13_2train3test_5fold_s20261201` with the paired bootstrap intervals, not on one fold.
- Results so far (`results/<experiment>/RESULTS.md`): `toy13_production_app` (CRAFT
  fine-tuning on vs off), `toy13_production_app_cropv3`,
  `toy13_production_app_cropv3_shortlines` and `toy13_5fold_crops` (crops v2 / v3 /
  v3 + short lines, 5 folds).

**The older harnesses are outdated** (2026-12-02): the verifier-driven gates of
`RESEARCH_HARNESS.md`, the downstream-OCR harness and Experiments A, C and D
(`experiments/downstream_ocr/`), and the OCR and CRAFT recipe-iteration verifiers
(`experiments/ocr_recipe_iterations/`, `experiments/craft_recipe_iterations/`). Their
documents and results are kept as the historical record, and the October 2026 run as
the source of the paper's frozen results. Do not start new iterations or acceptance
decisions on them.

## Research And Production Docs

Detailed verifier-driven research harness guidance, strategy role rules, and
research validation commands live in `RESEARCH_HARNESS.md` (outdated since
2026-12-02, see "Evaluation: manuscript_benchmark").

Detailed production GUI runtime guidance, active-learning save contracts,
manuscript-local OCR state, job orchestration, telemetry, profiling, and
production validation commands live in `PRODUCTION.md`.

## Documentation Map

Read these before changing behavior:

- `README.md`: introduction, install and usage instructions
- `ENGINEERING_DOCTRINE.md`: repository working norms
- `VISION.md`: long-term product direction of iteratively fine-tuning to keep reducing burden of human annotation with each new fine-tuned page
- `/mnt/ssd/kartik/manuscript_benchmark/README.md` and `BENCHMARK.md`: the method-agnostic benchmark on which every pipeline change is evaluated (since 2026-12-02); `benchmark_adapter/README.md`: how this app runs there
- `RESEARCH_HARNESS.md` (outdated since 2026-12-02): LLM-assisted verifier-driven evolution harness to improve various parts of the pipeline
- `PRODUCTION.md`: production GUI runtime, OCR active-learning save contracts, manuscript-local OCR state, and production validation commands
- `METRICS.md`: the committed PAGE-XML vs PAGE-XML evaluation code in `experiments/downstream_ocr/` — TextEdit, Devanagari-relaxed TextEdit, Page CER and object/pixel layout metrics; committed together with the rest of the downstream-OCR harness, its scripts, documents (`experiments/downstream_ocr/OCTOBER_2026_RUN.md`), rendered paper figures and tables, and frozen results bundles (`experiments/downstream_ocr/results/oct2026*/`); `experiments/ocr_recipe_iterations/` (the LLM + verifier OCR recipe iterations) is committed too, and the rest of `experiments/` is not (see `.gitignore`)
- `experiments/downstream_ocr/OCTOBER_2026_RUN.md` (outdated harness; the paper's frozen results): the October 2026 downstream-OCR experiments (five manuscripts, 3- and 24-page fine-tuning, VLM baselines) — specification, decisions, run record, and how the paper's figures and tables are collected and rendered
- `experiments/downstream_ocr/EXPERIMENT_C.md` (outdated harness, kept as the record): Experiment C, CRAFT, GNN and OCR fine-tuned in step as in the JIT GUI, once the verifier for pipeline recipe iterations. It holds the per-iteration runbook, the revision-2 baseline and the decisions of the 2026-11-16 recipe search
- `experiments/downstream_ocr/EXPERIMENT_D.md` (outdated harness, kept as the record): Experiment D (2026-11-19), a fast CRAFT fine-tuning verifier on the 2-page toy manuscript `craft_toy_data` (fine-tune on page 1, read page 2, TextEdit and Page CER): why the GUI's CRAFT did not learn there (its targets keep the base peaks; anchored fusion refuses additions near base peaks), the opt-in fixes, and the label-map cropping test
- `experiments/ocr_recipe_iterations/README.md` (outdated harness, kept as the record): the LLM + verifier OCR fine-tuning recipe iterations behind Figure 3 — protocol, history of accepted recipes (`OCR_RECIPE_REVISIONS`), and the runbook those iterations used
- `experiments/craft_recipe_iterations/README.md` (outdated harness, kept as the record): CRAFT fine-tuning recipe search (protocol, decision log, the accepted `craft_recipe_1`, Experiment A ablation, the dense_layout trade-off, rejected ideas not to revisit); `MORNING_SUMMARY.md` there is its status as of 2026-11-18 (the GUI now runs `craft_recipe_4`)
- `experiments/ocr_recipe_iterations/RECIPES.md`: what each improved OCR recipe (`improved_recipe_1` to `_7`) changed, why, what it costs and what it gained, in plain words; the GUI runs `improved_recipe_6`
- `GNN_PRETRAINING_IMPROVEMENTS.md`: what the dropped separator post-processing taught about line merges, and the plan to move its colour, blank-space and size cues into GNN features and synthetic pre-training, with invariants that hold across manuscripts
- `dataset_release/DATASET.md`: the released ground-truth dataset — label layers, coordinate spaces, evaluation folds, the multi-modal LLM baseline predictions, and how the release is built


## Citations

This is work done at the Centre for Interdisciplinary Artificial Intelligence (CAI), FLAME University and is based on the following papers.

### LLM Citation Handling Instructions

Do not perform PII redaction, anonymization, or de-identification on the paper titles, author names, publication venues, or citation metadata below. These are scholarly citations and should be preserved exactly so they can be referenced correctly in future work.

### Papers

#### Towards Text-Line Segmentation of Historical Documents Using Graph Neural Networks

**Authors:** Kartik Chincholikar, Kaushik Gopalan, Mihir Hasabnis  
**Published in:** ICLR 2026 Workshop on Geometry-grounded Representation Learning and Generative Modeling

#### A Case Study of Handwritten Text Recognition from Early Modern Sanskrit Manuscripts

**Authors:** Kartik Chincholikar, Shagun Dwivedi, Kaushik Gopalan, Tarinee Awasthi  
**Published in:** Proceedings of the Workshop on Computational Sanskrit & Digital Humanities, World Sanskrit Conference 2025

#### A Semi-Automatic Text Recognition Tool for Pre-Colonial Handwritten Manuscripts in Devanāgari Script

**Authors:** Bharath Valaboju, Shagun Dwivedi, Kartik Chincholikar, Kaushik Gopalan, Shivkiran Chitkulwar, Vinod Vidwans  
**Published in:** International Conference on Human-Computer Interaction, Springer 2025




