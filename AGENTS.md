# AGENTS.md

Guidance for coding agents working in this repository. Read `ENGINEERING_DOCTRINE.md`
first. The code is the source of truth; when a document disagrees with it, trust the code.

## Environment and jobs

- Use the conda environment `gnn_layout` (see `README.md` for installation
  of this branch, `ISCLS`).
- Long-running jobs (training, benchmark runs, sweeps) run in detached tmux sessions that
  log to a file, never in the interactive shell.
- GPUs may be shared: check `nvidia-smi` first and never use a card another user's or
  project's process is on.

## Repository layout

- `src/`: the GNN text-line segmentation core (paper *Towards Text-Line Segmentation of
  Historical Documents Using Graph Neural Networks*). CRAFT detects character regions, the
  heatmap becomes a point cloud, a heuristic graph plus extra candidate edges is built, a GNN
  classifies edges as keep or delete, and the kept edges' connected components are the text
  lines, exported as graph labels, PAGE-XML and line images.
  - `src/gnn_inference/`: automatic inference. `src/synthetic_data_gen/`: synthetic layouts
    and augmentation. `src/gnn_training/`: graph preparation, training, and
    `gnn_finetuning.py` (manuscript-local GNN fine-tuning, imported by the app).
  - `src/craft_finetuning/`: manuscript-local CRAFT fine-tuning, imported by the app.
  - `src/configs/`: configs for generation, augmentation, preprocessing and training.
  - `src/gnn_data/`: the flattened Sanskrit training data in GNN format.
- `app/`: the semi-automatic annotation and OCR tool: Flask backend (`app/app.py`), Vue
  frontend (`app/frontend/`), local OCR (`app/recognition/`), and the active-learning
  runtimes and registries. `app/tests/`: unit and end-to-end tests.
- `benchmark_adapter/`: runs the production app as one method of the external benchmark
  (see "Evaluation").
- Local only, never committed: `app/input_manuscripts/` (uploaded manuscripts and their
  state), `app/tests/logs/` (run outputs), `experiments/` (research scratch area),
  `dataset_release/` (the paper's dataset), and the base OCR checkpoints
  `app/recognition/pretrained_model/*.pth`.

Production code never imports from `experiments/` or `app/tests/`. The one exception in the
other direction is `benchmark_adapter/run_method.py`, which imports
`app/tests/backend_app_import.py` to load the Flask app as the tests do.

## Production app

The app segments text lines (Layout Mode), recognizes them (Read Mode), and exports
PAGE-XML and line images. It can fine-tune all three models on one manuscript from the
user's corrections; each lineage is a separate opt-in in the GUI:

- **CRAFT** (character detection), from the character boxes drawn and the nodes deleted in
  Layout Mode. A drawn box is always a positive label. Code: `app/craft_detection.py`,
  `app/craft_active_learning_runtime.py`, `app/manuscript_craft_registry.py`,
  `src/craft_finetuning/` (import it; do not fork it).
- **GNN** (layout), from corrected graphs in Layout Mode commit saves. Code:
  `app/layout_active_learning_runtime.py`, `app/manuscript_layout_registry.py`,
  `src/gnn_training/gnn_finetuning.py`, settings in
  `app/pretrained_gnn/gnn_active_learning.yaml`.
- **OCR** (CNN-BiLSTM-CTC), from corrected text in Read Mode commit saves. Code:
  `app/ocr_active_learning_runtime.py`, `app/manuscript_ocr_registry.py`,
  `app/recognition/active_learning*.py`.

Behaviour to preserve:

- A per-save job continues the active checkpoint incrementally; a backfill or rebase pools
  every corrected page into one run.
- Inference outranks training: a page load never waits on a training job, and interactive
  local OCR defers queued layout training (`app/job_orchestrator.py`,
  `app/device_leases.py`).
- Every manuscript is detected just in time: upload only resizes the images and writes
  `"craft_detection": {"mode": "jit"}` into `processing_settings.json`, and each page is
  detected when first opened or prefetched, with the manuscript's active CRAFT checkpoint
  alone (a promoted fine-tuned checkpoint detects by itself, without the base). A page's
  raw detection freezes at its first Layout Mode save. Only manuscripts made this way are
  supported.
- In Layout Mode a node is added by drawing a box around the character, not by a click.
- Text-line polygons and crops use the one strategy `local_polygons_stable_unwrap_v3`
  (`app/recognition/line_segmentation/strategy_config.py`): over a character with a drawn
  box the line polygon follows the box. OCR fine-tuning skips lines traced through fewer
  than `MIN_FINETUNE_BASELINE_NODE_COUNT` nodes (`app/recognition/pagexml_line_dataset.py`).
- The app is one fixed configuration, defined in code: `RUNTIME_OCR_RECIPE`
  (`improved_recipe_6`) in `app/recognition/active_learning_recipe.py`, `recipe_config()`
  (`RUNTIME_CRAFT_RECIPE = "craft_recipe_4"`) in `src/craft_finetuning/recipes.py`,
  `app/pretrained_gnn/gnn_active_learning.yaml`, and the text-line strategy above. Stored
  state and benchmark results record these names. There is no registry of alternatives
  and no environment variable that selects one: an alternative recipe or strategy is
  another candidate method, developed on its own branch or worktree and compared on the
  benchmark (see "Evaluation").
- Fine-tuned checkpoints live under each manuscript's `active_learning/` folder; the base
  checkpoints are never modified.

`PRODUCTION.md` is the full contract: save boundaries, registries, routes, job types,
telemetry and known limitations.

## Evaluation

Every pipeline change (fine-tuning settings, text-line strategies, model changes) is
evaluated on the method-agnostic benchmark `manuscript_benchmark`, a separate repository
(release planned) checked out beside this one as `../manuscript_benchmark`. Read its
`README.md`, `BENCHMARK.md` (the contract) and `DATASET.md`.

- Never change the benchmark's code or data.
- The app is one *method* there: `benchmark_adapter/run_method.py` drives the real Flask app
  as a patient annotator would (`benchmark_adapter/README.md`). A run records `app_code`
  (commit plus a hash of the uncommitted diff), which identifies the code behind a result.
- Decide on TextEdit and Page CER against the ground-truth transcriptions only; line counts,
  node sets and corrected layouts are diagnostics. Use one configuration for every
  manuscript, never per-manuscript tuning.
- OCR fine-tuning is not bit-reproducible, so decide on the 5-fold split with the report's
  paired bootstrap intervals, not on one fold.
- To compare code variants, run each from its own git worktree with the variant's patch
  (training runs in spawned processes, so an in-process patch does not reach it). Delete the
  worktrees and fine-tuned models when done.

The research harness behind the ECCV 2026 paper, with its frozen results, is preserved in
the git tag `eccv2026-paper`; it is not used for new decisions.

## Tests

Unit tests are fast and need no GPU. Run most from `app/`:

```bash
cd app && python -m unittest tests.test_job_orchestrator_unit -v
```

`test_layout_correction_visualization_unit` and `test_pipeline_visualization_unit` run from
the repository root as `app.tests.<module>`. The two `*_e2e.py` suites train on a GPU, on
copies of the local `toy_circular_layout` and `toy_dense_layout` manuscripts; see
`PRODUCTION.md`, "Runtime Validation Commands".

## Documentation map

- `README.md`: introduction, installation and usage.
- `ENGINEERING_DOCTRINE.md`: working norms.
- `VISION.md`: long-term product direction.
- `PRODUCTION.md`: the production runtime contract and validation commands.
- `METRICS.md`: definitions of TextEdit, Devanagari-relaxed TextEdit, Page CER and the
  layout metrics.
- `TYPING_TESTING.md`: the Read Mode Devanagari keyboard tests.
- `benchmark_adapter/README.md`: how the app runs on the benchmark.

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




