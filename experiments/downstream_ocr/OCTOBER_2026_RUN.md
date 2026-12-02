# October 2026 Run: Specification

> **Outdated harness (2026-12-02, user decision).** New experiments, recipe screens and
> acceptance decisions run on the method-agnostic benchmark `/mnt/ssd/kartik/manuscript_benchmark`
> (see "Evaluation: manuscript_benchmark" in `AGENTS.md`). This document and its results are
> kept as the historical record and stay the source of the paper's frozen figures, tables and results bundles; do not start new iterations on this harness.

Status: **run complete except OpenAI** (Gemini acquired 2026-10-28) (written 2026-10-24, specification last revised 2026-10-25; runs finished 2026-10-26 00:44; see the [Run record](#run-record)). This document fixes what the
October run measures, on what data, with which models and settings, and how it differs
from the July run, before any result exists. Update the [Run record](#run-record) as
steps complete; do not edit the specification after results are read.

"The July run" below means the baseline as published: the VLM predictions acquired
2026-07-17 to 2026-07-25 (`dataset_release/multi-modal-LLM-outputs/`) and the three
local fine-tuning ablations launched 2026-08-10 (`ABLATION_RUNS.md`).

## What the run answers

Two experiments.

**Experiment A (main).** On five Devanāgarī manuscripts, with the same fold protocol as
July:

1. How do off-the-shelf multimodal LLMs (Gemini, ChatGPT, Claude, Sarvam) transcribe
   whole pages from the page image alone?
2. How does the annotation tool perform with no fine-tuning, and after fine-tuning on
   1, 2 and 3 corrected pages: GNN only, OCR only, both, and OCR only with
   human-corrected test layout?

**Experiment B (extended fine-tuning, new).** On `dvadasha_mahavakyartha_vicara` only:

3. Does the error keep falling when the same four conditions are fine-tuned on 4, 8, 16
   and 24 corrected pages?

## Changes compared with the July run

| | July run | October run |
| --- | --- | --- |
| Manuscripts | 3: `moderate_layout`, `dense_layout`, `circular_layout` (then named `yajn`, `dense`, `circle_new`) | 5: the same 3, plus `mahavakyartha`, `dvadasha_mahavakyartha_vicara` |
| Pages | 31 | 77 |
| Test-page slots per method (5 folds) | 110 | 310 |
| Gemini model | `gemini-3.5-flash` | `gemini-4-argon` |
| ChatGPT model | `gpt-5.6-terra` | `gpt-6.1-sol` (**deferred**: API key rejected, see [Deferred](#deferred-openai)) |
| Claude model | `claude-sonnet-5` | `claude-sonnet-5-5` |
| Sarvam model | `sarvam-vision` | `sarvam-vision` (unchanged) |
| VLM request timeout | 45 s (Gemini, ChatGPT, Claude); 600 s (Sarvam) | 600 s for every provider |
| Gemini with human layout (`gemini_layout`) | run (`gemini-3.5-flash`, through the app's internal `_run_gemini_recognition_internal`) | **not run**: no competing method receives layout |
| Ground-truth text, 3 July manuscripts | as released | 11 of 31 pages carry small text-only corrections made after release (2 to 32 characters per page); no geometry or graph change, see [Ground truth](#ground-truth) |
| GPUs | joint on 0, GNN-only on 1, OCR-only on 2 | whichever GPUs are free at launch, one run per free GPU where possible (see [GPU allocation](#gpu-allocation)) |
| Output roots | `ft_joint_gnn_ocr_5fold_no_deleted_nodes`, `ft_gnn_only_5fold_no_deleted_nodes`, `ft_ocr_only_5fold` | `oct2026_joint_5fold`, `oct2026_gnn_only_5fold`, `oct2026_ocr_only_5fold` (all under `app/tests/logs/`) |
| Code | commit `38bd627` + dirty harness | branch `circular-layout-attempt-2`, commit `82a7996` + untracked harness; see [Code](#code) |
| Fine-tuning figure | one grid: 3 manuscripts x (Page CER, TextEdit); Gemini levels only in separate variants | the hard-layout manuscripts only (3 since 2026-10-29), with a Page CER row and a TextEdit row; the best VLM for each manuscript drawn as a level in its panels; see [Paper outputs](#paper-outputs) |
| Tables | per-run report tables | one table per figure, with the same numbers and 95% intervals, so either can go in the paper |
| Extended fine-tuning | none | new Experiment B: `dvadasha_mahavakyartha_vicara`, depths 1, 2, 3, 4, 8, 16, 24; see [Experiment B](#experiment-b-extended-fine-tuning) |
| Process launch | tmux for the local runs | tmux for every long-running step, including VLM acquisition and Experiment B |
| Figure pipeline | scripts read the run reports directly | run outputs, then a frozen results bundle, then rendering, so figures and tables can be redrawn without rerunning; see [Results archive](#results-archive-change-figures-without-rerunning) |

**No VLM is given layout.** In July, Gemini was also run with the human baselines
(`gemini_layout`). The October run drops that variant, so every competing method sees only
the page image. The July `gemini_layout` predictions stay in `dataset_release` and are not
rescored.

### Unchanged

- Fold protocol: `splits.py`, seed 42, 3 training pages, 5 folds. The three July
  manuscripts reproduce `dataset_release/folds/<id>.json` exactly (verified 2026-10-24).
- The end-to-end VLM prompt: `adapter.VLM_END_TO_END_PROMPT`, SHA-256 `2f5e8e89…`, the
  same hash as every July request.
- Pretrained checkpoints and recipes, all re-hashed 2026-10-24 and identical to July:

| Role | Path | SHA-256 (first 16) |
| --- | --- | --- |
| Base OCR | `app/recognition/pretrained_model/vadakautuhala.pth` | `0e2479123f51ce83` |
| Pretrained GNN | `app/pretrained_gnn/v2.pt` | `d13f261a0ac41088` |
| GNN preprocessing | `app/pretrained_gnn/gnn_preprocessing_v2.yaml` | `240397f8b8bd25ad` |
| GNN FT recipe | `experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml` | `cd6f71993555b8eb` |
| Augmentation | `src/configs/augment.yaml` | `0e3e5c810a736f73` |

- The 8 annotation-tool methods, the 50x graph augmentation, 20% history replay, the OCR
  active-learning recipe, and every metric definition (`METRICS.md`).
- The interpreter: `/home/kartik/.conda/envs/gnn_layout/bin/python` (Python 3.11.15,
  torch 2.4.1+cu121, torch_geometric 2.6.1).

## Data

| Manuscript | Pages | Test pages per fold | Layout ground truth | Source |
| --- | ---: | ---: | --- | --- |
| `circular_layout` | 9 | 6 | human-corrected graph | `dataset_release` |
| `dense_layout` | 7 | 4 | human-corrected graph | `dataset_release` |
| `moderate_layout` | 15 | 12 | human-corrected graph | `dataset_release` |
| `mahavakyartha` | 15 | 12 | human-checked graph (see below) | `CONVERSION.md` |
| `dvadasha_mahavakyartha_vicara` | 31 | 28 | human-checked graph (see below) | `CONVERSION.md` |

All 77 pages pass `validate-dataset --repair-geometry` (2026-10-24).

### Layout groups

Fixed here, before any result, and used by the figures, the tables and the pooled rows:

| Group | Manuscripts |
| --- | --- |
| Easy layout | `dvadasha_mahavakyartha_vicara`, `moderate_layout`, `mahavakyartha` |
| Hard layout | `dense_layout`, `circular_layout` |

### Ground truth

**The three July manuscripts.** Their graph labels (`layout_analysis_output/gnn-format`)
are byte-identical to `dataset_release/manuscripts/<id>/labels/graph`. Their PAGE-XML
differs from the release on 11 pages, and only in `TextEquiv/Unicode`: line count,
`Coords` and `Baseline` are unchanged. The October run scores against the current text,
so these pages are not directly comparable with July numbers:

| Manuscript | Pages with text corrections (characters changed) |
| --- | --- |
| `circular_layout` | `14` (32), `49` (2), `65` (2) |
| `dense_layout` | `10` (5), `22` (2), `28` (2) |
| `moderate_layout` | `233_0011` (3), `233_0013` (12), `233_0014` (6), `233_0015` (3), `233_0016` (9) |

**Raw CRAFT node proposals restored (2026-10-25, before any run).** The three July
manuscripts in `app/input_manuscripts/` were rebuilt from `dataset_release` on 2026-08-24.
The release deliberately leaves out `gnn-dataset/<page>_inputs_{normalized,unnormalized}.txt`,
the raw pre-correction CRAFT node proposals ("Not ground truth", `DATASET.md` section 11),
and keeps only `_dims.txt`. The predicted-layout path (`run_gnn_prediction_for_page` on
a copy of `gnn-dataset/`) needs those proposals, so the first joint launch failed at once
(`FileNotFoundError: Data for page 15 not found`, log kept as
`_launch/oct2026_joint.failed_20261025T1413.log`, output moved to
`app/tests/logs/_failed_oct2026_joint_5fold_20261025T1413`). The 62 missing files (all 31
pages) were copied, add-only, from the July runs' own copies
(`ft_joint_gnn_ocr_5fold_no_deleted_nodes/<old id>/runs/annotation_tool_predicted_layout_shared/fold_1/manuscript/gnn-dataset/`).
Those copies are byte-identical across every July run and fold, and their `_dims.txt`,
`heatmaps/`, `images_resized/` and `processing_settings.json` are byte-identical to the
live manuscripts, so the predicted-layout input is exactly July's. Per-file SHA-256s:
`_launch/oct2026_restore_raw_craft_nodes.log`. The GUI is unaffected: it prefers
`layout_analysis_output/gnn-format/`, which every page has. `images/` (pre-resize scans)
is also absent, but only the upload pipeline reads it.

**The two new manuscripts.** Each was converted from legacy text-only annotations: the
GNN `v2.pt` proposed the layout, and the human transcription was attached line by line.
Every page was then reviewed in the annotation tool. Only 10 of 15 (`mahavakyartha`) and
18 of 31 (`dvadasha_mahavakyartha_vicara`) pages have a Layout Mode commit, because the
tool records a layout revision only when something is edited. The pages without one
were checked and found correct as predicted (confirmed by the annotator, 2026-10-24).
Every page has a Read Mode text commit except `2148_0004`, which has a Layout Mode
commit followed only by text drafts. All pages count as layout ground truth.

Consequence: on pages accepted unchanged, the pretrained GNN's predicted layout matches
the ground truth almost exactly (pixel F1 0.993 on the smoke page). This is a real
result, not leakage, but it raises the no-fine-tuning layout scores of these two
manuscripts relative to the July three, and it leaves GNN fine-tuning less room to
improve. The per-manuscript panels and rows keep this visible. The pooled Easy row mixes
both kinds of ground truth (`moderate_layout` is human-corrected, the other two are
human-checked), so its caption says so.

## Splits (Experiment A)

Not partitioned k-folds. Each fold draws 3 training pages from one `Random(42)` stream;
the remaining pages are its test set, so training sets overlap and pages recur across
test sets. Fold order is ladder order: `ft_1` uses the first listed page, `ft_2` the
first two, `ft_3` all three. Every page is a test page in at least one fold.

The three July manuscripts reuse `dataset_release/folds/<id>.json` unchanged. The two new
manuscripts get folds from the same procedure (training pages listed; the test pages are
all the others):

| `mahavakyartha` | Training pages | Test pages |
| --- | --- | ---: |
| fold_1 | `1312_0012`, `1312_0003`, `1312_0002` | 12 |
| fold_2 | `1312_0013`, `1312_0006`, `1312_0005` | 12 |
| fold_3 | `1312_0005`, `1312_0004`, `1312_0013` | 12 |
| fold_4 | `1312_0003`, `1312_0012`, `1312_0013` | 12 |
| fold_5 | `1312_0016`, `1312_0010`, `1312_0003` | 12 |

| `dvadasha_mahavakyartha_vicara` | Training pages | Test pages |
| --- | --- | ---: |
| fold_1 | `2148_0022`, `2148_0005`, `2148_0002` | 28 |
| fold_2 | `2148_0026`, `2148_0010`, `2148_0009` | 28 |
| fold_3 | `2148_0009`, `2148_0006`, `2148_0026` | 28 |
| fold_4 | `2148_0005`, `2148_0023`, `2148_0026` | 28 |
| fold_5 | `2148_0040`, `2148_0019`, `2148_0004` | 28 |

`mahavakyartha` and `moderate_layout` both have 15 pages, page ids that sort
identically, and the same seed, so they draw the same positions: `mahavakyartha`'s folds
are `moderate_layout`'s with `233_` replaced by `1312_`. This is expected behaviour of
the protocol, not an error.

## Methods (Experiment A)

### Off-the-shelf multimodal LLMs (not fine-tuned)

| Method | Model | Input | Scored on |
| --- | --- | --- | --- |
| `gemini_e2e` | `gemini-4-argon` | page image + shared prompt | all metrics |
| `claude_e2e` | `claude-sonnet-5-5` | page image + shared prompt | all metrics |
| `sarvam_e2e` | `sarvam-vision`, Document Digitization, `sa-IN`, HTML | page image only; the API takes no prompt | TextEdit, and Page CER\* from its emitted line order; no layout metrics (no line geometry) |
| `openai_e2e` | `gpt-6.1-sol` | page image + shared prompt | **deferred** |

Each page is requested once per method and cached. The answer does not depend on the
fold, so every fold reuses it. Requests: 77 per method, 3 methods now (231 plus
retries), 77 more when OpenAI is added.

No VLM receives layout. The best VLM is drawn on every fine-tuning panel next to all
four curves, including OCR only with human layout, with no extra label about its input.
Part of the human-layout condition's advantage comes from the human layout. That is
intended: correcting the layout is part of the annotation-tool workflow.

### Annotation tool

Three runs, each with the same 8 methods, the same folds and the canonical GNN recipe:

| Run | GNN at depth N | OCR at depth N | Flag |
| --- | --- | --- | --- |
| Joint | fold-local fine-tuned | fold-local fine-tuned | none |
| GNN-only | fold-local fine-tuned | base `vadakautuhala.pth` | `--no-ocr-finetuning` |
| OCR-only | base `v2.pt` | fold-local fine-tuned | `--no-gnn-finetuning` |

How the requested conditions map onto runs and methods:

| Condition | Run | Methods |
| --- | --- | --- |
| No fine-tuning, predicted layout | any (use joint) | `annotation_tool_e2e` |
| No fine-tuning, human layout | any (use joint) | `annotation_tool_gt_layout` |
| GNN-only fine-tuning, 1/2/3 pages | GNN-only | `annotation_tool_pred_layout_ft_1/2/3` |
| OCR-only fine-tuning, 1/2/3 pages | OCR-only | `annotation_tool_pred_layout_ft_1/2/3` |
| GNN and OCR fine-tuning, 1/2/3 pages | joint | `annotation_tool_pred_layout_ft_1/2/3` |
| OCR-only fine-tuning with human layout correction, 1/2/3 pages | OCR-only | `annotation_tool_gt_layout_ft_1/2/3` |

## Execution plan

Run from the repository root, `/mnt/ssd/kartik/gnn_layout_ECCV`. Steps 1 and 2 run
concurrently (GPU and network respectively). Experiment B has its own plan in
[Experiment B](#experiment-b-extended-fine-tuning).

**Everything runs in tmux.** Each long-running step gets its own detached session named
`oct2026_<step>`. It logs to `app/tests/logs/_launch/<session>.log` with `STARTED` and
`FINISHED exit=<code>` markers, then drops to a shell so the pane survives for inspection.
This covers the local runs, every VLM acquisition and Experiment B, so nothing depends on
the launching SSH session staying open.

### 0. Smoke tests (done, or cheap)

- Local pipeline: `mahavakyartha`, fold_1, 1 test page, base and 1-page methods: passed
  2026-10-24 in about a minute (`app/tests/logs/_smoke_five_ms_mahavakyartha_fold1`).
- Before each paid full acquisition: one page per provider, into a throwaway cache, to
  confirm the response parses into PAGE-XML. `prepredict-vlms` has no page filter, so
  build a one-page manuscript copy (its `images_resized/` and
  `layout_analysis_output/page-xml-format/` entries for `1312_0002`) under
  `app/tests/logs/_smoke_oct2026_vlm/manuscript/mahavakyartha_1page`, and point
  `--manuscript-root` and `--output-root` there. The full run's cache is keyed by the
  real manuscript ids, so the smoke never mixes into it. For each smoke response, check
  that the output was not cut off: a finish reason that is not a length limit, and
  output tokens well under the 16,384 cap set for Claude (the Gemini call sets no cap: check
  that its JSON is complete). In July the largest
  answer was about 4,800 output tokens, and the new manuscripts have fewer lines per
  page (at most 21) than `dense_layout` (78). But whether `gemini-4-argon` spends part
  of that cap on internal reasoning has not been checked.

### 1. Local runs

New launcher `scripts/run_ablations_october.sh`, a copy of `run_ablations.sh` with the 5
manuscripts, a GPU index per session chosen at launch and passed as `GPU_JOINT`,
`GPU_OCR_ONLY` and `GPU_GNN_ONLY` (see [GPU allocation](#gpu-allocation)), starts staggered 0 / 240 / 480 s,
`OMP_NUM_THREADS=8`, logs in `app/tests/logs/_launch/oct2026_*.log`. `run_ablations.sh`
is left unchanged.

| tmux session | Output root | Flag |
| --- | --- | --- |
| `oct2026_joint` | `app/tests/logs/oct2026_joint_5fold` | none |
| `oct2026_gnn_only` | `app/tests/logs/oct2026_gnn_only_5fold` | `--no-ocr-finetuning` |
| `oct2026_ocr_only` | `app/tests/logs/oct2026_ocr_only_5fold` | `--no-gnn-finetuning` |

Each is `cli run-methods` with the 5 `--manuscript-root`s, the 8 annotation-tool
`--method-id`s and `--gnn-finetuning-config
experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml`. The July runs
took about 1 hour each on 31 pages; expect about 2.5 to 3 hours each on 77 pages, longer
when runs share a GPU.

#### GPU allocation

Use as many free GPUs as possible. The machine has three RTX 6000 Ada cards (0, 1, 2),
shared with other users, so the assignment is decided at launch, not fixed here:

1. Immediately before launching, read `nvidia-smi --query-gpu=index,memory.used,utilization.gpu
   --format=csv,noheader`. Count a GPU as free when it shows near-zero utilisation and memory
   use, and no other user's process.
2. Give each run its own free GPU, in the order joint, OCR-only, GNN-only. With fewer
   free GPUs than runs, put the remaining runs on the free GPUs, two to a card
   before three. Peak memory per run has not been measured: before stacking a second
   run on a card, check the first run's memory in `nvidia-smi` once its OCR training starts.
3. Record the GPU each run actually used in the [Run record](#run-record).

The GPU assignment does not affect results beyond normal GPU nondeterminism (see
[Checks](#checks-before-reading-results)). Each run uses one visible GPU, as in July, so the
OCR batch size is the recipe's.

On 2026-10-24, when this spec was written, only GPU 2 was free (GPUs 0 and 1 were at
95-100% utilisation), so launching that day would have put all three runs on GPU 2.

### 2. VLM acquisition, page image only

Into the new cache `app/tests/logs/oct2026_vlm_cache`, one command per provider, all 5
manuscripts, `--max-retries 3`, `--timeout-seconds 600`:

| Provider | tmux session | Extra settings |
| --- | --- | --- |
| `gemini` | `oct2026_vlm_gemini` | `--page-workers 4` |
| `claude` | `oct2026_vlm_claude` | `--page-workers 4` |
| `sarvam` | `oct2026_vlm_sarvam` | `--page-workers 8 --request-spacing-seconds 6` (as July) |

### 3. Scoring and reports

1. Add the cached VLM methods to the joint root:
   `cli run-methods ... --output-root app/tests/logs/oct2026_joint_5fold
   --vlm-predictions-root app/tests/logs/oct2026_vlm_cache --method-id gemini_e2e
   --method-id claude_e2e --method-id sarvam_e2e`. The existing `folds.json` files are
   reused; local results stay in place; reports are rebuilt. Since 2026-10-28 (user
   decision) each VLM transcription is normalized before it is scored: the whitespace
   inside every predicted line is removed (`vlm_cache.normalize_vlm_line_text`, applied
   by `materialize_cached_fold` to the run's copy; the cache keeps the raw output). The
   VLMs divide words as modern editions do, while the ground truth, like the manuscripts,
   writes words together, so without this Page CER counted word division as error
   (Gemini on `dvadasha`: 1,477 spaces inside lines across 31 pages against the ground
   truth's 8). The metrics are unchanged, TextEdit ignores whitespace either way, and the
   tool's predictions are not touched. (They never held a space: until 2026-11-13 the
   tool's decoders dropped every space. They keep spaces since then (`PRODUCTION.md`,
   "Both decoders keep spaces"); every bundle in `results/` predates that change.)

   **Open issue, found 2026-11-13, on hold (user decision): double danda.**
   - **Mismatch.** The ground truth writes a double danda as `।।` (two U+0964, the project's
     convention). The VLMs write the standard `॥` (U+0965). The tool learned `।।` and never
     writes `॥`. No normalization maps one to the other.
   - **Metric effects.**
     - Each `॥` costs 2 edits in Page CER and in Devanagari-relaxed TextEdit.
     - It costs 0 in TextEdit, which deletes dandas.
     - A perfect transcription written with `॥` scores Page CER 0.075 on `mahavakyartha`,
       0.040 on `moderate_layout`, 0.0008 on `dvadasha` and 0 on dense and circular.
       Pooled over the five, 0.014.
   - **Explains Gemini's mahavakyartha gap.** This is why Gemini's Page CER on
     `mahavakyartha` (0.129) is three times its TextEdit (0.042). Claude and Sarvam show the
     same gap there.
   - **Confirmed on real output.** Re-scoring the released Gemini 3.5 Flash moderate
     predictions with `॥` -> `।।` lowers their Page CER from 0.285 to 0.251, with TextEdit
     unchanged.
   - **The bundles' VLM Page CER is therefore too high** on `mahavakyartha` and `moderate`.
   - **On hold (user decision, 2026-11-13).** Two possible fixes are noted for later. Do
     neither until the user says so.
     - **VLM output normalization.** Map `॥` -> `।।` in `vlm_cache.normalize_vlm_line_text`,
       like the whitespace step above, then re-score the VLMs. This changes no metric and
       no tool number, only the VLM rows. It needs the raw VLM cache:
       `app/tests/logs/oct2026_vlm_cache` is no longer on disk, so a backup or new
       requests would be needed.
     - **Ground-truth normalization.** Change the ground-truth convention itself. This is
       not possible now: every recipe so far was trained and scored on `।।`, so future
       recipes would no longer be comparable with past ones. It would also reverse the
       2026-09-26 convention (`।।`, never `॥`) that the OCR training labels follow.
   - Details: `experiments/craft_recipe_iterations/expA/SPACES_RERUN.md`, caveat 3.
   - **Resolved 2026-11-14 (user decision), after this run.** The ground truth itself was
     converted to `॥` (and its zero-width joiners removed); the OCR keeps learning `।।`
     through `app/recognition/text_alphabet.py` (`PRODUCTION.md`, "Double danda"). The VLM
     normalization was dropped. Every number in this document and in `results/oct2026*/`
     was scored on the old `।।` ground truth and is not comparable with runs after the
     conversion (Experiment C, `experiments/downstream_ocr/EXPERIMENT_C.md`).
2. `scripts/make_ablation_tables.py` and `scripts/make_figures.py` hard-code the July
   run roots, manuscript ids and depths 0-3. Add an October run set (roots, the five
   manuscripts, layout groups, depth list), keeping July as the default so the published
   July figures and tables still regenerate unchanged.
3. Collect the results bundle, then generate the [Paper outputs](#paper-outputs) from it
   (see [Results archive](#results-archive-change-figures-without-rerunning)). Every number
   in them is read from saved files by the scripts; nothing is typed in by hand.

## Paper outputs

Planned order in the paper: Table 1, then Figure 1 (with Table 2 as its alternative),
then Figure 2 (with Table 3 as its alternative). Each figure's table holds the same
numbers, plus 95% intervals.

### Best VLM

For each manuscript and each experiment, the best VLM is the one with the lowest
TextEdit (upstream `textedit_all_page_avg`, the metric plotted in the figures) over that
experiment's test-page slots, with failed pages scored as empty output. TextEdit matches
lines without using their order or geometry, so it is defined the same way for every
VLM, Sarvam included. The same model is drawn in that manuscript's Page CER panel; if it
is Sarvam, its label carries the asterisk and the caption repeats the
[Sarvam Page CER](#sarvam-page-cer) note. Ties go to the lower Page CER. When OpenAI is
added later, the choice is made again and the figures and tables are regenerated.
Experiment B chooses on its own folds, so its best VLM may differ from Experiment A's
`dvadasha_mahavakyartha_vicara` panel.

### Table 1: VLMs on all five manuscripts

Rows grouped Easy layout and Hard layout, one block per manuscript, one row per VLM
(Claude, Gemini, Sarvam Vision; named with their versions). For each: TextEdit and
Page-CER, each with its 95% interval, the lowest per manuscript and metric in bold.
Sarvam's Page CER carries an asterisk (see below). Scored over Experiment A's test-page
slots, failed pages as empty output; the caption names the failed pages. File:
`tables/oct2026_vlm_results.tex`. Format (user decision 2026-10-28): the layout of the
paper's earlier VLM table (`table*`, caption above, `\resizebox` to the text width, two
decimals), without pooled rows, the relaxed TextEdit column or a failed-pages column;
the bundle still holds the pooled and relaxed values (`table1_vlm_results.*`).

#### Sarvam Page CER

Sarvam Vision returns HTML text with no text-line polygons, so Page CER cannot order its
lines by geometry as it does for the other models. The harness instead reads Sarvam's
lines in the order the HTML emits them (`page_cer_uses_output_order=True` in
`vlm_providers.py`); its layout metrics stay unavailable. No code change is needed. Every
table and figure that shows a Sarvam Page CER marks it with an asterisk and carries this
footnote:

> \* For Sarvam Vision, Page CER is computed by treating the model's emitted HTML
> text-line order as the reading order, as Sarvam does not provide text-line-level
> bounding polygons.

### Figure 1: 3-page fine-tuning, hard layouts

One `figure*`, the Hard layout group only (user decision 2026-10-29; until then two
stacked subfigures, Easy and Hard). The Easy manuscripts stay in Table 1 and Table 2.

- **Panels:** 3 columns, one per hard-layout manuscript (`moderate_layout`,
  `dense_layout`, `circular_layout`). `FIGURE1_GROUP` in `scripts/oct2026_outputs.py`
  names the group.
- **Rows:** Page CER on top, TextEdit below. TextEdit is the upstream
  `textedit_all_page_avg`, as in July.
- **x axis:** 0 to 3 corrected pages; 0 is no fine-tuning.
- **Series:** the four July curves with the July styles and colour-blind-safe palette
  (GNN only, OCR only, both, OCR only with human layout), plus the best VLM drawn as a
  flat level. The level is marked by line style rather than markers, and is labelled in
  each panel with the model's name, because the best model can differ between
  manuscripts.
- **Scales:** the y scale is shared within each metric row.
- **Legend:** one, below the panels.
- **Intervals:** off by default, as in July's main figure; they are in Table 2. The
  bundle holds the 95% interval for every curve point and every best-VLM level, so bands
  on the curves and bars on the levels can be switched on at the rendering stage alone.

File: `figures/oct2026_finetuning_by_layout.tex`.

### Table 2: matches Figure 1

Per manuscript, grouped Easy then Hard; its Hard rows are Figure 1's numbers, and it keeps
the Easy rows that Figure 1 no longer shows. Rows are depths 0-3. Columns are the four
conditions, each with Page CER and TextEdit and their 95% intervals. Each manuscript
gets one more row for its best VLM, naming the model. File:
`tables/oct2026_finetuning_by_layout.tex`.

### Figure 2: extended fine-tuning, `dvadasha_mahavakyartha_vicara`

Same styles, series and best-VLM level as Figure 1. One panel column, Page CER over
TextEdit, at full text width. The x axis is linear in pages from 0 to 24, with ticks at
the evaluated depths 0, 1, 2, 3, 4, 8, 16, 24, so the slope reads in true pages. The
best VLM is chosen on Experiment B's folds. File:
`figures/oct2026_extended_finetuning_dvadasha.tex`.

### Table 3: matches Figure 2

Rows are depths 0, 1, 2, 3, 4, 8, 16, 24. Columns as in Table 2, plus the best-VLM row.
File: `tables/oct2026_extended_finetuning_dvadasha.tex`.

### Figure 4: Page CER, hard layouts over `dvadasha_mahavakyartha_vicara`

Added 2026-10-30 (user decision). One `figure*`, Page CER only, the same series, styles
and best-VLM levels as Figures 1 and 2, with no recipe iterations:

- **Top row:** the three hard-layout manuscripts at 0 to 3 pages (Experiment A, Figure 1's
  numbers), one vertical scale across the row.
- **Bottom row:** one panel, `dvadasha_mahavakyartha_vicara` at 0 to 24 pages on a linear
  axis (Experiment B, Figure 2's numbers, its best VLM chosen on B's folds).
- **Widths:** the bottom panel is `\textwidth-1.8cm` wide (Figure 2's 1.6 cm margin plus
  room for the insets' overhang on the right), and the top row's three panels and two
  0.5 cm gaps add up to exactly that, so the two rows' axes share their left and right
  edges; tick labels carry two decimals in both rows so the y labels line up too (checked
  by measuring the compiled page).
- **x label:** one, under the bottom panel; it serves both rows. The rows are 1.7 cm apart,
  so the bottom panel's title does not read as the top row's axis label.
- **Page insets** (user decisions 2026-10-30): each panel shows one page of its manuscript
  in a framed inset. Landscape pages are cropped to 2:1 and drawn 1.7 x 0.85 cm; the
  portrait Circular Layout page is shown whole and upright, 1.0 x 1.33 cm (3:4, about the
  same area). Pages and crop centres are `THUMBNAIL_PAGES` in `scripts/oct2026_outputs.py`
  (Moderate `233_0006` from its left edge, with its marginal notes; Dense `23`; Circular
  `56`, its four diagrams; `dvadasha` `2148_0004`).
  - **Placement:** each inset takes the first corner, in the order top right, bottom left,
    bottom right, top left (`INSET_CORNERS`), that no curve, best-VLM level (it spans the
    panel) or level label (where it is actually placed) reaches; only a panel with no free
    corner raises the row's y range, 0.05 at a time. With improved recipe 6, three insets
    sit top right and Circular Layout's bottom left, where its curves leave room; the top
    row keeps its own range (0.10 to 0.55).
  - **Overhang:** 0.2 cm beyond the frame sideways, and 0.1 cm up at a top corner; never
    down (the x tick labels) or left of the first column (the y tick labels).
  - **Files:** `write_thumbnails` crops them from `app/input_manuscripts/<ms>/images_resized/`
    at every render (byte-identical each time); the JPEGs are committed in
    `figures/oct2026_thumbnails/`, so the figure renders where the page images are absent.
    The figure reads them from `\octfigdir oct2026_thumbnails/`; `\octfigdir` defaults to
    `figures/` (define it before `\input` to change it) and the paper needs `graphicx`.

File: `figures/oct2026_page_cer_summary.tex`, insets in `figures/oct2026_thumbnails/`.
No table of its own: its numbers are in Tables 2 and 3.

The July figure and table files are not overwritten.

## Experiment B: extended fine-tuning

**Manuscript:** `dvadasha_mahavakyartha_vicara`, 31 pages.

**Folds.** Same procedure as Experiment A (`splits.make_three_folds`, seed 42, 5 folds)
with `train_size=24`. Each fold draws 24 training pages, and the other 7 are its test
set, held fixed across every depth so the curve compares like with like. Test sets
overlap between folds: 35 test-page slots cover 24 distinct pages, and 7 pages are never
tested (`2148_0006`, `2148_0010`, `2148_0013`, `2148_0017`, `2148_0022`, `2148_0025`,
`2148_0038`). Draw order is ladder order. The folds are written to each Experiment B
root's `folds.json`:

| Fold | First 4 ladder pages | Test pages |
| --- | --- | --- |
| fold_1 | `2148_0022`, `2148_0005`, `2148_0002`, `2148_0026` | `2148_0007`, `2148_0008`, `2148_0012`, `2148_0016`, `2148_0021`, `2148_0027`, `2148_0039` |
| fold_2 | `2148_0025`, `2148_0022`, `2148_0042`, `2148_0019` | `2148_0004`, `2148_0005`, `2148_0011`, `2148_0018`, `2148_0023`, `2148_0026`, `2148_0028` |
| fold_3 | `2148_0021`, `2148_0010`, `2148_0028`, `2148_0003` | `2148_0002`, `2148_0007`, `2148_0009`, `2148_0018`, `2148_0020`, `2148_0041`, `2148_0042` |
| fold_4 | `2148_0010`, `2148_0016`, `2148_0022`, `2148_0038` | `2148_0003`, `2148_0011`, `2148_0014`, `2148_0015`, `2148_0021`, `2148_0026`, `2148_0041` |
| fold_5 | `2148_0009`, `2148_0038`, `2148_0003`, `2148_0028` | `2148_0002`, `2148_0007`, `2148_0011`, `2148_0015`, `2148_0019`, `2148_0040`, `2148_0042` |

**Depths.** Evaluated at 0, 1, 2, 3, 4, 8, 16 and 24 pages. The ladder is sequential:
each step adds one page and continues from the previous checkpoint, with history replay,
for both the GNN and the OCR model. So all 24 steps are trained, but only the listed
depths are evaluated, and predicted test layouts are regenerated only at those depths.

**Runs.** The same three as Experiment A, with the same recipe and GPU-allocation rule.
Each run has 16 methods: `annotation_tool_e2e`, `annotation_tool_gt_layout`, and
`annotation_tool_pred_layout_ft_N` plus `annotation_tool_gt_layout_ft_N` for N in 1, 2,
3, 4, 8, 16, 24.

| tmux session | Output root | Flag |
| --- | --- | --- |
| `oct2026_ext24_joint` | `app/tests/logs/oct2026_ext24_joint_5fold` | none |
| `oct2026_ext24_gnn_only` | `app/tests/logs/oct2026_ext24_gnn_only_5fold` | `--no-ocr-finetuning` |
| `oct2026_ext24_ocr_only` | `app/tests/logs/oct2026_ext24_ocr_only_5fold` | `--no-gnn-finetuning` |

**VLMs.** No new requests. The cached Gemini, Claude and Sarvam answers (and OpenAI's,
later) are scored on these folds by the Experiment A step 3.1 command, pointed at
`oct2026_ext24_joint_5fold` with only the `dvadasha_mahavakyartha_vicara` manuscript root
and `--train-size 24`, so it reuses that root's `folds.json`. Two dependencies:

- `--train-size` does not exist yet; it is harness change 1 below, so this scoring runs
  only after that change.
- Passing one manuscript to a cache that holds five is fine (checked in the code,
  2026-10-25). `vlm_cache.validate_vlm_cache` looks only at
  `<cache>/<manuscript_id>/<method_id>/`, and requires that directory's page set to equal
  the manuscript's current 31 pages. `materialize_cached_fold` then copies only the fold's
  test pages. The other manuscripts' cache directories are never read. Not yet exercised
  by a run, so the first Experiment B scoring confirms it.

**Harness changes needed** (experiment code only; defaults keep Experiment A and July
unchanged; unit tests added for each):

1. A `--train-size` option on `run-methods`, threaded through every
   `_load_or_create_run_folds` call in `runners.py` to `load_or_create_folds_json`
   (`splits.py` already takes `train_size`). Default 3.
2. Method ids for depths 4, 8, 16 and 24 (`pred_layout` and `gt_layout`). Every table
   keyed by method id must gain them: the `MethodSpec` registry in `runners.py`; in
   `reporting.py`, `METHOD_ORDER`, `METHOD_LABELS`, `FIGURE_METHOD_LABELS`,
   `EFFORT_LEVELS` (and so `EFFORT_LEVEL_COLORS`, which is indexed by level) and
   `ANNOTATION_GAIN_METHOD_PAIRS`. *Revised 2026-10-25, before implementing:* the
   default method lists in `cli.py` and `run_local_gt_layout_experiment` are **not**
   extended. A default run uses 3-page folds, so a 24-page default method would fail,
   which would break the "defaults unchanged" rule. The annotation-gains table also skips
   depths a run has no rows for, so 3-page reports gain no empty rows. The OCR and GNN ladders themselves need no change:
   both train any number of steps, keep a checkpoint for every step, and regenerate
   predicted test layouts only at the requested depths.
3. A depth list in the figure and table scripts, as part of the October run set.

**Compute and disk.** Each fold trains 24 sequential steps instead of Experiment A's 3,
for one manuscript. Estimate the time per step from Experiment A's logs before
launching. OCR checkpoints are about 215 MB per step, so about 26 GB per run that
fine-tunes OCR (5 folds x 24 steps). GNN checkpoints are about 53 MB per step, about
6 GB per run that fine-tunes the GNN. Both fit on `/mnt/ssd`.

**Checks.** The same as Experiment A's checks 1-4, within each Experiment B run. Its
1-3 page numbers are not expected to match Experiment A's `dvadasha_mahavakyartha_vicara`
panel, because the test sets differ.

## Results archive: change figures without rerunning

Running the experiments and drawing the paper outputs are separate stages. After the runs
finish, every figure and table can be redrawn from saved files in seconds, with no GPU,
no checkpoint and no API call.

**Stage 1: run outputs, kept as written.** Nothing under these roots is deleted after the
run:

| What | Where |
| --- | --- |
| Folds | `<root>/<manuscript>/folds.json` |
| Every prediction, per fold and method | `<root>/<manuscript>/runs/<method>/<fold>/prediction_page_xml/*.xml` |
| Per-page and aggregate metrics | `<root>/<manuscript>/metrics/<method>/{metrics.json,per_page.csv}` |
| Reports (summary, fold and per-page metrics, Tables 1/2 as JSON and CSV) | `<root>/report/`, `<root>/<manuscript>/report/` |
| Environment, commit, checkpoint hashes | `<root>/<manuscript>/reproducibility.json` |
| VLM raw responses, requests, attempts and adapted PAGE-XML | `app/tests/logs/oct2026_vlm_cache/` |
| Launch logs | `app/tests/logs/_launch/oct2026_*.log` |

Because predictions are kept, metrics can also be recomputed (for example, the
Devanāgarī-relaxed TextEdit with `cli refresh-textedit`) without retraining.

**Stage 2: a frozen results bundle.** One collection script,
`scripts/collect_oct2026_results.py` (to be written), reads Stage 1 and writes
`experiments/downstream_ocr/results/oct2026/`:

- `figure1_finetuning_by_layout.{json,csv}`, `figure2_extended_dvadasha.{json,csv}` and
  `table1_vlm_results.{json,csv}`: one row per manuscript x condition x depth x metric,
  with the point value, the 95% interval, the number of test-page slots and of unique
  pages, and failure counts.
- `best_vlm.json`: the chosen model per manuscript and experiment, with every
  candidate's TextEdit and Page CER, so the choice can be audited.
- `manifest.json`: the source path and SHA-256 of every Stage 1 file read, the git
  commit, and the time of collection.

**Stage 3: rendering.** `make_figures.py` and `make_ablation_tables.py` read only the
bundle. Colours, line styles, panel size, axis ranges, tick positions, legend placement,
captions and table formatting can all change by re-running Stage 3 alone. A change that
alters a number (a different metric, depth or best-VLM rule) re-runs Stage 2 from the
kept Stage 1 outputs, which still needs no GPU or API.

**Where the results live.** `app/tests/logs/` and almost all of `experiments/` are not
under version control, so Stage 1 exists only on this machine's `/mnt/ssd`. The Stage 2
bundle is small, a few MB of JSON and CSV, so it goes under version control: once the
runs finish and the bundle is collected, `experiments/downstream_ocr/results/oct2026/` is
added to the `.gitignore` allow-list and committed on branch
`circular-layout-attempt-2` (decided 2026-10-25), together with this specification,
`OCTOBER_2026_RUN.md`, so the results and their specification stay together. Two
things change with them, in the same commit:

- `.gitignore`: re-include `experiments/downstream_ocr/OCTOBER_2026_RUN.md`, and
  re-include `experiments/downstream_ocr/results/`, exclude its contents, then re-include
  `oct2026/`, following the file's existing pattern (git cannot re-include
  a file whose parent directory is excluded). Update the comment above the allow-list,
  which currently says it holds only the metrics code.
- The documents that say `experiments/` is untracked apart from the metrics code
  (`AGENTS.md`, `METRICS.md`) get the results bundle and this specification added to
  that exception.

## Metrics

Unchanged from July (`METRICS.md`): Page CER (micro), upstream TextEdit, Devanāgarī-relaxed
TextEdit, object precision/recall/G-F1 at IoU 0.50 and 0.75, pixel P/R/F1. A page a
provider never returned scores as an empty prediction and keeps its failure status.
Figures plot micro Page CER and upstream TextEdit (`textedit_all_page_avg`), as in
July. Tables and best-VLM choice score failed pages as empty output, over all test-page
slots. 95% bootstrap intervals: 10,000 resamples, seed 42, clustered on
`manuscript_id+page_id`.

## Checks before reading results

1. **The no-fine-tuning rows agree across the three runs.** `annotation_tool_e2e` and
   `annotation_tool_gt_layout` use frozen checkpoints. July agreed to within about 2e-4
   Page CER, not bit-for-bit (GPU nondeterminism). Treat a larger gap as a defect.
2. **GNN-only, human-layout column is flat.** `annotation_tool_gt_layout_ft_1/2/3` must
   equal `annotation_tool_gt_layout` within the same run.
3. **OCR-only, predicted-layout layout metrics are flat** across depths and equal to
   `annotation_tool_e2e`.
4. **Fine-tuned OCR rows differ between runs only by training noise.** July's joint and
   OCR-only human-layout rows differed by up to about 0.005 Page CER. Report the
   "OCR-only with human layout" condition from the OCR-only run specifically.
5. **VLM cache completeness**: every provider has a terminal record for all 77 pages;
   failure counts are listed per provider and manuscript. In July, Claude also failed on
   output the adapter rejects (`TextLine/Coords must contain at least three distinct
   points`, `invalid polygon geometry`), not only on timeouts. The longer timeout does not
   fix those; read the failure reasons before comparing Claude with the others.
6. **July regression**: on the three July manuscripts, the October `annotation_tool_*`
   numbers should be close to July's; expect differences only from the 11 corrected
   pages. A large shift means the shared production code changed behaviour.

## Code

The harness (`experiments/downstream_ocr/`) is untracked apart from the metrics files, so
its state is recorded here:

- `cli.py`, `runners.py`: last modified 2026-08-10 15:53/15:54, before the canonical
  July runs launched (18:49), so the local pipeline is the one July used.
- `gnn_finetuning.py`: moved to `src/gnn_training/gnn_finetuning.py` on 2026-08-14; the
  experiment module re-exports it unchanged.
- `vlm_providers.py`: Gemini and ChatGPT model ids had already been raised before this
  run; Claude was raised to `claude-sonnet-5-5` on 2026-10-24. The matching expected
  model ids in `tests/test_vlm_cache.py` were updated the same day. 77/77 unit tests
  pass.

Production code changed since `38bd627` that the harness imports:
- OCR inference width policy and batch size (2026-09-24). Production now uses
  `batch_max_pad` and batch size 1, which the harness already pinned in July.
- Line-crop median caching (2026-09-24). It computes the same value once per page
  instead of once per line.
- The batch-size fix in OCR training (2026-08-14). The July runs used a single visible
  GPU, so they already ran at the configured batch size.
None of these is expected to change results. Check 6 tests that empirically.

## Deferred: OpenAI

`OPENAI_API_KEY` is rejected (HTTP 401, 2026-10-24), so `openai_e2e` is not acquired.
When a working key is in `app/.env`: run one `prepredict-vlms --provider-id openai` into
`oct2026_vlm_cache` with the step 2 settings, then repeat step 3.1 with
`--method-id openai_e2e`, for Experiment A and for Experiment B. Then re-collect the
results bundle and re-render. Nothing else is rerun. Until then, Table 1 has no ChatGPT row.

## Improved recipe (added 2026-10-26)

Added after the results above were read. It does not change them: the current-recipe
run, its bundle `results/oct2026/` and its outputs stay as they are (commit `1922fe4`).

**Why.** With the current recipe, one corrected page made OCR worse on the two
low-error manuscripts (`mahavakyartha` 0.124 to 0.130 Page CER with human layout, all 5
folds), while it helped the three July manuscripts. An LLM-led investigation,
scored by the experiment's own evaluator (`experiments/ocr_recipe_iterations/iteration_1/`,
README there), found the cause in the OCR fine-tuning step: batch-1 training on one
page's ~10 lines, with no replay at step 1, a checkpoint chosen on those same lines,
and BatchNorm statistics re-estimated from that one page. 11 variants were compared at
1 page on all five manuscripts' folds, the best three at 1-3 pages and on Experiment B's
24-page folds (1-8 pages).

**The recipe.** `improved_recipe_1` = the current recipe with two changes
(`app/recognition/active_learning_recipe.py`, `OCR_RECIPE_REVISIONS`):
`freeze_batchnorm=True` (BatchNorm layers keep the parent checkpoint's statistics during
fine-tuning) and `update_retention=0.75` (each step keeps 75% of its weight change:
parent + 0.75 x (fine-tuned - parent)). It is a named option, selected in the harness by
`run-methods --ocr-recipe improved_recipe_1`. The GUI's default recipe stayed unchanged
until explicitly adopted (user decision 2026-10-26); on 2026-10-28 the user adopted
`improved_recipe_6` (`PRODUCTION.md`, "OCR runtime recipe"), while the harness keeps
applying `--ocr-recipe` to the unchanged base recipe. Unit tests:
`app/tests/test_ocr_recipe_revisions_unit.py`.

**Later recipes (added 2026-10-27).** The same LLM + verifier loop was run five times
more, each time starting from the newest accepted recipe, under a protocol fixed before its
results (`experiments/ocr_recipe_iterations/README.md`): `improved_recipe_2` is
`improved_recipe_1` with 180 training iterations per page step instead of 60;
`improved_recipe_3` is `improved_recipe_2` with learning rate 0.4 instead of 0.2;
`improved_recipe_4` trains 360 iterations, takes the mean of the second half's iterates as
the step's result, and predicts with the parent plus half of the newest update; and
`improved_recipe_5` adds online random affine augmentation of the training lines, replays
every corrected line (the newest page about half the draws), and decodes predictions by
CTC beam search with a character language model of the corrected text; and
`improved_recipe_6` adds a small random grid distortion to each augmented draw and trains
10 iterations per previously corrected line (between 360 and 2880). Each was rerun
through the harness (Experiment A and B joint runs), collected into
`results/oct2026_improved_recipe_<n>/`, and added to Figure 3; Figures 1-2 and Tables 1-3
always show the newest accepted recipe (`improved_recipe_6`). Their results are in the [Run record](#run-record) and in
`experiments/ocr_recipe_iterations/iteration_<n>/`; what each recipe changed, why, and what
it gained, in plain words: `experiments/ocr_recipe_iterations/RECIPES.md`. Full settings:

| Recipe | `freeze_batchnorm` | `update_retention` | `num_iter` | `lr` | step result | served | history replayed | augmentation | decoder |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| `current_recipe` | False | 1.0 | 60 | 0.2 | `best_norm_ED` | the step result | 10 lines | none | greedy |
| `improved_recipe_1` | **True** | **0.75** | 60 | 0.2 | `best_norm_ED` | the step result | 10 lines | none | greedy |
| `improved_recipe_2` | True | 0.75 | **180** | 0.2 | `best_norm_ED` | the step result | 10 lines | none | greedy |
| `improved_recipe_3` | True | 0.75 | 180 | **0.4** | `best_norm_ED` | the step result | 10 lines | none | greedy |
| `improved_recipe_4` | True | 0.75 | **360** | 0.4 | **iterate mean (second half)** | **parent + 50% of the update** | 10 lines | none | greedy |
| `improved_recipe_5` | True | 0.75 | 360 | 0.4 | iterate mean (second half) | parent + 50% of the update | **all (newest page half the draws)** | **random affine** | **character LM beam search** |
| `improved_recipe_6` | True | 0.75 | **10 per history line, 360-2880** | 0.4 | iterate mean (second half) | parent + 50% of the update | all (newest page half the draws) | **random affine + grid warp** | character LM beam search |

Bold marks what each recipe changed. Everything else is the same in all seven (the GUI
runtime recipe: Adadelta, batch size 1, `batch_max_pad` width policy); the code is the source of
truth (`app/recognition/active_learning_recipe.py`, `OCR_RECIPE_REVISIONS`, applied on top
of `app/ocr_active_learning_runtime._runtime_recipe()`).

**Evidence and its limits** (investigation, OCR fine-tuning with human layout):
pooled over all 77 pages the improved recipe lowers Page CER by a further 0.0065, 0.0083
and 0.0073 at 1, 2 and 3 pages (paired page-clustered bootstrap, p < 0.0001 each), never
leaves a manuscript worse than untuned, and keeps its lead on the 24-page folds through 8
pages. Its one loss is `dense_layout` at 1 page (+0.0097 against the current recipe; tied
by 2-3 pages). Two caveats belong with any use of it: two runs of the same recipe differ by
up to 0.004-0.005 Page CER on one manuscript (GPU nondeterminism), and the recipe was
chosen on these same folds. A leave-one-manuscript-out check (choose on four, score the
fifth) picks the same recipe every time and beats the current one on 4 of 5 held-out
manuscripts (not `dense_layout`). Later revisions (`improved_recipe_2`, ...) should be
chosen on data the paper does not report.

**What is rerun.** Only the two joint runs, with everything else identical (folds, GNN
recipe, methods, evaluator): `oct2026_improved_recipe_1_joint_5fold` (Experiment A) and
`oct2026_improved_recipe_1_ext24_joint_5fold` (Experiment B), launched by
`scripts/run_improved_recipe_october.sh`. The figures no longer show the single-model
ablations, so the GNN-only and OCR-only runs are not repeated. Both remaining curves come
from the joint run: predicted layout (`annotation_tool_pred_layout_ft_N`) and human layout
(`annotation_tool_gt_layout_ft_N`, the recogniser fine-tuned with perfect test layout;
the current-recipe bundle took this column from its OCR-only run, which check 4 found
within 0.0038 Page CER of the joint run's). The VLM rows are recipe-independent and are
taken from the current-recipe joint roots; the collector refuses them unless the folds
are identical.

**Presentation (user decisions, 2026-10-26).**

- Table 1: the VLMs on all five manuscripts.
- Figure 1 (two subfigures, depths 0-3; since 2026-10-29 the hard layouts only) and Figure 2 (`dvadasha`, depths 0-24), both with
  the improved recipe. Series: GNN + OCR fine-tuned on predicted layout, OCR fine-tuned
  with perfect layout, and the best VLM. No GNN-only or OCR-only curves.
- Figure 3 (`figures/oct2026_recipe_iteration.tex`): the LLM + verifier iteration, on
  Experiment B's 24-page folds. The joint curve of each recipe (current, improved 1; later
  revisions append to `RECIPE_BUNDLES` in `scripts/oct2026_outputs.py`, each darker than
  the last) and the best VLM. Its vertical axis is broken (decided 2026-10-26, after the
  first render): on one scale the VLM level (0.22 Page CER) put the recipe curves
  (0.065-0.108) in the bottom quarter and their ~0.005 gap at about 2 mm. A thin strip
  above each metric's panel holds the VLM level and its value; the panel below zooms in
  on the curves. `make_figures.py --figure3-axis full` renders the single-scale version.
  Since 2026-10-28 the axis is broken only when the VLM level is far above every panel's
  curves (including it would stretch the panel's range by more than half,
  `_vlm_far_above_curves`); otherwise the level is drawn inside a panel zoomed to 0.01
  (`_zoom_range`), since a strip above the panel would show it above recipes that beat
  it. With Gemini as the best VLM (0.064 Page CER, 0.054 TextEdit) the axis is whole.
  Figures 1 and 2 keep one scale.
- Tables 2, 3 and 4 hold Figures 1, 2 and 3's numbers with 95% intervals.
- Figure 4 (added 2026-10-30): Page CER only, the hard layouts over `dvadasha`; see
  [Figure 4](#figure-4-page-cer-hard-layouts-over-dvadasha_mahavakyartha_vicara). Its numbers are in Tables 2 and 3.
- `moderate_layout` moves from the Easy to the Hard group, in Figure 1 and in Table 1's
  groups; the names Easy and Hard stay. This regrouping was decided after the
  results were read; it replaces the [Layout groups](#layout-groups) table for the paper
  outputs. Easy: `dvadasha_mahavakyartha_vicara`, `mahavakyartha` (human-checked
  layouts). Hard: `moderate_layout`, `dense_layout`, `circular_layout` (human-corrected
  layouts).

**Bundle and rendering.** `collect_oct2026_results.py --recipe improved_recipe_1` writes
`results/oct2026_improved_recipe_1/` with the new grouping and `checks.json` check 1
(untuned rows of the improved joint runs against the current-recipe joint runs; the
recipe does not touch them). `--recipe current_recipe` (the default) still reproduces
`results/oct2026/` byte for byte apart from `manifest.json` (checked 2026-10-26).
`make_figures.py` and `make_ablation_tables.py --run-set oct2026` now default to the
improved bundle and render Figures 1-3 and Tables 1-4.

**Harness and production changes** (all defaults unchanged): `freeze_batchnorm` and
`update_retention` in `OcrActiveLearningRecipe`; `recognition/train.py` keeps BatchNorm in
eval mode when asked; `recognition/active_learning.py` writes `retained_update.pth` and
records the unscaled checkpoint; the GUI runtime passes both fields through. Harness:
`--ocr-recipe` on `run-methods`, the revision recorded in every
`ocr_active_learning_recipe.json`. Harness tests 85/85, app tests
(active-learning backend 32, registry 11, OCR batch size 4, new recipe tests 10) pass.
Equivalence smoke (`app/tests/logs/_smoke_improved1_mahavakyartha_fold1`): `mahavakyartha`
fold_1, 1 page, human layout: 0.1153 Page CER through the harness against 0.1209 and
0.1197 in the investigation's two runs (base 0.1278 in both), within that recipe's
run-to-run noise.

## Run record

| Step | GPU | Started | Finished | Exit / outcome | Notes |
| --- | --- | --- | --- | --- | --- |
| 0 Smoke, local | 2 | 2026-10-24 13:45 | 2026-10-24 13:46 | 0 | `mahavakyartha` fold_1, 1 page |
| 0 Smoke, VLM | none (API) | 2026-10-25 14:13 | 2026-10-25 14:14 | Claude, Sarvam pass; Gemini fails | `mahavakyartha_1page` (`1312_0002`). Claude `end_turn`, 1,910 output tokens; Sarvam `Completed`. Gemini: 4 attempts, all `402 RESOURCE_EXHAUSTED` ("prepayment credits are depleted"): billing, not the request |
| 0 Smoke, local, July 3 | 2 | 2026-10-25 14:17 | 2026-10-25 14:22 | 0 | after the CRAFT-node restore; fold_1, 1 test page, base methods, ft_1. `annotation_tool_e2e` and `annotation_tool_gt_layout` per-page Page CER, TextEdit, relaxed TextEdit and pixel F1 equal July's to 4 decimals on all 3 pages |
| 1 Joint (first attempt) | 2 | 2026-10-25 14:13 | 2026-10-25 14:13 | 1 | missing raw CRAFT nodes, see [Ground truth](#ground-truth) |
| 1 Joint | 2 | 2026-10-25 14:22 | 2026-10-25 18:00 | 0 | early check 6 (joint only), October minus July on the 3 July manuscripts: untuned rows within 0.0011 Page CER; fine-tuned rows within 0.0071 Page CER and 0.0062 TextEdit; pixel F1 within 0.0004 except `circular_layout` ft_3 (-0.0092). No regression beyond training noise. Stacked peak with OCR-only: 42.1 GB (17:58) |
| 1 GNN-only | 2 | 2026-10-25 18:01 | 2026-10-25 20:26 | 0 | started on GPU 2 when joint exited 0, stacked beside OCR-only (`oct2026_stack_a`), see stacking note below |
| 1 OCR-only | 2 | 2026-10-25 15:50 | 2026-10-25 18:26 | 0 | stacked beside joint on GPU 2, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, see stacking note below |
| 2 Gemini e2e | none (API) | 2026-10-28 09:58 | 2026-10-28 10:16 | 0; 76/77 success | blocked on 2026-10-25 (AI Studio prepaid credits depleted, 402 at the smoke; a second key's Free Tier project then gave `429 RESOURCE_EXHAUSTED`, `limit: 0`). Acquired 2026-10-28 with a working key in `app/.env`, after a one-page smoke (`_smoke_oct2026_vlm/cache_gemini_2026-10-28`: success, 1,400 output tokens, complete JSON), in session `oct2026_vlm_gemini` with the step 2 settings. One failure: `moderate_layout` `233_0016`, `json_schema_error` on all 4 attempts (polygons written as flat 4-number lists), scored as empty output. The Gemini call sets no output-token cap (Claude's and ChatGPT's is 16,384); the largest answer, 19,312 output tokens (`moderate_layout` `233_0013`), parsed completely |
| 2 Claude e2e | none (API) | 2026-10-25 14:18 | 2026-10-25 14:26 | 0; 77/77 success | every success `end_turn`; max 6,343 output tokens (`dense_layout` 22). One adapter rejection on `dense_layout` 28, attempt 1 (`TextLine/Coords must contain at least three distinct points`), succeeded on retry |
| 2 Sarvam e2e | none (API) | 2026-10-25 14:18 | 2026-10-25 14:27 | 0; 76/77 success | `dense_layout` 10: `html_parse_error` on all 4 attempts, as in July; scored as empty output |
| 3 Scoring, A | none (CPU) | 2026-10-25 18:01 | 2026-10-25 18:02 | 0 | `claude_e2e`, `sarvam_e2e` into `oct2026_joint_5fold`; Gemini not included (no cache). `reproducibility.training_run.json` kept; the rewritten manifest differs only in `created_at_utc` |
| A checks 1-5 | none | 2026-10-25 20:35 | | all pass | 1: max spread 0.00024 Page CER (`circular_layout` gt_layout); 2: 5/5 flat; 3: 15/15 flat; 4: max 0.0038; 5: Claude 77/77, Sarvam 76/77 (`dense_layout` 10) |
| B harness patch | none | 2026-10-25 20:27 | 2026-10-25 20:27 | applied; 85/85 tests | hashes `_launch/oct2026_harness_sha256_experimentB.txt`; only cli.py, reporting.py, runners.py, splits.py changed |
| B Joint, 24 pages | 2 | 2026-10-25 20:27 | 2026-10-25 22:52 | 0 | stacked with B OCR-only; `folds.json` `train_size` 24, folds match the table above |
| B GNN-only, 24 pages | 2 | 2026-10-25 22:53 | 2026-10-26 00:43 | 0 | started when B joint exited 0, stacked with nothing (B OCR-only had finished) |
| B OCR-only, 24 pages | 2 | 2026-10-25 20:31 | 2026-10-25 21:35 | 0 | stacked with B joint |
| B Scoring | none (CPU) | 2026-10-26 00:44 | 2026-10-26 00:44 | 0 | `claude_e2e`, `sarvam_e2e` into `oct2026_ext24_joint_5fold` with `--train-size 24`; per-manuscript cache validation confirmed by this run |
| Results bundle collected | none | 2026-10-26 00:44 | 2026-10-26 00:44 | 0 | `results/oct2026/`, 820 KB, 293 source files hashed in `manifest.json`. `checks.json`: A checks 1-4 all pass (max spreads 0.00024 and 0.0038); B checks 1-4 all pass (0.00003, 0.0010); check 5 as above; check 6 max abs Page CER change vs July 0.0071 (joint), 0.0046 (OCR-only), 0.0094 (GNN-only), i.e. training noise. Best VLM (TextEdit): A: Claude on dvadasha, dense, circular; Sarvam on moderate, mahavakyartha. B: Claude |
| Results bundle committed | none | 2026-10-26 | 2026-10-26 14:34 | committed | `1922fe4`, by the user (the `claude` account has no git identity), with this specification; on `circular-layout-attempt-2` and `ISCLS`; not pushed; `.gitignore`, `AGENTS.md`, `METRICS.md` updated. Further work is on `ISCLS` |
| Paper outputs | none | 2026-10-26 | 2026-10-26 | written | `figures/oct2026_finetuning_by_layout.tex`, `figures/oct2026_extended_finetuning_dvadasha.tex`, `tables/oct2026_vlm_results.tex`, `tables/oct2026_finetuning_by_layout.tex`, `tables/oct2026_extended_finetuning_dvadasha.tex`; compiled and checked at a 12.2 cm text width. Without Gemini and OpenAI; re-render after they are added |
| OpenAI e2e | none (API) | | | | deferred |
| Checkpoint cleanup | none | 2026-10-26 14:40 | 2026-10-26 14:41 | 232.5 GB freed | all 1,440 `.pth`/`.pt` files under the six `oct2026_*` roots and the three July `ft_*` roots (user-approved), list in `_launch/oct2026_checkpoint_cleanup_*.txt`; predictions, metrics, reports kept. Re-predicting a deleted run needs retraining |
| Improved recipe, A joint | 0 | 2026-10-26 14:44 | 2026-10-26 19:24 | 0 | `oct2026_improved_recipe_1_joint_5fold`, `--ocr-recipe improved_recipe_1`; stacked with the B joint rerun on GPU 0, which other users' jobs also shared, see [Improved recipe](#improved-recipe-added-2026-10-26). Untuned rows equal the current-recipe run's within 0.00024 Page CER (check 1). Improved minus current, joint runs, pooled over all 77 pages (paired page-clustered bootstrap, p < 0.0001 each), Page CER at 1, 2, 3 pages: predicted layout -0.0061, -0.0064, -0.0055; perfect layout -0.0065, -0.0079, -0.0073. 29 of 30 manuscript x depth x layout cells favour the improved recipe; the exception is `dense_layout`, 3 pages, predicted layout (+0.0018, within noise). `mahavakyartha` at 1 page: +0.0066 from untuned with the current recipe, -0.0034 with the improved one (predicted layout); +0.0053 and -0.0066 with perfect layout |
| Improved recipe, B joint | 0 | 2026-10-26 14:48 | 2026-10-26 18:33 | 0 | `oct2026_improved_recipe_1_ext24_joint_5fold`, `--train-size 24`. Untuned rows equal the current-recipe run's within 0.00003 Page CER (check 1). Improved minus current, joint run, predicted layout, Page CER at 1, 2, 3, 4, 8, 16, 24 pages: -0.0054, -0.0063, -0.0068, -0.0050, -0.0052, -0.0055, -0.0044 (paired page-clustered bootstrap, p = 0.010, 0.001, 0.0003, 0.004, 0.0006, <0.0001, 0.0001); perfect layout the same within 0.0007. At 24 pages: 0.0648 against 0.0692. Best VLM unchanged (Claude, 0.218). A single-manuscript gap of ~0.005 is near the run-to-run noise measured in the investigation (0.004-0.005); its sign is the same at all 7 depths |
| Improved recipe bundle and outputs | none | 2026-10-26 19:25 | 2026-10-26 19:40 | written | collected and rendered by `oct2026_improved_orchestrate` (log `_launch/improved_recipe_orchestrate.log`), then Figure 3 (broken axis) and Table 4 (best-VLM row as two lines) re-rendered by hand after inspection. `results/oct2026_improved_recipe_1/`; outputs `figures/oct2026_{finetuning_by_layout,extended_finetuning_dvadasha,recipe_iteration}.tex`, `tables/oct2026_{vlm_results,finetuning_by_layout,extended_finetuning_dvadasha,recipe_iteration}.tex`; all compiled together at a 12.2 cm text width (`figures/oct2026_preview_all_outputs.pdf`). Remaining LaTeX warnings: Figure 1/2 legend 4 pt wide and Table 2 11 pt tall at that test width. Best VLMs unchanged (Claude: dvadasha, dense, circular; Sarvam: moderate, mahavakyartha; B: Claude). Without Gemini and OpenAI |
| Improved recipe 2 (iteration 2), A joint | 0 | 2026-10-27 01:54 | 2026-10-27 06:39 | 0 | `oct2026_improved_recipe_2_joint_5fold`, `--ocr-recipe improved_recipe_2` (= recipe 1 with `num_iter=180`), chosen by `experiments/ocr_recipe_iterations/iteration_2/` under the protocol in `experiments/ocr_recipe_iterations/README.md`; GPU 0 alone. Untuned rows equal recipe 1 runs' within 0.00016 (check 1). Recipe 2 minus recipe 1, all five pooled, Page CER at 1, 2, 3 pages: predicted layout -0.0056, -0.0086, -0.0075; perfect layout -0.0066, -0.0097, -0.0089 (all 95% intervals below 0) |
| Improved recipe 2, B joint | 1 | 2026-10-27 01:58 | 2026-10-27 05:56 | 0 | `oct2026_improved_recipe_2_ext24_joint_5fold`; GPU 1 alone. Recipe 2 minus recipe 1, joint, predicted layout, Page CER at 1, 2, 3, 4, 8, 16, 24 pages: -0.0017, -0.0037, -0.0038, -0.0020, -0.0044, -0.0010, -0.0021 (p = 0.11, 0.004, 0.002, 0.08, <0.001, 0.15, 0.06; lower at every depth, single run). At 24 pages 0.0627, against 0.0648 (recipe 1) and 0.0692 (current) |
| Improved recipe 2 bundle and outputs | none | 2026-10-27 06:40 | 2026-10-27 06:40 | written | `results/oct2026_improved_recipe_2/` collected and all 7 outputs rendered by `oct2026_improved2_orchestrate`; Figure 3 with three recipes checked visually; superseded as the newest by recipe 3 once its bundle is collected |
| Improved recipe 3 (iteration 3), A joint | 2 | 2026-10-27 06:38 | 2026-10-27 10:09 | 0 | `oct2026_improved_recipe_3_joint_5fold`, `--ocr-recipe improved_recipe_3` (= recipe 2 with `lr=0.4`), chosen by `experiments/ocr_recipe_iterations/iteration_3/`. Untuned rows equal recipe 2 runs' within 0.00024 (check 1). Recipe 3 minus recipe 2, all five pooled, Page CER at 1, 2, 3 pages: predicted layout -0.0059, -0.0070, -0.0059; perfect layout -0.0063, -0.0065, -0.0064 (all 95% intervals below 0). Largest gains on the harder manuscripts (`moderate_layout` up to -0.021); `mahavakyartha`, the lowest-error one, is slightly behind recipe 2 at 1-2 pages (+0.003 to +0.005, near run-to-run noise) though still better than untuned |
| Improved recipe 3, B joint | 1 | 2026-10-27 06:42 | 2026-10-27 09:56 | 0 | `oct2026_improved_recipe_3_ext24_joint_5fold`. Recipe 3 minus recipe 2, joint, predicted layout, Page CER at 1, 2, 3, 4, 8, 16, 24 pages: -0.0038, -0.0051, -0.0028, -0.0038, -0.0014, -0.0032, -0.0012. Figure 3's four curves are ordered at every depth; at 24 pages 0.0692 (current), 0.0648, 0.0627, 0.0616 (recipe 3) |
| Improved recipe 3 bundle and outputs | none | 2026-10-27 10:09 | 2026-10-27 10:09 | written | `results/oct2026_improved_recipe_3/` collected and all 7 outputs rendered by `oct2026_improved3_orchestrate`: Figures 1-2 and Tables 1-3 from recipe 3, Figure 3 and Table 4 with all four recipes (checked visually). Committed by the user in `30b7150` |
| Improved recipe 4 (iteration 4), A joint | 0 | 2026-10-27 16:57 | 2026-10-27 23:24 | 0 | `oct2026_improved_recipe_4_joint_5fold`, `--ocr-recipe improved_recipe_4` (= recipe 3 with 360 iterations, the mean of the second half's iterates as the step result, predictions from parent + 50% of the newest update), chosen by `experiments/ocr_recipe_iterations/iteration_4/`; stacked with B joint on GPU 0 (GPU 1 ran iteration 5's search, GPU 2 was another user's). Recipe 4 minus recipe 3, Page CER at 1, 2, 3 pages, perfect layout: `dvadasha` -0.0045, -0.0026, -0.0033; `mahavakyartha` -0.0083, -0.0075, -0.0027; `dense_layout` -0.0058, -0.0071, -0.0084; `circular_layout` -0.0037, -0.0067, -0.0052; `moderate_layout` +0.0161, -0.0004, -0.0050 (the served half-update's known cost at 1 page on the most out-of-domain manuscript; iteration 4's guard measured +0.011) |
| Improved recipe 4, B joint | 0 | 2026-10-27 17:01 | 2026-10-27 23:34 | 0 | `oct2026_improved_recipe_4_ext24_joint_5fold`. Recipe 4 minus recipe 3, Page CER at 1, 2, 3, 4, 8, 16, 24 pages: predicted layout -0.0052, -0.0031, -0.0031, -0.0022, -0.0023, -0.0016, -0.0016; perfect layout -0.0051, -0.0032, -0.0034, -0.0020, -0.0025, -0.0018, -0.0017. Figure 3's five curves are ordered at every depth; perfect layout at 24 pages 0.0685 (current), 0.0644, 0.0619, 0.0607, 0.0591 (recipe 4) |
| Improved recipe 4 bundle and outputs | none | 2026-10-27 23:34 | 2026-10-27 23:34 | written | `results/oct2026_improved_recipe_4/` collected and all 7 outputs rendered by `oct2026_improved4_orchestrate` (log `_launch/improved_recipe_4_orchestrate.log`); superseded as the newest by recipe 5 once its bundle is collected |
| Improved recipe 5 equivalence smoke | 0 | 2026-10-27 23:37 | 2026-10-27 23:40 | 0 | `_smoke_improved5_dvadasha_ext24_fold1` (fold 1, `--no-gnn-finetuning`): Page CER 0.0968 untuned, 0.0731 at 1 page and 0.0697 at 2 against `run.py`'s three seeds 0.0711-0.0734 and 0.0676-0.0747; every step replayed all history lines, augmented online, skipped the validation pass, averaged 36 iterates and predicted with the served half-update and the `char_lm_beam` decoder |
| Improved recipe 5 (iteration 5), A joint | 0 | 2026-10-27 23:41 | 2026-10-28 04:26 | 0 | `oct2026_improved_recipe_5_joint_5fold`, `--ocr-recipe improved_recipe_5` (= recipe 4 with online random affine augmentation, every corrected line replayed with the newest page about half the draws, no validation pass, and CTC beam-search decoding with a character language model of the corrected text), chosen by `experiments/ocr_recipe_iterations/iteration_5/`; stacked with B joint on GPU 0 as for recipe 4 (GPU 1 runs iteration 6's search, GPU 2 is another user's) |
| Improved recipe 5, B joint | 0 | 2026-10-27 23:45 | 2026-10-28 03:45 | 0 | `oct2026_improved_recipe_5_ext24_joint_5fold` |
| Improved recipe 5 bundle and outputs | none | 2026-10-28 04:26 | 2026-10-28 04:26 | written | `results/oct2026_improved_recipe_5/` collected and all 7 outputs rendered by `oct2026_improved5_orchestrate` (log `_launch/improved_recipe_5_orchestrate.log`). Against recipe 4, Figure 3's folds, Page CER at 1, 2, 3, 4, 8, 16, 24 pages, predicted layout: 0.0804, 0.0773, 0.0744, 0.0685, 0.0595, 0.0547, 0.0509 (-0.0064, -0.0051, -0.0057, -0.0074, -0.0107, -0.0096, -0.0091); perfect layout 0.0796, 0.0764, 0.0732, 0.0678, 0.0591, 0.0539, 0.0501 (-0.0063 .. -0.0104). Experiment A lower at every manuscript and depth, `moderate_layout` at 1 page included (-0.0199 perfect layout, -0.0185 predicted); superseded as the newest by recipe 6 once its bundle is collected |
| Improved recipe 6 equivalence smoke | 0 | 2026-10-28 04:29 | 2026-10-28 04:32 | 0 | `_smoke_improved6_dvadasha_ext24_fold1` (fold 1, `--no-gnn-finetuning`): Page CER 0.0968 untuned, 0.0676 at 1 page (`run.py`'s seed 1111: the same 0.06760) and 0.0658 at 2 (its three seeds 0.0657-0.0667); the steps trained 360 iterations (12 history lines at step 2, below the 360 floor) with `online_augmentation: random_affine_warp` |
| Improved recipe 6 (iteration 6), A joint | 0 | 2026-10-28 04:34 | 2026-10-28 08:45 | 0 | `oct2026_improved_recipe_6_joint_5fold`, `--ocr-recipe improved_recipe_6` (= recipe 5 with a random grid distortion after each augmented draw's affine, and 10 iterations per previously corrected line, between 360 and 2880), chosen by `experiments/ocr_recipe_iterations/iteration_6/`; stacked with B joint on GPU 0 (GPU 1 ran iteration 7's search, GPU 2 was another user's). Recipe 6 minus recipe 5, all five pooled, Page CER at 1, 2, 3 pages: predicted layout -0.0030, -0.0015, -0.0009; perfect layout -0.0029, -0.0019, -0.0019. With perfect layout lower at every depth on four manuscripts; `mahavakyartha` +0.0014 at 2 pages (predicted layout up to +0.0036), within run-to-run noise |
| Improved recipe 6, B joint | 0 | 2026-10-28 04:38 | 2026-10-28 10:11 | 0 | `oct2026_improved_recipe_6_ext24_joint_5fold`. Recipe 6 minus recipe 5, Page CER at 1, 2, 3, 4, 8, 16, 24 pages: predicted layout -0.0016, -0.0017, -0.0019, -0.0003, -0.0011, -0.0024, -0.0012; perfect layout -0.0023, -0.0017, -0.0019, -0.0002, -0.0012, -0.0024, -0.0010. Lower at every depth, so recipe 6 stays in Figure 3 (the user's criterion, 2026-10-28). At 24 pages 0.0496 predicted layout, 0.0491 perfect (recipe 5: 0.0509, 0.0501) |
| Improved recipe 6 bundle and outputs | none | 2026-10-28 10:11 | 2026-10-28 10:11 | written | `results/oct2026_improved_recipe_6/` collected and all 7 outputs rendered by `oct2026_improved6_orchestrate` (log `_launch/improved_recipe_6_orchestrate.log`); Figure 3 with seven recipes checked visually. The recipe iterations end here (user decision 2026-10-28): iteration 7's `improved_recipe_7` is accepted by the search but left for later, with no paper runs |
| Gemini scoring, A and B | none (CPU) | 2026-10-28 10:18 | 2026-10-28 10:20 | 0 | `gemini_e2e`, `claude_e2e`, `sarvam_e2e` into `oct2026_joint_5fold` and, with `--train-size 24`, `oct2026_ext24_joint_5fold`: the commands of step 3.1 and the B scoring (log `_launch/oct2026_score_gemini.log`) |
| Gemini bundles and outputs | none | 2026-10-28 10:21 | 2026-10-28 10:30 | written | every bundle (`current_recipe`, `improved_recipe_1`-`6`) re-collected: each gained only its `gemini_e2e` rows (30 in Figure 1's file, 6 in Figure 2's, 24 in Table 1's) and no other value changed. Gemini (`gemini-4-argon`) is now the best VLM for every manuscript in both experiments; all five pooled, Page CER / TextEdit: Gemini 0.182 / 0.117, Claude 0.310 / 0.240, Sarvam 0.342 / 0.239; B (`dvadasha`): Gemini 0.116 / 0.054. Figure 3's axis is now broken only when the VLM level is far above every panel's curves (see [Paper outputs](#paper-outputs)); Gemini's is not, so each panel has one zoomed scale with the VLM level inside it, and recipes 5 and 6 fall below Gemini's TextEdit from 8 pages on (0.051 against 0.054). Checked visually; preview recompiled (`figures/oct2026_preview_all_outputs.pdf`) |
| VLM whitespace normalization, re-scoring and outputs | none (CPU) | 2026-10-28 12:15 | 2026-10-28 12:25 | 0 | VLM transcriptions scored with the whitespace inside each line removed (see step 3.1; user decision after the metric investigation of 2026-10-28). `gemini_e2e`, `claude_e2e`, `sarvam_e2e` re-scored into both joint roots (log `_launch/oct2026_score_vlm_nospace.log`), every bundle re-collected: only the three VLMs' Page CER rows changed (15 in Figure 1's file, 3 in Figure 2's, 24 in Table 1's per bundle). All five pooled, Page CER: Gemini 0.182 -> 0.138, Claude 0.310 -> 0.263, Sarvam 0.342 -> 0.303 (TextEdit unchanged: 0.117, 0.240, 0.239); B (`dvadasha`): Gemini 0.116 -> 0.064. Gemini stays the best VLM everywhere (chosen by TextEdit). Figure 3: recipes 5 and 6 fall below Gemini's Page CER between 4 and 8 pages (0.068 and 0.059 against 0.064), as on TextEdit. Table 1 reformatted the same day to the paper's earlier VLM table (TextEdit and Page-CER only, no pooled rows, failed pages named in the caption). All 7 outputs re-rendered, checked visually, preview recompiled |
| Figure 1, hard layouts only | none | 2026-10-29 | 2026-10-29 | written | user decision: Figure 1 drops the Easy subfigure and shows the three hard-layout manuscripts in one grid (`FIGURE1_GROUP`); caption rewritten for one group, Table 2's caption says its Hard rows are Figure 1's numbers. No bundle change; the other outputs re-render byte-identical. Checked visually, preview recompiled |
| Figure 4, Page CER summary | none | 2026-10-30 | 2026-10-30 | written | user decision: a new figure, Page CER only, the three hard layouts (0-3 pages) above `dvadasha` (0-24 pages), the bottom panel exactly as wide as the top row (see [Figure 4](#figure-4-page-cer-hard-layouts-over-dvadasha_mahavakyartha_vicara)). The user's proposed caption said the hard layouts match Gemini with 3 pages; on Circular Layout the predicted-layout curve does not (0.442 against 0.341), so the caption states each manuscript's finding from the bundle. Other outputs re-render byte-identical. Checked visually and by measuring the compiled page's axis edges; preview recompiled |
| Figure 4: one x label, page insets | none | 2026-10-30 | 2026-10-30 | written | user decision: one x label (under the bottom panel), and a crop of one page of each manuscript at each panel's top-right corner, overhanging the frame (see [Figure 4](#figure-4-page-cer-hard-layouts-over-dvadasha_mahavakyartha_vicara)). Fixed on the way: `axis_range` rounded (0.59 + 0.01) / 0.05 = 12.000000000000002 up to 13, so raising a row's top by 0.05 raised it by 0.10; no earlier output was affected (all re-render byte-identical). Edges re-measured on the compiled page; preview recompiled |
| Figure 4: bigger insets, Circular upright | none | 2026-10-30 | 2026-10-30 | written | user decision: insets about 20% bigger (1.7 x 0.85 cm) and the portrait Circular Layout page shown whole and upright (1.0 x 1.33 cm). A tall inset at Circular's top right would have needed the top row's range raised to about 0.70, so each inset now takes the first free corner (`INSET_CORNERS`); Circular's is bottom left and the row is back to 0.10-0.55. Checked visually for overlaps; other outputs byte-identical; preview recompiled |

**GPU note (2026-10-25).** At launch only GPU 2 was free: GPUs 0 and 1 were at 100% with
another project's 600-epoch training (`w4c25_pollution`, running since 2026-10-23/24).
GPU 2's memory, sampled every 5 s (`_launch/oct2026_gpu2_memory.log`), showed the joint
run at 1-2 GB most of the time with brief spikes to 18 GB and 34 GB of 48 GB in its first
OCR fine-tuning step. Two stacked runs spiking together would exceed the card, so the
runs were not stacked (allocation rule 2). OCR-only, then GNN-only, wait in
`oct2026_queue_a` (`scripts/oct2026_gpu_queue.sh`), which starts each on the first GPU
that has no compute process except the MPS server, < 1000 MiB and < 5% utilisation on 3
checks 60 s apart: GPU 2 after joint finishes, or GPU 0/1 if they free up first.

**Stacking (user decision, 2026-10-25 15:45).** Over the joint run's first 80 minutes
GPU 2 averaged 49% utilisation and about 2 GB, with brief peaks to 35.3 GB and one
30-minute stretch at about 18 GB. Running one run at a time left half the card idle.
The user chose to stack runs two to a card, accepting the risk that coinciding peaks
exceed 48 GB. `oct2026_queue_a` was stopped before it had launched anything. OCR-only was
started by hand on GPU 2 beside joint. `oct2026_stack_a` (`_launch/oct2026_stack_a.running.sh`)
starts GNN-only on GPU 2 once joint exits 0, unless a run log shows a CUDA out-of-memory
error. The orchestrator was restarted, still waiting on joint, with Experiment B stacked
the same way: B joint and B OCR-only together, then B GNN-only after B joint. Every
stacked run sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which changes how
PyTorch caches GPU memory, not what it computes. Fallback on any out-of-memory crash:
relaunch that run and go back to one run per card. Per-process memory:
`_launch/oct2026_gpu2_memory_by_process.log`.

**Harness freeze.** `runners.py` imports `reporting.py` lazily when it writes the
report, so the Experiment B harness changes are made and tested in a scratch copy and
applied only after all three Experiment A runs have finished. Experiment A's harness
hashes are in `_launch/oct2026_harness_sha256_experimentA.txt`. The patch is ready
(2026-10-25): `_launch/oct2026_expB_harness.patch` (cli.py, runners.py, reporting.py,
splits.py, new tests/test_extended_finetuning.py). It adds `--train-size` to every
subcommand that writes folds, refuses an existing `folds.json` drawn with another
train size, registers the 8 extended method ids, and extends the reporting tables
(new effort levels 8-15 come after July's 0-7, so July's levels and colours are kept).
Verified in the scratch copy: 85/85 unit tests pass, including one that reproduces the
Experiment B fold table above. Regenerating the July joint root's three per-manuscript
reports and its combined report with the old and the patched code gives identical files
apart from output paths and the "Generated at" timestamp. With a single
`--manuscript-root`, `run-methods` writes straight into the output root, so Experiment
B's files are `<root>/folds.json`, `<root>/metrics/...` and so on, with no
`<manuscript>/` level.

**Tooling written 2026-10-25** (all under `experiments/downstream_ocr/scripts/`):

- `run_ablations_october_ext24.sh`: the Experiment B launcher (one manuscript, 16 methods,
  `--train-size 24`).
- `oct2026_orchestrate.sh`, running in tmux session `oct2026_orchestrate` (log
  `_launch/oct2026_orchestrate.log`). When joint finishes with exit 0, it runs step 3.1:
  every VLM whose cache has all 77 pages, scored CPU-only into the joint root. When all
  three A runs exit 0, it applies the B patch, runs the unit tests, and queues the three
  B runs in `oct2026_queue_b` (same one-run-per-free-GPU rule). When those exit 0, it
  scores the VLMs on B's folds and collects the bundle. It stops at the first failure.
  Since 2026-10-25 15:08 it runs from a read-only frozen copy,
  `_launch/oct2026_orchestrate.running.sh` (same SHA-256, `0a97dcb2…`), because bash
  reads a running script as it goes and an edit could derail it. It was restarted while
  still waiting on joint, so no stage had run. The queue script, both launchers and the
  B patch are read-only for the same reason.
  Scoring rewrites `reproducibility.json`, so each training run's copy is first saved
  as `reproducibility.training_run.json`. Both scoring commands pass the canonical recipe.
- `collect_oct2026_results.py` (Stage 2). It copies per-manuscript values and intervals
  from each run's `report/summary_metrics.json`, and refuses to proceed if they disagree
  with the per-page records. Only the pooled Table 1 rows are computed, with the
  harness's own `_bootstrap_micro_metric`. It also writes `checks.json` with checks 1-6.
  Check 1 uses a tolerance of 3e-4: July's largest spread was 2.38e-4, which this spec
  calls "about 2e-4".
- `oct2026_outputs.py` (Stage 3), called as `make_figures.py --run-set oct2026
  [--intervals] [--vlm-label-side left|right]` and `make_ablation_tables.py --run-set
  oct2026 [--decimals N]`. It reads the bundle only. The default `--run-set july` output
  is byte-identical to the existing July `.tex` files (checked). Rendered and compiled on
  stand-in data (July numbers under the new ids) at a 12.2 cm text width; needs
  `pgfplots, subcaption, multirow, booktabs, graphicx, makecell`.
  Each panel's best-VLM label goes at the first spot that clears every curve: the
  preferred end of the level, above then below, then the other end. If none is clear,
  the row's shared top is raised by 0.05, at most twice, but only while that removes
  collisions. This is purely presentational: no value changes.
