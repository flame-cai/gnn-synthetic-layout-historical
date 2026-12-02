# Fine-Tuning Ablation Runs (joint / GNN-only / OCR-only)

> **Outdated harness (2026-12-02, user decision).** New experiments, recipe screens and
> acceptance decisions run on the method-agnostic benchmark `/mnt/ssd/kartik/manuscript_benchmark`
> (see "Evaluation: manuscript_benchmark" in `AGENTS.md`). This document and its results are
> kept as the historical record; do not start new iterations on this harness.

This document makes the three 5-fold downstream-OCR runs reproducible: what each
one isolates, the exact commands, how they are launched under `tmux` so they
survive an SSH logoff, and the invariants to check before trusting the numbers.

The Annotation-tool pipeline fine-tunes two models on the same 1/2/3 corrected
pages: the **GNN** (binary edge classification producing text-line grouping) and
the **CNN-BiLSTM-CTC OCR** model. These runs separate their contributions.

> **Canonical GNN recipe: `configs/gnn_finetuning_no_deleted_nodes.yaml`.**
> The default `gnn_finetuning.yaml` enables deleted-node supervision, which
> destroys layout quality on pages where the annotator deleted many CRAFT nodes
> (`circle_new` fold_4 ft=1: G-F1 0.577 -> 0.214) and makes the fine-tuning
> curve non-monotonic. Always pass `--gnn-finetuning-config` as shown below.
> Evidence and mechanism: [GNN_SUPERVISION_FINDINGS.md](GNN_SUPERVISION_FINDINGS.md).

## The three conditions

| Run | GNN at depth N | OCR at depth N | CLI flag |
| --- | --- | --- | --- |
| Joint | fold-local fine-tuned checkpoint | fold-local fine-tuned checkpoint | *(none)* |
| GNN-only | fold-local fine-tuned checkpoint | immutable `vadakautuhala.pth` | `--no-ocr-finetuning` |
| OCR-only | immutable pretrained `v2.pt` | fold-local fine-tuned checkpoint | `--no-gnn-finetuning` |

Everything else is identical across the three: same folds, same 8 methods, same
50x graph augmentation, same 20% history replay, same OCR active-learning
recipe, same metrics. The flags are rejected in combination, because "neither
model fine-tuned" is already measured by `annotation_tool_e2e`.

`annotation_tool_e2e` (pretrained GNN + base OCR) and `annotation_tool_gt_layout`
(human-corrected layout + base OCR) are ordinary methods that bypass the ladder
entirely, so they are the `finetune_pages = 0` row and are unaffected by either
flag.

## Prerequisites

Interpreter: **`/home/kartik/.conda/envs/gnn_layout/bin/python`**. Address it by
path, not `conda run -n gnn_layout` — the env lives in another user's home and
does not resolve by name for every account. It matches `requirements.txt`:
Python 3.11.15, torch 2.4.1+cu121, torch_geometric 2.6.1, torch-spline-conv
1.2.2+pt24cu121. PyG must stay pre-2.8; 2.8 drops the `torch-spline-conv` path
that `SplineConvBackbone` needs.

Two packages are listed in `requirements.txt` but were missing from the env and
are imported by the vendored OmniDocBench code, so the CLI cannot even import
without them:

```bash
/home/kartik/.conda/envs/gnn_layout/bin/python -m pip install Levenshtein pylatexenc
```

Data — all three manuscripts must carry corrected graph labels
(`layout_analysis_output/gnn-format`), raw CRAFT inputs (`gnn-dataset`),
`heatmaps/`, `images_resized/`, and `layout_analysis_output/page-xml-format`:

| Manuscript | Pages |
| --- | --- |
| `yajn` | 15 |
| `dense` | 7 |
| `circle_new` | 9 |

Base checkpoints are hard-coded (`runners.py:61-63`) and re-hashed into every
run's `reproducibility.json`:

| Role | Path | SHA-256 (first 16) |
| --- | --- | --- |
| Base OCR | `app/recognition/pretrained_model/vadakautuhala.pth` | `0e2479123f51ce83` |
| Pretrained GNN | `app/pretrained_gnn/v2.pt` | `d13f261a0ac41088` |
| GNN preprocessing | `app/pretrained_gnn/gnn_preprocessing_v2.yaml` | `240397f8b8bd25ad` |
| GNN FT recipe (canonical) | `experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml` | `cd6f71993555b8eb` |
| GNN FT recipe (default, superseded) | `experiments/downstream_ocr/configs/gnn_finetuning.yaml` | `35cc4f64ad5c225b` |
| Augmentation | `src/configs/augment.yaml` | `0e3e5c810a736f73` |

No VLM keys or pre-prediction cache are needed; these runs contain no VLM
methods.

## Folds

`splits.py` defaults: `train_size=3`, `fold_count=5`, `seed=42`, written to
`<output-root>/<manuscript>/folds.json` and reused if already present. Because
the seed and page sets are fixed, all three runs derive identical folds without
copying anything.

These are **not partitioned k-folds**. Each fold draws 3 training pages with
`rng.sample` from one shared `Random(42)` stream and the remaining pages become
the test set, so training sets overlap across folds and pages recur across test
sets — which is why confidence intervals bootstrap over
`(manuscript_id, page_id)` clusters. Fold order is also ladder order: `ft_1`
uses `train_page_ids[0]`, `ft_2` the first two, `ft_3` all three.

## Commands

All commands run from the repo root, `/mnt/ssd/kartik/gnn_layout_ECCV`.

Shared arguments for every run:

```
--manuscript-root app/input_manuscripts/yajn
--manuscript-root app/input_manuscripts/dense
--manuscript-root app/input_manuscripts/circle_new
--method-id annotation_tool_e2e
--method-id annotation_tool_gt_layout
--method-id annotation_tool_pred_layout_ft_1
--method-id annotation_tool_gt_layout_ft_1
--method-id annotation_tool_pred_layout_ft_2
--method-id annotation_tool_gt_layout_ft_2
--method-id annotation_tool_pred_layout_ft_3
--method-id annotation_tool_gt_layout_ft_3
--gnn-finetuning-config experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml
```

The recipe flag is a no-op for the OCR-only run (`--no-gnn-finetuning` never
consults it) but is passed anyway so all three manifests record one recipe.

Joint (both models fine-tuned):

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 \
/home/kartik/.conda/envs/gnn_layout/bin/python -u -m experiments.downstream_ocr.cli run-methods \
  <shared arguments> \
  --output-root app/tests/logs/ft_joint_gnn_ocr_5fold_no_deleted_nodes
```

GNN-only:

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 \
/home/kartik/.conda/envs/gnn_layout/bin/python -u -m experiments.downstream_ocr.cli run-methods \
  <shared arguments> \
  --output-root app/tests/logs/ft_gnn_only_5fold_no_deleted_nodes \
  --no-ocr-finetuning
```

OCR-only:

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=8 \
/home/kartik/.conda/envs/gnn_layout/bin/python -u -m experiments.downstream_ocr.cli run-methods \
  <shared arguments> \
  --output-root app/tests/logs/ft_ocr_only_5fold \
  --no-gnn-finetuning
```

Add `--fold-id fold_1 --max-test-pages 1` for a bounded smoke before committing
GPU hours.

`OMP_NUM_THREADS=8` keeps three concurrent torch processes from each grabbing
all 72 cores. It does not affect results.

## Launching under tmux

`experiments/downstream_ocr/scripts/run_ablations.sh` creates three detached
sessions, one per condition, staggers their starts (0 / 240 / 480 s) so the
CPU-bound augmentation bursts do not collide, and tees each run to a logfile:

```bash
bash experiments/downstream_ocr/scripts/run_ablations.sh
```

| Session | Condition | GPU | Output root | Log |
| --- | --- | --- | --- | --- |
| `ft_joint` | joint | 0 | `ft_joint_gnn_ocr_5fold_no_deleted_nodes` | `_launch/ft_joint.log` |
| `ft_gnn_only` | GNN-only | 1 | `ft_gnn_only_5fold_no_deleted_nodes` | `_launch/ft_gnn_only.log` |
| `ft_ocr_only` | OCR-only | 2 | `ft_ocr_only_5fold` | `_launch/ft_ocr_only.log` |

`scripts/run_ablations_no_deleted_nodes.sh` is retained as the as-run script for
the corrected re-runs of the two GNN conditions; it is equivalent to the
canonical launcher for those two.

Each session prints `STARTED` and `FINISHED exit=<code>` markers and then drops
to an interactive shell, so the pane survives for inspection. The tmux server
daemonizes and keeps running after the launching SSH session ends.

## Monitoring

The logs are world-readable, so any account can follow progress:

```bash
tail -f /mnt/ssd/kartik/gnn_layout_ECCV/app/tests/logs/_launch/ft_joint.log
grep -h "STARTED\|FINISHED" /mnt/ssd/kartik/gnn_layout_ECCV/app/tests/logs/_launch/*.log
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
```

Attaching is different: the sessions belong to whichever account launched them,
and the tmux socket is mode `0700`. If that account is not yours:

```bash
sudo -u <launching-user> tmux ls
sudo -u <launching-user> tmux attach -t ft_joint
```

## Where the reports land

For each output root `<ROOT>`:

```
<ROOT>/report/experiment_report.md                     <- combined, all manuscripts
<ROOT>/report/table_2_annotation_tool_gains.{csv,json} <- the fine-tuning gain table
<ROOT>/report/table_1_off_the_shelf_models.{csv,json}
<ROOT>/report/summary_metrics.{csv,json}, fold_metrics.*, per_page_metrics.csv, figures/
<ROOT>/<manuscript>/report/experiment_report.md        <- per manuscript
<ROOT>/<manuscript>/metrics/<method_id>/{metrics.json,per_page.csv}
<ROOT>/<manuscript>/folds.json
<ROOT>/<manuscript>/reproducibility.json
```

The column of interest is Table 2's `without_gt_layout_*` fields (predicted test
layout, i.e. no layout post-correction) across `finetune_pages` 0-3.

Each run also records its own ablation state, so a report is self-describing:

- `<ROOT>/<manuscript>/metrics/<method>/metrics.json` -> `finetuning_ablation`
- `<ROOT>/<manuscript>/runs/annotation_tool_finetuning_ladder/<fold>/ladder_summary.json`
  -> `finetuning_ablation`, `checkpoint_by_finetune_page_count`,
  `gnn_checkpoint_by_finetune_page_count`
- per-method `ocr_active_learning_recipe.json` -> `gnn_finetuning_condition`,
  `ocr_finetuning_condition`

## Validate before reading results

Two checks that must hold, both cheap:

1. **`annotation_tool_e2e` is identical across all three runs.** It uses frozen
   checkpoints and identical folds, so any drift means something in the shared
   path was perturbed and the comparison is void.
2. **In the GNN-only run, the GT-layout column is flat.** With OCR fine-tuning
   off, `annotation_tool_gt_layout_ft_1/2/3` feed the same human-corrected layout
   through the same base checkpoint as `annotation_tool_gt_layout`, so all four
   rows must be identical.

Compare with:

```bash
for r in ft_joint_gnn_ocr_5fold_no_deleted_nodes ft_gnn_only_5fold_no_deleted_nodes ft_ocr_only_5fold; do
  echo "== $r"
  /home/kartik/.conda/envs/gnn_layout/bin/python - "$r" <<'PY'
import json, sys
from pathlib import Path
root = Path("app/tests/logs") / sys.argv[1]
for manuscript in sorted(p.name for p in root.iterdir() if (p / "metrics").is_dir()):
    for method in ("annotation_tool_e2e", "annotation_tool_gt_layout",
                   "annotation_tool_gt_layout_ft_1", "annotation_tool_gt_layout_ft_2",
                   "annotation_tool_gt_layout_ft_3"):
        path = root / manuscript / "metrics" / method / "metrics.json"
        if path.is_file():
            a = json.loads(path.read_text())["aggregate"]
            print(f"  {manuscript:10s} {method:32s} cer={a['micro_page_cer']:.6f}")
PY
done
```

## Known degeneracies — do not over-read

- **GNN-only run, GT-layout column:** constant by construction (see check 2). It
  is not evidence about fine-tuning; it is the same condition repeated.
- **OCR-only run, predicted-layout column:** all layout metrics (`G-F1`, pixel
  F1) are identical across depths and equal to `annotation_tool_e2e`, because the
  layout never changes. Only text metrics move.
- **OCR-only run, GT-layout column:** reproduces the joint run's GT column, since
  GT-layout rows never touch the GNN.

## Re-running

- `folds.json` is reused when the output root already exists, so re-running
  cannot silently reshuffle splits.
- Graph augmentation is resumable: a matching manifest is reused, but a
  mismatched or partial augmentation directory raises rather than mixing stale
  artifacts. Use a fresh output root after an interrupted run.
- Everything downstream of augmentation (GNN training, layout regeneration, OCR
  training, inference, metrics) is recomputed and overwritten.
- Only the report can be rebuilt standalone:

```bash
/home/kartik/.conda/envs/gnn_layout/bin/python -m experiments.downstream_ocr.cli write-report \
  --output-root app/tests/logs/ft_joint_gnn_ocr_5fold_no_deleted_nodes/yajn
```

## Implementation notes

Both flags live in experiment code only; `app/` is untouched.

- `cli.py` — `--no-gnn-finetuning` / `--no-ocr-finetuning` on `run-methods`,
  threaded to both the single- and multi-manuscript call sites, with a
  parse-time guard rejecting the combination.
- `runners.py:run_local_finetuning_ladder` — `finetune_gnn=False` prepares one
  predicted held-out layout from the pretrained GNN and maps it to every depth;
  when `annotation_tool_e2e` is also in the run, its already-prepared layouts are
  reused, so the OCR-only run performs one layout preparation per fold instead of
  four. `finetune_ocr=False` skips the OCR training loop and pins every depth to
  `BASE_OCR_CHECKPOINT`.

## Gemini comparison levels

Two figures carry the Gemini baselines. Both draw them as flat levels across the
whole x axis, because they are **not fine-tuned** and nothing in the fine-tuning
ladder moves them. They exist to answer "where does a frontier VLM sit relative to
this curve", not to be a further ablation.

| Figure | Shows |
| --- | --- |
| `figures/diminishing_returns_combined_vlm.tex` | all four ablations, plus the two Gemini levels over every test-page slot |
| `figures/pipeline_vs_gemini.tex` | only the two ablations that have a Gemini counterpart, and both Gemini accountings |

| Level | Given to the model | Compare against |
| --- | --- | --- |
| `gemini_e2e` | the page image only | the predicted-layout curves |
| `gemini_layout` | the page image **and** the human ground-truth baselines | `OCR only, perfect layout` |

`gemini_layout` is handed the layout the other methods have to solve, so reading it
against the predicted-layout curves overstates it. Both come straight from
`dataset_release/multi-modal-LLM-outputs/<released_id>/<method>/pages/<page>/prediction.xml`
— acquired once in July 2026, before any fold existed — so nothing here calls a paid API.

### Producing the levels

```bash
/home/kartik/.conda/envs/gnn_layout/bin/python \
  experiments/downstream_ocr/scripts/make_vlm_baseline_metrics.py \
  --output-root app/tests/logs/vlm_gemini_release_5fold

/home/kartik/.conda/envs/gnn_layout/bin/python \
  experiments/downstream_ocr/scripts/make_figures.py \
  --output-dir experiments/downstream_ocr/figures --figure vlm

/home/kartik/.conda/envs/gnn_layout/bin/python \
  experiments/downstream_ocr/scripts/make_figures.py \
  --output-dir experiments/downstream_ocr/figures --figure gemini
```

The first command scores the released predictions with `evaluate_prediction_folder`,
against `app/input_manuscripts/<released_id>/layout_analysis_output/page-xml-format`,
over the fold test sets read from `ft_joint_gnn_ocr_5fold_no_deleted_nodes/<manuscript>/folds.json`
— the same evaluator, ground truth and folds as the three ablation runs, so the levels
and the curves are commensurable. It writes a harness-shaped metrics tree that
`make_figures.py --figure vlm` and `--figure gemini` read; no number is typed into
either figure by hand.

Note the manuscript roots were renamed to the released ids after the ablation runs
were launched: `yajn` -> `moderate_layout`, `dense` -> `dense_layout`,
`circle_new` -> `circular_layout`. The commands in [Commands](#commands) above still
name the old directories. The retained runs keep the old `manuscript_id` inside
`folds.json` and the reports, which is why the script carries an explicit mapping
between the two.

`gemini_layout` is not in the `runners.py` method registry — it was acquired through
the app-internal layout-grounded path and its `gemini_gt_layout` slot is in
`DISABLED_METHOD_IDS` — so the script rebuilds its `MethodSpec` from the release
manifest's provider block (`provides_layout=true`, `page_cer_uses_output_order=false`).

### What the run checks before it scores anything

- the page raster the model was sent is byte-identical to the one the ground truth is
  defined on, on all 31 pages and both methods;
- a layout-grounded request consumed exactly the PAGE-XML it is scored against
  (`gemini_layout` matches on all 31);
- every prediction carries the ground truth's `imageFilename`/`imageWidth`/`imageHeight`,
  so no rescaling is implied;
- the released `dataset_release/folds/<released_id>.json` agrees with the run's `folds.json`.

`gemini_e2e` on `moderate_layout` is the one documented exception: its
`pagexml_sha256` predates a later revision of that manuscript's transcriptions. That
file was never model input for an end-to-end request — only a template the adapter read
page dimensions from — so the drift is recorded in
`release_contract.pagexml_digest_drifted_page_ids` rather than fatal. This is the
allowance the CLI spells `--allow-vlm-pagexml-drift`.

### Two aggregates, and which figure draws which

Every method writes both:

- `aggregate` scores every fold test-page slot. A page the API never returned is an
  empty prediction scoring as a total miss. This is the harness convention and the only
  aggregate that keeps the page set identical to the fine-tuning curves. It is what
  `diminishing_returns_combined_vlm.tex` draws, and the dashed level in
  `pipeline_vs_gemini.tex`. Drawn without an interval — see
  [Confidence intervals](#confidence-intervals).
- `aggregate_returned_pages` re-scores the same records over only the pages **both**
  Gemini variants returned, so the pair stays on one page set — but that set is no
  longer the curves' page set. It is the thin dotted level in `pipeline_vs_gemini.tex`,
  and is not drawn at all in `diminishing_returns_combined_vlm.tex`. Its interval is the
  bar in that figure's right-hand gutter.

Both carry `<metric>_ci_lower` / `_ci_upper` / `_bootstrap_unique_pages`, plus the
bootstrap's level, resample count and cluster unit.

The two differ only on `moderate_layout`, where the run lost `233_0004` (`gemini_e2e`,
`api_error`), `233_0009` (`gemini_layout`, `api_timeout`) and `233_0015`
(`gemini_layout`, `other_output_error`). The gap is not cosmetic, so do not read the
`moderate_layout` levels as a clean model comparison:

| `moderate_layout` | `gemini_e2e` | `gemini_layout` |
| --- | ---: | ---: |
| Page CER, all 60 slots | 0.348 | 0.381 |
| Page CER, 46 slots both returned | 0.299 | 0.254 |
| TextEdit, all 60 slots | 0.255 | 0.293 |
| TextEdit, 46 slots both returned | 0.192 | 0.153 |

Counting the failures, `gemini_layout` scores *worse* than `gemini_e2e` purely because
it lost one more page; over the 12 pages both returned it is clearly better. Both
figure captions state the loss counts for this reason. `dense_layout` and
`circular_layout` returned every page, so their two levels coincide there and only
one line is visible per variant.

Two things follow for `pipeline_vs_gemini.tex`. The dotted levels are the fairer
*model* comparison but sit on a different page set from the curves they are drawn
against, so a curve crossing a dotted level is weaker evidence than a curve crossing
a dashed one. And on `moderate_layout` TextEdit, neither pipeline condition overtakes
the dotted level within three corrected pages — the one panel of six where the
returned-pages accounting changes the reading, which is why the caption names it.

### Palette and legend

The two Gemini figures do **not** share Gemini's colours, and that is deliberate.

| Figure | Gemini (end to end) | Gemini (with GT layout) |
| --- | --- | --- |
| `diminishing_returns_combined_vlm.tex` | vermillion `#D55E00` | wine `#882255` |
| `pipeline_vs_gemini.tex` | slate `#4477AA` | clay `#9C3B1B` |

`pipeline_vs_gemini.tex` draws only four colours — black, yellow and these two — as thin
dashed, dotted and bar strokes, where a hue collision is hardest to recover from.
Simulated (Viénot–Brettel LMS projection, CIEDE2000 in CIELAB), vermillion and wine do
not survive that: wine goes near-neutral dark grey under deuteranopia and closes on the
black joint curve at dE00 25, and under tritanopia vermillion and wine both go red at
dE00 21. Slate and clay hold a worst case of **dE00 31** across normal, protan, deutan and
tritan vision — against 21 for the old pair — and sit 11 L* apart, so a greyscale print
separates them too. Colour is never the only channel in either figure: dash pattern,
line width and marker all carry the same distinction.

If the two figures ever need to agree on Gemini's colour, move `pipeline_vs_gemini.tex`'s
pair into `VLM_COLORS`. Note that will not make the four-ablation figure safe: its worst
case is 20.3, set by yellow against `cbGrey` under tritanopia — a pair of its own fixed
colours — so the Gemini hues are not what limits it.

The legend of `pipeline_vs_gemini.tex` also uses fixed-width label columns
(`p{\dimexpr0.5\textwidth-1.2cm\relax}`) rather than `l`, so its longer entries wrap to a
second line inside the figure instead of running into the margin of a narrow template.
`\raggedright` keeps the wrapped lines from stretching, which is why those rows end with
`\tabularnewline` and not `\\`. The other four figures keep the plain `l` columns.

### Confidence intervals

`pipeline_vs_gemini.tex` is the only figure that draws them. Every interval on it is the
harness's own, not a second statistic invented for the figure:

| Object | Drawn as | Source |
| --- | --- | --- |
| pipeline curve | shaded band along the curve | `<condition>_<metric>_ci_lower/_upper` in `table_2_annotation_tool_gains.json` |
| returned-pages level | capped bar in the right-hand gutter | `aggregate_returned_pages` in the VLM metrics tree |
| all-pages level | *nothing* | — |

`make_vlm_baseline_metrics.py` calls `reporting._bootstrap_micro_metric` directly, so a
Gemini level is bootstrapped exactly like a fine-tuning row: 95%, 10,000 resamples, seed
42, clustered on `manuscript_id+page_id`. It asserts the bootstrap's own point estimate
against the aggregate it annotates, which is what stops the resampler and the aggregator
drifting apart. The seeding makes it reproducible — a re-run reproduces all twelve
aggregates byte for byte.

**Why not a fold-level interval.** Five folds is the wrong denominator here twice over.
The folds are not partitioned, so their test sets overlap heavily; at `ft=0` every fold
evaluates the *same* model, and the spread of fold means then understates the uncertainty
in all twelve conditions — narrower than the page bootstrap by a median factor of 2.0 and
by up to 5.1x (`moderate_layout`, perfect layout, Page CER: 0.006 wide against 0.030).
And the Gemini predictions are one-shot and identical in every fold a page appears in, so
they have no fold-to-fold variation to measure at all. Clustering on the page covers
curves and levels on the same footing; fold spread covers neither well.

**Why the all-pages levels are left bare.** With a page the API never returned scored as
empty output, that level's interval is driven by how many of the failures a resample
happens to draw, not by the model — on `moderate_layout` it reaches [0.245, 0.554] in
Page CER and [0.144, 0.482] in TextEdit for `gemini_layout`, wide enough to swamp the
panel and to measure the acquisition run rather than Gemini. The returned-pages
intervals on the same manuscript are [0.235, 0.275] and [0.130, 0.173].

**What they change.** At three corrected pages the pipeline band clears its matched
returned-pages interval outright in five of the twelve comparisons. In five more the
intervals overlap and only the point estimates cross — most visibly on `circular_layout`,
where the joint curve ends at 0.475 [0.426, 0.519] against a level of 0.512. In the last
two, both `moderate_layout` TextEdit, there is no crossing at all. Separated intervals
are sufficient evidence of a difference, not necessary, so an overlap is not evidence of
equivalence; but do not write "beats Gemini" against one of the middle five without
saying so.

Re-scoring is cheap (no GPU, no API, seconds), so re-run both commands after any change
to the ground truth or the evaluator.

## Superseded runs

`ft_joint_gnn_ocr_5fold` and `ft_gnn_only_5fold` were produced with the **default**
deleted-node-supervision recipe on 2026-08-10 and are superseded. They are kept
as the evidence base for
[GNN_SUPERVISION_FINDINGS.md](GNN_SUPERVISION_FINDINGS.md) and must not be used
for results: both are non-monotonic on `circle_new`. `ft_ocr_only_5fold` is
unaffected (the GNN recipe is never consulted when `--no-gnn-finetuning` is set)
and remains canonical.

## Launch record

- Canonical runs launched 2026-08-10 18:49:47 +05:30 (joint, GNN-only, with the
  no-deleted-nodes recipe) and 2026-08-10 16:14:33 +05:30 (OCR-only); all exited 0.
- Superseded default-recipe runs launched 2026-08-10 16:06:33 +05:30, git `38bd627` with a dirty worktree
  (`.gitignore`, the two experiment files above, plus tracked `__pycache__/*.pyc`
  artifacts that the interpreter rewrites on import).
- Verified before launch: 52 existing unit tests pass; both ablations pass a
  bounded one-page smoke on `dense`/`fold_1` asserting each invariant above.
- Budget roughly 6-12 h per run and tens of GB per output root.
