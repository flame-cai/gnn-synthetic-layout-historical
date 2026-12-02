# Production GUI App

This document describes the production behavior of the semi-automatic
annotation and OCR app under `app/`. Changes to the pipeline are evaluated on the
method-agnostic benchmark `/mnt/ssd/kartik/manuscript_benchmark` (since 2026-12-02;
see "Evaluation" in `AGENTS.md` and `benchmark_adapter/README.md`). The older
verifier harness of `RESEARCH_HARNESS.md` is outdated and kept as the record. This
file is about GUI runtime behavior, saved
manuscript state, production text-line strategy adoption, local OCR inference,
Gemini OCR integration, exports, active-learning jobs, telemetry, and
operational validation.

## Purpose And Scope

The app supports manuscript digitization with human correction in the loop:

- layout correction by adding and deleting graph nodes
- graph correction by adding and deleting edges
- text-line and text-region grouping
- optional reading-direction annotation for ambiguous lines
- PAGE XML generation
- OCR through Gemini or the local OCR checkpoint family
- manual OCR text correction
- PAGE XML, line-image, OCR-training-format, resized-image, and overlay export
- manuscript-local active learning for three models, as three separate opt-ins:
  the local OCR model, the layout GNN, and (for manuscripts uploaded with
  just-in-time character detection) the CRAFT character detector

Production fine-tuning recipes (2026-11-19):

| Model | Recipe | Defined in | Override |
| --- | --- | --- | --- |
| OCR | `improved_recipe_6` | `OCR_RECIPE_REVISIONS` | `OCR_RUNTIME_RECIPE_REVISION` |
| Layout GNN | `gnn_active_learning.yaml` | `app/pretrained_gnn/` | — |
| CRAFT | `craft_recipe_4` | `src/craft_finetuning/recipes.py` | `CRAFT_RUNTIME_RECIPE_REVISION` |

`craft_recipe_4` (since 2026-11-19, user decision) is `craft_recipe_3`'s training with
the boxes drawn in Layout Mode as gold labels, and **no fusion**. Once CRAFT has been
fine-tuned, the fine-tuned checkpoint detects each new page alone, its nodes and its
heatmap. See "`craft_recipe_4`" under "CRAFT Active-Learning Runtime".

**Pending (user, 2026-11-19).** It is validated only on the box-annotated toy manuscript
`craft_toy_data` (`experiments/downstream_ocr/EXPERIMENT_D.md`). The real manuscripts must be
re-annotated with drawn CRAFT boxes (no point additions), and the recipe tested on them,
before it can be considered validated on real pages.

`craft_recipe_3` (2026-11-18 to 2026-11-19, user decision) is `craft_recipe_2` plus the
rotation-equivariant training of the Experiment C recipe search and box-aware moves
(see "`craft_recipe_3`" under "CRAFT Active-Learning Runtime"). The same adoption
moved the GUI's crops to `local_polygons_stable_unwrap_v2` ("Production Text-Line
Strategy").

`craft_recipe_2` (2026-11-14 to 2026-11-18, user decision; `craft_recipe_1` before) is
`craft_recipe_1` training plus "moves", with anchored detection: the base CRAFT
still detects every page, and the fine-tuned model only deletes and adds nodes.
- **Why it replaced `craft_recipe_1`.** `craft_recipe_1` clearly helps circular_layout
  in Experiment A, but is worse on dense_layout when the GNN is fine-tuned too.
  `craft_recipe_2` removes that dense_layout regression and ties elsewhere: mean
  TextEdit over depths 1-3, 3 CRAFT seeds, paired, dense_layout 0.2494 against 0.2620.
- **Acceptance.** It missed its pre-registered acceptance rule by 0.0002 TextEdit at
  3 pages, inside seed noise. See "Anchored detection (fusion)".
- CRAFT learning remains its own opt-in.

Brainstorming, screening, refining and optimising the fine-tuning recipes of all
three models is future work. Candidates are screened and accepted on TextEdit
and Page CER against the ground-truth transcriptions only, with one recipe for
every manuscript. See `experiments/craft_recipe_iterations/README.md` and
`experiments/ocr_recipe_iterations/README.md`.

The production app is not the research harness. It may use a strategy or recipe
that was selected by research gates, but changing production behavior must be
an explicit production adoption step.

## Runtime Source Files

Important production runtime files:

- `app/app.py`
- `app/frontend/`
- `app/gnn_inference.py`
- `app/inference.py` (upload: `resize_manuscript_images`, `process_new_manuscript`)
- `app/active_learning_jobs.py`
- `app/craft_detection.py`
- `app/craft_active_learning_runtime.py`
- `app/manuscript_craft_registry.py`
- `app/device_leases.py`
- `app/job_orchestrator.py`
- `app/layout_active_learning_runtime.py`
- `app/manuscript_layout_registry.py`
- `app/manuscript_ocr_registry.py`
- `app/ocr_active_learning_runtime.py`
- `app/ocr_model_manager.py`
- `app/pretrained_gnn/gnn_active_learning.yaml`
- `src/gnn_training/gnn_finetuning.py`
- `src/craft_finetuning/` (imported, not owned, by the app: `artifacts.py`,
  `detection.py`, `pages.py`, `train.py`, `recipes.py`)
- `app/profiling.py`
- `app/telemetry.py`
- `app/recognition/active_learning.py`
- `app/recognition/active_learning_recipe.py`
- `app/recognition/dataset.py`
- `app/recognition/ocr_defaults.py`
- `app/recognition/pagexml_line_dataset.py`
- `app/recognition/recognize_manuscript_text_v2_pretrained.py`
- `app/recognition/train.py`
- `app/recognition/line_segmentation/ocr_crops.py`
- `app/recognition/line_segmentation/reading_direction.py`
- `app/recognition/line_segmentation/registry.py`
- `app/recognition/line_segmentation/runtime_config.py`
- `app/recognition/line_segmentation/strategy_config.py`
- `scripts/adopt_text_line_strategy_for_app.py`

Important production/runtime tests:

- `app/tests/test_download_results_export_unit.py`
- `app/tests/test_active_learning_joint_e2e.py`
- `app/tests/test_craft_active_learning_unit.py`
- `app/tests/test_craft_jit_detection_unit.py`
- `app/tests/test_job_orchestrator_unit.py`
- `app/tests/test_layout_active_learning_e2e.py`
- `app/tests/test_layout_active_learning_unit.py`
- `app/tests/test_line_segmentation_strategy_unit.py`
- `app/tests/test_manuscript_ocr_registry_unit.py`
- `app/tests/test_profiling_unit.py`
- `app/tests/test_read_mode_line_image_previews_unit.py`
- `app/tests/test_recognition_active_learning_backend_unit.py`
- `app/tests/test_recognition_active_learning_unit.py`
- `app/tests/test_recognition_telemetry_unit.py`
- `app/tests/test_strategy_ablation_config_unit.py`
- `app/tests/test_strategy_adoption_unit.py`
- `app/tests/test_strategy_aware_ocr_crops_unit.py`

## Manuscript Runtime State

The Flask backend stores manuscripts under:

```text
app/input_manuscripts/<manuscript>/
```

Important manuscript-local paths include:

- `images/`: uploaded original images.
- `images_resized/`: images resized for layout processing. For a JIT manuscript
  (below) this is the page list.
- `heatmaps/`: CRAFT heatmaps.
- `gnn-dataset/`: initial graph-format files (raw CRAFT peaks and dimensions).
  Legacy manuscripts got `heatmaps/` and `gnn-dataset/` for every page at
  upload; a JIT manuscript gets them page by page, when the page is first
  needed (see "CRAFT Just-In-Time Detection").
- `processing_settings.json`: upload-time processing settings, including
  `target_longest_side`, `min_distance`, and optional line-segmentation
  overrides such as `BINARIZE_THRESHOLD`. It also records the opt-in
  `pipeline_visualization` setting and, for manuscripts uploaded since
  just-in-time detection, `"craft_detection": {"mode": "jit", "schema_version":
  1}`. Without that marker a manuscript is legacy.
- `craft_detection/` (JIT manuscripts only): per-page detection provenance,
  the versioned detection store, and page locks.
- `visualizations/<page>/`: optional, disposable pipeline-stage images and a
  `manifest.json`. These are diagnostics only and are never read by layout,
  OCR, exports, or active learning.
- `node_corrections/`: legacy cumulative node correction summaries used by the
  download metrics export.
- `layout_analysis_output/gnn-format/`: corrected graph, labels, and dimensions
  written by layout saves. A page whose nodes were added by dragging a box
  around a character in Layout Mode also gets `<page>_node_boxes.json`
  (`{"schema_version": 1, "coordinate_space": "heatmap", "boxes": {"<node
  index>": [x0, y0, x1, y1]}}`, heatmap px = GUI image px * 0.5, indexed like
  `_inputs_unnormalized.txt`). Each layout save rewrites it, or removes it when
  no node has a box, and page load reattaches the boxes to their nodes
  (`app/layout_node_boxes.py`). CRAFT fine-tuning reads it as the exact
  character extent.
- `layout_analysis_output/_baseline_page_xml/`: baseline-only PAGE XML produced
  from the corrected graph before the production text-line strategy writes final
  `Coords`.
- `layout_analysis_output/page-xml-format/`: final PAGE XML plus sibling
  line-segmentation and reading-direction metadata sidecars.
- `layout_analysis_output/image-format/`: app line images organized by page and
  text region.
- `layout_analysis_output/images_resized/`: resized images copied beside saved
  PAGE XML for export and OCR.
- `overlay_exports/`: generated page overlay JPEGs from the `/save-overlay`
  route.
- `active_learning/recognition/`: manuscript-local OCR registry, revisions,
  checkpoints, prepared pages, telemetry, profiling, and job state.
- `active_learning/layout/`: the same for the layout GNN — registry, corrected
  graph snapshots per revision, cached augmentations, checkpoints, training runs,
  and profiling.
- `active_learning/craft/` (JIT manuscripts only): the same for the CRAFT
  character detector.
- `active_learning/telemetry/`: shared across all lineages.

Uploading a manuscript name that already exists currently replaces that
manuscript directory in `app/app.py`. Treat manuscript names as mutable working
folders, not archival identifiers.

## Optional Pipeline Visualizations

Pipeline visualizations were a temporary diagnostic and the upload-screen switch
has been removed. The capability remains: set `APP_PIPELINE_VISUALIZATION=true`,
or set `pipeline_visualization.enabled` in a manuscript's
`processing_settings.json`, which takes precedence. When enabled, `app/pipeline_visualization.py` records the
following real artifacts for every uploaded page under
`visualizations/<page>/`:

1. original resized page image;
2. CRAFT heatmap;
3. GNN preprocessing overlay: angular-KNN candidate connectivity, categorical
   heuristic-degree one-hot node colors, and categorical heuristic-overlap
   one-hot edge colors;
4--5. one predicted-versus-human-corrected graph comparison, written only after
   a human layout correction. It uses the color-blind-safe Okabe-Ito palette:
   blue means human-added/predicted-missing and vermilion means
   human-deleted/predicted-extra;
6. the exact processed OCR line images, including configured unwrapped crops,
   both as a contact sheet and as `06_processed_line_images/` files preserving
   their text-region hierarchy;
7--8. one per-line OCR comparison. Predicted and human-corrected Unicode text
   are grapheme-aligned in identically sized cells, one directly above the
   other, with the same blue/vermilion correction semantics and per-line CED
   (grapheme edit distance) and CER.

Stages 1--3 are queued after upload for a legacy manuscript, and after each
fresh detection of a page (first open, prefetch, or re-detection) for a JIT
manuscript, which has no heatmap before that. Stages 4--6 are queued after a layout
save, but the combined graph comparison is written only when the frontend
supplies a real pre-correction versus corrected graph difference. The combined
OCR comparison is written once a committed Read Mode save has both XML
snapshots. The manifest marks unavailable downstream stages as `pending`; the
app never invents ground truth before a human save.

## Headless Layout-Correction Overlay

`app/visualize_layout_corrections.py` creates one standalone image without
starting Flask or the frontend:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python app/visualize_layout_corrections.py app/input_manuscripts/<manuscript>/images/<page>.jpg
```

The script re-runs the production GNN against the original `gnn-dataset`
inputs in a temporary directory, compares that graph with the corrected graph
under `layout_analysis_output/gnn-format`, and writes only
`visualizations/<page>_layout_corrections.png`. Manuscript-local output is
rejected outside `visualizations/`.

The page background is converted to grayscale. The overlay uses orange
(`#f58231`) for prediction-missing/human-added nodes and edges, blue
(`#4363d8`) for prediction-extra/human-deleted nodes and edges, and black for
unchanged graph elements. Every graph element has a thin black outline, and
node radius is required to exceed edge width. The output omits the correction
legend by default so it retains the source page dimensions; pass `--legend` to
append the legend. Counts are net graph
differences; an edit that was later undone has no surviving location to draw.

For a committed Read Mode text save, the sidecar also copies the current PAGE
XML immediately before the save to `07_ocr_predictions_page.xml`, then copies
the updated PAGE XML to `08_ocr_ground_truth_page.xml`. These two snapshots are
created synchronously around the XML update so a later background task cannot
replace the OCR prediction before it is captured. The background sidecar then
writes `07_08_ocr_text_correction_diff.jpg`, its UTF-8 metrics JSON, and one
losslessly rendered PNG per line under `07_08_ocr_text_correction_diff/`.

The sidecar is best effort: it has a separate daemon worker, serializes its own
writes, and logs an error without changing the upload, layout-save, or OCR
result. To enable it by default for non-browser uploads, set
`APP_PIPELINE_VISUALIZATION=true`; a manuscript's saved upload setting takes
precedence. `max_line_previews` in `processing_settings.json` controls the
contact-sheet cap (default 24, bounded to 1--100).

## Production Text-Line Strategy

The production app strategy is stored in
`app/recognition/line_segmentation/strategy_config.py` as
`production_strategy_name`.

The current checked-in role pins are:

- research benchmark: `local_polygons_stable_unwrap_v1`
- research proposed: unset
- production app: `local_polygons_stable_unwrap_v3` (pinned 2026-12-01, adoption confirmed
  by the user 2026-12-02; `local_polygons_stable_unwrap_v2` from 2026-11-18,
  `local_polygons_stable_unwrap_v1` before)

`local_polygons_stable_unwrap_v3` (`LocalPolygonsStableUnwrapV3Strategy`) is v2 plus the
character boxes the annotator drew in Layout Mode: v1's production runtime config plus
`STABLE_UNWRAP_V3_CONFIG` (`STABLE_UNWRAP_V2_CONFIG` and `character_box_mode: "replace"`).
At every layout save `app/gnn_inference.py` reads the page's `<page>_node_boxes.json`
sidecar and passes the boxes, grouped by line, in the strategy config
(`character_boxes_by_line_id`, page-image px). On a line with boxes:

- each box is an exact component of its line, and a heatmap component more than half of
  whose pixels lie inside the boxes is dropped (one that only partly overlaps a box is kept
  for its unboxed part);
- each box is linked to its neighbours along the line, so it never becomes a separate
  piece of the mask;
- over each box's span along the line, the mask is trimmed to the box's extent across the
  line and the box is filled, so bridges, anchors, pads and ink completion make a boxed
  character's crop neither too small nor too big.

Lines without boxes are exactly as in v2. Verification on `manuscript_benchmark`
(`results/toy13_5fold_crops/RESULTS.md`, 13 manuscripts × 5 folds, k = 1 and 2, CRAFT
fine-tuning on and off): v3 ties v2. Pooled Page CER and TextEdit differ by at most
0.24 pp, and the two significant differences point in opposite directions, so the
pre-registered rule (lower in every cell) was not met. It was adopted for its crops:
line polygons cover 0.992 of the drawn boxes instead of 0.900, and the base OCR reads the
boxed lines of a corrected page slightly better (CER 41.1% to 40.6%;
`results/toy13_production_app_cropv3/RESULTS.md`). The patch and 33 review sheets are in
`experiments/crop_v3_character_boxes/` (local, git-ignored).

OCR fine-tuning keeps skipping lines traced through only 1 or 2 nodes
(`MIN_FINETUNE_BASELINE_NODE_COUNT = 3` in `app/recognition/pagexml_line_dataset.py`).
Training on them when their text is verified was tested and rejected: TextEdit worse in
every cell over 5 folds (the OCR learned to write Latin-digit folio numbers on small marks;
`results/toy13_production_app_cropv3_shortlines/RESULTS.md`).

`local_polygons_stable_unwrap_v2` (`LocalPolygonsStableUnwrapV2Strategy`) is
`local_polygons_stable_unwrap_v1`'s code (`LocalPolygonsStableUnwrapStrategy` in
`app/recognition/line_segmentation/local_polygons_stable_unwrap.py`) under its own
name, run with v1's production runtime config plus `STABLE_UNWRAP_V2_CONFIG`: the crop
part of the Experiment C round-4 incumbent `rot_topo`, which with `craft_recipe_3`'s
rotation training is −0.0050 Page CER / −0.0038 TextEdit against revision 2
(`experiments/downstream_ocr/EXPERIMENT_C.md`, final report).

- `ink_completion_px` 10: a dark-ink component that touches a line's mask and ends
  within 10 px of it is added to the mask whole (matras, vowel signs, anusvara).
- `baseline_single_pass`, `ring_close_min_turns` 0.875, `ring_check_closed`: baseline
  topology repairs. The GNN export's backtracking walk of a line with a spur is read as
  its longest simple path; an open near-complete ring is closed, so the ring code cuts
  it at the top; a closed walk that is not ring-like is read as an open line. Lines with
  a reading-direction annotation are never touched.

A Layout Mode save's export takes up to about 3 s longer with v2 than with v1 (CPU, seven
pages of the five Experiment C manuscripts; 11.0 s against 8.2 s on a dense_layout page).

The repairs change the baseline every unwrap walks, so the strategy records them per
line (`baseline_topology_repairs` in the line-segmentation metadata) and the crop layer
hands them to the unwrap ("Production OCR Crop Boundary"). The name tells which crops a
page has. A page keeps the polygons, metadata and crops of the strategy it was last saved
with (v1 before 2026-11-18, v2 until 2026-12-01) until its next Layout Mode save; nothing is
re-cropped. The older research benchmark and experiment harnesses (outdated) stay on v1
(`experiments/downstream_ocr/runners.py`, `HARNESS_TEXT_LINE_STRATEGY`), so their frozen
results reproduce.

They do not necessarily run with identical runtime knobs. The research harness
gets role configs from `app/tests/precommit_gate_config.py`; the checked-in
benchmark config for `local_polygons_stable_unwrap_v1` is currently only
`BINARIZE_THRESHOLD=0.45`. The GUI runtime gets config from
`get_strategy_runtime_config()` in
`app/recognition/line_segmentation/runtime_config.py`. For production, that
config currently sets the same threshold and also enables:

- `image_fallback_when_no_heatmap_components=True`
- `anchor_window_clip_enabled=True`

So the current production app intentionally deviates from the benchmark in
human-corrected edge cases, while sharing the same strategy code:

- If a corrected text line has no assigned heatmap components, production can
  remap a wider local strip around the corrected baseline, run adaptive
  binarization on the page image, assign nearby foreground islands to the line's
  anchors, and use those island bounds plus padding for PAGE `Coords`. If no
  plausible foreground is found, it still falls back to the historical
  minimum-width baseline band.
- For short or sparse non-closed corrected lines, production can clip the
  remaining heatmap/fallback rectangles to spacing-aware anchor windows around
  the human-corrected node or baseline anchors. Multi-anchor windows scale from
  local anchor spacing; one-node point lines use fixed point caps because there
  is no spacing estimate.

Anchor-window clipping is a final narrowing pass after the existing local
polygon cleanup, including adjacent-line up/down cleanup. It only intersects
the remaining rectangles with the anchor neighborhood; it does not replace the
earlier cleanup. Research harness benchmark runs do not get these
production-only behaviors unless the harness config explicitly enables the same
keys, and such a run should be recorded as a production-runtime comparison
rather than the checked-in benchmark baseline.

Registered strategies currently include:

- `legacy_axis_bound_v1`
- `local_polygons_v1`
- `local_polygons_stable_unwrap_v1`
- `local_polygons_stable_unwrap_v2`
- `local_polygons_stable_unwrap_v3`
- `local_tangent_band_v1`
- `local_polygons_hstraight_smooth_unwrap_v1`

Only `legacy_axis_bound_v1`, `local_polygons_v1`, `local_polygons_stable_unwrap_v1`,
`local_polygons_stable_unwrap_v2` and `local_polygons_stable_unwrap_v3` are currently
marked independent enough for
research or production role pins. `local_tangent_band_v1` and
`local_polygons_hstraight_smooth_unwrap_v1` remain registered for historical or
experimental use but are rejected for production adoption.

Production role validation requires:

- the strategy is registered
- the strategy is marked `production_role_independent=True`
- the strategy has explicit runtime config in
  `app/recognition/line_segmentation/runtime_config.py`

Production adoption is done with:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python scripts/adopt_text_line_strategy_for_app.py --strategy <strategy_name> --reason "<reason>" --apply
```

Production adoption updates only `production_strategy_name` and
`production_adoption_history`. It must not modify research benchmark/proposed
roles or ablation gates. In particular, do not change
`app/tests/pipeline_ablation_experiment.py`,
`app/tests/recognition_finetuning_experiment.py`,
`app/tests/precommit_gate_config.py`, or `scripts/run_precommit_eval.py` when
the task is only to adopt a strategy in the app.

Existing PAGE XML, OCR line images, and active-learning checkpoint lineage are
not migrated automatically when the production strategy changes.

## Production Layout Save Boundary

Production layout saves start from the live corrected GUI graph, not from the
research eval fixtures. The route is:

- `POST /semi-segment/<manuscript>/<page>`

The frontend sends `saveScope` and `saveIntent`:

- `saveScope == "layout"` regenerates layout artifacts.
- `saveScope == "text_only"` updates text in existing PAGE XML.
- `saveIntent == "commit"` is an explicit user save.
- `saveIntent == "draft"` is background Text Review autosave state.

For layout saves, `generate_xml_and_images_for_page()` in `app/gnn_inference.py`
does the production layout work:

1. Converts the corrected GUI graph into graph-format files.
2. Includes manual node and edge edits.
3. Recomputes connected-component text-line labels from saved graph edges.
4. Includes text-region labels.
5. Resolves optional reading-direction annotations.
6. Writes baseline PAGE XML under `_baseline_page_xml/`.
7. Loads `production_strategy_name`.
8. Loads explicit production runtime config, plus manuscript processing
   overrides from `processing_settings.json`.
9. Applies `apply_text_line_segmentation_strategy(...)`.
10. Writes final PAGE `TextLine/Coords`.
11. Writes sibling `<page>_line_segmentation_metadata.json`.
12. Writes app line images through the shared OCR crop layer.
13. Copies the resized page image into `layout_analysis_output/images_resized/`.

For text-only saves, `update_page_text_content()` updates PAGE `TextEquiv`
content in place and does not regenerate layout geometry or line images.

The save route also keeps the legacy `node_corrections/<page>.json` counters.
Those counters are used by the ZIP export's `node_metrics.json`; they are not
the active-learning or human-effort source of truth. Use
`active_learning/telemetry/human_interventions.json` for unified
intervention logging.

## Reading Direction And Layout Staleness

Layout mode supports optional reading-direction annotations for line orientation
and unwrap ambiguity. In the frontend, holding `q` and hovering records a
cross-line cut. The backend normalizes the cut into:

- component node indices
- cut start, end, and midpoint
- a unit reading-direction tangent
- source and timestamp metadata

On save, `app/recognition/line_segmentation/reading_direction.py` resolves each
annotation against the current final text-line components by node overlap. An
annotation that cannot be normalized or no longer matches a current component is
stored as stale and is not used for crop orientation.

Reading-direction metadata is saved beside PAGE XML as:

```text
<page>_reading_direction_metadata.json
```

For a single-node text line, the resolved reading direction supplies the local
station axis and the cross-cut supplies the local normal axis used for PAGE
`Coords` construction and OCR crop unwrapping. Without a valid annotation, point
baselines keep the historical horizontal default.

The layout fingerprint used by Text Review state includes canonicalized PAGE
`Coords`, canonicalized `Baseline` points, and the reading-direction metadata
payload. If the layout changes after OCR prediction or text review, the page
workflow can report stale states such as `stale_layout` or
`ground_truth_stale_layout`. This protects reread/review workflows, but it is
separate from validating the line-segmentation metadata sidecar.

## Production OCR Crop Boundary

OCR crop preparation is centralized in:

```text
app/recognition/line_segmentation/ocr_crops.py
```

The production crop contract is:

- saved PAGE `TextLine/Coords`
- saved PAGE `Baseline`
- optional sibling line-segmentation metadata
- optional reading-direction metadata copied into line metadata

The same crop boundary is used by:

- app line-image export in `app/gnn_inference.py`
- local OCR inference in `app/recognition/recognize_manuscript_text_v2_pretrained.py`
- active-learning page preparation in `app/recognition/pagexml_line_dataset.py`
- manuscript-aware OCR inference in `app/ocr_model_manager.py`

Each of these callers computes the page median gray once per page and passes it
as `crop_config["page_median_color"]`; both the unwrap and masked crops fill
out-of-line pixels with it. Recomputing it per line made the full-page median
66-86% of crop time.

Line-segmentation metadata is saved beside PAGE XML as:

```text
<page>_line_segmentation_metadata.json
```

If strategy metadata is valid and requests a supported unwrap crop model, the
crop layer unwraps the line. The unwrap takes the line's station and normal extents
(`local_s_min`/`max`, `local_n_min`/`max`) and, for v2 and v3 lines, its baseline-topology
repairs (`baseline_topology_repairs`) from that metadata, so a crop cut without the
strategy config (OCR inference, OCR training) follows the polygon the strategy built.
A key the caller's `crop_config` sets is never overridden. (Known and unchanged:
app line-image export passes the strategy config, whose `minimum_half_width_px` is 12;
OCR inference and training crops pass only the page median, so their unwrap uses 8.)
If metadata is missing, malformed, unsupported,
non-unwrapped for an unwrap strategy, or unwrap guards fail, OCR crop
preparation falls back to the historical masked PAGE `Coords` crop.

During local OCR inference, unwrapped `curved_open` and `closed_circular` lines
without a valid reading-direction annotation use decoded-text auto-orientation.
The runtime recognizes both the identity crop and its 180-degree rotation, then
selects the decoded string with stronger Devanagari evidence. Devanagari
letters, marks, and numbers are positive evidence; letters and numbers from
other scripts are negative evidence; punctuation and whitespace are neutral.
Model confidence is not used, and exact evidence ties preserve the identity
crop. Annotated curved lines, straight lines, point lines, and masked crop
fallbacks retain the single-orientation path. Production writes the selected
transform into the PAGE `TextEquiv/@custom` audit metadata.

That persisted transform is the orientation contract for subsequent use of the
line. Read Mode applies it when serving the line-image preview, and text-only
saves preserve it while replacing the Unicode text. Active-learning dataset
preparation and the downloadable `ocr-training-format` apply the same transform
to the image paired with the corrected Unicode label. The layout crop on disk
remains the canonical, unmodified crop; oriented preview and training images
are derived from it so the transform is applied exactly once.
An explicit Layout Mode reading-direction annotation always takes precedence.
If stale auto-orientation metadata is also present, preview, fine-tuning
preparation, and OCR-training export ignore it; the next text save removes it.

With the current production strategy, new layout saves write metadata requesting:

```text
crop_model = "local_polygon_stable_unwrap"
```

That crop path uses stable arclength/tangent unwrapping with vectorized remap
grids and a masked fallback. Existing pages without usable metadata continue to
use masked PAGE `Coords` crops.

Active-learning revision snapshots copy PAGE XML, line-segmentation metadata,
reading-direction metadata, and the resized page image. Revision training then
prepares OCR crops from the snapshot PAGE XML plus snapshot metadata; it does
not require heatmaps.

## Local OCR And Gemini Runtime

The local OCR runtime uses the EasyOCR-style Sanskrit checkpoint family. The
base pretrained checkpoint is:

```text
app/recognition/pretrained_model/vadakautuhala.pth
```

Do not treat that base checkpoint as mutable. Fine-tuned checkpoints belong in
manuscript-local runtime artifact folders.

Local OCR inference reads each line at its natural width: resized to height 50
with the aspect ratio kept, width capped at 2000, and no right padding beyond
the 32-pixel CTC minimum. `get_model_config` takes the width policy from
`DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.width_policy` (`batch_max_pad`), so
inference sees the same input width that fine-tuning and the research harness
use. Inference batch size is pinned to 1, because `batch_max_pad` pads a batch
to its widest line and larger batches would make a line's text depend on the
other lines in its batch. Lines are decoded as the runtime recipe says (see
[OCR runtime recipe](#ocr-runtime-recipe)): under `improved_recipe_6`, by CTC
beam search with a character language model of the manuscript's corrected text
(`ocr_active_learning_runtime.recognition_decoder`, `recognition/ctc_lm_decoder.py`),
and greedily (argmax on CPU indices) while no page has been committed with text. Across the
5-fold held-out evaluation of `circle_new`, `dense`, and `yajn`, this matches
the former fixed 2000-pixel padding within 0.15 CER points while making
per-line inference about 2-3x faster.

Both decoders keep spaces (`CTCLabelConverter.decode` in `recognition/utils.py`,
`CtcCharLmDecoder`): the space is an ordinary output class, fine-tuning labels keep
the corrected text's spaces, and a decoded line has its runs of spaces collapsed and
its ends trimmed. A manuscript whose corrected text divides words is therefore read
with spaces, while the language model of a manuscript written without them keeps
spaces rare. Until 2026-11-13 both decoders dropped every space, and users had to
type them back in Read Mode.

**Double danda (since 2026-11-14, user decision).** The ground truth writes a double
danda as `॥` (U+0965), a single one as `।` (U+0964); odd runs pair from the left
(`।।।` is `॥।`). The OCR character set has no `॥`, and the training loader deletes
characters outside the set, so `recognition/text_alphabet.py` maps between the two:
training labels (`LmdbDataset`) and the decoder's language-model text
(`CtcCharLmDecoder`) see `॥` as `।।`; every prediction (`ocr_defaults`
inference, the GUI's `process_page_xml`) has its danda pairs written back as `॥`.
A Read Mode save pairs any typed `।।` into `॥` (`_pair_dandas_in_text_content` in
`app.py`); nothing else in the text, spaces included, is changed on save.
`scripts/apply_text_conventions.py` (rules `pair_double_dandas`, `zero_width_joiner`)
and `scripts/check_manuscript_hygiene.py` follow the same convention. The ground truth
of the five paper manuscripts, `vadakautuhala` and the four `newar_*` manuscripts was
converted on 2026-11-14 (backup: `/mnt/ssd/kartik/gt_backups/20261114_pre_double_danda/`;
log: `app/scripts/work/text_conventions_20261114T071135Z/applied.json`), which also
removed its zero-width joiners (ZWNJ/ZWJ, which the OCR cannot write). The Newa-script
copies, `dataset_release/` and the `craft_ft*` test manuscripts were not changed.
Metric definitions did not change, but scores computed before and after the conversion
are not comparable (a `॥` is one character where `।।` was two).

The app is manuscript-aware. Local OCR inference loads the current manuscript
checkpoint from the manuscript OCR registry instead of assuming one global
active model forever. If no manuscript-local active checkpoint exists, the app
falls back to the base checkpoint. If the active checkpoint is missing, the
registry tries the previous active checkpoint and then the base checkpoint,
recording the fallback.

The backend exposes reader capabilities at:

- `GET /recognition/readers`

The default reader is local OCR. Gemini is available only when `GEMINI_API_KEY`
is configured in the server environment. Gemini request timeout is controlled
by `GEMINI_OCR_TIMEOUT_SECONDS`; invalid values fall back to 45 seconds and
valid values are clamped to 5 through 300 seconds. Gemini failures return
retryable recovery metadata with local OCR listed as the fallback reader.

OCR predictions are not supervised training data by themselves. Both local OCR
and Gemini predictions are recorded in the manuscript OCR registry with:

- predicted lines
- recognition engine
- checkpoint id and checkpoint path for local OCR
- confidences when available
- layout fingerprint
- recorded timestamp

Corrected Gemini predictions can still become supervised local OCR training data
after the user commits them in Text Review. Gemini is a prediction source, not a
checkpoint lineage.

## OCR Active-Learning Runtime

The runtime stores manuscript-local active-learning state under:

```text
input_manuscripts/<manuscript>/active_learning/recognition/
```

This state includes:

- `registry.json`
- page revisions
- revision snapshots of PAGE XML, sidecars, and images
- active checkpoint lineage
- candidate checkpoint lineage
- promotion summaries
- fallback state
- `needs_rebase` tracking
- pending jobs
- prepared pages
- training artifacts
- active-learning telemetry under `active_learning/telemetry/` and profiling summaries

Only foreground Text Review commit saves with non-empty text become supervised
OCR ground truth. The exact supervised OCR boundary is:

- `saveIntent == "commit"`
- `saveScope == "text_only"`
- at least one non-empty corrected text line

Draft autosaves, raw OCR predictions, and Page Layout saves may update PAGE XML,
layout lineage, or recoverability state, but they are not OCR supervision. A
layout save with text present is still not supervised OCR input unless it is a
Text Review `text_only` commit.

The frontend currently autosaves dirty Text Review drafts about every 20 seconds
while Text Review is active. Draft saves create revision/recovery state but do
not enqueue OCR training.

When active learning is enabled and a new supervised commit revision is saved:

- if the page has not already contributed to a promoted checkpoint, the runtime
  queues an `ocr_fine_tune` job using the active checkpoint as the parent and
  approved historical revisions as replay data
- if the page has already contributed to a promoted checkpoint and is changed,
  the registry marks `needs_rebase` and may queue an `ocr_rebase` job over the
  latest approved supervised revisions

After each successful OCR fine-tune step, the runtime compacts checkpoint
artifacts by copying the selected sibling checkpoint to:

```text
active_learning/recognition/checkpoints/<checkpoint_id>/model.pth
```

The registry points at that stable `model.pth`. The runtime keeps small metadata
and logs, including `fine_tune_metadata.json` and `selector_metrics.json`, but
removes regenerated heavyweight materialization such as sibling `.pth` files in
`training_run/`, the step `dataset/`, the step `lmdb/`, and prepared-page
training scratch directories. This does not change future fine-tuning inputs:
rebase and history replay use the base checkpoint plus revision snapshots under
`active_learning/recognition/revisions/`, not deleted LMDB or training scratch
directories.

After promotion, obsolete manuscript checkpoint directories are pruned when they
are not one of:

- the base checkpoint
- the current active checkpoint
- the previous active checkpoint used for fallback
- the in-flight candidate
- a parent or candidate checkpoint referenced by a pending OCR job

Pruned checkpoint records remain in `registry.json` with `status="pruned"` for
lineage/audit purposes, but their model directory is removed. Set
`OCR_RUNTIME_COMPACT_CHECKPOINT_ARTIFACTS=0` to skip per-candidate compaction or
`OCR_RUNTIME_PRUNE_OBSOLETE_CHECKPOINTS=0` to keep obsolete checkpoint
directories during debugging.

### OCR runtime recipe

The GUI fine-tunes and recognises with `improved_recipe_6` (adopted 2026-10-28),
the newest OCR recipe accepted by the LLM + verifier recipe iterations and rerun
for the paper's Figure 3 (`experiments/ocr_recipe_iterations/README.md`; what
each recipe changed and why, in plain words:
`experiments/ocr_recipe_iterations/RECIPES.md`).
`ocr_active_learning_runtime._runtime_recipe()` applies that revision
(`OCR_RECIPE_REVISIONS` in `app/recognition/active_learning_recipe.py`) to the
base recipe `_base_runtime_recipe()`. Set `OCR_RUNTIME_RECIPE_REVISION` to
another revision name to change it (`current_recipe` is the base itself, the
behaviour before 2026-10-28). The experiment harness always starts from
`_base_runtime_recipe()` (its `current_recipe`) and applies its own
`--ocr-recipe`, so the GUI's choice does not change the experiments.

One page step under `improved_recipe_6`:

- BatchNorm statistics frozen; Adadelta, learning rate 0.4, batch size 1.
- Every line of every corrected page is replayed, the newest page's lines
  replicated to about half of the draws. Each draw is, with probability 0.8, a
  random affine variant of its line followed by a small random grid distortion
  (`dataset.RandomLineAffine`).
- 360 iterations, or 10 per line on earlier corrected pages, up to 2880
  (`num_iter_per_history_line`, `max_num_iter`). No validation pass; the step's
  result is the mean of the iterates over the second half (`iterate_average`).
- The checkpoint the next step continues from (`model.pth`) keeps 75% of the
  step's update; recognition uses `served.pth` next to it (parent + 50% of the
  update), recorded as the checkpoint's `inference_path` in the registry
  (`ManuscriptOcrRegistry.active_inference_checkpoint`). Rebase, fallback and
  pruning work on `model.pth` as before.
- Recognition decodes with the character LM of the corrected text: every
  page's latest supervised commit, one entry per TextLine
  (`corrected_text_lines`).

A step therefore trains 360-2880 iterations instead of 60, roughly 0.5-4 minutes
on an RTX 6000 Ada rather than ~10 s (the first page's step, fine-tune plus
promotion, took 30 s in the app-level check of 2026-10-28). Reading a page still preempts a running
step (it is requeued and restarts), so a page read while the previous page's step
runs is predicted with the checkpoint before that step. Manuscripts fine-tuned
before the switch keep their checkpoints, and later steps continue from them
with the new recipe; an `ocr_rebase` replays every corrected page with it.

The base recipe is
`DEFAULT_OCR_ACTIVE_LEARNING_RECIPE` in
`app/recognition/active_learning_recipe.py`:

- `training_policy=page_plus_random_history`
- `history_sample_line_count=10`
- `width_policy=batch_max_pad`
- `oversampling_policy=none`
- `augmentation_policy=none`
- `lr_scheduler=none`
- `optimizer=adadelta`
- `lr=0.2`
- `num_iter=60`
- `curve_metric=early_weighted_page_cer`
- `regression_guard_abs=0.005`

The shared default recipe uses `sibling_checkpoint_strategy=page_cer_selector`.
The GUI's base recipe overrides this to `best_norm_ed` unless
`OCR_RUNTIME_SIBLING_CHECKPOINT_STRATEGY` is set; revisions from
`improved_recipe_4` on set `iterate_average` themselves, so the variable only
matters for `current_recipe` to `improved_recipe_3`.

The GUI runtime does not rerun the full research verifier on every save.
Runtime candidate checkpoints are directly promoted after successful training
and recorded in the manuscript OCR registry. Future hyperparameter changes
should be evaluated on `manuscript_benchmark` (`AGENTS.md`, "Evaluation") before
replacing this runtime recipe.

## Layout Active-Learning Runtime

The app fine-tunes up to three models. OCR active learning improves the
recognition model from corrected text; layout active learning improves the
text-line GNN from corrected graphs; CRAFT active learning (JIT manuscripts
only, see "CRAFT Active-Learning Runtime") improves the character detector from
corrected nodes. They are separate opt-ins with separate lineages, and the GUI
exposes one toggle each:

- **Characters** — CRAFT. Default off, stored server-side, and disabled for
  legacy manuscripts.
- **Layout** — layout GNN. Default off; it trains a second model.
- **Text** — OCR. Default on, preserving previous behaviour.

The three switches sit under "Learn from corrections" in the top bar with fixed
labels, so the bar never changes size with the status. Each switch's colour
shows its state: grey off, green on and ready, pulsing blue learning now, amber
waiting (queued, paused while a page is read, or saved pages not learned yet),
red with "!" last update failed, striped not available. A dot on the knob means
a model trained on this manuscript is in use. The tooltip and the collapsible
Legend (hidden by default) give the full status text, and the Legend holds the
layout backfill action ("Learn from N corrected pages").

Layout state is manuscript-local and lives beside the OCR state:

```text
input_manuscripts/<manuscript>/active_learning/layout/
    registry.json
    checkpoints/<checkpoint_id>/model.pt
    revisions/<page>/rev_NNNN/gnn-format/     snapshot of the six corrected files (+ node boxes if any)
    augmentations/<page>/rev_NNNN/            cached 50 variants for replay
    training/<candidate_id>/
    profiling/
```

### Supervision boundary

Layout supervision is a **Layout Mode commit save with at least one node**:

- `saveIntent == "commit"`
- `saveScope == "layout"`
- the saved graph has at least one node

Saving asserts the layout is correct, so a page the human did not have to edit
still counts. Re-saving an unchanged graph is deduplicated by a content hash
over node positions (rounded to 0.1 px), the canonicalised edge set, region
labels, and reading directions, so it records no new revision and queues no
job. Draft autosaves and Read Mode `text_only` commits never touch layout
lineage, exactly as Layout Mode saves never become OCR supervision.

Each non-duplicate supervised revision snapshots the six `gnn-format` files
(plus `<page>_node_boxes.json` when the page has one; it is optional and never
decides whether a page counts as corrected) before any job runs, so training uses the graph as it was saved even if the
user keeps editing while the job is queued.

### Recipe

`app/pretrained_gnn/gnn_active_learning.yaml`, whose hyperparameters are
identical to the canonical experiment recipe
`experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml`:
50 augmentations per page, 20% history replay, Adam 1e-3 with 5-epoch warmup,
10 epochs, focal loss, selection on `val_textline_f1_score`, continuing the
serialized checkpoint's model object rather than rebuilding the architecture.

`deleted_node_supervision` is **disabled**, and this matters more in the GUI
than in the experiment: deleting spurious CRAFT nodes is a primary Layout Mode
action, so app pages routinely sit in the high-deletion regime where
re-inserting deleted nodes as all-negative edge supervision collapsed held-out
layout quality (`circle_new` fold_4: G-F1 0.577 -> 0.214). Keeping it off also
means training never needs the raw `gnn-dataset/` proposals. Evidence:
`experiments/downstream_ocr/GNN_SUPERVISION_FINDINGS.md`.

The production copy exists because `experiments/` is untracked (only its
PAGE-XML evaluation metrics are committed; see `METRICS.md`) and production
must not import untracked code. Keep the two in step, and take any change back
through the research harness first.

### Training schedules

Two schedules, same hyperparameters; only the data schedule differs.

- **Incremental** (`gnn_fine_tune`, one per supervised save): continues the
  manuscript's active checkpoint on the new page's 50 augmentations plus a
  deterministic 20% replay of each already-consumed page. This is the
  experiment recipe, and it is O(1) per save.
- **Pooled** (`gnn_backfill`, `gnn_rebase`): trains one checkpoint from the
  pretrained base over every saved page at once, each contributing all 50
  augmentations to every epoch, with no history subsample. Used when every page
  is already in hand, where a ladder would only approximate what pooling can do
  exactly — and where pooling is also roughly half the GPU work at ten pages.

Backfill is offered from the toggle when a manuscript has corrected pages the
layout model has not learned from yet, including pages corrected before this
feature existed: those are adopted into the registry and snapshotted first.
Recorrecting a page that already shaped the active checkpoint marks
`needs_rebase` and queues one pooled rebase rather than stacking a second step
for the same page.

### Contention: page load never blocks

This is the one place layout learning deliberately differs from OCR. Local OCR
inference is an explicit user action, so `prepare_for_interactive_ocr(...)` can
preempt and requeue a running job. GNN inference runs on **every page open**, so
the same strategy would both stall navigation and starve training, since a
requeued GNN step restarts from scratch.

Instead, `GET /semi-segment/<manuscript>/<page>` predicts with the newest
*promoted* layout checkpoint and ignores queued or running work. Nothing in the
layout runtime calls `preempt_for_interactive`. Consequences worth knowing:

- A page opened while a fine-tune is in flight uses the previous checkpoint.
  The status line says training is running; the page does not wait.
- If CUDA is out of memory because a training job holds the GPU, GNN inference
  falls back to CPU rather than failing. Inference is small, so this is a slower
  page load, not a broken one.
- `load_model_once` keys its cache on the resolved checkpoint path, so a
  promotion is picked up by the next page load with no restart.
- The registry resolves active -> previous active -> pretrained base, so a
  missing or half-written checkpoint degrades page load instead of ending it.

A page that already has saved `gnn-format` edges is returned from disk and never
re-predicted, so improving the model never overwrites human layout corrections.
Fine-tuning only affects pages not yet corrected.

The reverse also holds: training must not start underneath imminent inference.
Automatic layout jobs (`gnn_fine_tune`, `gnn_rebase`) are queued with a
`not_before` head start, `LAYOUT_RUNTIME_TRAINING_START_DELAY_SECONDS` (default
25), and every interactive read pushes that deadline back through
`defer_layout_training_for_interactive_work(...)`, which also defers queued
`craft_fine_tune` jobs (never OCR jobs). A user-requested backfill is
not deferred. Preemption remains the backstop for a job that did start: local
OCR calls `prepare_for_interactive_ocr(...)`, which cancels and requeues any
running GPU job including a layout one. This deferral was added because the
first real GUI session preempted and restarted 5 of 6 layout jobs; the head
start removes the race rather than resolving it.

### Replace With New Layout

The layout counterpart of Read Mode's Replace With New Reading, and the only way
to re-run the GNN on a page that already has a saved graph:

    GET /semi-segment/<manuscript>/<page>?relayout=1

It re-predicts edges over the page's **current** node set, so manual node
additions and deletions survive, and it carries the saved per-node region labels
forward because the node set is unchanged. Text-line labels are not carried
forward: they are the components of the edge set being replaced. Nothing is
written — the user keeps the result by saving the page or discards it by
reloading. The response reports `layoutFromSavedGraph`, which the GUI uses to
show the button only where there is something to replace.

### Checkpoint retention

Each layout checkpoint is roughly 51 MB and one is produced per corrected page,
so promotion prunes checkpoint directories the fallback ladder can no longer
reach. Protected: base, active, previous active, the in-flight candidate, and
anything a pending job still needs. Pruned records remain in `registry.json`
with `status="pruned"` for lineage. Set
`LAYOUT_RUNTIME_PRUNE_OBSOLETE_CHECKPOINTS=0` to keep them while debugging.

Layout learning is a follow-up to the save, never a gate on it. Layout artifacts
are written before the runtime is called, and a failure there is caught, logged,
and reported without failing the save.

### Job types and routing

`gnn_fine_tune`, `gnn_rebase` and `gnn_backfill` join `ocr_fine_tune` and
`ocr_rebase` on the same orchestrator, the same exclusive `gpu` lease, and one
shared state listener. `app/active_learning_jobs.py` routes both isolated job
execution and job-state events to the runtime that owns the job type, so neither
lineage writes into the other's registry. Layout jobs are isolated child
processes like OCR jobs.

Because the orchestrator runs isolated jobs as daemonic processes, and a
daemonic process may not have children, graph augmentation falls back to serial
execution there. Augmenting one page is sub-second either way.

### Routes

- `GET /manuscript/<name>/layout-active-learning` — status, including how many
  corrected pages the layout model has and has not learned from.
- `POST /manuscript/<name>/layout-active-learning/backfill` — queue one pooled
  run over every corrected page.

`POST /semi-segment/<manuscript>/<page>` accepts `layoutActiveLearningEnabled`
alongside the existing `activeLearningEnabled`, and returns
`layoutActiveLearning` plus `layoutActiveLearningQueuedJobIds`.

## CRAFT Just-In-Time Detection

Manuscripts uploaded before this feature were detected in bulk at upload
(`segment_graph.images2points`) and are **legacy**: every function in
`app/craft_detection.py` is a strict no-op for them, they are never detected
again, and nothing is written for them beyond what the app always wrote.

A manuscript is **JIT** when its `processing_settings.json` has
`"craft_detection": {"mode": "jit", "schema_version": 1}`, which `/upload`
writes. Upload then only resizes the images (`process_new_manuscript(...,
run_detection=False)`) and queues a background prefetch of the first page; no
heatmaps or raw nodes are written for the other pages. `/upload` and
`/manuscript/<name>/pages` list a JIT manuscript's pages from
`images_resized/*.jpg` and a legacy one's from `gnn-dataset/*_dims.txt`, as
before (`list_manuscript_page_ids`).

A JIT page is detected **when it is first needed**, with the manuscript's
active CRAFT checkpoint at that moment (`active_learning/craft/registry.json`,
active -> previous active -> pretrained base; no registry means base):

- `GET /semi-segment/<manuscript>/<page>` calls
  `ensure_page_detected(..., reason="open")` before GNN inference, then queues
  a background prefetch of the next page in sorted order. It is deliberately not
  inside `run_gnn_prediction_for_page`, which experiment code runs on copies.
- A promoted CRAFT checkpoint queues a prefetch of the page after the last
  opened one.

Rules:

- A page with saved `gnn-format` nodes, or a frozen provenance, is **frozen**
  and is never detected again (the fast path reads only).
- An unsaved, unfrozen page whose detection came from an older checkpoint, or
  from a page image (sha256) or `min_distance` other than the current ones, is
  **re-detected on open**. A prefetch never re-detects a page served in the
  last 10 minutes, so a page someone is correcting is not swapped underneath
  them, and never waits: a busy page lock or a busy detector means "skip".
- The page's raw detection **freezes at the first save that writes its
  corrected graph** (`freeze_page_detection`, called just before
  `generate_xml_and_images_for_page`). The GUI echoes the `detection_id` it
  loaded as `craftDetectionId`: if that detection was replaced since, it is
  restored byte-identically from the store before freezing, because the user's
  corrections were made against it; an unknown or missing id freezes the live
  detection with `supervision_usable=false`. If XML generation raises before it
  wrote the graph, the freeze is reverted.

A detection whose inputs change while it runs (page image, `min_distance`, or
the JIT marker; typically a re-upload replacing the manuscript directory) is
discarded before anything is written (`DetectionInputsChanged`).

Live files are exactly the four that upload used to write, byte for byte
(`craft_finetuning.artifacts.compute_page_artifacts` + `save_artifact_files`,
fp32, no autocast): `heatmaps/<p>.jpg`, `gnn-dataset/<p>_inputs_normalized.txt`,
`_inputs_unnormalized.txt`, `_dims.txt`. A real-GPU check on 2026-11-11 found
JIT output byte-identical to `images2points` and to the cached upload artifacts
of `vadakautuhala/3976_0002` (the cached `circular_layout/11` node files differ
only by CRLF line endings).

Per page, JIT manuscripts also get:

```text
craft_detection/pages/<p>.json               provenance of the live detection
craft_detection/store/<p>/<detection_id>/    region_score.npz (fp16, key region_score,
                                             shape (H//2, W//2)) + exact copies of the 4 files
craft_detection/locks/<p>.lock
active_learning/telemetry/craft_detection_events.jsonl
```

Provenance (schema 1): `page_id`, `detection_id` (`<checkpoint>.<utc>.<hex8>`),
`checkpoint_id`, `checkpoint_path`, `detected_at`, `reason` (open | prefetch |
save), `device`, `seconds`, `min_distance`, `image {path, sha256, w, h}`,
`heatmap_shape`, `node_count`, `score_stats {max, p99, frac_above_0.45}`,
`region_score {path, dtype}`, `served_at`, `frozen`, `frozen_at`,
`supervision_usable`, `note`, and `fusion` for anchored detections only (below).
The node files and heatmap JPEG come from the
fp32 region score; `region_score.npz` is an fp16 copy of it (rounding at most
~5e-4), kept as the teacher map for CRAFT fine-tuning targets. Writes go store
first, then the live files
(temp file + `os.replace`), then the provenance; the store keeps the live
detection and its predecessor only.

Inference outranks training here too. One detection runs at a time per process;
a page open waits for it, a prefetch does not. On CUDA out-of-memory a page open
preempts the running orchestrator job (it is requeued), retries, then falls back
to CPU; a prefetch gives up. If detection fails on open but older artifacts
exist, they are served and the failure is logged; otherwise the open fails.

`GET /semi-segment` returns `craftDetection` (`status` ∈ legacy | frozen |
current | detected | redetected | skipped, `detection_id`, `checkpoint_id`,
`node_count`, `note`) and `craftActiveLearning`.

Models stay cached between pages in two slots: the pretrained base and the
manuscript's fine-tuned checkpoint, so an anchored detection does not reload
one to run the other. A CUDA out-of-memory clears both.

### Anchored detection (fusion)

Research in CRAFT iteration 6 (`experiments/craft_recipe_iterations/it6/README.md`)
found that a fine-tuned CRAFT should not replace the base detector on dense
text: any weight update re-draws many fragile peaks. It should only edit the
base detection. Production supports this. The runtime recipe `craft_recipe_2`
turns it on (since 2026-11-14); `craft_recipe_1` checkpoints still detect alone.

- **When.** The active checkpoint is fine-tuned (not `base`) and its sidecar
  `active_learning/craft/checkpoints/<id>/detection.json` has
  `fusion.enabled: true` (written by training, see below). Otherwise detection
  is exactly as before: the base checkpoint, and any fine-tuned checkpoint
  without that sidecar or with fusion off (every `craft_recipe_1` checkpoint,
  and older ones), detect alone, byte for byte as today.
- **How** (`src/craft_finetuning/fusion.py`, `fuse_scores`). The base CRAFT
  detects the page as usual; the fine-tuned model (the editor) runs on the same
  device. Thresholds are the app's peak threshold, 0.4 of each map's range.
  - Delete a base peak where the editor's normalized score is 0.4 or below.
  - Add an editor peak where the base score is 0.4 or below and no surviving
    base peak is within `min_distance`.
  - Every other node stays where the base put it.
- **Geometry-aware rules** (`FusionConfig.geometry`; off in every recipe: screened in
  iteration 6 without a gain, kept for research).
  Scales come from the sidecar's layout geometry: `pitch` is the median
  same-line nearest-node distance of the checkpoint's training pages.
  - A deletion is vetoed if a surviving base peak is within `del_pitch` (1.5)
    pitches: text is never thinned from inside a line.
  - An addition needs `add_pitch` (0.6) pitches from every surviving peak
    instead of `min_distance`.
  - Without a usable geometry (fewer than 10 same-line neighbours), the fixed
    rules above apply.
- **Map.** With `map_mode: "orig"` (default) the published region score is the
  base map, with deleted basins set to min(base, editor) and added basins to
  max(base, editor), so no polygon shrinks except where a blob is deleted.
  `"k"` publishes the editor's own map instead.
- **Editor phase averaging.** `editor_tta_shift` (even image px, default 0)
  averages the editor's map over 4 sub-stride shifts before it decides. Base
  map and node positions are never phase-averaged.
- **Published like any detection.** The four live files, the fp16
  `region_score.npz` (the fused map), the store and the freeze rules are
  unchanged. Provenance adds `fusion`: `enabled`, `config` (the `FusionConfig`
  fields), `geometry`, `geometry_used`, `stats` (`orig_peaks`, `k_peaks`,
  `deleted`, `added`, `delete_vetoed_on_text`), `base_checkpoint_id`,
  `base_checkpoint_path`, `sidecar_path`. The detection event logs `fusion`
  stats too.
- **Choke point.** `craft_detection._detect_page` is called by every attempt of
  `_run_detection` (first try, OOM retry, CPU fallback), so a fused detection
  stays fused on every path. It calls `_detect_fn` (which tests replace with a
  fake) once per model.
- **Cost.** Two CRAFT passes per page instead of one, plus peak extraction on
  both maps.

## CRAFT Active-Learning Runtime

`app/craft_active_learning_runtime.py` and `app/manuscript_craft_registry.py`,
the third lineage, for JIT manuscripts only. Legacy manuscripts report
`available: false` and the GUI disables the toggle with a tooltip.

```text
input_manuscripts/<manuscript>/active_learning/craft/
    registry.json        schema_version 1; never written by a read
    registry.lock        filelock around every load-modify-save
    checkpoints/<id>/model.pth
    checkpoints/<id>/detection.json   detection sidecar (below)
    revisions/<page>/rev_NNNN/   mini manuscript root (below)
    training/<candidate_id>/report.json
    profiling/
```

Unlike the OCR and layout registries, reading never writes (no registry is
created by asking for status), and every mutation reloads the file under
`registry.lock` before saving it atomically, so the Flask process and a training
child cannot lose each other's updates.

**Supervision and revisions.** The boundary is the layout one: a Layout Mode
commit save with at least one node, on a page whose detection is frozen. Every
such save records a revision (deduplicated by a hash over the corrected nodes,
line labels, the drawn node boxes sidecar if present, and the frozen
`detection_id`) and snapshots a mini manuscript root that
`craft_finetuning.pages.load_page` reads unchanged: `images_resized/<p>.jpg`,
the three `gnn-dataset` files, the `gnn-format` inputs/labels/edges/dims/node
boxes, `processing_settings.json`, `page-xml-format/<p>.xml`, and the page's
`region_score.npz`. The node edit count is the raw-versus-corrected diff that
`load_page` computes. After a new snapshot, the page's older snapshots are
deleted unless one is the page's latest usable revision (the only one a job
selects) or a running or queued job references it (`in_flight_revision_refs`,
pending jobs); deletion never leaves `active_learning/craft/revisions/`.

**Training gate.** A job is queued only if the toggle is on, the detection is
`supervision_usable`, and the page has at least one effective node edit: an edit
its training target keeps under the runtime recipe (`effective_edit_count`, from
`craft_finetuning.targets.build_page_target` on the snapshot; about 0.4 s on CPU for a
dense page). A move is not one, since anchored detection cannot move a node. A save
without one records a revision and queues nothing. Revisions recorded before
2026-11-18 count their raw added plus deleted nodes (`node_edit_count`). Queued CRAFT
jobs of the same manuscript that have not started are cancelled first, because
each step replays every page. Enabling the toggle while there are unlearned
edited pages queues one job; turning it off cancels the manuscript's queued
CRAFT jobs, a job that starts while it is off does nothing, and a job that was
already training discards its candidate if the toggle is off when it would
promote. The toggle gates training only: detection always uses the latest
promoted checkpoint. The CRAFT save hook runs after the OCR hook
and before the layout hook, so its job is queued ahead of the GNN job.

**The job** (`craft_fine_tune`, isolated child process, `gpu` lease, priority
`BACKGROUND_TRAINING`, `not_before` head start
`CRAFT_RUNTIME_TRAINING_START_DELAY_SECONDS`, default 25): resolves the parent
(the active checkpoint) when it starts; takes the latest usable revision of
each page with at least one effective node edit, the 24 most recent pages
(`CRAFT_RUNTIME_MAX_TRAINING_PAGES`); loads each snapshot with `load_page`,
names it after the manuscript, and keys its stored region score
`"<manuscript>/<page>"`; then runs `craft_finetuning.train.finetune` with
`init_checkpoint = teacher_checkpoint = parent` (None for the base) and the
recipe `recipes.RUNTIME_CRAFT_RECIPE` in `src/craft_finetuning/recipes.py`
(`craft_recipe_4` since 2026-11-19; `craft_recipe_3` from 2026-11-18; `craft_recipe_2`
from 2026-11-14; `craft_recipe_1` before). Training is `craft_recipe_1`'s, plus moves,
rotation training and drawn boxes as gold labels (below).
- `craft_recipe_1` uses the full model, Adam 1e-4 with backbone 1e-5, 150 steps,
  frozen BatchNorm, active-pixel distillation to the parent checkpoint, a kept-node
  anchor and peak-window-aware additions.
- It was accepted on 2026-11-11 under its search name `craft_recipe_s150_safe`.
- Rejected candidates are only in
`experiments/craft_recipe_iterations/README.md`. Override it with
`CRAFT_RUNTIME_RECIPE_REVISION`; an unknown name fails the job, and the active
checkpoint is kept. The result is saved to a temp file and renamed to
`checkpoints/<id>/model.pth`, its detection sidecar is written next to it, and
then, under the registry lock, it is marked, promoted
(previous = old active), its revisions marked consumed, and unreachable
checkpoints pruned (only under `active_learning/craft/checkpoints/`; base,
active, previous, in-flight and pending ones are protected; the pretrained
`craft_mlt_25k.pth` is never touched). On failure the active checkpoint is
unchanged and the candidate and training directories are removed. Set
`CRAFT_RUNTIME_PRUNE_OBSOLETE_CHECKPOINTS=0` to keep old checkpoints.

**Detection sidecar** (`checkpoints/<id>/detection.json`, schema 1). Tells JIT
detection how to use the checkpoint.

- Fields: `checkpoint_id`, `parent_checkpoint_id`, `recipe`, `fusion` (the
  recipe's `FusionConfig`, from `recipes.fusion_config`), `geometry`
  (`layout_geometry` of the job's training pages: `pitch`, `line_gap`,
  `n_nodes`; null with fewer than 10 same-line neighbours), `geometry_pages`,
  `created_at`.
- Written before promotion, so no detection sees the checkpoint without it.
- It lives in the checkpoint's directory: promotion (registry pointers only)
  keeps it; pruning and failure cleanup remove it with the weights. The
  registry's checkpoint record names it (`detection_sidecar_path`).
- Written for every recipe. With `craft_recipe_1` it says `fusion.enabled:
  false`, and detection is unchanged. Checkpoints trained before the sidecar
  existed have none and also detect as before.

**`craft_recipe_4`: the runtime recipe since 2026-11-19 (user decision).**
`CRAFT_RUNTIME_RECIPE_REVISION=craft_recipe_3` runs the previous recipe. Existing lineages
continue from their active checkpoint; no page is re-detected. Each checkpoint's sidecar
decides how it detects, so a checkpoint trained before the switch keeps anchored detection
until the next fine-tune replaces it.

- **Why (Experiment D, `experiments/downstream_ocr/EXPERIMENT_D.md`).** On the toy
  manuscript, `craft_recipe_3` did not carry page 1's box corrections to the identical
  page 2. There were two causes:
  - its targets kept the base peaks: the box next to a deleted node was capped below it, and
    a pasted box lost its peak window to CRAFT's own second blob of the glyph;
  - anchored detection refuses a new node within 20 px of a base node, or where the base
    map is above 0.4.
- **Training: drawn boxes are gold labels.** This is `target.box_mode="replace"` with
  `target.box_deleted="ignore"`; `box_moves` is superseded.
  - A box always trains, is never capped, and inside its rectangle the target is the box's
    Gaussian (σ = side / 4).
  - A deleted node the user re-boxed contributes nothing: inside a box, or a move within the
    move radius, however small.
  - Clicked additions and other deletions keep `craft_recipe_3`'s rules. On a page without
    drawn boxes, the targets equal `craft_recipe_3`'s (unit-tested).
  - The training gate counts the box as an edit, so a move onto a drawn box trains.
- **Detection: no fusion.** The sidecar says `fusion.enabled: false`, so JIT detection uses
  the fine-tuned checkpoint alone, as with `craft_recipe_1`: its peaks (20 px window, as
  always) and its region score (heatmap and polygons). Before the first fine-tune, the base
  CRAFT detects, as always.
- **Validation.**
  - Toy, 3 seeds: page 2 reads ककक against कक for `craft_recipe_3`.
  - The GUI health check (`experiments/craft_recipe_iterations/jit_e2e/`) covers the no-fusion
    path.
  - Not yet validated on real manuscripts. Their ground truth has click additions only, so
    on them this recipe trains like `craft_recipe_3` but detects without anchoring, which hurt
    dense_layout when recipe 1 did it.
  - **Pending:** re-annotate the real manuscripts with drawn boxes and test there (user,
    2026-11-19).

**`craft_recipe_3`: the runtime recipe from 2026-11-18 to 2026-11-19 (user decision).**
`CRAFT_RUNTIME_RECIPE_REVISION=craft_recipe_2` runs the recipe before it.

- Training: `craft_recipe_2` plus rotation-equivariant augmentation (`aug_prob` 0.5,
  `aug_rot_deg` 180, `aug_shift_px` 8; Experiment C's `expc_craft_rot`) and box-aware
  moves (`target.box_moves`). Detection: as `craft_recipe_2`.
- **From a gesture to a Gaussian.** In Layout Mode a click-hold-drag-release draws a
  box around a character and adds a node at its centre. Since 2026-11-19 (user
  decision) a plain click no longer adds a node: it shows the hint "Drag a box around
  the character to add a point" (`ManuscriptViewer.vue`, `showPointAddHint`). Pages
  saved earlier may still hold clicked nodes (radius 0, no box), and fine-tuning keeps
  the click rules below for them. The layout save writes the box to `<page>_node_boxes.json` in heatmap px
  (GUI image px × 0.5). An added node's training Gaussian is centred on the node. A
  click takes the median blob shape of the kept nodes on its line; a box takes its own
  shape, σ = max(1.5 px, side / 4) per axis. Both take the line's median peak. Inside a
  kept node's blob the node splits that blob; elsewhere it is pasted, as the maximum
  with the teacher. Within min_distance / 2 of a surviving peak, its peak is capped at
  0.85 × that peak, so the editor never learns a peak the detector's maximum filter
  would drop.
- **Box-aware moves.** A deleted raw peak and an added node within the move radius
  (0.5 × min_distance) are paired, nearest first. A pair without a box is a move, as in
  `craft_recipe_2`: one kept detection at the raw peak, no edit. A pair with a box is
  decided by the teacher's score at the box centre, on fusion's min-max scale:
  - at most `MIN_PEAK_VALUE` (0.4): the box marks ink the detector missed, where
    anchored detection can add a node. The deleted peak trains as a negative and the
    box as a positive.
  - above it: the box re-centres the same blob, which anchored detection cannot do. The
    deleted peak is ignored (no negative, no kept-node anchor), and the box is a
    positive capped below that peak, which keeps the node.
- **Validation.** The rotation training was validated in Experiment C (in `ink_rot`
  and `rot_topo`). The box rule is not yet tested in a harness: the current ground
  truth has click additions only. It is to be screened once a dataset with drawn-box
  annotations exists.

**`craft_recipe_2`: the runtime recipe from 2026-11-14 to 2026-11-18 (user decision).**
`CRAFT_RUNTIME_RECIPE_REVISION=craft_recipe_1` runs the recipe before it.

- Training: `craft_recipe_1` plus moves (`target.move_radius_frac` 0.5). A
  deleted peak with an added node within half the peak window is one
  re-positioned detection, not a negative plus a positive; both stay kept.
- Detection: anchored with the fixed rules (`CRAFT_RECIPE_FUSION`: `geometry`
  false, `editor_tta_shift` 0, `map_mode` orig).
- **Paired results.** Mean TextEdit over 1-3 pages, 3 CRAFT seeds, with the same
  GNN_k / OCR_k:
  - dense_layout: 0.2494, against 0.2620 for `craft_recipe_1` and 0.2517 without
    CRAFT fine-tuning;
  - circular_layout: 0.3657 against 0.3643;
  - the other three manuscripts tie within 0.001.
- **Acceptance.** Pooled over the five manuscripts, the TextEdit change against
  `craft_recipe_1` is -0.0007 / -0.0004 / +0.0002 at 1 / 2 / 3 pages, and Page CER is
  lower at every depth.
  - The pre-registered stage-3 rule ("no higher at any depth") missed by 0.0002 at
    depth 3, inside seed noise.
  - The user adopted it on 2026-11-14 for removing `craft_recipe_1`'s dense_layout
    regression.
- **Experiment A harness.** `--craft-recipe craft_recipe_2` re-detects test pages with
  the same anchored detection (`experiments/downstream_ocr/craft_ladder.py`,
  `_write_fused_artifacts`). On dense_layout fold 1 it reproduced the iteration-6
  runs' node counts exactly.
- Also ported, off by default: equivariance augmentation (`RecipeConfig.aug_prob`,
  `aug_rot_deg`, `aug_shift_px`; used by `craft_recipe_3`), geometry-aware edit
  selection (`target.move_radius_pitch`, `del_offtext_pitch`,
  `add_min_pitch`), `target.use_split` / `use_paste`. With their defaults,
  training is unchanged.

**Routes.**

- `GET /manuscript/<name>/craft-active-learning` — `{available, reason,
  enabled, code, label, active_checkpoint_id, trained_page_count,
  untrained_page_count, pending_jobs}`; reads only.
- `POST /manuscript/<name>/craft-active-learning` with `{enabled}` — stores the
  toggle in the CRAFT registry; 409 for a legacy manuscript.

`POST /semi-segment/<manuscript>/<page>` accepts `craftDetectionId` and returns
`craftDetection` (the freeze result), `craftActiveLearning` and
`craftActiveLearningQueuedJobIds`.

## Job Orchestration And Device Leases

The app uses a generic job orchestrator for background work. The active
production integrations are OCR fine-tune/rebase, layout GNN
fine-tune/rebase/backfill, and CRAFT fine-tune (`craft_fine_tune`). JIT CRAFT
detection does not go through the queue (`craft_batch_infer` stays unused): it
runs in the request or prefetch thread and preempts a running job only on CUDA
out-of-memory.

The orchestrator supports:

- queued job records
- numeric priorities
- direct handlers and isolated child-process jobs
- OCR fine-tune and rebase job types
- exclusive resource leases such as `gpu`
- cancellation
- requeue-on-cancel behavior
- queue wait and runtime status reporting
- listener callbacks that mirror job state into the manuscript OCR registry

Interactive local OCR calls `prepare_for_interactive_ocr(...)`. If a lower
priority GPU job is running, the orchestrator marks it for cancellation and
requeue, sets manuscript status to `paused_for_ocr`, and waits briefly for the
resource to clear before running interactive OCR.

The device lease manager is intentionally simple: one owner per resource name.
It does not implement multi-GPU scheduling or memory-aware placement.

## Telemetry And Profiling

Production saves and jobs record structured telemetry and coarse profiling
summaries.

Telemetry includes:

- page save events in `telemetry/page_events.jsonl`
- job lifecycle events in `telemetry/job_events.jsonl`
- per-revision page edit summaries in `telemetry/page_edit_summary.json`
- unified per-page and per-manuscript human-effort summaries in
  `telemetry/human_interventions.json`
- layout edit metrics such as node additions, node deletions, edge additions,
  edge deletions, reset-heuristic count, text-region annotation deltas,
  reading-direction annotation deltas, and total layout intervention count
- text edit metrics measured against the built-in reader prediction, including
  changed line count, total edit distance, page CER, mean line CER, and
  per-line diffs
- active-learning entry decisions
- promotion and fallback summaries

Profiling includes:

- job wall time
- CUDA availability
- device name
- peak CUDA memory allocated and reserved when CUDA is available
- optional sampled CUDA traces

Set `ACTIVE_LEARNING_PROFILE_CUDA=1` to capture a sampled CUDA trace. The
current helper samples once per job family by writing a marker under the
manuscript profiling root.

Layout-save timing for the synchronous Layout Mode save to PAGE XML boundary is
off by default. Set `LAYOUT_SAVE_TIMING_ENABLED=1` before starting the Flask
backend to append chunked timing records to:

```text
app/input_manuscripts/<manuscript>/layout_analysis_output/profiling/layout_save_timings.jsonl
```

Each record covers `generate_xml_and_images_for_page()` in `app/gnn_inference.py`,
including graph materialization, connected-component label writing, reading
direction metadata, baseline PAGE XML, production `Coords` strategy application,
app line-image export, resized-image copy, and cleanup. Optional
`LAYOUT_SAVE_TIMING_LOG_DIR` and `LAYOUT_SAVE_TIMING_LOG_PATH` override the
default destination for local profiling runs.

Generated telemetry and profiling artifacts are runtime evidence, not research
source-of-truth config. A checked-in evaluator that turns these artifacts into
manuscript-level effort curves is still a known gap.

## Read Mode Previews And Exports

Read Mode can serve processed line-image previews through:

- `GET /line-image/<manuscript>/<page>/<line_numeric_id>`

The preview payload intentionally includes only lines that are non-straight
according to line-segmentation metadata or have a reading-direction annotation.
This keeps the Text Review view focused on lines where crop orientation is most
likely to matter.

`GET /semi-segment/<manuscript>/<page>` also returns `lineRegions`, mapping each
line id of `polygons` to the id of the PAGE-XML `TextRegion` holding it. Tab in
Text Review walks the lines of one region top to bottom before moving on to the
next region (regions in the order of their first line on the page), and
Shift+Tab goes back. A line outside every region counts as a region of its own,
so a page without region annotations keeps the plain top-to-bottom order.

The results ZIP route is:

- `GET /download-results/<manuscript>`

The ZIP currently includes:

- `page-xml-format/`
- `image-format/`
- `images_resized/` for annotated pages
- `ocr-training-format/` with text-line images and `gt.txt` rows for lines that
  have non-empty PAGE `Unicode` text and a matching saved line image
- `node_metrics.json` derived from the legacy `node_corrections/` summaries

The route returns `404` if no annotated PAGE XML exists for the manuscript.

The overlay export route is:

- `POST /save-overlay/<manuscript>/<page>`

It draws the current graph over the original page image when available, falls
back to the resized page image, and writes:

```text
overlay_exports/<page>_overlay.jpg
```

## Text Recovery After A Layout Change

A Layout Mode save regenerates `TextLine/Coords` and line ids and is sent with an
empty text payload, so any text the user had already corrected in Read Mode does
not survive the save. Before regenerating, the save route copies the current PAGE
XML to:

```text
layout_analysis_output/text_recovery_backups/<page>/<backup_id>.xml
```

`POST /recover-text/<manuscript>/<page>` recovers in two passes.

The **text pass** matches backup lines onto the current lines with
`0.75 * text_similarity + 0.25 * bbox_IoU` over whitespace- and joiner-stripped
text, rejects a best match within `0.04` of the runner-up as ambiguous, and never
reuses a backup line twice. Text similarity is a hard gate there, so a line whose
fresh reading is wrong recovers nothing, and a line the reader left empty is
filtered out before matching even starts.

The **geometry pass** then matches what is left using `Baseline` position alone.
A layout save only changes the lines the human edited; every other line keeps a
pixel-identical baseline and merely gets a new `structure_line_id`, so geometry
is the stable identity. Each baseline is resampled to 64 arclength-equidistant
points, and distance is the symmetric mean distance from each sample to the other
baseline's polyline, normalised by the page's median smaller-Coords-dimension. A
pair is accepted at `<= 0.08` of that unit when the runner-up is at least
`max(0.20, 4 x best)` away. Measured over 766 text-verified pairs, true pairs sit
at p90 `0.000` and max `0.09` while the nearest wrong candidate is 3+ units away,
so the accept threshold sits in a wide empty gap; sweeping it from `0.02` to
`0.30` changes nothing. (Those figures were measured with sample-to-sample
distances; sample-to-polyline is never larger.)

The distance is measured to the other *polyline*, not to its samples, because the
edited line itself must survive a small edit. Two resamplings of nearly the same
baseline put their samples at slightly different stations, and on a long line the
samples are far apart (~37 px on a 2,360 px line), so a sample-to-sample distance
read up to half that spacing for a line that had barely changed. One character
added to or removed from such a line pushed it past `0.08` and its text was lost;
replayed through the routes with a fresh (and unreadable) OCR reading in between,
sample-to-polyline restores every line, the edited one included
(`newar_sanskrit_dataset/analysis/text_recovery_scenarios.py`,
`test_geometry_pass_recovers_a_long_line_after_a_one_character_edit`).

The runner-up rule is scaled by the best distance rather than flat, because an
exact match at distance `0` is decisive however close the next line happens to
sit. A flat `0.5` floor declined perfect matches on tight layouts purely for
having a neighbour at `0.4982`. Replayed adversarially over the 766 text-verified
pairs, geometry-only matching contradicts the text pass on **0** of them.

Verified across all three released layout regimes by replaying each page against
itself with the text replaced by garbage and then by nothing: `circular_layout`
250/250 lines, `moderate_layout` 309/309, `dense_layout` 309/309. Closed circular
lines do inflate the page unit, but the median is dominated by ordinary lines, so
the unit stays in the 50-124 px range on real circular pages.

Three properties keep the geometry pass from causing harm:

- it sees only what the text pass did not consume, so it cannot take a match away
  from text evidence;
- its candidates are restricted to backup lines that carry text, so it can never
  blank a line (an early prototype without this restriction "recovered" 131 lines
  by erasing good OCR text);
- its targets include current lines whose fresh text is **empty** — invisible to
  the text pass and the safest lines to restore, since nothing is overwritten.

Matches carry `match_method` (`"text"` or `"baseline_geometry"`), and the plan
reports `text_matched_line_count`, `geometry_matched_line_count`, and
`geometry_matched_line_ids`. Text Review draws text-verified recoveries normally,
geometry recoveries in **amber** ("matched by position only — check that the text
belongs to the line"), and unmatched lines in **red**. `unrecovered_line_ids`
still lists only lines that carry text: an empty line geometry could not place is
not a failed recovery, and reddening every such line after a re-read would drown
the signal.

Measured over 65 pages of real backups, replaying each page's recorded OCR
prediction as the post-re-read text and its reviewed text as the backup: the text
pass alone recovers **77.9%** of human-corrected lines. Adding the geometry pass,
and counting only lines whose baseline actually survives a real layout save,
takes that to **94.3%** — about one corrected line in five lost today, versus one
in eighteen. Pass-1 output is unchanged on all 65 pages.

Recovery is opt-in, so the risk is a user who edits the fresh reading without
pressing `Recover Text` and strands the earlier work. Each backup therefore also
records `had_read_mode_annotations`, classified at backup time by
`ManuscriptOcrRegistry.has_read_mode_annotations(...)`. Page text counts as
annotated when either:

- the OCR registry has a Text Review revision for the page — a supervised
  commit, or a draft autosave, which only fires on a dirty text draft (Layout
  Mode saves are non-supervised commits and do not qualify); or
- the page carries Unicode text that is not identical to the last prediction
  this app recorded for it.

The second condition exists because in-tool history is not the only source of
annotated text. Manuscripts transcribed elsewhere and imported as PAGE XML —
`dense_layout`, `moderate_layout`, `circular_layout`, and the legacy conversions
described in each manuscript's `CONVERSION.md` — carry human transcription on
every page with no registry revisions and no predictions, and a
revision-only test called them unannotated. Across the manuscripts currently in
`app/input_manuscripts/`, the revision-only test protected 97 of 134 transcribed
pages; the current test protects all 134. Text that still matches the recorded
prediction verbatim is not an annotation and does not warn.

The flag is surfaced in `pageWorkflow.text_recovery` and is `null` on backups
written before it existed; consumers must treat `null` as "may hold
annotations".

Read Mode raises a modal on the first edit attempt — clicking a line, tabbing to
one, or typing into a focused one — and on a Text Review commit (`S`,
`Shift+S`, save-on-leave), when recovery is available, the backup is
unanswered, and `had_read_mode_annotations` is not `false`. The commit check
exists because committing a fresh reading without ever editing it would
otherwise bury the backed-up text with no prompt at all; the commit is not sent,
and the user saves again after answering.

The answer is stored with the backup, on the server, as an `answer` object in
the backup's metadata JSON (`recovered`, `declined`, or `migrated`), and
surfaced as `pageWorkflow.text_recovery.answer`. So the user is asked once per
layout change in any browser, and a new layout save, which writes a new
backup, asks again. `POST /recover-text` records `recovered`;
`POST /text-recovery-answer/<manuscript>/<page>` (`{"backupId"}`) records
`declined`. Only the latest backup can be answered, and writing an answer keeps
the metadata file's mtime, since the latest backup is chosen by mtime.

Recovering writes into the page XML at once, so it is guarded against putting
old text over newer text by mistake:

- the GUI sends the `backupId` it showed; a different latest backup returns
  `409 backup_changed`;
- once the backup is answered, the page's text may be newer than the backup, so
  recovery returns `409 already_answered` unless the request carries
  `confirmAnswered: true`, which the GUI sends only after a confirmation dialog;
- every recovery first copies the page XML to
  `text_recovery_backups/<page>/before_recovery/<utc>.xml`, recorded in the
  answer as `before_recovery_snapshot`.

A layout save of a page with no text writes no backup. Before this, a second
layout save before any recovery wrote an empty backup that became the latest one
and hid the backup that still held the text.

The recorded `backup_xml` path is relative to the server's working directory, so
the loader reads the backup's XML from next to its metadata file. (It used to
resolve the recorded path against the backup folder, never found it, and fell
back to a listing that ignored the metadata: `had_read_mode_annotations`,
`backed_up_at`, and answers were silently dropped.)

`app/scripts/mark_old_text_recovery_backups.py` marks the latest backup of a
page `migrated` only when recovering could not restore anything the page lacks:
Recover would change no line, or every line it would change was edited after the
layout change (it differs from the OCR reading the registry recorded after the
backup). A page with a changed line still equal to that reading keeps its prompt
and is listed. Dry run unless `--apply`; it never modifies page text.

This classification is read-only with respect to active learning. It adds one
registry load to a layout save, reads revisions and the recorded prediction, and
changes no supervision boundary, job, or checkpoint lineage.

## Known Production Limitations

- Restart, interruption, and rebuild hardening for the live OCR runtime is still
  shallow. See `docs/exec-plans/tech-debt-tracker.md`.
- The runtime records useful telemetry, but there is not yet a checked-in
  evaluator that turns it into human-effort curves.
- `app/app.py` still mixes route handlers, legacy node-correction logging,
  PAGE-XML generation orchestration, OCR recognition startup, and
  active-learning queueing.
- `app/app.py` still appends `app/recognition` to `sys.path` for local OCR
  imports.
- The device lease manager provides exclusive single-resource locking, not full
  multi-device scheduling.
- `craft_recipe_2` removed `craft_recipe_1`'s dense_layout regression, but on the
  other manuscripts it only ties `craft_recipe_1` (see "Purpose And Scope").
  Recipe refinement for all three models is future work.
- JIT CRAFT detection runs in the Flask process (one at a time) and keeps up to
  two CRAFT models cached (the pretrained base and one fine-tuned checkpoint)
  on the GPU it first chose; it does not move between GPUs as their load
  changes. Switching between manuscripts with different fine-tuned checkpoints
  still reloads that slot. Re-uploading a legacy manuscript's name replaces it
  with a new JIT manuscript, as any re-upload replaces the directory.
- Anchored detection runs two CRAFT passes per page. A fused page's stored
  detection (raw nodes and `region_score.npz`) is the fused one, so later
  fine-tuning on that page starts from the fused map; the iteration-6 research
  trained on base-detector artifacts. With `craft_recipe_2` as the runtime recipe,
  every fine-tuned JIT detection is fused.
- The slow OCR study can still hit Windows `conda run` Unicode output issues;
  trust generated artifacts or use a direct environment Python fallback as
  described in `RESEARCH_HARNESS.md`.

## Runtime Validation Commands

Run these from the repository root in the `gnn_layout` environment.

Job orchestrator:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python -m unittest app.tests.test_job_orchestrator_unit -v
```

Manuscript OCR registry:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python -m unittest app.tests.test_manuscript_ocr_registry_unit -v
```

OCR active-learning runtime and backend behavior:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python -m unittest app.tests.test_recognition_active_learning_unit -v
conda run -n gnn_layout python -m unittest app.tests.test_recognition_active_learning_backend_unit -v
```

Telemetry and profiling:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python -m unittest app.tests.test_recognition_telemetry_unit -v
conda run -n gnn_layout python -m unittest app.tests.test_profiling_unit -v
```

Layout active learning. The unit tests are fast and need no GPU; the two
end-to-end suites train for real and need the pretrained GNN checkpoint, the
released ground-truth graphs, and (for the joint suite) the base OCR
checkpoint. They skip cleanly when those are absent:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python -m unittest app.tests.test_layout_active_learning_unit -v
conda run -n gnn_layout python -m unittest app.tests.test_layout_active_learning_e2e -v
conda run -n gnn_layout python -m unittest app.tests.test_active_learning_joint_e2e -v
```

`test_layout_active_learning_e2e` is the evidence that fine-tuning works, in
two directions. It trains on the three pages of the released `circular_layout`
fold_1 and scores the six held-out pages on their ground-truth node set, so
predicted and ground-truth edges are directly comparable. It also runs a
falsifiable check: one page corrected under a deliberately absurd convention
(every node isolated, no edges) must make the model decline to connect nodes on
a different, never-seen page. Observed on an RTX 6000 Ada:

| Check | Held-out measure | Before | After |
| --- | --- | --- | --- |
| Normal, 3 pages, incremental | text-line F1 | 0.7962 | 0.9063 |
| Normal, 3 pages, pooled backfill | text-line F1 | 0.7962 | 0.9086 |
| Extreme, 1 page, all edges deleted | predicted positive-edge rate | 0.1083 | 0.0001 |

Production strategy, crop behavior, and adoption:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python -m unittest app.tests.test_line_segmentation_strategy_unit -v
conda run -n gnn_layout python -m unittest app.tests.test_strategy_ablation_config_unit -v
conda run -n gnn_layout python -m unittest app.tests.test_strategy_adoption_unit -v
conda run -n gnn_layout python -m unittest app.tests.test_strategy_aware_ocr_crops_unit -v
```

Read Mode previews and export behavior:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python -m unittest app.tests.test_read_mode_line_image_previews_unit -v
conda run -n gnn_layout python -m unittest app.tests.test_download_results_export_unit -v
```

CRAFT just-in-time detection and CRAFT active learning. Fast, no GPU: a fake
detector and a monkeypatched `finetune` stand in for CRAFT. Run from `app/`:

```powershell
$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python -m unittest tests.test_craft_jit_detection_unit -v
conda run -n gnn_layout python -m unittest tests.test_craft_active_learning_unit -v
conda run -n gnn_layout python -m unittest tests.test_craft_anchored_detection_unit -v
conda run -n gnn_layout python -m unittest tests.test_craft_fusion_unit -v
```

All three models together, JIT detection and background fine-tuning, on a real
GPU. It runs for a few minutes and needs under 10 GB.
`experiments/craft_recipe_iterations/jit_e2e/health_check_three_models.py`
drives the real Flask routes (`app.test_client()`) and the real orchestrator
against a throwaway JIT manuscript, built under its own folder from three
`circular_layout` images:

- upload resizes only;
- JIT detection, GNN layout and prefetch;
- a Layout Mode commit queues CRAFT and GNN jobs, and a Read Mode commit queues an
  OCR job;
- a page load does not wait on training;
- all three models promote;
- the next page uses the promoted CRAFT, GNN and OCR checkpoints;
- the frozen page stays frozen;
- `app/input_manuscripts/` is unchanged.

It writes `health_check_result.json` beside itself. After a pass it deletes its throwaway manuscript; after a failure it keeps it for debugging.

```bash
CUDA_VISIBLE_DEVICES=<free gpu> python experiments/craft_recipe_iterations/jit_e2e/health_check_three_models.py
```

Pipeline changes (recipes, text-line strategies) are evaluated on
`/mnt/ssd/kartik/manuscript_benchmark` (see `AGENTS.md`, "Evaluation"). The older research
gates, slow OCR policy studies and text-line strategy promotion are documented in
`RESEARCH_HARNESS.md`, outdated since 2026-12-02.
