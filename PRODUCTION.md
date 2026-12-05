# Production GUI App

This document describes the production behavior of the semi-automatic
annotation and OCR app under `app/`: GUI runtime behavior, saved manuscript
state, the text-line strategy, local OCR inference, Gemini OCR integration,
exports, active-learning jobs, telemetry, and operational validation.

The app is one *method* of the method-agnostic benchmark `manuscript_benchmark`
(a separate repository, release planned), checked out beside this one as
`../manuscript_benchmark`. `benchmark_adapter/run_method.py` runs the production
app there (see `benchmark_adapter/README.md`).

## Purpose And Scope

The app supports manuscript digitization with human correction in the loop:

- layout correction by adding and deleting graph nodes (a node is added by
  dragging a box around a character)
- graph correction by adding and deleting edges
- text-line and text-region grouping
- optional reading-direction annotation for ambiguous lines
- PAGE XML generation
- OCR through Gemini or the local OCR checkpoint family
- manual OCR text correction
- PAGE XML, line-image, OCR-training-format and resized-image export
- manuscript-local active learning for three models, as three separate opt-ins:
  the local OCR model, the layout GNN, and the CRAFT character detector

## One Configuration

The app runs one fixed configuration. Its names identify it in stored state
(registries, checkpoint sidecars, line-segmentation metadata) and in benchmark
results:

| Component | Name | Defined in |
| --- | --- | --- |
| OCR fine-tuning and decoding | `improved_recipe_6` | `RUNTIME_OCR_RECIPE`, `RUNTIME_OCR_RECIPE_NAME` in `app/recognition/active_learning_recipe.py` |
| Layout GNN fine-tuning | - | `app/pretrained_gnn/gnn_active_learning.yaml` |
| CRAFT fine-tuning | `craft_recipe_4` | `RUNTIME_CRAFT_RECIPE`, `recipe_config()` in `src/craft_finetuning/recipes.py` |
| Text-line polygons and OCR crops | `local_polygons_stable_unwrap_v3` | `PRODUCTION_STRATEGY_NAME` in `app/recognition/line_segmentation/strategy_config.py`; `PRODUCTION_STRATEGY_RUNTIME_CONFIG` in `app/recognition/line_segmentation/runtime_config.py` |

There are no alternative recipes or strategies in the code, and no environment
variable selects one. The OCR recipe refuses any other value of its fixed policy
fields, and the text-line code raises `ValueError` for any other strategy name.
A different recipe or strategy is a different candidate method: compare it on
the benchmark from its own branch or git worktree (`benchmark_adapter/README.md`),
on TextEdit and Page CER against the ground-truth transcriptions, with one
configuration for every manuscript.

The environment variables the app reads are credentials and opt-in diagnostics;
none changes what a model learns or predicts: `GEMINI_API_KEY`,
`GEMINI_OCR_TIMEOUT_SECONDS`, `APP_PIPELINE_VISUALIZATION`,
`LAYOUT_EFFORT_LOGGING_ENABLED`, `LAYOUT_EFFORT_LOG_DIR`,
`LAYOUT_SAVE_TIMING_ENABLED`, `LAYOUT_SAVE_TIMING_LOG_DIR`,
`LAYOUT_SAVE_TIMING_LOG_PATH` and `ACTIVE_LEARNING_PROFILE_CUDA`. GPU selection
honours `CUDA_VISIBLE_DEVICES`.

## Runtime Source Files

- Backend and frontend: `app/app.py` (routes), `app/frontend/`,
  `app/inference.py` (upload resize: `resize_manuscript_images`),
  `app/gnn_inference.py` (GNN inference and layout saves),
  `app/layout_node_boxes.py`, `app/text_recovery.py`,
  `app/segmentation/segment_graph.py` (`get_least_used_gpu`).
- Jobs: `app/job_orchestrator.py`, `app/device_leases.py`,
  `app/active_learning_jobs.py`.
- OCR: `app/ocr_active_learning_runtime.py`, `app/manuscript_ocr_registry.py`,
  `app/ocr_model_manager.py`, and in `app/recognition/`:
  `active_learning.py`, `active_learning_recipe.py`, `auto_orientation.py`,
  `console.py`, `ctc_lm_decoder.py`, `dataset.py`, `lmdb_tools.py`, `model.py`,
  `modules/`, `ocr_defaults.py`, `pagexml_line_dataset.py`,
  `recognize_manuscript_text_v2_pretrained.py`, `text_alphabet.py`, `train.py`,
  `utils.py`.
- Text lines and crops, in `app/recognition/line_segmentation/`:
  `strategy_config.py`, `runtime_config.py`, `local_polygons_stable_unwrap.py`,
  `geometry.py`, `unwrap.py`, `ocr_crops.py`, `pagexml.py`,
  `reading_direction.py`, `types.py`.
- Layout GNN learning: `app/layout_active_learning_runtime.py`,
  `app/manuscript_layout_registry.py`,
  `app/pretrained_gnn/gnn_active_learning.yaml`,
  `src/gnn_training/gnn_finetuning.py`.
- CRAFT: `app/craft_detection.py`, `app/craft_active_learning_runtime.py`,
  `app/manuscript_craft_registry.py`, and `src/craft_finetuning/` (imported,
  not owned, by the app: `artifacts.py`, `detection.py`, `geometry.py`,
  `pages.py`, `recipes.py`, `targets.py`, `train.py`).
- Telemetry and diagnostics: `app/telemetry.py`, `app/profiling.py`,
  `app/layout_effort_logging.py`, `app/pipeline_visualization.py`,
  `app/visualize_layout_corrections.py`.

GNN checkpoints (`app/pretrained_gnn/v2.pt` and every fine-tuned one) are
pickles of `gnn_training.training.models.gnn_models` classes; do not move or
rename that module. The tests are listed under "Runtime Validation Commands".

## Manuscript Runtime State

The Flask backend stores manuscripts under `app/input_manuscripts/<manuscript>/`.
Important manuscript-local paths include:

- `images/`: uploaded original images.
- `images_resized/`: images resized for layout processing; also the page list
  (`list_manuscript_page_ids` in `app/craft_detection.py`).
- `heatmaps/`: CRAFT heatmaps.
- `gnn-dataset/`: initial graph-format files (raw CRAFT peaks and dimensions).
  `heatmaps/` and `gnn-dataset/` are written page by page, when a page is first
  needed (see "CRAFT Just-In-Time Detection").
- `processing_settings.json`: upload-time processing settings:
  `target_longest_side`, `min_distance`, the optional
  `line_segmentation_args.BINARIZE_THRESHOLD` override, the
  `pipeline_visualization` setting, and the just-in-time detection marker
  `"craft_detection": {"mode": "jit", "schema_version": 1}`
  (`craft_detection.jit_marker()`), which every upload writes.
- `craft_detection/`: per-page detection provenance, the versioned detection
  store, and page locks.
- `visualizations/<page>/`: optional, disposable pipeline-stage images and a
  `manifest.json`. These are diagnostics only and are never read by layout,
  OCR, exports, or active learning.
- `node_corrections/`: cumulative per-page node-correction counters used by the
  download metrics export.
- `layout_analysis_output/gnn-format/`: corrected graph, labels, and dimensions
  written by layout saves. A page whose nodes were added by dragging a box
  around a character in Layout Mode also gets `<page>_node_boxes.json`
  (`{"schema_version": 1, "coordinate_space": "heatmap", "boxes": {"<node
  index>": [x0, y0, x1, y1]}}`, heatmap px = GUI image px * 0.5, indexed like
  `_inputs_unnormalized.txt`). Each layout save rewrites it, or removes it when
  no node has a box, and page load reattaches the boxes to their nodes
  (`app/layout_node_boxes.py`). CRAFT fine-tuning reads it as the exact
  character extent, and the text-line strategy builds boxed characters'
  polygons from it.
- `layout_analysis_output/_baseline_page_xml/`: baseline-only PAGE XML produced
  from the corrected graph before the text-line strategy writes final `Coords`.
- `layout_analysis_output/page-xml-format/`: final PAGE XML plus sibling
  line-segmentation and reading-direction metadata sidecars.
- `layout_analysis_output/image-format/`: app line images organized by page and
  text region.
- `layout_analysis_output/images_resized/`: resized images copied beside saved
  PAGE XML for export and OCR.
- `layout_analysis_output/text_recovery_backups/`: PAGE XML backups taken
  before layout saves (see "Text Recovery After A Layout Change").
- `layout_analysis_output/layout_effort.json`: per-page layout effort log (see
  "Telemetry And Profiling").
- `active_learning/recognition/`: manuscript-local OCR registry, revisions,
  checkpoints, prepared pages, telemetry, profiling, and job state.
- `active_learning/layout/`: the same for the layout GNN: registry, corrected
  graph snapshots per revision, cached augmentations, checkpoints, training runs,
  and profiling.
- `active_learning/craft/`: the same for the CRAFT character detector.
- `active_learning/telemetry/`: shared across all lineages.

Uploading a manuscript name that already exists replaces that manuscript
directory (`/upload` in `app/app.py`). Treat manuscript names as mutable working
folders, not archival identifiers.

## Optional Pipeline Visualizations

Pipeline visualizations are an opt-in diagnostic with no switch in the GUI.
Set `APP_PIPELINE_VISUALIZATION=true` before an upload (the upload records the
value as `pipeline_visualization.enabled` in `processing_settings.json`; the
`/upload` form field `pipelineVisualizationEnabled` overrides it), or set
`pipeline_visualization.enabled` in a manuscript's `processing_settings.json`,
which takes precedence over the environment variable. When enabled,
`app/pipeline_visualization.py` records the following artifacts for a page
under `visualizations/<page>/`:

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

Stages 1--3 are queued after each fresh CRAFT detection of a page (first open,
prefetch, or re-detection). Stages 4--6 are queued after a layout save, but the
combined graph comparison is written only when the frontend supplies a real
pre-correction versus corrected graph difference. The manifest marks
unavailable downstream stages as `pending`; the app never invents ground truth
before a human save.

For a committed Read Mode text save, the sidecar copies the current PAGE XML
immediately before the save to `07_ocr_predictions_page.xml`, then copies the
updated PAGE XML to `08_ocr_ground_truth_page.xml`. These two snapshots are
created synchronously around the XML update so a later background task cannot
replace the OCR prediction before it is captured. The background sidecar then
writes `07_08_ocr_text_correction_diff.jpg`, its UTF-8 metrics JSON, and one
losslessly rendered PNG per line under `07_08_ocr_text_correction_diff/`.

The sidecar is best effort: it has a separate daemon worker, serializes its own
writes, and logs an error without changing the upload, layout-save, or OCR
result. `max_line_previews` in `processing_settings.json` controls the
contact-sheet cap (default 24, bounded to 1--100).

## Headless Layout-Correction Overlay

`app/visualize_layout_corrections.py` creates one standalone image without
starting Flask or the frontend:

```bash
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
append the legend. Counts are net graph differences; an edit that was later
undone has no surviving location to draw.

## Text-Line Strategy

The text-line strategy is `local_polygons_stable_unwrap_v3`
(`PRODUCTION_STRATEGY_NAME` in
`app/recognition/line_segmentation/strategy_config.py`), implemented by
`LocalPolygonsStableUnwrapStrategy` in
`app/recognition/line_segmentation/local_polygons_stable_unwrap.py` and applied
by `apply_text_line_segmentation_strategy(...)`
(`app/recognition/line_segmentation/__init__.py`). Every Layout Mode save writes
the strategy's name into the page's line-segmentation metadata.

The strategy turns each corrected text line (its baseline and the CRAFT
heatmap) into a local polygon, writes it as PAGE `Coords`, and records in the
line metadata the stable unwrap the OCR crop uses. Its runtime config is
`PRODUCTION_STRATEGY_RUNTIME_CONFIG` in
`app/recognition/line_segmentation/runtime_config.py`, returned by
`get_strategy_runtime_config()` and overlaid with the manuscript's
`line_segmentation_args` from `processing_settings.json`:

- `BINARIZE_THRESHOLD=0.45` (a manuscript may override it).
- `image_fallback_when_no_heatmap_components=True`: if a corrected text line
  has no assigned heatmap components, the strategy remaps a wider local strip
  around the corrected baseline, runs adaptive binarization on the page image,
  assigns nearby foreground islands to the line's anchors, and uses those
  island bounds plus padding for PAGE `Coords`. If no plausible foreground is
  found, it falls back to a minimum-width baseline band.
- `anchor_window_clip_enabled=True`: for short or sparse non-closed corrected
  lines, the remaining heatmap/fallback rectangles are clipped to
  spacing-aware anchor windows around the human-corrected node or baseline
  anchors. Multi-anchor windows scale from local anchor spacing; one-node point
  lines use fixed point caps because there is no spacing estimate. This is a
  final narrowing pass after the local polygon cleanup (including adjacent-line
  up/down cleanup); it only intersects the remaining rectangles with the anchor
  neighborhood.
- `ink_completion_px` 10: a dark-ink component that touches a line's mask and
  ends within 10 px of it is added to the mask whole (matras, vowel signs,
  anusvara).
- `baseline_single_pass`, `ring_close_min_turns` 0.875, `ring_check_closed`:
  baseline topology repairs. The GNN export's backtracking walk of a line with
  a spur is read as its longest simple path; an open near-complete ring is
  closed, so the ring code cuts it at the top; a closed walk that is not
  ring-like is read as an open line. Lines with a reading-direction annotation
  are never touched. The repairs change the baseline every unwrap walks, so the
  strategy records them per line (`baseline_topology_repairs` in the
  line-segmentation metadata) and the crop layer hands them to the unwrap
  ("OCR Crop Boundary").
- `character_box_mode: "replace"`: the character boxes the annotator drew in
  Layout Mode. At every layout save `app/gnn_inference.py` reads the page's
  `<page>_node_boxes.json` sidecar and passes the boxes, grouped by line, in the
  strategy config (`character_boxes_by_line_id`, page-image px). On a line with
  boxes:
  - each box is an exact component of its line, and a heatmap component more
    than half of whose pixels lie inside the boxes is dropped (one that only
    partly overlaps a box is kept for its unboxed part);
  - each box is linked to its neighbours along the line, so it never becomes a
    separate piece of the mask;
  - over each box's span along the line, the mask is trimmed to the box's
    extent across the line and the box is filled, so bridges, anchors, pads and
    ink completion make a boxed character's crop neither too small nor too big.

  Lines without boxes are unaffected by this key.

OCR fine-tuning skips lines traced through only 1 or 2 nodes
(`MIN_FINETUNE_BASELINE_NODE_COUNT = 3` in
`app/recognition/pagexml_line_dataset.py`).

A page keeps the polygons, metadata and crops it was saved with until its next
Layout Mode save. Pages whose metadata still names
`local_polygons_stable_unwrap_v2` (the same code without drawn character boxes)
are cropped from their stored polygons exactly as before
(`UNWRAPPED_STRATEGY_NAMES` in `app/recognition/line_segmentation/unwrap.py`).

## Layout Save Boundary

Layout saves start from the live corrected GUI graph, sent to
`POST /semi-segment/<manuscript>/<page>`. The frontend sends `saveScope` and
`saveIntent`:

- `saveScope == "layout"` regenerates layout artifacts.
- `saveScope == "text_only"` updates text in existing PAGE XML.
- `saveIntent == "commit"` is an explicit user save.
- `saveIntent == "draft"` is background Text Review autosave state.

For layout saves, `generate_xml_and_images_for_page()` in `app/gnn_inference.py`
does the layout work:

1. Converts the corrected GUI graph into graph-format files.
2. Includes manual node and edge edits.
3. Recomputes connected-component text-line labels from saved graph edges.
4. Includes text-region labels.
5. Resolves optional reading-direction annotations.
6. Writes baseline PAGE XML under `_baseline_page_xml/`.
7. Loads the strategy's runtime config, plus manuscript processing overrides
   from `processing_settings.json`, the reading-direction annotations and the
   drawn character boxes.
8. Applies `apply_text_line_segmentation_strategy(...)`.
9. Writes final PAGE `TextLine/Coords`.
10. Writes sibling `<page>_line_segmentation_metadata.json`.
11. Writes app line images through the shared OCR crop layer.
12. Copies the resized page image into `layout_analysis_output/images_resized/`.

For text-only saves, `update_page_text_content()` updates PAGE `TextEquiv`
content in place and does not regenerate layout geometry or line images.

The save route also updates the cumulative `node_corrections/<page>.json`
counters. Those counters are used by the ZIP export's `node_metrics.json`; they
are not the active-learning or human-effort source of truth. Use
`active_learning/telemetry/human_interventions.json` for unified
intervention logging.

## Reading Direction And Layout Staleness

Layout mode supports optional reading-direction annotations for line orientation
and unwrap ambiguity. In the frontend, holding `q` and hovering records a
cross-line cut. The backend normalizes the cut into component node indices, cut
start, end and midpoint, a unit reading-direction tangent, and source and
timestamp metadata.

On save, `app/recognition/line_segmentation/reading_direction.py` resolves each
annotation against the current final text-line components by node overlap. An
annotation that cannot be normalized or no longer matches a current component is
stored as stale and is not used for crop orientation. Reading-direction metadata
is saved beside PAGE XML as `<page>_reading_direction_metadata.json`.

For a single-node text line, the resolved reading direction supplies the local
station axis and the cross-cut supplies the local normal axis used for PAGE
`Coords` construction and OCR crop unwrapping. Without a valid annotation, point
baselines default to horizontal.

The layout fingerprint used by Text Review state includes canonicalized PAGE
`Coords`, canonicalized `Baseline` points, and the reading-direction metadata
payload. If the layout changes after OCR prediction or text review, the page
workflow can report stale states such as `stale_layout` or
`ground_truth_stale_layout`. This protects reread/review workflows, but it is
separate from validating the line-segmentation metadata sidecar.

## OCR Crop Boundary

OCR crop preparation is centralized in
`app/recognition/line_segmentation/ocr_crops.py`. Its inputs are the saved PAGE
`TextLine/Coords` and `Baseline`, the optional sibling line-segmentation
metadata (`<page>_line_segmentation_metadata.json`), and optional
reading-direction metadata copied into line metadata. The same crop boundary is
used by:

- app line-image export in `app/gnn_inference.py`
- local OCR inference in `app/recognition/recognize_manuscript_text_v2_pretrained.py`
- active-learning page preparation in `app/recognition/pagexml_line_dataset.py`
- manuscript-aware OCR inference in `app/ocr_model_manager.py`

Each of these callers computes the page median gray once per page and passes it
as `crop_config["page_median_color"]`; both the unwrap and masked crops fill
out-of-line pixels with it.

Layout saves write line metadata requesting
`crop_model = "local_polygon_stable_unwrap"`. If strategy metadata is valid and
requests a supported unwrap crop model, the crop layer unwraps the line with
stable arclength/tangent unwrapping and vectorized remap grids. The unwrap
takes the line's station and normal extents
(`local_s_min`/`max`, `local_n_min`/`max`) and its baseline-topology repairs
(`baseline_topology_repairs`) from that metadata, so a crop cut without the
strategy config (OCR inference, OCR training) follows the polygon the strategy
built. A key the caller's `crop_config` sets is never overridden. App
line-image export passes the strategy config, whose `minimum_half_width_px` is
12; OCR inference and training crops pass only the page median, so their
unwrap uses the unwrap default of 8. If metadata is missing, malformed,
unsupported, non-unwrapped for an unwrap strategy, or unwrap guards fail, OCR
crop preparation falls back to the masked PAGE `Coords` crop.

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

Active-learning revision snapshots copy PAGE XML, line-segmentation metadata,
reading-direction metadata, and the resized page image. Revision training then
prepares OCR crops from the snapshot PAGE XML plus snapshot metadata; it does
not require heatmaps.

## Local OCR And Gemini Runtime

The local OCR runtime uses the EasyOCR-style Sanskrit checkpoint family
(ResNet + BiLSTM + CTC). The base pretrained checkpoint is
`app/recognition/pretrained_model/vadakautuhala.pth`. Do not treat it as
mutable; fine-tuned checkpoints belong in manuscript-local runtime artifact
folders.

Local OCR inference reads each line at its natural width: resized to height 50
with the aspect ratio kept, width capped at 2000, and no right padding beyond
the 32-pixel CTC minimum. `get_model_config` in
`recognize_manuscript_text_v2_pretrained.py` takes the width policy from
`RUNTIME_OCR_RECIPE.width_policy` (`batch_max_pad`), so inference sees the same
input width as fine-tuning. Inference batch size is pinned to 1, because
`batch_max_pad` pads a batch to its widest line and larger batches would make a
line's text depend on the other lines in its batch. Lines are decoded as the
runtime recipe says (see [OCR runtime recipe](#ocr-runtime-recipe)): by CTC
beam search with a character language model of the manuscript's corrected text
(`ocr_active_learning_runtime.recognition_decoder`,
`recognition/ctc_lm_decoder.py`), and greedily while no page has been committed
with text.

Both decoders keep spaces (`CTCLabelConverter.decode` in `recognition/utils.py`,
`CtcCharLmDecoder`): the space is an ordinary output class, fine-tuning labels keep
the corrected text's spaces, and a decoded line has its runs of spaces collapsed and
its ends trimmed. A manuscript whose corrected text divides words is therefore read
with spaces, while the language model of a manuscript written without them keeps
spaces rare.

**Double danda.** The ground truth writes a double danda as `॥` (U+0965), a
single one as `।` (U+0964); odd runs pair from the left (`।।।` is `॥।`). The OCR
character set has no `॥`, and the training loader deletes characters outside the
set, so `recognition/text_alphabet.py` maps between the two: training labels
(`LmdbDataset`) and the decoder's language-model text (`CtcCharLmDecoder`) see
`॥` as `।।`; every prediction (`ocr_defaults` inference, the GUI's
`process_page_xml`) has its danda pairs written back as `॥`. A Read Mode save
pairs any typed `।।` into `॥` (`_pair_dandas_in_text_content` in `app.py`);
nothing else in the text, spaces included, is changed on save.
`app/scripts/apply_text_conventions.py` (rules `pair_double_dandas`,
`zero_width_joiner`) and `app/scripts/check_manuscript_hygiene.py` apply and
check the same convention on manuscript ground truth. Scores computed on text
with `॥` are not comparable to scores on text with `।।` (one character against
two).

The app is manuscript-aware. Local OCR inference loads the current manuscript
checkpoint from the manuscript OCR registry instead of assuming one global
active model. If no manuscript-local active checkpoint exists, the app
falls back to the base checkpoint. If the active checkpoint is missing, the
registry tries the previous active checkpoint and then the base checkpoint,
recording the fallback.

Recognition is requested with `POST /recognize-text` (`recognitionEngine`
`local` or `gemini`); `GET /recognition/readers` reports the available readers.
The default reader is local OCR. Gemini is available only when `GEMINI_API_KEY`
is configured in the server environment. Gemini request timeout is controlled
by `GEMINI_OCR_TIMEOUT_SECONDS`; invalid values fall back to 45 seconds and
valid values are clamped to 5 through 300 seconds. Gemini failures return
retryable recovery metadata with local OCR listed as the fallback reader.

OCR predictions are not supervised training data by themselves. Both local OCR
and Gemini predictions are recorded in the manuscript OCR registry with the
predicted lines, the recognition engine, the checkpoint id and path (local OCR),
confidences when available, the layout fingerprint, and a timestamp.

Corrected Gemini predictions can still become supervised local OCR training data
after the user commits them in Text Review. Gemini is a prediction source, not a
checkpoint lineage.

## OCR Active-Learning Runtime

The runtime stores manuscript-local active-learning state under
`app/input_manuscripts/<manuscript>/active_learning/recognition/`. This state
includes `registry.json` (page revisions, active and candidate
checkpoint lineage, promotion summaries, fallback state, `needs_rebase`
tracking, pending jobs), revision snapshots of PAGE XML, sidecars and images,
prepared pages, training artifacts, and profiling summaries; telemetry goes to
`active_learning/telemetry/`. `GET /manuscript/<name>/active-learning` returns
the manuscript's OCR active-learning status.

Only foreground Text Review commit saves with non-empty text become supervised
OCR ground truth. The exact supervised OCR boundary is:

- `saveIntent == "commit"`
- `saveScope == "text_only"`
- at least one non-empty corrected text line

Draft autosaves, raw OCR predictions, and Page Layout saves may update PAGE XML,
layout lineage, or recoverability state, but they are not OCR supervision. A
layout save with text present is still not supervised OCR input unless it is a
Text Review `text_only` commit.

The frontend autosaves dirty Text Review drafts about every 20 seconds while
Text Review is active. Draft saves create revision/recovery state but do not
enqueue OCR training.

When active learning is enabled and a new supervised commit revision is saved:

- if the page has not already contributed to a promoted checkpoint, the runtime
  queues an `ocr_fine_tune` job using the active checkpoint as the parent and
  approved historical revisions as replay data
- if the page has already contributed to a promoted checkpoint and is changed,
  the registry marks `needs_rebase` and may queue an `ocr_rebase` job over the
  latest approved supervised revisions

After each successful OCR fine-tune step, the runtime compacts checkpoint
artifacts by copying the selected checkpoint to
`active_learning/recognition/checkpoints/<checkpoint_id>/model.pth`, the stable
path the registry points at. The runtime keeps small metadata and logs,
including `fine_tune_metadata.json` and `selector_metrics.json`, but
removes regenerated heavyweight materialization such as sibling `.pth` files in
`training_run/`, the step `dataset/`, the step `lmdb/`, and prepared-page
training scratch directories. This does not change future fine-tuning inputs:
rebase and history replay use the base checkpoint plus revision snapshots under
`active_learning/recognition/revisions/`, not deleted LMDB or training scratch
directories.

After promotion, obsolete manuscript checkpoint directories are pruned unless
they are the base checkpoint, the current active checkpoint, the previous active
checkpoint (used for fallback), the in-flight candidate, or a parent or
candidate checkpoint referenced by a pending OCR job. Pruned checkpoint records
remain in `registry.json` with `status="pruned"` for lineage/audit purposes,
but their model directory is removed.

### OCR runtime recipe

`RUNTIME_OCR_RECIPE` (named `improved_recipe_6`, `RUNTIME_OCR_RECIPE_NAME`) in
`app/recognition/active_learning_recipe.py` is the app's one OCR configuration.
The runtime passes it in every OCR job payload, and the job records it. Its
policy fields accept only their one value, and its numeric fields are
range-checked. One page step:

- BatchNorm statistics frozen; Adadelta, learning rate 0.4, no learning-rate
  schedule, batch size 1, lines at their natural width (`batch_max_pad`).
- Every line of every corrected page is replayed, the newest page's lines
  replicated to about half of the draws. Each draw is, with probability 0.8, a
  random affine variant of its line followed by a small random grid distortion
  (`dataset.RandomLineAffine`, `augmentation_policy=random_affine_warp`).
- 360 iterations, or 10 per line on earlier corrected pages, up to 2880
  (`num_iter_per_history_line`, `max_num_iter`). No validation pass; the step's
  result is the mean of the iterates over the second half (`iterate_average`).
- The checkpoint the next step continues from (`model.pth`) keeps 75% of the
  step's update; recognition uses `served.pth` next to it (parent + 50% of the
  update), recorded as the checkpoint's `inference_path` in the registry
  (`ManuscriptOcrRegistry.active_inference_checkpoint`). Rebase, fallback and
  pruning work on `model.pth`.
- Recognition decodes with the character LM of the corrected text: every
  page's latest supervised commit, one entry per TextLine
  (`corrected_text_lines`).

A step trains 360-2880 iterations, roughly 0.5-4 minutes on an RTX 6000 Ada.
Reading a page preempts a running step (it is requeued and restarts), so a page
read while the previous page's step runs is predicted with the checkpoint
before that step.

The GUI runtime does not run an evaluation gate on every save: a candidate
checkpoint is promoted directly after successful training and recorded in the
manuscript OCR registry.

## Layout Active-Learning Runtime

The app fine-tunes up to three models. OCR active learning improves the
recognition model from corrected text; layout active learning improves the
text-line GNN from corrected graphs; CRAFT active learning (see "CRAFT
Active-Learning Runtime") improves the character detector from corrected nodes.
They are separate opt-ins with separate lineages, and the GUI exposes one toggle
each:

- **Characters**: CRAFT. Default off, stored server-side.
- **Layout**: layout GNN. Default off; it trains a second model.
- **Text**: OCR. Default on.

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
app/input_manuscripts/<manuscript>/active_learning/layout/
    registry.json
    checkpoints/<checkpoint_id>/model.pt
    revisions/<page>/rev_NNNN/gnn-format/     snapshot of the six corrected files (+ node boxes if any)
    augmentations/<page>/rev_NNNN/            cached 50 variants for replay
    training/<candidate_id>/
    profiling/
```

A page keeps the cached augmentations of at most
`MAX_AUGMENTATION_REVISIONS_PER_PAGE` (2) revisions, oldest pruned first, never
one that can still be replayed.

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
decides whether a page counts as corrected) before any job runs, so training
uses the graph as it was saved even if the user keeps editing while the job is
queued.

### Recipe

`app/pretrained_gnn/gnn_active_learning.yaml`: 50 augmentations per page
(`src/configs/augment.yaml`), 20% history replay, Adam 1e-3 with 5-epoch
warmup, 10 epochs, focal loss, selection on `val_textline_f1_score`,
continuing the serialized checkpoint's model object rather than rebuilding the
architecture. The training code is `src/gnn_training/gnn_finetuning.py`.

`deleted_node_supervision` is **disabled**. Deleting spurious CRAFT nodes is a
primary Layout Mode action, so app pages routinely sit in a high-deletion
regime where re-inserting deleted nodes as all-negative edge supervision
degrades held-out layout quality. Keeping it off also means training never
needs the raw `gnn-dataset/` proposals, only the corrected graph.

### Training schedules

Two schedules, same hyperparameters; only the data schedule differs.

- **Incremental** (`gnn_fine_tune`, one per supervised save): continues the
  manuscript's active checkpoint on the new page's 50 augmentations plus a
  deterministic 20% replay of each already-consumed page. It is O(1) per save.
- **Pooled** (`gnn_backfill`, `gnn_rebase`): trains one checkpoint from the
  pretrained base over every saved page at once, each contributing all 50
  augmentations to every epoch, with no history subsample. Used when every page
  is already in hand, where a per-page ladder would only approximate what
  pooling does exactly.

Backfill is offered from the toggle when a manuscript has corrected pages the
layout model has not learned from yet, including pages corrected before layout
learning was turned on: those are adopted into the registry and snapshotted
first. Recorrecting a page that already shaped the active checkpoint marks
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
layout runtime calls `preempt_for_interactive`. Consequences:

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
`not_before` head start of `DEFAULT_TRAINING_START_DELAY_SECONDS` (25 s, in
`app/layout_active_learning_runtime.py`), and every interactive local OCR read
pushes that deadline back through
`defer_layout_training_for_interactive_work(...)`, which also defers queued
`craft_fine_tune` jobs (never OCR jobs). A user-requested backfill is not
deferred. Preemption remains the backstop for a job that did start: local OCR
calls `prepare_for_interactive_ocr(...)`, which cancels and requeues any running
GPU job including a layout one. The head start exists because saving a layout
is very often followed within seconds by reading that page, and a preempted
layout job restarts from scratch.

### Replace With New Layout

The layout counterpart of Read Mode's Replace With New Reading, and the only way
to re-run the GNN on a page that already has a saved graph:

    GET /semi-segment/<manuscript>/<page>?relayout=1

It re-predicts edges over the page's **current** node set, so manual node
additions and deletions survive, and it carries the saved per-node region labels
forward because the node set is unchanged. Text-line labels are not carried
forward: they are the components of the edge set being replaced. Nothing is
written; the user keeps the result by saving the page or discards it by
reloading. The response reports `layoutFromSavedGraph`, which the GUI uses to
show the button only where there is something to replace.

### Checkpoint retention

Each layout checkpoint is roughly 51 MB and one is produced per corrected page,
so promotion prunes checkpoint directories the fallback ladder can no longer
reach. Protected: base, active, previous active, the in-flight candidate, and
anything a pending job still needs. Pruned records remain in `registry.json`
with `status="pruned"` for lineage. A promoted checkpoint is copied to
`checkpoints/<checkpoint_id>/model.pt` and the training run's copy is removed.

Layout learning is a follow-up to the save, never a gate on it. Layout artifacts
are written before the runtime is called, and a failure there is caught, logged,
and reported without failing the save.

### Job types and routing

`gnn_fine_tune`, `gnn_rebase` and `gnn_backfill` join `ocr_fine_tune`,
`ocr_rebase` and `craft_fine_tune` on the same orchestrator, the same exclusive
`gpu` lease, and one shared state listener. `app/active_learning_jobs.py` routes
both isolated job execution and job-state events to the runtime that owns the
job type, so no lineage writes into another's registry. Layout jobs are
isolated child processes like OCR jobs.

Because the orchestrator runs isolated jobs as daemonic processes, and a
daemonic process may not have children, graph augmentation falls back to serial
execution there. Augmenting one page is sub-second either way.

### Routes

- `GET /manuscript/<name>/layout-active-learning`: status, including how many
  corrected pages the layout model has and has not learned from.
- `POST /manuscript/<name>/layout-active-learning/backfill`: queue one pooled
  run over every corrected page.

`POST /semi-segment/<manuscript>/<page>` accepts `layoutActiveLearningEnabled`
alongside `activeLearningEnabled`, and returns `layoutActiveLearning` plus
`layoutActiveLearningQueuedJobIds`.

## CRAFT Just-In-Time Detection

Every manuscript is detected just in time (`app/craft_detection.py`). `/upload`
writes `"craft_detection": {"mode": "jit", "schema_version": 1}` into
`processing_settings.json`, only resizes the images
(`resize_manuscript_images`), and queues a background prefetch of the first
page; no heatmaps or raw nodes are written at upload. `/upload` and
`/manuscript/<name>/pages` list the pages from `images_resized/*.jpg`
(`list_manuscript_page_ids`).

A page is detected **when it is first needed**, with the manuscript's active
CRAFT checkpoint at that moment (`active_learning/craft/registry.json`, active
-> previous active -> pretrained base; no registry means base):

- `GET /semi-segment/<manuscript>/<page>` calls
  `ensure_page_detected(..., reason="open")` before GNN inference, then queues
  a background prefetch of the next page in sorted order. It is deliberately
  in the route, not inside `run_gnn_prediction_for_page`.
- A promoted CRAFT checkpoint queues a prefetch of the page after the last
  opened one.

Until the first promoted fine-tune, the pretrained base
(`app/segmentation/pretrained_unet_craft/craft_mlt_25k.pth`) detects every page.
After that, the promoted fine-tuned checkpoint detects each new page alone,
exactly as the base does: its peaks (the `min_distance` peak window, 20 px by
default) and its region score (heatmap and polygons).

Rules:

- A page with saved `gnn-format` nodes, or a frozen provenance, is **frozen**
  and is never detected again (the fast path reads only).
- An unsaved, unfrozen page whose detection came from an older checkpoint, or
  from a page image (sha256) or `min_distance` other than the current ones, is
  **re-detected on open**. A prefetch never re-detects a page served in the
  last 10 minutes (`PREFETCH_RECENTLY_SERVED_SECONDS`), so a page someone is
  correcting is not swapped underneath them, and never waits: a busy page lock
  or a busy detector means "skip".
- The page's raw detection **freezes at the first save that writes its
  corrected graph** (`freeze_page_detection`, called just before
  `generate_xml_and_images_for_page`). The GUI echoes the `detection_id` it
  loaded as `craftDetectionId`: if that detection was replaced since, it is
  restored byte-identically from the store before freezing, because the user's
  corrections were made against it; an unknown or missing id freezes the live
  detection with `supervision_usable=false`. If XML generation raises before it
  wrote the graph, the freeze is reverted (`revert_page_detection_freeze`).

A detection whose inputs change while it runs (page image or `min_distance`;
typically a re-upload replacing the manuscript directory) is discarded before
anything is written (`DetectionInputsChanged`).

Live files are the four that `src/gnn_inference/segmentation/segment_graph.py`
(`images2points`) writes, written exactly as it writes them
(`craft_finetuning.artifacts.compute_page_artifacts` + `save_artifact_files`,
fp32, no autocast): `heatmaps/<p>.jpg`, `gnn-dataset/<p>_inputs_normalized.txt`,
`_inputs_unnormalized.txt`, `_dims.txt`.

Per page, a manuscript also gets:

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
`supervision_usable`, `note`, and `previous_detection_id`. The node files and
heatmap JPEG come from the fp32 region score; `region_score.npz` is an fp16 copy
of it (rounding at most ~5e-4), kept as the teacher map for CRAFT fine-tuning
targets. Writes go store first, then the live files (temp file + `os.replace`),
then the provenance; the store keeps the live detection and its predecessor
only.

Inference outranks training here too. One detection runs at a time per process;
a page open waits for it, a prefetch does not. On CUDA out-of-memory a page open
preempts the running orchestrator job (it is requeued), retries, then falls back
to CPU; a prefetch gives up. If detection fails on open but older artifacts
exist, they are served and the failure is logged; otherwise the open fails.

`GET /semi-segment` returns `craftDetection` (`status` ∈ frozen | current |
detected | redetected | skipped, `detection_id`, `checkpoint_id`,
`node_count`, `note`) and `craftActiveLearning`.

Models stay cached between pages in two slots: the pretrained base and the
manuscript's fine-tuned checkpoint. A CUDA out-of-memory clears both.

## CRAFT Active-Learning Runtime

`app/craft_active_learning_runtime.py` and `app/manuscript_craft_registry.py`,
the third lineage.

```text
app/input_manuscripts/<manuscript>/active_learning/craft/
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
its training target keeps under the recipe (`effective_edit_count`, from
`craft_finetuning.targets.build_page_target` on the snapshot; the raw added plus
deleted count `node_edit_count` if the target cannot be built). A drawn box is
always one; an added node without a box (which the GUI cannot produce) is not. A
save without one records a revision and queues nothing. Queued CRAFT jobs of the
same manuscript that have not started are cancelled first, because each step
replays every page. Enabling the toggle while there are unlearned edited pages
queues one job; turning it off cancels the manuscript's queued CRAFT jobs, a job
that starts while it is off does nothing, and a job that was already training
discards its candidate if the toggle is off when it would promote. The toggle
gates training only: detection always uses the latest promoted checkpoint. The
CRAFT save hook runs after the OCR hook and before the layout hook, so its job
is queued ahead of the GNN job.

**The job** (`craft_fine_tune`, isolated child process, `gpu` lease, priority
`BACKGROUND_TRAINING`, a `not_before` head start of
`DEFAULT_TRAINING_START_DELAY_SECONDS`, 25 s): resolves the parent (the active
checkpoint) when it starts; takes the latest usable revision of each page with
at least one effective node edit, the 24 most recent pages
(`MAX_TRAINING_PAGES`); loads each snapshot with `load_page`, names it after the
manuscript, and keys its stored region score `"<manuscript>/<page>"`; then runs
`craft_finetuning.train.finetune` with
`init_checkpoint = teacher_checkpoint = parent` (None for the base) and the
recipe (below). The result is saved to a temp file and renamed to
`checkpoints/<id>/model.pth`, its detection sidecar is written next to it, and
then, under the registry lock, it is marked, promoted (previous = old active),
its revisions marked consumed, and unreachable checkpoints pruned (only under
`active_learning/craft/checkpoints/`; base, active, previous, in-flight and
pending ones are protected; the pretrained `craft_mlt_25k.pth` is never
touched). On failure the active checkpoint is unchanged and the candidate and
training directories are removed.

**Recipe: `craft_recipe_4`** (`RUNTIME_CRAFT_RECIPE`; the settings are
`recipe_config()` in `src/craft_finetuning/recipes.py`, a `RecipeConfig` with
its `TargetConfig`).

- **Optimisation.** The full model, Adam 1e-4 (backbone 1e-5), 150 steps,
  frozen BatchNorm. Outside the edits the model is distilled, over active
  pixels, to the parent checkpoint run on the same crop, plus a kept-node term
  over the basins of the nodes the user kept. About half of each batch is
  rotated by up to ±180 degrees and shifted by up to ±8 px, and the model must
  output the equally transformed target (`aug_prob` 0.5, `aug_rot_deg` 180,
  `aug_shift_px` 8).
- **Targets** (`craft_finetuning.targets`). Targets are built on the page's
  stored region score (the teacher map), changed only where the user corrected
  the page: a deleted peak's separate blob becomes a hard negative; a deleted
  peak sharing a blob with a kept peak becomes one Gaussian at the kept node.
- **Drawn boxes are gold labels.** In Layout Mode a node is added by dragging a
  box around a character (a plain click only shows the hint "Drag a box around
  the character to add a point"); the layout save writes the box to
  `<page>_node_boxes.json`. A box always trains and is never capped: inside its
  rectangle the target is the box's Gaussian (σ = max(1.5 px, side / 4) per
  axis), whatever the teacher had there, and it outranks a kept peak that shares
  its peak window from outside the box. A deleted raw peak the user re-boxed
  (inside a drawn box, or paired with a boxed node within half the peak window,
  `move_radius_frac` 0.5) contributes nothing. An added node without a box is
  not a training signal.

**Detection sidecar** (`checkpoints/<id>/detection.json`, schema 1). A record of
how the checkpoint was made; detection does not read it.

- Fields: `checkpoint_id`, `parent_checkpoint_id`, `recipe`, `fusion` (the
  constant `recipes.SIDECAR_FUSION`, `enabled: false`: the checkpoint detects
  alone), `geometry` (`layout_geometry` of the job's training pages: `pitch`,
  `line_gap`, `n_nodes`; null with fewer than 10 same-line neighbours),
  `geometry_pages`, `created_at`.
- Written before promotion. It lives in the checkpoint's directory: promotion
  (registry pointers only) keeps it; pruning and failure cleanup remove it with
  the weights. The registry's checkpoint record names it
  (`detection_sidecar_path`).

**Routes.**

- `GET /manuscript/<name>/craft-active-learning`: `{available, reason,
  enabled, code, label, active_checkpoint_id, trained_page_count,
  untrained_page_count, pending_jobs}`; reads only.
- `POST /manuscript/<name>/craft-active-learning` with `{enabled}`: stores the
  toggle in the CRAFT registry and returns the same status plus
  `queued_job_ids` and `canceled_job_ids`.

`POST /semi-segment/<manuscript>/<page>` accepts `craftDetectionId` and returns
`craftDetection` (the freeze result), `craftActiveLearning` and
`craftActiveLearningQueuedJobIds`.

## Job Orchestration And Device Leases

The app uses a generic job orchestrator (`app/job_orchestrator.py`) for
background work. The active production integrations are OCR fine-tune/rebase
(`ocr_fine_tune`, `ocr_rebase`), layout GNN fine-tune/rebase/backfill
(`gnn_fine_tune`, `gnn_rebase`, `gnn_backfill`), and CRAFT fine-tune
(`craft_fine_tune`). JIT CRAFT detection does not go through the queue
(`craft_batch_infer` stays unused): it runs in the request or prefetch thread
and preempts a running job only on CUDA out-of-memory.

The orchestrator supports queued job records, numeric priorities
(`INTERACTIVE`, `SAVE_FOLLOWUP`, `BACKGROUND_TRAINING`, `BULK_PREPROCESS`),
`not_before` start deadlines that interactive work can push back, direct
handlers and isolated child-process jobs, exclusive resource leases such as
`gpu`, cancellation with requeue, queue-wait and runtime status reporting, and
one state listener, which `app/active_learning_jobs.py` routes to the registry
of the lineage that owns the job.

Interactive local OCR calls `prepare_for_interactive_ocr(...)`. If a lower
priority GPU job is running, the orchestrator marks it for cancellation and
requeue, sets manuscript status to `paused_for_ocr`, and waits briefly for the
resource to clear before running interactive OCR.

The device lease manager (`app/device_leases.py`) is intentionally simple: one
owner per resource name. It does not implement multi-GPU scheduling or
memory-aware placement.

## Telemetry And Profiling

Production saves and jobs record structured telemetry and coarse profiling
summaries.

Telemetry includes:

- page save events in `active_learning/telemetry/page_events.jsonl`
- job lifecycle events in `active_learning/telemetry/job_events.jsonl`
- per-revision page edit summaries in `active_learning/telemetry/page_edit_summary.json`
- unified per-page and per-manuscript human-effort summaries in
  `active_learning/telemetry/human_interventions.json`
- JIT detection events in `active_learning/telemetry/craft_detection_events.jsonl`
  and CRAFT save decisions in `active_learning/telemetry/craft_learning_events.jsonl`
- layout edit metrics such as node additions, node deletions, edge additions,
  edge deletions, reset-heuristic count, text-region annotation deltas,
  reading-direction annotation deltas, and total layout intervention count
- text edit metrics measured against the built-in reader prediction, including
  changed line count, total edit distance, page CER, mean line CER, and
  per-line diffs
- active-learning entry decisions
- promotion and fallback summaries

Each layout save also appends a layout-effort record to
`layout_analysis_output/layout_effort.json` (`app/layout_effort_logging.py`):
the frontend's edit timing (edit count, active edit time, key-hold counts and
durations), the layout edit counts, and the save's processing time, with
per-page and per-manuscript summaries. It is on by default; set
`LAYOUT_EFFORT_LOGGING_ENABLED=false` (or send `layoutEffortLoggingEnabled:
false` with the save) to turn it off, and `LAYOUT_EFFORT_LOG_DIR` to write it
elsewhere.

Job profiling records wall time, CUDA availability, device name, and peak CUDA
memory allocated and reserved when CUDA is available. Set
`ACTIVE_LEARNING_PROFILE_CUDA=1` to capture a sampled CUDA trace; the helper
samples once per job family by writing a marker under the manuscript profiling
root.

Layout-save timing for the synchronous Layout Mode save to PAGE XML boundary is
off by default. Set `LAYOUT_SAVE_TIMING_ENABLED=1` before starting the Flask
backend to append chunked timing records to
`layout_analysis_output/profiling/layout_save_timings.jsonl` in the manuscript.
Each record covers `generate_xml_and_images_for_page()` in `app/gnn_inference.py`,
including graph materialization, connected-component label writing, reading
direction metadata, baseline PAGE XML, text-line strategy application, app
line-image export, resized-image copy, and cleanup. Optional
`LAYOUT_SAVE_TIMING_LOG_DIR` and `LAYOUT_SAVE_TIMING_LOG_PATH` override the
default destination for local profiling runs.

Generated telemetry and profiling artifacts are runtime evidence, not
configuration. A checked-in evaluator that turns these artifacts into
manuscript-level effort curves is still a known gap.

## Read Mode Previews And Exports

Read Mode can serve processed line-image previews through
`GET /line-image/<manuscript>/<page>/<line_numeric_id>`. The preview payload
includes only lines that are non-straight according to line-segmentation
metadata or have a reading-direction annotation, where crop orientation is most
likely to matter.

`GET /semi-segment/<manuscript>/<page>` also returns `lineRegions`, mapping each
line id of `polygons` to the id of the PAGE-XML `TextRegion` holding it. Tab in
Text Review walks the lines of one region top to bottom before moving on to the
next region (regions in the order of their first line on the page), and
Shift+Tab goes back. A line outside every region counts as a region of its own,
so a page without region annotations keeps the plain top-to-bottom order.

The results ZIP route is `GET /download-results/<manuscript>`. The ZIP includes:

- `page-xml-format/`
- `image-format/`
- `images_resized/` for annotated pages
- `ocr-training-format/` with text-line images and `gt.txt` rows for lines that
  have non-empty PAGE `Unicode` text and a matching saved line image
- `node_metrics.json` derived from the `node_corrections/` counters

The route returns `404` if no annotated PAGE XML exists for the manuscript.

## Text Recovery After A Layout Change

A Layout Mode save regenerates `TextLine/Coords` and line ids and is sent with an
empty text payload, so any text the user had already corrected in Read Mode does
not survive the save. Before regenerating, the save route copies the current PAGE
XML (`app/text_recovery.py`) to
`layout_analysis_output/text_recovery_backups/<page>/<backup_id>.xml`, with a
metadata JSON beside it. A layout save of a page with no text writes no
backup, so an empty backup can never become the latest one and hide a backup
that still holds text. The latest backup is chosen by metadata mtime, and its
XML is read from next to its metadata file.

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
`max(0.20, 4 x best)` away. Measuring to the other *polyline* rather than its
samples lets a line that was itself slightly edited (one character added or
removed) still match. Closed circular lines inflate the page unit, which makes
the pass stricter there, not looser.

The geometry pass sees only what the text pass did not consume, so it cannot
take a match away from text evidence; its candidates are backup lines that carry
text, so it can never blank a line; and its targets include current lines whose
fresh text is **empty**, which the text pass cannot see.

Matches carry `match_method` (`"text"` or `"baseline_geometry"`), and the plan
reports `text_matched_line_count`, `geometry_matched_line_count`, and
`geometry_matched_line_ids`. Text Review draws text-verified recoveries normally,
geometry recoveries in **amber** ("matched by position only — check that the text
belongs to the line"), and unmatched lines in **red**. `unrecovered_line_ids`
lists only lines that carry text: an empty line geometry could not place is
not a failed recovery.

Recovery is opt-in, so the risk is a user who edits the fresh reading without
pressing `Recover Text` and strands the earlier work. Each backup therefore also
records `had_read_mode_annotations`, classified at backup time by
`ManuscriptOcrRegistry.has_read_mode_annotations(...)` (through
`page_has_read_mode_annotations` in `app/ocr_active_learning_runtime.py`). Page
text counts as annotated when either:

- the OCR registry has a Text Review revision for the page: a supervised
  commit, or a draft autosave, which only fires on a dirty text draft (Layout
  Mode saves are non-supervised commits and do not qualify); or
- the page carries Unicode text that is not identical to the last prediction
  this app recorded for it. This covers manuscripts transcribed elsewhere and
  imported as PAGE XML, which carry human text on every page with no registry
  history.

Text that still matches the recorded prediction verbatim is not an annotation
and does not warn. The flag is surfaced in `pageWorkflow.text_recovery`; it is
`null` on backups that predate it, and consumers must treat `null` as "may hold
annotations".

Read Mode raises a modal on the first edit attempt (clicking a line, tabbing to
one, or typing into a focused one) and on a Text Review commit (`S`,
`Shift+S`, save-on-leave), when recovery is available, the backup is
unanswered, and `had_read_mode_annotations` is not `false`. On a commit the
commit is not sent, and the user saves again after answering, so committing a
fresh reading cannot silently bury the backed-up text.

The answer is stored with the backup, on the server, as an `answer` object in
the backup's metadata JSON (`recovered`, `declined`, or `migrated`), and
surfaced as `pageWorkflow.text_recovery.answer`. So the user is asked once per
layout change in any browser, and a new layout save, which writes a new
backup, asks again. `POST /recover-text` records `recovered`;
`POST /text-recovery-answer/<manuscript>/<page>` (`{"backupId"}`) records
`declined`. Only the latest backup can be answered, and writing an answer keeps
the metadata file's mtime.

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
  shallow.
- The runtime records useful telemetry, but there is not yet a checked-in
  evaluator that turns it into human-effort curves.
- `app/app.py` still mixes route handlers, node-correction counting,
  PAGE-XML generation orchestration, OCR recognition startup, and
  active-learning queueing.
- `app/app.py` still appends `app/recognition` to `sys.path` for local OCR
  imports.
- The device lease manager provides exclusive single-resource locking, not full
  multi-device scheduling.
- JIT CRAFT detection runs in the Flask process (one at a time) and keeps up to
  two CRAFT models cached (the pretrained base and one fine-tuned checkpoint)
  on the GPU it first chose; it does not move between GPUs as their load
  changes. Switching between manuscripts with different fine-tuned checkpoints
  still reloads that slot.
- No GPU end-to-end suite trains CRAFT. CRAFT promotion, detection of the next
  page with the promoted checkpoint, and a frozen page staying frozen after a
  promotion are covered only by the CPU unit tests, with a fake detector and a
  stubbed `finetune` (`test_craft_jit_detection_unit`,
  `test_craft_active_learning_unit`).

## Runtime Validation Commands

Run these in the `gnn_layout` environment. In Windows PowerShell, set
`$env:CONDA_NO_PLUGINS='true'` first. The unit tests need no GPU and clean up
after themselves (312 tests, about 15 s on a CPU).

Run every unit module from `app/` as `tests.<module>`, except the two
visualization modules at the end, which run from the repository root as
`app.tests.<module>`:

```bash
cd app
# Job orchestrator, OCR registry, OCR active-learning runtime, recipe, dataset preparation, backend:
conda run -n gnn_layout python -m unittest tests.test_job_orchestrator_unit -v
conda run -n gnn_layout python -m unittest tests.test_manuscript_ocr_registry_unit -v
conda run -n gnn_layout python -m unittest tests.test_recognition_active_learning_unit -v
conda run -n gnn_layout python -m unittest tests.test_recognition_active_learning_backend_unit -v
conda run -n gnn_layout python -m unittest tests.test_ocr_recipe_revisions_unit -v
conda run -n gnn_layout python -m unittest tests.test_recognition_finetuning_page_plus_history_unit -v
conda run -n gnn_layout python -m unittest tests.test_ocr_batch_size_unit -v
conda run -n gnn_layout python -m unittest tests.test_pagexml_line_dataset_unit -v
conda run -n gnn_layout python -m unittest tests.test_text_alphabet_unit -v
# Telemetry and profiling:
conda run -n gnn_layout python -m unittest tests.test_recognition_telemetry_unit -v
conda run -n gnn_layout python -m unittest tests.test_profiling_unit -v
conda run -n gnn_layout python -m unittest tests.test_layout_effort_logging_unit -v
# Layout active learning and drawn node boxes:
conda run -n gnn_layout python -m unittest tests.test_layout_active_learning_unit -v
conda run -n gnn_layout python -m unittest tests.test_layout_node_boxes_unit -v
# Text-line strategy, baseline topology, crops, auto-orientation:
conda run -n gnn_layout python -m unittest tests.test_line_segmentation_strategy_unit -v
conda run -n gnn_layout python -m unittest tests.test_baseline_normalization_unit -v
conda run -n gnn_layout python -m unittest tests.test_strategy_aware_ocr_crops_unit -v
conda run -n gnn_layout python -m unittest tests.test_auto_orientation_unit -v
# Read Mode previews, line regions, export, text recovery:
conda run -n gnn_layout python -m unittest tests.test_read_mode_line_image_previews_unit -v
conda run -n gnn_layout python -m unittest tests.test_read_mode_line_regions_unit -v
conda run -n gnn_layout python -m unittest tests.test_download_results_export_unit -v
conda run -n gnn_layout python -m unittest tests.test_text_recovery_unit -v
# CRAFT's GPU selection:
conda run -n gnn_layout python -m unittest tests.test_least_used_gpu_unit -v
# CRAFT just-in-time detection, CRAFT active learning, the recipe and its targets
# (a fake detector and a stubbed finetune stand in for CRAFT; these run only from app/):
conda run -n gnn_layout python -m unittest tests.test_craft_jit_detection_unit -v
conda run -n gnn_layout python -m unittest tests.test_craft_active_learning_unit -v
conda run -n gnn_layout python -m unittest tests.test_craft_finetuning_unit -v
```

Pipeline visualizations and the headless layout-correction overlay, from the
repository root:

```bash
conda run -n gnn_layout python -m unittest app.tests.test_pipeline_visualization_unit -v
conda run -n gnn_layout python -m unittest app.tests.test_layout_correction_visualization_unit -v
```

Frontend, from the repository root: the Read Mode typing tests
(`TYPING_TESTING.md`), the type-check, and the build:

```bash
npm --prefix app/frontend run test:typing
npm --prefix app/frontend run type-check
npm --prefix app/frontend run build
```

The two GPU end-to-end suites train for real. They read the corrected pages of
two local `toy_*` manuscripts in `app/input_manuscripts/` (not part of the
repository; read only, every test works on a copy under `app/tests/logs/`),
need the base checkpoints, and skip cleanly when any of these is absent. Run
them from `app/` on a free GPU:

```bash
cd app
conda run -n gnn_layout python -m unittest tests.test_layout_active_learning_e2e -v
conda run -n gnn_layout python -m unittest tests.test_active_learning_joint_e2e -v
```

`test_layout_active_learning_e2e` (`toy_circular_layout`, pretrained GNN)
checks that layout fine-tuning works, in two directions. It trains on three
corrected pages (11, 14, 28) and requires text-line F1 on two held-out
corrected pages (35, 56, scored on their corrected node set) to rise, both
incrementally and with a pooled backfill. It also corrects one page under a
deliberately absurd convention (every node isolated, no edges) and requires the
model to stop connecting nodes on a different, never-seen page (predicted
positive-edge rate below 0.01). Two further tests check that layout training
reuses its snapshots and leaves OCR state untouched, and that Replace With New
Layout re-predicts without touching saved files.

`test_active_learning_joint_e2e` (`toy_dense_layout`, pretrained GNN and base
OCR checkpoint) queues an OCR and a layout fine-tune from the same page on one
real orchestrator and checks that both promote without writing into each
other's registry, that a page load never waits on the queued training, and that
the next page is predicted and read with the promoted checkpoints.

Observed on an RTX 6000 Ada: held-out text-line F1 0.7313 to 0.8750
(incremental) and 0.8531 (pooled backfill); positive-edge rate 0.1064 to 0.0009; the
layout suite takes about 3 minutes, the joint suite about 2.
