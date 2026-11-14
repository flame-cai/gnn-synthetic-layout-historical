# GNN pre-training improvements (notes, 2026-11-14)

## Status

**Separator-aware line formation** was a scaffolding post-processing step for GNN
outputs. It was tried overnight on 2026-11-14:
- after the GNN, it cut predicted links that crossed coloured rules or diagram strokes,
  or blank channels wider than the corrected pages' lines ever bridge;
- it gave clear Experiment A gains;
- it was then **dropped from production and from the harness** by user decision the same
  day: hand-made rules about red ink and blank gaps do not generalize.

A first attempt at a colour-relative, invariant version (v2) did not get there either.
- With a single page-level ink colour it cut 15% of good links on dense_layout, because
  one ink varies from black cores to brown thin strokes.
- With per-character colour palettes its precision was perfect, but it lost most of
  the recall.

The research record and code are kept in `experiments/craft_recipe_iterations/it6/`
(README sections from "Scaffolding: separator-aware line formation" on, and
`separators/`, including both module versions and their tests).

The cues belong in the GNN: these notes explain what the experiment taught and how to
move that knowledge into the GNN's features and synthetic pre-training, using
invariants that hold across manuscripts.

**Target for the new GNN.** A re-pretrained GNN with the new features should recover at
least the gains the post-processing showed. The comparison is:
- paired, with the same CRAFT and OCR checkpoints;
- under a pre-registered rule like iteration 6's;
- on Experiment A and on a held-out manuscript.

## What the post-processing experiment taught us

Evidence: `experiments/craft_recipe_iterations/it6/README.md`, sections "Scaffolding:
separator-aware line formation", "Is the separator concept statistical cheating?" and
"Production decision".

- **Merges are the dominant layout error.**
  - At 3 corrected pages, 34% of GT lines on dense_layout, 23% on moderate_layout and 18%
    on circular_layout sat inside a predicted line that also covered another GT line.
  - Almost all were side by side: main text plus a marginal note or page marker, two
    table cells, two cells of a yantra.
  - TextEdit charges a merge about twice: one segment is matched with extra text, the
    other is unmatched.
- **One wrong link each.** 79-92% of merged lines hang on exactly one cross-line link.
  That link is short, about 1.5 character pitches, so the GNN's geometric features
  barely tell it from a good link.
- **The image separates them.**
  - The link crosses a long stroke that runs across it on both sides: a margin, column
    or table rule, or a diagram stroke.
  - Or the link bridges a blank channel wider than any true line on that manuscript does.
- **Gains of the post-processing** (CRAFT recipe 1, 3 seeds, mean TextEdit over 0-3 pages):
  dense -0.034, circular -0.015, moderate -0.007, dvadasha -0.001, mahavakyartha +0.000.
  The learned blank cut adds from the first corrected page on.
- **Caveat.** The post-processing was designed with diagnostics on the evaluation pages, so these
  gains are optimistic. The untuned first version gained as much, and an unseen-manuscript
  check (Newar) showed no false cuts. Do not repeat that design pattern here (see "Protocol").

## Why the GNN cannot learn this today

- **Inputs are geometry only** (`src/gnn_training/gnn_data_preparation/feature_engineering.py`,
  `app/pretrained_gnn/gnn_preprocessing_v2.yaml`):
  - node coordinates normalised by page size, and the heuristic degree;
  - edge relative position, distance, aspect ratio and overlap count;
  - the page aspect ratio.
- **No image, no character size.** `use_node_font_size: False`, and the size column is 0
  in the real graphs.
- **Not scale-invariant.** Distances are in page units, not in the page's character
  pitch, so the same handwriting at another resolution looks different.
- **Pre-training data is point clouds** (`src/synthetic_data_gen/`):
  - rejection-sampled textboxes with main text, marginalia, page numbers and glosses;
  - no rules, ink, paper, colour or blank channels.
  So pre-training cannot teach image cues, and fine-tuning on 1-3 corrected pages
  cannot learn features that do not exist.

## Principle: invariants, not manuscript specifics

Red rules and black text are true of these manuscripts, not of manuscripts in general.
Features must express what stays true across manuscripts.

| Invariant | Use | Do not use |
|---|---|---|
| **Scale.** Lengths in the page's own pitch (median nearest-neighbour distance, or character size). | link length / pitch, blank run / pitch, crossing extent / pitch | absolute pixels; page-normalised distances as the main geometry |
| **Illumination and paper colour.** Ink measured against the local paper level. | local-contrast ink mask (`ink_mask`: dark ink minus a local median) | global thresholds, absolute brightness |
| **Colour, made relative.** What matters is the link crossing ink that differs from the ink of the two characters it joins, relative to the page's own ink-to-paper contrast. | ΔE (CIELAB) between the ink along the link and the endpoints' ink, divided by the page's ink-paper ΔE | absolute hue ("red"), absolute a* |
| **Geometry of what is crossed, relative to the link.** A separator runs *across* the link and continues on *both* sides; a headline runs *along* it; a danda or rubric is about one pitch tall; a diagram tip ends on one side. | two-sided transverse extent of the crossed structure in pitches, within a few pitches of the crossing; separately for "foreign-colour ink" and for "any ink outside the endpoints' own components" (catches black rules too) | "touches coloured pixels" alone |
| **Ink continuity.** True links bridge little blank paper, but how little depends on hand and script. | longest ink-free stretch / pitch; also its rank among the page's candidate links (page-relative) | a fixed global blank threshold |
| **Character-size consistency.** Marginalia, glosses and table numerals are often smaller. | log(size_u / size_v), size / pitch | absolute font size |
| **Rotation and curvature** (circular layouts). | angles relative to the link and to the local line direction (PCA of nearby nodes) | page-axis angles (dy as "vertical") |

**Traps found in the data:**
- **Ink varies within one character.** Thick strokes are near black and thin strokes
  brown. A single page-level ink colour flags real text as "foreign"; the invariant v2
  attempt failed this way. Compare with each character's own colours, or let the
  network learn it.
- **Rubrication.** Red dandas and verse numbers *inside* a line make colour changes along
  true links. Colour change alone must not mean "cut"; the two-sided extent is what
  separates a rule from a rubric.
- **Stains.** Coloured blobs that are not rules need shape and extent, not colour.
- **Diagram strokes touching text.** A triangle tip poking into a ring of text is
  one-sided, and the GT line continues across it.
- **Conventions differ.** Whether a marginal note or a table cell is its own line is a
  GT convention. Pre-training should give the model the evidence (a structure in
  between, a blank channel); per-manuscript fine-tuning on the corrected pages decides
  how to use it. The dropped post-processing's learned blank threshold was a hand-made version of that.

## Proposed features

All features are computed from the page image at GNN time. `images_resized/` is available
in production and in the harness, at about 0.3-0.5 s per page.

| Feature | Definition |
|---|---|
| `e_len_pitch` | link length / pitch |
| `e_cross_extent_foreign` | min over the two sides of the transverse extent (pitches, within 3 pitches of the crossing) of the largest crossed structure whose colour differs from both endpoints' ink by a page-relative ΔE |
| `e_cross_extent_any` | the same for any ink not belonging to the endpoints' own connected components; catches black rules |
| `e_colour_contrast` | max ΔE along the link relative to the endpoints' ink / the page's ink-paper ΔE |
| `e_blank_run`, `e_blank_rank` | longest ink-free stretch within ±0.5 pitch / pitch, and its percentile among the page's candidate links |
| `e_ink_coverage` | fraction of the link with ink within ±0.5 pitch |
| `e_size_ratio` | abs(log(size_u / size_v)) |
| `e_angle_local` | angle between the link and the local text direction |
| `n_size_pitch` | character size / pitch, taken from the CRAFT blob (populate the unused font-size column) |
| `n_ink_contrast` | page-relative ΔE of this character's ink to the page's dominant ink (a rubric indicator, not a cut) |

Prototype extractors are archived in
`experiments/craft_recipe_iterations/it6/separators/line_separators_v1_production.py`
(red-specific) and `line_separators_v2_draft_unfinished.py` (colour-relative, per-character
palettes, unfinished). Rebuild them inside the GNN preprocessing as features, not as cuts.

## Synthetic data generation

Today the generator outputs point clouds. There are two options.

**A. Feature-level simulation (cheap).**
- Add separator primitives to the generated layouts: margin and column rules, table
  grids, circles and triangles, underlines.
- Add ink-continuity attributes: character extents, headline continuity, word and segment
  gaps.
- Compute the new edge features geometrically, with noise models fitted to real page
  statistics.
- It fits the current generator, but leaves a sim-to-real gap for image features.

**B. Render synthetic pages.**
- Render glyph-like blobs joined by headlines, paper texture, illumination gradients,
  stains and rules.
- Run the same feature extractor as inference, so pre-training and inference share one
  feature pipeline.
- This is more work.

Either way, **randomise so that only the invariants carry signal**:
- rules in random hues, including the text's own colour, so geometry must carry the
  signal, and black rules;
- text in random dark colours, with rubrics (random-colour characters, dandas and
  numerals inside lines), so colour change alone is not a cut;
- stains and blobs of random colour and shape that are not separators;
- marginalia, page numbers, glosses and table cells at gaps from under 1 pitch to many
  pitches, with and without rules between them;
- character-size differences per textbox, random scale, rotation, and curved and
  circular lines;
- labels following the convention "separate lines across a rule, or across a channel
  wider than the hand's normal gaps".

Optional auxiliary target: per-edge "crosses a separator", to speed up learning of the
crossing features.

Not to be confused with the rejected "extra-node GNN augmentation" (2026-11-12, not to
revisit). This plan changes features and synthetic layouts, not node-set augmentation.

## Protocol

Avoid the post-processing experiment's leakage:
- **Design and tune** features, extractors and generator settings on synthetic data and a
  development set only.
- **Evaluate once** on Experiment A, with a pre-registered rule, TextEdit and Page CER
  against the GT transcriptions.
- **Hold out at least one manuscript entirely**, with a reviewed layout and transcriptions.
  The Newar manuscripts serve for layout-only checks; their OCR cannot be scored.
- **Ablate by feature group:** scale-only (pitch units, size), plus ink continuity, plus
  crossing structures, plus colour contrast.
- **Paired comparison:** new GNN without post-processing against today's GNN with it.

## Migration notes

- **New feature dimensions mean a new base GNN.** Existing fine-tuned GNN checkpoints
  cannot be continued.
  - Version the checkpoint with its feature set, so `gnn_inference` picks the matching
    extractor.
  - Manuscripts already fine-tuned on the old GNN keep it until rebased.
- **The fine-tuning recipe** (`app/pretrained_gnn/gnn_active_learning.yaml`) needs no
  change in principle; the corrected pages supply the per-manuscript convention.
- **Page-load cost.** The image features add about 0.3-0.5 s per GNN prediction (the
  post-processing prototype's cost).
