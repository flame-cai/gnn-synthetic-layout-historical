# VISION

This repository exists to reduce the total human effort required to digitize historical manuscripts. The goal is a digitization workflow in which previously corrected pages (annotated data) train the AI models that predict the next pages, so the burden of annotation keeps shrinking in a loop.

The repository has two connected products:
1. `src/`: the graph neural network text-line segmentation core (for GNN improvements and research).
2. `app/`: the semi-automatic annotation tool, with a frontend, a backend, and a manuscript-local active-learning runtime for all three models.

## Semi-automatic annotation tool pipeline
The digitization pipeline has four steps, and a human can correct the output of each:

Step 1: CRAFT-based character detection. CRAFT detects the characters on the page. It sometimes makes mistakes, so the Layout Mode GUI lets the user add missed characters (by drawing a box around each) and delete false detections.

Step 2: GNN-based binary edge classification. A GNN connects the detected characters so that characters of the same text line are connected. It sometimes makes mistakes, so the Layout Mode GUI lets the user add or delete edges. The GNN currently only classifies edges; we want it to also perform these tasks, which only the human does today in the GUI:
- text-region labelling: all characters (nodes) of a text region should get the same node label;
- text-line orientation: classifying the orientation of each text line, which decides the reading order for the script in use.

Step 3: The graph-based text lines are converted to PAGE-XML baselines. The baselines, the CRAFT heatmaps and the original image give the PAGE-XML `Coords`, which are used to prepare text-line images for the OCR model, for inference and for training. This text-line segmentation strategy is algorithmic (traditional computer vision), not learned. The orientation annotations of Step 2 and the character boxes drawn in Step 1 influence the line images it prepares.

Step 4: The OCR model (a CNN-BiLSTM-CTC) predicts the text of each line image. The predictions contain mistakes, so the Read Mode GUI lets the user correct the text.

## Development motifs
There are two main motifs of development in the vision.

### Active learning
We improve the AI models (CRAFT, GNN, OCR) iteratively from the human's corrections, so that they make better predictions on later pages and the burden of manual annotation falls after each training iteration. All three models can be fine-tuned manuscript-locally from these corrections, each as a separate opt-in.

The long-term product target is a manuscript-local active-learning loop:

1. Earlier pages need the most correction.
2. Those corrections become training signals.
3. Background jobs run safely without freezing the app.
4. Later pages need less manual intervention.
5. Every change of the active model is explicit, reviewable, and reversible.

Success is therefore multi-objective:

- lower human correction burden
- stable or improved output quality
- reproducible evidence for research claims
- a frontend workflow that stays predictable while background work happens

In the production GUI, reviewed ground truth is a save-state contract rather than a separate lock button. `Save Page` and `Save & Next Page` in Text Review commit reviewed text as supervised OCR ground truth. Draft autosaves, raw OCR predictions, and Page Layout saves remain recoverability or layout-lineage states and do not enter OCR fine-tuning. See `PRODUCTION.md` for the full contract.

### Verifier-driven evolution
Every change to the pipeline must pass an external verifier. The verifier is the method-agnostic benchmark `manuscript_benchmark`, a separate repository (release planned, checked out beside this one as `../manuscript_benchmark`). It defines the inputs (training pages with their labels, and test page images), the output (one PAGE-XML file per test page), the data splits and the metrics; any method that turns page images into PAGE-XML can be run on it. This repository's app is one such method (`benchmark_adapter/`). The benchmark's code and data are never changed to suit a method.

The loop is:

1. Pick one narrow part of the pipeline and the metric it should improve.
2. An LLM-assisted agent proposes and implements a candidate change.
3. The candidate runs on the benchmark from its own copy of the code, next to the current production app.
4. The decision rests on TextEdit and Page CER against the ground-truth transcriptions (with the benchmark's folds and paired bootstrap intervals), not on proxies such as line counts or node sets.
5. A candidate that wins is adopted into production explicitly, in reviewed code or config (for text-line strategies, with `scripts/adopt_text_line_strategy_for_app.py`).

This loop has already improved the text-line unwrapping algorithm and the OCR fine-tuning hyperparameters (the research behind the ECCV 2026 workshop paper, preserved in the git tag `eccv2026-paper`). The same discipline should extend to other stages:

- character detection (CRAFT) fine-tuning
- GNN text-line segmentation and its pre-training
- text-region grouping
- OCR post-processing and crop normalization
- inference and fine-tuning speed, and compute requirements

## Non-negotiable constraints

- The app must remain usable while research changes are being evaluated.
- Production behaviour changes only by explicit, reviewable, reproducible adoption.
- Generated artifacts must not be the only place where important conclusions live.
- The benchmark stays independent of the methods it evaluates.
- Human-effort reduction should become a first-class logged metric, not only an anecdotal goal.
