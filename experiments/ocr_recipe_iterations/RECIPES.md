# What changed in each OCR fine-tuning recipe

This document says, in plain words, what each improved OCR fine-tuning recipe changes, why,
what it costs and what it gained. Every setting is given with its exact value. It
summarises evidence that lives elsewhere: each iteration's own write-up
(`iteration_<n>/README.md`) has the diagnosis, every candidate tried and the statistics; the
paper runs are recorded in `experiments/downstream_ocr/OCTOBER_2026_RUN.md`; and the code,
`OCR_RECIPE_REVISIONS` in `app/recognition/active_learning_recipe.py`, is the source of
truth for the settings. If this document and the code disagree, the code is right.

Status (2026-10-28): recipes 1-6 are in the code and in the paper's Figure 3. Recipe 6 is
what the GUI uses. Recipe 7 was accepted by the search but is not applied yet: it is kept
as `iteration_7/recipe_7.patch`.

## The setting

**The model.** The tool's recogniser reads one text-line image at a time: a ResNet
convolutional network (44.3 M parameters, with BatchNorm layers) turns the image into a
sequence of features, a 2-layer bidirectional LSTM (9.45 M parameters) reads that sequence,
and a final layer gives, for each slice of the line (a "frame"), a probability for each of
188 classes: the characters plus "blank". This is a CTC model: the text is read off the frames by
collapsing repeats and dropping blanks. Lines are resized to 50 pixels high and keep their
natural width. Every manuscript starts from the same pretrained model,
`app/recognition/pretrained_model/vadakautuhala.pth`, trained on a different manuscript.

**A page step.** When the user saves a corrected page, the tool fine-tunes the recogniser
on corrected text (a "page step"), and the next pages are read with the new model. Steps
form a chain: each step starts from the model the previous step produced. A recipe is the
complete set of rules for one step: which lines it trains on, how long, how hard, which of
the trained models it keeps, and how predictions turn the model's output into text.

**How a recipe was judged.** Recipe 1 came from a separate investigation (iteration 1) on
the paper's five manuscripts. Recipes 2-7 each came from one round of the protocol in
`README.md` (fixed before any result): an LLM diagnoses where the error is and proposes
candidates, written down before they run; a fixed verifier, the experiment harness's own
evaluator, scores them. The measure is pooled Page CER (character errors over all test
pages divided by their characters) on the held-out pages of Figure 3's folds:
`dvadasha_mahavakyartha_vicara`, 5 folds, each with 24 training pages corrected in a fixed
order and 7 test pages, read at 1, 2, 3, 4 and 8 corrected pages with ground-truth line
layout. A candidate is accepted only if:

1. one run is lower than the current recipe at every depth (screening), then
2. three seeds, averaged, are lower at every depth, and a paired bootstrap over test pages
   puts the average change's 95% interval below 0;
3. on the guard (all five manuscripts, 1-3 corrected pages) the pooled error is not worse
   than the current recipe's by more than 0.002, and no manuscript ends up worse than the
   untuned model;
4. a step takes at most 3 times as long as the current recipe's.

The largest seed-averaged gain wins ties. One recipe serves every manuscript: a rule may
depend on what the tool knows (pages and lines corrected so far, their text, the model's
own outputs), never on which manuscript it is. Test pages' labels are never used.

An accepted recipe is then rerun through the full experiment harness ("paper runs":
Experiment A, five manuscripts at 1-3 pages, and Experiment B, `dvadasha` at 1-24 pages,
with the layout GNN fine-tuned alongside and test pages read on predicted layout). Those
runs are what Figures 1-3 plot. "Search" numbers below are from the protocol (ground-truth
layout, 1-8 pages); "paper" numbers from these runs.

## The original recipe (`current_recipe`, the October run)

One page step:

- **Training lines:** the newly corrected page's lines (about 10-14 on `dvadasha`), plus 10
  lines drawn at random from earlier corrected pages. The first step has no earlier pages,
  so it trains on the one page alone.
- **Training:** one line per update (batch size 1), Adadelta optimiser, learning rate 0.2,
  60 updates ("iterations"). No augmentation: the model sees the same line images every
  time.
- **Which model is kept:** every 5 iterations the model is scored on a "validation" set,
  which is the same training lines, and the step keeps the model with the best normalised
  edit distance on them (`best_norm_ED`).
- **BatchNorm:** the ResNet's 32 BatchNorm layers re-estimate their statistics (the running
  mean and variance of each channel) from the page being trained, one line at a time.
- **Result:** the whole change in weights is kept; the next step continues from that model
  and predictions use it.
- **Reading:** greedy decoding, the most likely character in each frame.

The problem it had (iteration 1): one corrected page made the two low-error manuscripts
worse (`mahavakyartha` 0.124 to 0.130 Page CER, worse in all 5 folds; `dvadasha` worse in 3
of 5 folds), while it helped `moderate_layout`, where it had been tuned. The model learnt
the manuscript's conventions (169 fewer `।`-for-`|` errors on `dvadasha`) but lost general
glyph accuracy (55 more dropped viramas, doubled consonants, a stray Latin `r` learnt from
folio-marker lines).

## Recipe 1 (`improved_recipe_1`, iteration 1, 2026-10-26)

**What changed.**

- BatchNorm statistics are frozen: those layers keep the pretrained model's statistics
  during fine-tuning instead of re-estimating them from one page at batch size 1
  (`freeze_batchnorm: True`).
- Each step keeps 75% of its change in weights: new weights = old + 0.75 x (fine-tuned -
  old), for every weight in the network (`update_retention: 0.75`). The next step continues
  from this model, and predictions use it.

**Why.** Both cut the over-fitting to one page: the statistics no longer swing with a
single page, and the step's update is shrunk towards the model it started from (the idea of
WiSE-FT's interpolation).

**Cost.** None (same training).

**Search** (iteration 1, against the original recipe): all five manuscripts pooled, -0.0065,
-0.0083, -0.0073 Page CER at 1, 2, 3 pages (p < 0.0001 each), better on every manuscript
and depth except `dense_layout` at 1 page (+0.0097, tied by 2-3 pages), and never worse
than the untuned model; Figure 3's folds at 1, 2, 3, 4, 8 pages: -0.0084, -0.0065, -0.0080,
-0.0079, -0.0048.

**Paper runs** (against the original recipe): Experiment B, predicted layout, at 1, 2, 3, 4,
8, 16, 24 pages: -0.0054, -0.0063, -0.0068, -0.0050, -0.0052, -0.0055, -0.0044 (0.0648 at
24 pages against 0.0692). Experiment A pooled at 1, 2, 3 pages: predicted layout -0.0061,
-0.0064, -0.0055; perfect layout -0.0065, -0.0079, -0.0073; 29 of 30 manuscript x depth x
layout cells better (the exception `dense_layout`, 3 pages, predicted layout, +0.0018).
`mahavakyartha` at 1 page went from 0.0066 worse than untuned to 0.0034 better.

**Tried and not adopted:** 20 replay lines from the pretrained model's own manuscript;
freezing BatchNorm alone; keeping the last iterate instead of `best_norm_ED`; keeping 50% or
75% of the update alone; freezing the whole convolutional network (it gave up most of the
gain on `moderate_layout`, the manuscript most unlike the pretrained one: -0.0241 against
-0.0727 at 1 page).

## Recipe 2 (`improved_recipe_2`, iteration 2, 2026-10-27)

**What changed.** Each step trains 180 iterations instead of 60 (`num_iter: 180`).
Everything else as recipe 1.

**Why.** Once BatchNorm and the update size were stable, each step was under-trained: the
same budget whether 1 or 24 pages had been corrected.

**Cost.** About 1.9x recipe 1's step time.

**Search** (3 seeds, against recipe 1, at 1, 2, 3, 4, 8 pages): -0.0012, -0.0033, -0.0030,
-0.0036, -0.0025; average -0.0027, 95% interval [-0.0034, -0.0020]; guard pooled -0.0090,
-0.0108, -0.0080.

**Paper runs** (against recipe 1): Experiment B, predicted layout, at 1, 2, 3, 4, 8, 16, 24
pages: -0.0017, -0.0037, -0.0038, -0.0020, -0.0044, -0.0010, -0.0021 (0.0627 at 24 pages).
Experiment A pooled at 1, 2, 3 pages: predicted layout -0.0056, -0.0086, -0.0075; perfect
layout -0.0066, -0.0097, -0.0089.

**Tried and not adopted:** 120 iterations (also passed, smaller gain); replaying 30 history
lines; replaying all history (5-7x slower, only helped at 8 pages); 4 lines per update;
background and rotation augmentation (it turned out never to rotate anything, see recipe
5); keeping 90% or 60% of each update; learning rate 0.4 at 60 iterations.

## Recipe 3 (`improved_recipe_3`, iteration 3, 2026-10-27)

**What changed.** The learning rate is 0.4 instead of 0.2 (`lr: 0.4`). Everything else as
recipe 2.

**Why.** More iterations stopped helping (240 was no better than 180); larger steps did.

**Cost.** About 1.24x recipe 2's step time.

**Search** (3 seeds, against recipe 2, at 1, 2, 3, 4, 8 pages): -0.0044, -0.0035, -0.0044,
-0.0040, -0.0029; average -0.0038, 95% interval [-0.0056, -0.0022]; guard pooled -0.0068,
-0.0060, -0.0084. Absolute: 0.0897, 0.0858, 0.0810, 0.0767, 0.0720 (untuned 0.103).

**Paper runs** (against recipe 2): Experiment B, predicted layout, at 1, 2, 3, 4, 8, 16, 24
pages: -0.0038, -0.0051, -0.0028, -0.0038, -0.0014, -0.0032, -0.0012 (0.0616 at 24 pages).
Experiment A pooled at 1, 2, 3 pages: predicted layout -0.0059, -0.0070, -0.0059; perfect
layout -0.0063, -0.0065, -0.0064. Largest gains on the harder manuscripts
(`moderate_layout` up to -0.021); `mahavakyartha`, the lowest-error one, slightly behind
recipe 2 at 1-2 pages (+0.003 to +0.005, at the edge of run-to-run noise).

**Tried and not adopted:** 240 iterations; replaying all history at 180 iterations;
replaying 30 history lines; keeping 60% of each update; 4 lines per update.

## Recipe 4 (`improved_recipe_4`, iteration 4, 2026-10-27)

**What changed.**

- Each step trains 360 iterations (`num_iter: 360`).
- The step's result is no longer one kept model but the average of the models at every 5th
  iteration over the second half, iterations 185-360: 36 models averaged weight by weight
  (`sibling_checkpoint_strategy: "iterate_average"`, `average_iterates_from: 0.5`). The
  validation pass still runs every 5 iterations, but only to feed this average;
  `best_norm_ED` is no longer used.
- Two models come out of a step, from the same average. The training chain keeps 75% of the
  step's change, as before, and the next step continues from it. Predictions use a separate
  model that keeps only 50% of the newest step's change: old + 0.5 x (average - old)
  (`serve_retention: 0.5`).

**Why.**

- Each step fits its ~22 lines perfectly by iteration 50-140, and `best_norm_ED`, scored
  on those same lines, kept the first model that did. But models a few iterations apart
  then differed by up to 0.010 Page CER on held-out pages: at a constant learning rate and
  batch size 1 the weights keep jittering. Averaging the second half's models removes most
  of that jitter (stochastic weight averaging), and a longer tail (360 iterations) averages
  more of it.
- Predictions did best with 50-60% of the newest change, but shrinking the chain itself
  slowed what later steps built on. Splitting the two costs nothing: the newest change rests
  on one page, while older changes have been re-fitted by later steps and their replay.

**Cost.** About 1.61x recipe 3's step time (the paper runs' steps took 57-185 s, the
slowest of all recipes, mostly the validation pass over 360 iterations).

**Search** (3 seeds, against recipe 3, at 1, 2, 3, 4, 8 pages): -0.0037, -0.0034, -0.0025,
-0.0016, -0.0031; average -0.0029, 95% interval [-0.0038, -0.0020]; guard pooled -0.0019,
-0.0026, -0.0028. Absolute: 0.0866, 0.0826, 0.0783, 0.0739, 0.0676.

**Paper runs** (against recipe 3): Experiment B at 1, 2, 3, 4, 8, 16, 24 pages: predicted
layout -0.0052, -0.0031, -0.0031, -0.0022, -0.0023, -0.0016, -0.0016; perfect layout
-0.0051, -0.0032, -0.0034, -0.0020, -0.0025, -0.0018, -0.0017. Experiment A better
everywhere except `moderate_layout` at 1 page (+0.0161, perfect layout): that manuscript is
the most unlike the pretrained one, so its first update is large and mostly right, and
serving only half of it costs there (the guard had shown +0.011; still 0.10 below untuned).
Recipe 5 more than recovered it.

**Tried and not adopted:** serving 50% or 60% without averaging; averaging over iterations
95-180 only; averaging at 360 iterations without the served split (`swa_i360`, which had
the best guard but a smaller gain on the curve; the user kept the protocol's rule);
learning rate 0.6. Also measured and set aside: a CTC blank penalty (worse); re-estimating
BatchNorm statistics on the manuscript's unlabelled lines (worse).

## Recipe 5 (`improved_recipe_5`, iteration 5, 2026-10-28)

**What changed.**

- **Fresh variants of the lines.** Each time a line is drawn for training, with probability
  0.8 it is replaced by a random geometric variant of itself: shifted vertically by up to
  4% of its height, stretched vertically by a factor 0.88-1.06 and horizontally by
  0.85-1.15, and sheared by up to 0.15; the canvas is widened as needed and the empty parts
  filled with the line's own background colour (`augmentation_policy: "random_affine"`,
  `dataset.RandomLineAffine`). The text label stays the same.
- **Every corrected line is replayed.** Each step trains on all lines of all earlier
  corrected pages, not 10 sampled ones (`replay_all_history: True`), and the newest page's
  lines are copied so that they make up about half of the draws (`newest_page_share: 0.5`).
- **No validation pass** (`validate_at_checks: False`): it only fed the average, which
  needs none.
- **Reading with a language model of the corrected text.** Predictions are decoded by CTC
  prefix beam search: it keeps the 16 best partial readings of the line (beam 16, ignoring
  characters below log-probability -12 in a frame) and scores each by the recogniser's
  probability plus 0.5 x a character language model's log-probability plus 1 per character
  (a length bonus). The language model is a 6-gram character model (the probability of each
  character given the 5 before it, interpolated Witten-Bell smoothing) built from the
  corrected pages' own text, rebuilt at every step (`decoder: "char_lm_beam"`,
  `app/recognition/ctc_lm_decoder.py`). Before the first correction there is no text, so
  reading is greedy.
- Everything else as recipe 4: 360 iterations, learning rate 0.4, average of iterations
  185-360, chain keeps 75%, predictions 50%.

**Why.**

- Each step fitted its ~23 lines by iteration 50-140 of 360, so the averaged tail saw the
  same perfectly fitted images again and again. Fresh, label-preserving variants keep the
  gradients informative exactly where the average is taken. No geometric augmentation had
  been tested before: iteration 2's rotation never rotated (the paper texture made its
  safety check return angle 0 for every line).
- Ten sampled replay lines were 26% of the history at 4 pages, 11% at 8 and 3% at 24.
  Replaying everything had helped at 8 pages before but was 5-7x slower; that cost was the
  validation pass, which is now gone.
- The corrected text constrains which character sequences are likely in this manuscript.

**Cost.** Faster than recipe 4: about 0.28x its step time (23-27 s per step in the paper
runs), because the validation pass is gone.

**Search** (3 seeds, against recipe 4, at 1, 2, 3, 4, 8 pages): -0.0053, -0.0053, -0.0051,
-0.0058, -0.0091; average -0.0061, 95% interval [-0.0076, -0.0046]; guard pooled -0.0074,
-0.0061, -0.0066, every manuscript better at every depth. Absolute: 0.0806, 0.0763, 0.0730,
0.0685, 0.0591.

**Paper runs** (against recipe 4): Experiment B at 1, 2, 3, 4, 8, 16, 24 pages: predicted
layout -0.0064, -0.0051, -0.0057, -0.0074, -0.0107, -0.0096, -0.0091 (0.0804 at 1 page,
0.0509 at 24); perfect layout -0.0063, -0.0050, -0.0056, -0.0071, -0.0104, -0.0093, -0.0090.
The gain grows with the pages corrected. Experiment A lower at every manuscript and depth in
both layouts; `moderate_layout` at 1 page -0.0199 (perfect layout).

**Tried and not adopted:** worse or no gain: learning-rate warm-up; a delayed learning rate
for the convolutional network; a pull of the weights back towards the step's starting model
(decoupled L2-SP); label smoothing for CTC (clearly worse); dropping the validation pass on
its own (a time saving, no gain by itself). Smaller gains: 540 iterations; averaging the
served models across steps; the augmentation or the replay alone, or the augmentation at
lower strength (probability 0.5, smaller shifts and scales).

## Recipe 6 (`improved_recipe_6`, iteration 6, 2026-10-28; the GUI's recipe)

**What changed.**

- **A small random distortion inside each variant.** After the geometric variant of recipe
  5, the same draw gets a random grid distortion: control points are placed every 0.45 x
  the line's height, each is moved by a random amount (normal distribution, standard
  deviation 0.02 x the height, clipped at 2.5 standard deviations), and the image is warped
  smoothly between them (`augmentation_policy: "random_affine_warp"`).
- **Steps grow with the corrected text.** A step trains 10 iterations per line on the
  earlier corrected pages, rounded up to a multiple of 5, but at least 360 and at most 2880
  (`num_iter_per_history_line: 10`, `max_num_iter: 2880`). On `dvadasha` (fold 1 of the
  paper runs) that is 360 at 1-3 pages, 390 at 4, 960 at 8, 2120 at 16, and 2880 from the
  22nd page on. The average is still taken over the second half.
- Everything else as recipe 5.

**Why.**

- The errors left were mostly substitutions of consonants and conjunct half-forms, which
  depend on local stroke shape; affine variants change only the overall geometry. The
  distortion's strength was chosen so it never erases an anusvara dot (0% erased, at most
  1.4% merged with the headline); 0.035 x height already visibly deforms conjuncts.
- With fresh variants and full replay, deep steps no longer fitted their lines (training
  loss over the averaged tail 0.004-0.021 at 4-8 pages, against under 0.001 for recipe 4),
  and each history line got only ~180 / H draws per step (H history lines: 2 each at 8
  pages, 0.6 at 24).

**Cost.** The first pages' steps cost as much as recipe 5's (25-29 s in the paper runs);
deep steps cost more: ~50 s at 8 pages, ~100 s at 16, 160-220 s at 24 (paper runs on a
shared GPU; 30 s for the first page's step in the app). Averaged over 1-8 pages, 2.77x
recipe 5's step time in the search.

**Search** (3 seeds, against recipe 5, at 1, 2, 3, 4, 8 pages): -0.0025, -0.0017, -0.0010,
-0.0015, -0.0011; average -0.00153, 95% interval [-0.0025, -0.0006]; guard pooled -0.0026,
-0.0019, -0.0029. Absolute: 0.0782, 0.0747, 0.0721, 0.0671, 0.0580. The distortion alone
(`warp`, at 1.13x) gained the same within 0.00002; the tie went to the larger gain under
the protocol's rule, and the extra iterations are aimed at 16-24 pages, which the search
does not measure.

**Paper runs** (against recipe 5): Experiment B at 1, 2, 3, 4, 8, 16, 24 pages: predicted
layout -0.0016, -0.0017, -0.0019, -0.0003, -0.0011, -0.0024, -0.0012 (0.0496 at 24 pages);
perfect layout -0.0023, -0.0017, -0.0019, -0.0002, -0.0012, -0.0024, -0.0010. Lower at
every depth, so it is in Figure 3. Experiment A pooled at 1, 2, 3 pages: predicted layout
-0.0030, -0.0015, -0.0009; perfect layout -0.0029, -0.0019, -0.0019 (`mahavakyartha` up to
+0.0036, within run-to-run noise).

**In the GUI** (adopted 2026-10-28): the runtime fine-tunes and recognises with this recipe
(`OCR_RUNTIME_RECIPE_REVISION` selects another one). The chain is saved as `model.pth`, the
served half-update as `served.pth` beside it, and recognition decodes with the language
model of the manuscript's committed text. See `PRODUCTION.md`, "OCR runtime recipe".

**Tried and not adopted:** the growing iteration count alone (no gain on its own); ink
contrast and brightness changes (no gain on top of the distortion). Measured and ruled
out as not label-preserving at 50 px: stroke width, blur, rotation.

## Recipe 7 (`improved_recipe_7`, iteration 7, 2026-10-28; accepted, not applied)

**What changes**, three things together:

- **Pseudo-labelled lines.** Each step also trains on up to 26 lines from not-yet-corrected
  pages (the next 10 pages in the order the user corrects them), labelled with the tool's
  own transcription. A line qualifies if its decoded text has at least 20 characters and
  the model is confident in it: the average over frames of the log-probability of the most
  likely class is at least -0.025; the most confident qualify first. The model that
  transcribes them (the teacher) is the previous step's served model; at the first step
  there is no such model that has seen the manuscript, so the step trains twice and the
  first pass's served model is the teacher. Pseudo lines count as history for the newest
  page's half share but not in the iteration count.
- **The language model no longer repeats the character prior.** The decoder's language-model
  term per character becomes 0.5 x (log P6(c | previous 5) - log P1(c)), where P1 is how
  common the character is in the corrected text; the length bonus is 0. The recogniser's own
  probabilities already favour common characters, and counting that twice made beam search
  delete rare marks (virama, anusvara). (Pointwise mutual information fusion,
  `char_lm_pmi_beam`.)
- **Labels keep their case.** Until recipe 6 the training loader lowercased every label,
  while the character set and the evaluation keep case, so from 2 pages on the model read
  the shelf mark `M-2148` (on every `dvadasha` page) as `m-2148` (`case_sensitive_labels`).

**Search** (3 seeds, against recipe 6, at 1, 2, 3, 4, 8 pages): -0.0059, -0.0075, -0.0070,
-0.0052, -0.0043; average -0.00598, 95% interval [-0.00712, -0.00481]; guard pooled -0.0046,
-0.0051, -0.0040, lower on all five manuscripts at every depth. Absolute: 0.0722, 0.0672,
0.0650, 0.0619, 0.0538. Step time 1.20x recipe 6's. Each of the three alone was smaller
(pseudo labels -0.0032, PMI -0.0017, case not lower at 1 page), as was averaging two runs
per step (-0.0018).

**Not applied** (user decision, 2026-10-28): no paper runs, not in Figure 3, not in the
GUI. `iteration_7/recipe_7.patch` holds the production code, the harness wiring and the
GUI wiring, except the pseudo labels, which the GUI has no pool of uncorrected pages for
yet. A caveat before the GUI uses pseudo labels: with every uncorrected page as the pool,
the -0.025 confidence floor admits lines with 10-19% errors on manuscripts the model reads
badly (circular, dense, moderate layouts), which the guard's 1-2 page pools could not show;
a gate on how well the teacher read the page just corrected would keep them out.

## What no recipe changed

- The model architecture, the pretrained starting model and the 50-pixel line height with
  natural width (`batch_max_pad`).
- One line per update (batch size 1) and the Adadelta optimiser, with a fresh optimiser at
  every step.
- Lines whose baseline has fewer than 3 points (folio numbers, catchwords, short marginal
  marks) are never trained on.
- Which pages are corrected, and in what order: the user's choice (the experiments use a
  fixed order per fold).
- The layout GNN's own fine-tuning (a separate recipe, `app/pretrained_gnn/gnn_active_learning.yaml`).

## Figure 3's numbers

Page CER on Figure 3's test pages (`dvadasha`, Experiment B paper runs, layout GNN and
recogniser fine-tuned, test pages read on predicted layout; 0 pages is the untuned tool):

| Recipe | 0 | 1 | 2 | 3 | 4 | 8 | 16 | 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 0.1079 | 0.1029 | 0.1006 | 0.0965 | 0.0890 | 0.0836 | 0.0756 | 0.0692 |
| 1 | 0.1079 | 0.0975 | 0.0943 | 0.0898 | 0.0840 | 0.0784 | 0.0701 | 0.0648 |
| 2 | 0.1079 | 0.0958 | 0.0906 | 0.0860 | 0.0820 | 0.0740 | 0.0691 | 0.0627 |
| 3 | 0.1079 | 0.0920 | 0.0855 | 0.0832 | 0.0782 | 0.0726 | 0.0659 | 0.0616 |
| 4 | 0.1079 | 0.0868 | 0.0824 | 0.0801 | 0.0759 | 0.0703 | 0.0643 | 0.0600 |
| 5 | 0.1079 | 0.0804 | 0.0773 | 0.0744 | 0.0685 | 0.0595 | 0.0547 | 0.0509 |
| 6 | 0.1079 | 0.0788 | 0.0756 | 0.0725 | 0.0682 | 0.0585 | 0.0524 | 0.0496 |

After one corrected page, recipe 6 reads better than the original recipe did after 8
(0.0788 against 0.0836); after 24 pages its error is 28% lower than the original recipe's
(0.0496 against 0.0692). The
best off-the-shelf multimodal LLM, given the page image only, is Gemini (`gemini-4-argon`)
at 0.064 Page CER on these pages (its transcription scored with the spaces inside each line
removed, as the ground truth writes words together): recipes 5 and 6 read better than it
from between 4 and 8 corrected pages on.

Typical step times in the 24-page paper runs (a shared RTX 6000 Ada; the first number at
the first page, the last at 24 pages): original 15-40 s; recipe 1 14-74 s; recipe 2
31-54 s; recipe 3 25-50 s; recipe 4 57-185 s; recipe 5 23-27 s; recipe 6 25-29 s rising to
160-220 s.

## Left to the user (not recipes)

Three options were found that also improve the untuned tool, so they are inference options
rather than gains from corrected pages, and none is in any recipe:

- Averaging the recogniser's outputs over copies of each line shifted up and down by 1-2
  pixels (iteration 4): -0.0029 for the untuned model, -0.0011 for recipe 3 at 8 pages, at
  5x recognition time.
- A language model that mixes the corrected text (0.4) with the pretrained model's
  manuscript text (0.6), length bonus 2 (iteration 5): in screening -0.0103 from recipe 4
  against -0.0066 for recipe 5's own decoder, about 0.004 more, but it takes the untuned
  tool from 0.103 to 0.0935 by itself.
- A language model of the model's own transcriptions of uncorrected pages (iteration 7):
  takes the untuned tool from 0.103 to 0.0956 by itself.
