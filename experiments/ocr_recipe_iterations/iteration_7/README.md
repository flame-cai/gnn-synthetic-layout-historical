# Iteration 7: on top of `improved_recipe_6`

Protocol: `../README.md` (as in iterations 2-6, with `improved_recipe_6` as base and
reference; the 3x time limit is relative to recipe 6's mean step time over depths 1-8).
Outputs: `app/tests/logs/recipe_iterations/iteration_7/`. Started 2026-10-28 ~03:30 IST.

`run.py`'s base for this iteration is `improved_recipe_5` with iteration 6's `warp_h10`
knobs in every variant, which is `improved_recipe_6` (the warp draws and the iteration
formula are those of the production options, see `../iteration_6/README.md`). So `control`
is iteration 6's `warp_h10` run for run: `iteration_7/control*` link to
`iteration_6/warp_h10*`, with no equivalence run needed, and the search does not depend on
when recipe 6's production options are applied.

## Where the error is (before this iteration)

Recipe 6 (3 seeds; pooled Page CER on Figure 3's folds, ground-truth layout): 0.103
untuned, then 0.0782, 0.0747, 0.0721, 0.0671, 0.0580 at 1, 2, 3, 4, 8 pages.

Four brainstorming agents, each with one area and the same brief (product, recipe, numbers,
everything tried so far, the rules), measured before proposing. Their scripts and outputs
are in the session scratchpad; the numbers that decided the candidates:

1. *Semi-supervised (unlabelled pages).* The fold's not-yet-corrected training pages are
   legitimate unlabelled data (the tool has every page image; never the test pages). Recipe
   6's own transcriptions of their long lines (>= 20 characters) have 5-7% CER, and almost
   none is fully correct (87-97% of lines carry an error), so "only correct lines" filters
   cannot work; the question is whether CTC fine-tuning tolerates ~5% label noise. A/B at
   step 1 (folds 1-5, recipe 6 replayed): adding the 26 most confident long pool lines,
   labelled with the decoded text, lowered pooled Page CER from 0.0773 to 0.0734 (seed
   1111) and 0.0787 to 0.0742 (seed 2222), lower in 10/10 fold-cells; with their true
   labels (a ceiling) 0.0726. At step 2, with the previous step's model as teacher: 0.0748
   -> 0.0717. Short lines (folio numbers, marginalia) among the picks removed most of the
   gain. A one-pass base-model teacher at step 1 gained only 0.0014 (3/5 folds): most of the
   gain comes from the corrected page's better teacher.
2. *Decoding.* On recipe 6 the character LM earns almost nothing over greedy decoding (0.0005-
   0.0013): its substitution and insertion fixes are cancelled by deletions it causes
   (combining marks 1059 -> 1130 on folds 1-3). Shallow fusion adds alpha x log P_LM(c|h),
   whose unigram part penalises rare symbols (virama, anusvara) a second time, on top of the
   CTC posterior's own prior. Subtracting the unigram of the same text (PMI fusion, length
   bonus 0) re-decoded recipe 6's served models (seed 1111, all folds) at -0.0024, -0.0022,
   -0.0012, -0.0014, -0.0008 (25/25 fold-depth cells lower; also lower on training pages
   17-24 held out as a tuning set, 24/25); circular_layout -0.0081 .. -0.0047, moderate_layout
   -0.0037 .. -0.0023 at 1-3 pages. Robust over alpha 0.3-0.5, beta 0-0.5.
3. *Data / sampling.* Fine-tuning lowercases every training label (`sensitive: False` in
   `_build_finetune_options`, `dataset.py` `label.lower()`), while the character set and
   Page CER keep case: from 2 pages on the model reads the shelf mark `M-2148` (one per
   dvadasha page) as `m-2148` (31/35 test pages at 2 pages, 35/35 later; 35/35 correct
   untuned and at 1 page). Errors that vanish under case folding: 0, 0.0009, 0.0011, 0.0011,
   0.0011 at 1, 2, 3, 4, 8 pages; 0.008-0.010 on circular_layout at 2-3 pages. Remaining
   conjunct errors are concentrated in conjunct cores never seen in the corrected pages (64%
   at 1 page, 29% at 8), which get worse than untuned (+11%): forgetting. Rare-core weighted
   replay did not move its own target in a step-9 A/B; loss-proportional replay would
   mostly replay the `M-2148` line.
4. *Optimisation / weight space.* The step is not in the interpolation regime any more
   (augmented, fully replayed): the training loss over the averaged half is 0.012-0.034 and
   still falling. Each step moves the weights ~4-5 (L2) from the parent at every depth, and
   two seeds from the same parent end 5-6 apart: 59-72% of an update's squared norm is
   seed noise, which accumulates along the chain (the three seeds' depth-8 chain
   checkpoints are as far from each other as from the base). Averaging two independent
   runs of a step (the same lines, different draw order and augmentation) lowered held-out
   CER in 5/5 measured cells at the served share (-0.0007 mean) and the chain share
   (-0.0028); averaging the three seeds' depth-8 chains lowered held-out CER in 5/5 folds
   (0.0546 -> 0.0517). The served share's optimum falls with depth (~0.5 at 1-2 pages,
   ~0.22 at 8), but with averaged runs it goes back to ~0.5.

## Candidates (written before any of their results)

| Variant | Change on top of `improved_recipe_6` | Why |
| --- | --- | --- |
| `pseudo` | each step also trains on the 26 most confident pool lines (the next 10 not-yet-corrected pages of the fold's order; confidence = mean per-frame log max-posterior >= -0.025; decoded text >= 20 characters), labelled with the recipe's own decoded transcription; from step 2 the teacher is the previous step's served model, at step 1 the step is trained twice and the first pass's served model is the teacher. The pseudo lines are not counted in the iteration formula, and count as history for the newest page's share | evidence 1; the confidence floor keeps manuscripts the model reads badly (circular_layout, ~0.30 CER) from training on garbage, one fixed rule |
| `pmi` | decoding: the LM term is alpha (log P6(c|h) - log P1(c)), P1 the unigram of the same corrected text; alpha 0.5, length bonus 0 | evidence 2; no training change, no step time |
| `case` | the training labels keep their case | evidence 3; a bug fix, no cost; at 1 page it changes only the label of one line per page, so its 1-page screen is decided by noise |
| `soup2` | each step trains twice from the same parent (seeds s and s + 1000), the two step results (iterate averages) are averaged, then the chain keeps 75% and predictions use 50% as now | evidence 4; ~2x step time (limit 3x) |
| `pseudo_pmi_case` | the three cheap changes together | they act on different things (more lines, the decoder, the labels) and should add up |

Not screened: a served share falling with the page count (identical to control at 1-2
pages, so it cannot be lower there; and with averaged runs its optimum returns to 0.5);
base-manuscript anchor lines chosen to cover unseen conjunct cores (out-of-manuscript
labelled data; random anchors hurt in iteration 1; at most ~0.002 at 1 page); an LM built
from the model's own transcriptions of unlabelled pages (it lowers the untuned point by
itself, 0.1030 -> 0.0956: an inference option); rare-core weighted replay (step-9 A/B: no
effect on its target).

Smoke: each knob ran fold 1 at 1-2 pages (`--tag smoke`, deleted afterwards) before the
screening jobs were queued.

## Screening (seed 1111, `ext24`, 2026-10-28 04:29-06:01, 6 jobs on GPU 1)

Change in pooled Page CER from `control` (recipe 6, 3-seed mean; negative = better):

| Variant | 1 | 2 | 3 | 4 | 8 | mean | lower at every depth | step time vs `control_equiv` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `pseudo_pmi_case` | -0.0060 | -0.0080 | -0.0072 | -0.0047 | -0.0030 | -0.0058 | yes | 1.20x |
| `pseudo` | -0.0029 | -0.0031 | -0.0039 | -0.0022 | -0.0013 | -0.0027 | yes | 1.20x |
| `pmi` | -0.0030 | -0.0017 | -0.0021 | -0.0015 | -0.0023 | -0.0021 | yes | 1.00x |
| `soup2` | -0.0012 | -0.0017 | -0.0016 | -0.0025 | -0.0014 | -0.0017 | yes | 1.32x |
| `case` | +0.0013 | -0.0002 | -0.0015 | -0.0010 | -0.0020 | -0.0007 | no | 1.01x |
| `control_equiv` | -0.0009 | -0.0002 | -0.0004 | -0.0005 | -0.0004 | -0.0005 | yes | 1.00x |

Absolute pooled Page CER: `pseudo_pmi_case` 0.0721, 0.0667, 0.0649, 0.0624, 0.0550 at 1, 2,
3, 4, 8 pages (control 0.0782, 0.0747, 0.0721, 0.0671, 0.0580).

`control_equiv` is recipe 6 at seed 1111 rerun now, under the same machine load as the
candidates (another user's CPU-heavy job made every step slower than in iteration 6), so
step times are measured against it rather than against the iteration-6 `control` runs.
It also measures rerun noise: identical to `control`'s seed-1111 run at 1 page, 0.0002-0.0011
apart later (GPU kernels are not deterministic). Seed 1111 is slightly below the 3-seed mean,
so a single-seed screen is biased by about -0.0005; every finalist's gain is 3-12x that.

`case` is not lower at 1 page, as expected (it changes one label per page there; see the
candidates table); from 3 pages on it is lower by 0.0010-0.0020, the size the data agent
measured for the `M-2148` errors. It is part of `pseudo_pmi_case`.

The three cheap changes add up (and more: -0.0027, -0.0021 and -0.0007 alone, -0.0058
together), plausibly because they interact through the pseudo labels: in the combination
the pseudo labels are decoded with PMI fusion and keep their case.

Finalists: `pseudo_pmi_case`, `pseudo`, `pmi`, `soup2` (seeds 2222 and 3333, guard
`ladder3` on the five manuscripts), queued 06:02 on GPU 1 (8 workers), `pseudo_pmi_case`
first. In the guard the fold has 3 training pages, so the pseudo-label pool is 2 pages at
step 1, 1 page at step 2 and empty at step 3: a weaker test of the pseudo labels than the
GUI (every uncorrected page) but a test of harm on the manuscripts the model reads badly.

## Finalists and decision

`pseudo_pmi_case`, 3 seeds (seed 2222 and 3333 finished 08:25): pooled Page CER 0.0722,
0.0672, 0.0650, 0.0619, 0.0538 at 1, 2, 3, 4, 8 pages against control's 0.0782, 0.0747,
0.0721, 0.0671, 0.0580: lower at every depth (-0.0060, -0.0075, -0.0071, -0.0052, -0.0042;
each seed alone lower at every depth). Paired bootstrap over test pages (seed-averaged,
depths 1-8): -0.00598, 95% CI [-0.00712, -0.00481]. Step time 1.20x `control_equiv` (the 3x
limit). Guard (`ladder3`, seed 1111): pooled -0.0046, -0.0051, -0.0040 at 1-3 pages, lower on
all five manuscripts at every depth (-0.0032 to -0.0113), every manuscript 0.027-0.19 below
untuned:

| Manuscript | 1 page | 2 pages | 3 pages |
| --- | ---: | ---: | ---: |
| circular_layout | -0.0082 | -0.0101 | -0.0113 |
| dense_layout | -0.0049 | -0.0070 | -0.0039 |
| dvadasha_mahavakyartha_vicara | -0.0032 | -0.0042 | -0.0032 |
| mahavakyartha | -0.0061 | -0.0088 | -0.0043 |
| moderate_layout | -0.0061 | -0.0034 | -0.0035 |

All finalists, 3 seeds (finished 09:48; change from control's 3-seed mean, then the paired
bootstrap over depths 1-8):

| Variant | 1 | 2 | 3 | 4 | 8 | lower at every depth | estimate | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `pseudo_pmi_case` | -0.0059 | -0.0075 | -0.0070 | -0.0052 | -0.0043 | yes | -0.00598 | [-0.00712, -0.00481] |
| `pseudo` | -0.0038 | -0.0042 | -0.0038 | -0.0026 | -0.0013 | yes | -0.00315 | [-0.00396, -0.00234] |
| `soup2` | -0.0015 | -0.0017 | -0.0021 | -0.0021 | -0.0016 | yes | -0.00177 | [-0.00232, -0.00122] |
| `pmi` | -0.0017 | -0.0017 | -0.0019 | -0.0014 | -0.0020 | yes | -0.00172 | [-0.00231, -0.00116] |

(`compare.py`'s time column for these runs, 2.3-3.0x, is against iteration 6's `control`
runs, made before another user's job loaded the CPUs; against `control_equiv`, run under
the same load, the step times are `pmi` 1.00x, `pseudo` and `pseudo_pmi_case` 1.20x, `soup2`
1.32x.) `pmi`'s guard ran on four of the five manuscripts before the iterations were
concluded: lower than control on all four at every depth (-0.0006 to -0.0112).

**Accepted: `pseudo_pmi_case` = `improved_recipe_7`** (by the search; its production code
and paper runs were left for later, see the status below). The other finalists (`pseudo`,
`pmi`, `soup2`) are each a part of it or smaller, so under the protocol's rule (the largest seed-averaged gain among
those that pass) none of them can win; their guard runs were moved behind iteration 8's
screening and then not run, when the user concluded the iterations (09:30).

A caveat for the GUI, found by the brainstorming agents of the (stopped) iteration 8: in
the guard the pseudo-label pool is 1-2 pages, so on the manuscripts the
model reads badly (circular, dense, moderate) almost no pseudo lines pass the floor (0-3
per step) and the guard gain there is PMI decoding and case. In the GUI the pool is every
uncorrected page, and with the untuned model the -0.025 floor admits long lines at 10-19%
CER on those manuscripts. Whether that harms them was not measured (iteration 8 was
stopped); a gate on the teacher's CER on the page just corrected (no pseudo lines when the
model whose prediction the user corrected read its long lines above ~0.12 CER) would keep
such labels out: on dvadasha and mahavakyartha it stays open (8.9% and 9.7% untuned), on
circular and dense it would close, on moderate until about 3 corrected pages.

## Status (2026-10-28 ~10:45): left for later

The user concluded the recipe iterations with recipe 6 in Figure 3 and left recipe 7 for
later: it is accepted by the search above, but not applied to `app/recognition` and not
rerun for the paper. Its production code, harness wiring, paper-script registration and GUI
wiring (except the pseudo labels, which the GUI cannot run yet) are `recipe_7.patch` in this
directory, made against the repository as it then was and checked to apply cleanly; its
header says what it contains, how it was verified, and how to apply it.
