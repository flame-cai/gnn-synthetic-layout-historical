# Iteration 2: data efficiency on top of `improved_recipe_1`

Protocol: `../README.md` ("Protocol for iteration 2"), fixed before any result here.
Base: `improved_recipe_1` (BatchNorm frozen, 75% of each update kept), applied through
the production code (`run.py --iteration 2`). Outputs:
`app/tests/logs/recipe_iterations/iteration_2/`.

## Where the error is (before this iteration)

With `improved_recipe_1`, Figure 3's curve (`dvadasha`, Experiment B folds, predicted
layout) falls from 0.108 Page CER untuned to 0.065 at 24 pages, and human layout is
within 0.002-0.004 of it at every depth, so what is left is the recogniser's. The recipe
gives every page step the same budget however much corrected text exists: the new page's
~12 lines plus 10 replayed history lines, 60 single-line iterations. By page 8 the model
has ~100 corrected lines but trains on ~22 per step; by page 24, ~300.

## Candidates (screened before any of their results)

| Variant | Change | Why |
| --- | --- | --- |
| `hist30` | replay 30 history lines | more of the corrected text per step |
| `histall_e2` | replay all history; 2 epochs over the step's lines, 60-180 iterations | the budget grows with the corrected text; capped at 3x for the GUI |
| `iter120` | 120 iterations | more training on the same lines |
| `bs4` | 4 lines per optimiser step | less noisy updates; possible now that BatchNorm is frozen |
| `aug` | background and rotation augmentation (10 variants per line) | more varied crops from few lines |
| `ret090`, `ret060` | keep 90% / 60% of each update | is 0.75 too cautious or not cautious enough |
| `lr04` | lr 0.4 | larger steps, with retention as the brake |
| `histall_e2_bs4` | `histall_e2` with 4 lines per step | the two combined |

## Results

**Screening, round 1** (one seed; Experiment B folds, `dvadasha`; change in pooled Page
CER from `control` = `improved_recipe_1`, at 1, 2, 3, 4, 8 pages; training time per step
relative to control). Only `iter120` was better at every depth:

| Variant | d1 | d2 | d3 | d4 | d8 | time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `iter120` | -0.0010 | -0.0020 | -0.0010 | -0.0011 | -0.0021 | 1.9x |
| `ret060` | -0.0022 | -0.0027 | -0.0003 | +0.0022 | -0.0001 | 0.9x |
| `lr04` | +0.0030 | -0.0007 | -0.0019 | -0.0021 | -0.0016 | 0.9x |
| `histall_e2` | +0.0001 | +0.0003 | +0.0009 | +0.0024 | -0.0044 | 7.2x |
| `aug`, `bs4`, `hist30`, `ret090`, `histall_e2_bs4` | | | | | | mean +0.0018 to +0.0037 |

**Screening, round 2** (added after round 1, along the one direction that helped):
`iter180` better at every depth (mean -0.0029, 2.0x); `iter120_ret090` and
`iter120_lr01` not.

**Finalists, 3 seeds each** (1111, 2222, 3333; control also run with all three):

| | `iter120` | `iter180` |
| --- | --- | --- |
| better at every depth (seed mean) | yes: -0.0014, -0.0026, -0.0021, -0.0032, -0.0018 | yes: -0.0012, -0.0033, -0.0030, -0.0036, -0.0025 |
| gate bootstrap, seed- and depth-averaged | -0.0022 [-0.0029, -0.0015] | **-0.0027 [-0.0034, -0.0020]** |
| guard, 5 manuscripts pooled, d1-d3 vs control | -0.0089, -0.0075, -0.0060 | -0.0090, -0.0108, -0.0080 |
| guard, worst manuscript vs its untuned model | -0.0072 (better) | -0.0092 (better) |
| training time per step | 1.6x | 1.9x |

Both pass every criterion. **Accepted: `iter180`, as `improved_recipe_2`**
(`improved_recipe_1` with `num_iter=180`), the larger improvement. The diagnosis held in
part: once BatchNorm and the update size were stabilised, each page step was
under-trained; giving every step more iterations helped, while replaying more history
did not, at the 3x time limit.

Harness equivalence smoke (`app/tests/logs/_smoke_improved2_dvadasha_ext24_fold1`):
0.0909 Page CER on fold 1 at 1 page, against 0.0889, 0.0863, 0.0930 for `run.py`'s three
seeds. Paper runs launched 2026-10-27 01:54 (`oct2026_improved_recipe_2_*`).

One screening job (`control`, `moderate_layout`, guard) died of CUDA out-of-memory when
another job's inference peaked at 33 GB on the same GPU, and was rerun by the queue.
