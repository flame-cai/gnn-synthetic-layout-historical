# Iteration 3: on top of `improved_recipe_2`

Protocol: `../README.md` (iteration 2's, with `improved_recipe_2` as base and reference;
the 3x time limit relative to it). Outputs: `app/tests/logs/recipe_iterations/iteration_3/`.
Run on GPU 2 only, while the recipe-2 paper runs use GPUs 0 and 1 (a search job's
inference peak once took 33 GB and crashed a neighbour; a paper run must not share).

`control` (= `improved_recipe_2`) has exactly the configuration of iteration 2's
`iter180`, so its three seeds and its guard are reused: `iteration_3/control*` link to
`iteration_2/iter180*`, and `iteration_3/base` to `iteration_2/base`.

## Candidates (written before any of their results)

| Variant | Change | Why |
| --- | --- | --- |
| `iter240` | 240 iterations | iteration 2's trend: 60 < 120 < 180 |
| `histall_i180` | replay all history at 180 iterations | replaying all history helped at 8 pages in iteration 2, but its iteration budget broke the time limit; here the budget is fixed |
| `hist30` | replay 30 history lines | as above, smaller |
| `ret060` | keep 60% of each update | helped at early depths and on the guard in iteration 2 |
| `lr04` | lr 0.4 | helped on later depths and the guard in iteration 2 |
| `bs4` | 4 lines per step | helped on the guard in iteration 2 |

## Results

**Screening** (one seed; Experiment B folds, `dvadasha`; change in pooled Page CER from
`control` = `improved_recipe_2` at 1, 2, 3, 4, 8 pages; training time per step relative
to control). Only `lr04` was better at every depth:

| Variant | d1 | d2 | d3 | d4 | d8 | time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lr04` | -0.0043 | -0.0027 | -0.0040 | -0.0033 | -0.0021 | 1.3x |
| `ret060` | -0.0021 | -0.0010 | -0.0013 | +0.0004 | -0.0014 | 1.4x |
| `histall_i180` | -0.0002 | -0.0004 | -0.0017 | +0.0001 | -0.0024 | 5.2x |
| `iter240` | +0.0003 | +0.0020 | -0.0008 | -0.0004 | -0.0002 | 1.8x |
| `hist30` | +0.0006 | +0.0014 | +0.0005 | +0.0004 | -0.0019 | 2.4x |
| `bs4` | +0.0018 | +0.0046 | +0.0045 | +0.0060 | +0.0052 | 0.6x |

More iterations stopped helping (`iter240`); a larger learning rate did. (Time ratios are
inflated by three jobs sharing one GPU.)

**Finalist `lr04`, 3 seeds** (control's three seeds reused, see above):

| Criterion | `lr04` |
| --- | --- |
| better at every depth (seed mean) | yes: -0.0044, -0.0035, -0.0044, -0.0040, -0.0029 |
| gate bootstrap, seed- and depth-averaged | -0.0038 [-0.0056, -0.0022] |
| guard, 5 manuscripts pooled, d1-d3 vs control | -0.0068, -0.0060, -0.0084 |
| guard, worst manuscript vs its untuned model | -0.0085 (better) |
| training time per step | 1.24x |

**Accepted: `lr04`, as `improved_recipe_3`** (`improved_recipe_2` with `lr=0.4`). Harness
equivalence smoke (`app/tests/logs/_smoke_improved3_dvadasha_ext24_fold1`): 0.0827 Page CER
on fold 1 at 1 page, against 0.0818, 0.0807, 0.0818 for `run.py`'s three seeds. Paper runs
launched 2026-10-27 06:38 (`oct2026_improved_recipe_3_*`).

**Paper runs** (harness, Experiment A and B joint, finished 2026-10-27 10:09). Recipe 3
minus recipe 2, all five manuscripts pooled, Page CER at 1, 2, 3 pages: predicted layout
-0.0059, -0.0070, -0.0059; perfect layout -0.0063, -0.0065, -0.0064 (all 95% intervals
below 0). On Figure 3's folds, lower at every depth (-0.0012 to -0.0051). The gain is
largest on the harder manuscripts (`moderate_layout` up to -0.021). One exception to
report: on `mahavakyartha`, the lowest-error manuscript, recipe 3 is slightly behind
recipe 2 at 1-2 pages (+0.003 to +0.005, at the edge of run-to-run noise), though still
better than its untuned model. A larger learning rate helps where there is more to learn.
