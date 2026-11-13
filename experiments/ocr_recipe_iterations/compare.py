"""Compare every variant of an iteration with its reference (control) on the same slots.

Both acceptance metrics are reported (README, "Acceptance gate"; TextEdit added 2026-11-13):
pooled micro Page CER, and pooled TextEdit (the harness's headline `textedit_all_page_avg`,
the mean of per-page ratios over all test-page slots). For each metric, variant and tag: the
change from the reference at each depth, pooled over all test-page slots (and over
manuscripts for the guard tag), whether it is lower at every depth, the mean change over
depths, and the worst manuscript relative to its untuned model; plus the training time per
step relative to the reference. Seeds: runs named <variant>__s<seed> are averaged with the
seed-1111 run <variant>. Runs from before 2026-11-13 have no TextEdit and show "--".

Usage: python experiments/ocr_recipe_iterations/compare.py --iteration 8 [--tag ext24]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

LOGS = Path(__file__).resolve().parents[2] / "app" / "tests" / "logs"
METRICS = {"page_cer": "pooled Page CER", "textedit": "pooled TextEdit"}


def load(root: Path, tag: str) -> dict:
    """(run, manuscript) -> {depth: {fold: summary}} for one tag."""
    out = defaultdict(lambda: defaultdict(dict))
    for path in root.glob(f"*/*__{tag}/fold_*/depth_*/summary.json"):
        run, ms_dir, fold, depth = path.parts[-5], path.parts[-4], path.parts[-3], int(path.parts[-2].split("_")[1])
        if run == "base" or run.startswith("_"):
            continue  # the untuned model is the reference for "worst", not a variant
        out[(run, ms_dir.split("__")[0])][depth][fold] = json.loads(path.read_text())
    return out


def base_for(root: Path, manuscript: str, tag: str) -> dict:
    for ms_dir in (f"{manuscript}__{tag}", manuscript):
        folds = {p.parts[-3]: json.loads(p.read_text()) for p in root.glob(f"base/{ms_dir}/fold_*/depth_0/summary.json")}
        if folds:
            return folds
    return {}


def micro(summaries) -> float:
    return sum(s["page_cer_distance"] for s in summaries) / sum(s["page_cer_gt_chars"] for s in summaries)


def value(summaries, metric: str) -> float | None:
    """Pooled metric over the slots of several fold summaries (None if TextEdit was not computed)."""
    summaries = list(summaries)
    if metric == "page_cer":
        return micro(summaries)
    if any(s.get("textedit_all_page_avg") is None for s in summaries):
        return None
    return sum(s["textedit_all_page_avg"] * s["pages"] for s in summaries) / sum(s["pages"] for s in summaries)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iteration", type=int, default=2)
    parser.add_argument("--tag", default="ext24")
    parser.add_argument("--reference", default="control")
    args = parser.parse_args()
    root = LOGS / "recipe_iterations" / f"iteration_{args.iteration}"
    data = load(root, args.tag)
    variants = sorted({run.split("__s")[0] for run, _ in data})
    manuscripts = sorted({ms for _, ms in data})

    def pooled(variant: str, depth: int, metric: str) -> tuple[float, float, int] | None:
        """Seed-averaged pooled metric, mean train seconds, seed count (None if incomplete)."""
        runs = sorted({run for run, _ in data if run.split("__s")[0] == variant})
        vals, secs = [], []
        for run in runs:
            parts = [data[(run, ms)][depth] for ms in manuscripts if (run, ms) in data]
            if len(parts) != len(manuscripts) or any(len(p) < 5 for p in parts):
                continue
            summaries = [s for p in parts for s in p.values()]
            got = value(summaries, metric)
            if got is None:
                continue
            vals.append(got)
            secs.append(sum(s["train_seconds"] for s in summaries) / len(summaries))
        return (sum(vals) / len(vals), sum(secs) / len(secs), len(vals)) if vals else None

    depths = sorted({d for v in data.values() for d in v})
    every_by_metric = defaultdict(dict)
    for metric, name in METRICS.items():
        ref = {d: pooled(args.reference, d, metric) for d in depths}
        print(f"tag {args.tag}: {len(manuscripts)} manuscript(s); change in {name} from {args.reference} (negative = better)")
        print(f"{'variant':18s} " + " ".join(f"{'d' + str(d):>8s}" for d in depths) + "   mean  every   time  seeds  worst-vs-untuned")
        for variant in variants:
            cells, deltas, ratio, seeds = [], [], None, None
            for d in depths:
                got = pooled(variant, d, metric)
                if got is None or ref[d] is None:
                    cells.append(f"{'--':>8s}")
                    continue
                delta = got[0] - ref[d][0]
                deltas.append(delta)
                cells.append(f"{delta:+8.4f}")
                ratio, seeds = got[1] / ref[d][1], got[2]
            worst = None
            for ms in manuscripts:
                base = base_for(root, ms, args.tag)
                for run in {r for r, m in data if m == ms and r.split("__s")[0] == variant}:
                    for d, folds in data[(run, ms)].items():
                        if base and folds and set(folds) <= set(base):
                            tuned, untuned = value(folds.values(), metric), value([base[f] for f in folds], metric)
                            if tuned is not None and untuned is not None:
                                change = tuned - untuned
                                worst = change if worst is None else max(worst, change)
            every = "yes" if deltas and len(deltas) == len(depths) and all(x < 0 for x in deltas) else "no"
            every_by_metric[variant][metric] = every == "yes"
            mean = f"{sum(deltas) / len(deltas):+.4f}" if deltas else "   --  "
            print(f"{variant:18s} " + " ".join(cells) + f"  {mean}  {every:>5s}  {ratio or 0:5.2f}x  {seeds or 0:5d}  "
                  + (f"{worst:+.4f}" if worst is not None else "--"))
        print()
    passing = [v for v in variants if all(every_by_metric[v].get(m) for m in METRICS)]
    print("lower at every depth on both Page CER and TextEdit (gate criterion 1, seed-averaged): "
          + (", ".join(passing) if passing else "none"))


if __name__ == "__main__":
    main()


def gate(root: Path, candidate: str, reference: str, tag: str, depths, seeds=(1111, 2222, 3333), n=10_000,
         metric: str = "page_cer") -> dict:
    """Acceptance criterion 2 for one metric: seed-averaged, depth-averaged paired difference,
    bootstrapped over pages (a page recurs across folds and depths, so it is one cluster).

    metric "page_cer": Σ distance difference / Σ ground-truth characters (micro Page CER);
    metric "textedit": mean per-slot TextEdit difference (TextEdit is a mean of per-page ratios).
    """
    import csv
    import random

    if metric not in METRICS:
        raise ValueError(f"metric must be one of {sorted(METRICS)}")

    def slots(variant: str, seed: int, depth: int) -> dict:
        run = variant if seed == 1111 else f"{variant}__s{seed}"
        out = {}
        for path in root.glob(f"{run}/*__{tag}/fold_*/depth_{depth}/per_page.csv"):
            for r in csv.DictReader(path.open()):
                if metric == "page_cer":
                    pair = (float(r["page_cer_distance"]), float(r["page_cer_gt_chars"]))
                elif r.get("textedit") in (None, ""):
                    raise ValueError(f"{path} has no TextEdit (run before 2026-11-13); rerun it with run.py")
                else:
                    pair = (float(r["textedit"]), 1.0)
                out[(r["manuscript_id"], r["fold_id"], r["page_id"], depth)] = pair
        return out

    diff, weight = defaultdict(float), defaultdict(float)
    for depth in depths:
        cand = [slots(candidate, s, depth) for s in seeds]
        ref = [slots(reference, s, depth) for s in seeds]
        keys = set.intersection(*(set(x) for x in cand + ref))
        for key in keys:
            cluster = (key[0], key[2])  # manuscript + page
            diff[cluster] += sum(c[key][0] for c in cand) / len(seeds) - sum(r[key][0] for r in ref) / len(seeds)
            weight[cluster] += cand[0][key][1]
    ids = sorted(diff)
    estimate = sum(diff.values()) / sum(weight.values())
    rng = random.Random(f"gate:{candidate}:{reference}:{tag}" + ("" if metric == "page_cer" else f":{metric}"))
    samples = []
    for _ in range(n):
        pick = [ids[rng.randrange(len(ids))] for _ in ids]
        samples.append(sum(diff[i] for i in pick) / sum(weight[i] for i in pick))
    samples.sort()
    return {"metric": metric, "candidate": candidate, "reference": reference, "estimate": estimate,
            "ci": (samples[int(0.025 * n)], samples[int(0.975 * n) - 1]), "pages": len(ids), "seeds": list(seeds)}


def gate_both(root: Path, candidate: str, reference: str, tag: str, depths, seeds=(1111, 2222, 3333), n=10_000) -> dict:
    """Criterion 2 on both acceptance metrics: passes only if both 95% intervals lie below 0."""
    results = {m: gate(root, candidate, reference, tag, depths, seeds, n, metric=m) for m in METRICS}
    return {**results, "passes": all(r["ci"][1] < 0 for r in results.values())}
