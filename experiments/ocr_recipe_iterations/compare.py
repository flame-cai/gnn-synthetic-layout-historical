"""Compare every variant of an iteration with its reference (control) on the same slots.

For each variant and tag: micro Page CER change from the reference at each depth, pooled
over all test-page slots (and over manuscripts for the guard tag), whether it is lower at
every depth, the mean change over depths, the worst manuscript relative to its untuned
model, and the training time per step relative to the reference. Seeds: runs named
<variant>__s<seed> are averaged with the seed-1111 run <variant>.

Usage: python experiments/ocr_recipe_iterations/compare.py --iteration 2 [--tag ext24]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

LOGS = Path(__file__).resolve().parents[2] / "app" / "tests" / "logs"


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

    def pooled(variant: str, depth: int) -> tuple[float, float, int] | None:
        """Seed-averaged pooled CER, mean train seconds, seed count (None if incomplete)."""
        runs = [run for run, _ in data if run.split("__s")[0] == variant]
        runs = sorted(set(runs))
        cers, secs = [], []
        for run in runs:
            parts = [data[(run, ms)][depth] for ms in manuscripts if (run, ms) in data]
            if len(parts) != len(manuscripts) or any(len(p) < 5 for p in parts):
                continue
            summaries = [s for p in parts for s in p.values()]
            cers.append(micro(summaries))
            secs.append(sum(s["train_seconds"] for s in summaries) / len(summaries))
        return (sum(cers) / len(cers), sum(secs) / len(secs), len(cers)) if cers else None

    depths = sorted({d for v in data.values() for d in v})
    ref = {d: pooled(args.reference, d) for d in depths}
    print(f"tag {args.tag}: {len(manuscripts)} manuscript(s); change in pooled Page CER from {args.reference} (negative = better)")
    print(f"{'variant':18s} " + " ".join(f"{'d' + str(d):>8s}" for d in depths) + "   mean  every   time  seeds  worst-vs-untuned")
    for variant in variants:
        cells, deltas, ratio, seeds = [], [], None, None
        for d in depths:
            got = pooled(variant, d)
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
                        change = micro(folds.values()) - micro([base[f] for f in folds])
                        worst = change if worst is None else max(worst, change)
        every = "yes" if deltas and len(deltas) == len(depths) and all(x < 0 for x in deltas) else "no"
        mean = f"{sum(deltas) / len(deltas):+.4f}" if deltas else "   --  "
        print(f"{variant:18s} " + " ".join(cells) + f"  {mean}  {every:>5s}  {ratio or 0:5.2f}x  {seeds or 0:5d}  "
              + (f"{worst:+.4f}" if worst is not None else "--"))


if __name__ == "__main__":
    main()


def gate(root: Path, candidate: str, reference: str, tag: str, depths, seeds=(1111, 2222, 3333), n=10_000) -> dict:
    """Acceptance criterion 2: seed-averaged, depth-averaged paired difference, bootstrapped over pages."""
    import csv
    import random

    def slots(variant: str, seed: int, depth: int) -> dict:
        run = variant if seed == 1111 else f"{variant}__s{seed}"
        out = {}
        for path in root.glob(f"{run}/*__{tag}/fold_*/depth_{depth}/per_page.csv"):
            for r in csv.DictReader(path.open()):
                out[(r["manuscript_id"], r["fold_id"], r["page_id"], depth)] = (float(r["page_cer_distance"]), float(r["page_cer_gt_chars"]))
        return out

    diff, chars = defaultdict(float), defaultdict(float)
    for depth in depths:
        cand = [slots(candidate, s, depth) for s in seeds]
        ref = [slots(reference, s, depth) for s in seeds]
        keys = set.intersection(*(set(x) for x in cand + ref))
        for key in keys:
            cluster = (key[0], key[2])  # manuscript + page
            diff[cluster] += sum(c[key][0] for c in cand) / len(seeds) - sum(r[key][0] for r in ref) / len(seeds)
            chars[cluster] += cand[0][key][1]
    ids = sorted(diff)
    estimate = sum(diff.values()) / sum(chars.values())
    rng = random.Random(f"gate:{candidate}:{reference}:{tag}")
    samples = []
    for _ in range(n):
        pick = [ids[rng.randrange(len(ids))] for _ in ids]
        samples.append(sum(diff[i] for i in pick) / sum(chars[i] for i in pick))
    samples.sort()
    return {"candidate": candidate, "reference": reference, "estimate": estimate,
            "ci": (samples[int(0.025 * n)], samples[int(0.975 * n) - 1]), "pages": len(ids), "seeds": list(seeds)}
