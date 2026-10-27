"""Tabulate the investigation: per manuscript and variant, micro Page CER at each depth
over all fold test-page slots, its change from the untuned base, and the number of folds
that improve. Reads app/tests/logs/ft1_investigation/<variant>/<manuscript>/<fold>/depth_<n>/summary.json.

Usage: python experiments/ocr_ft1_investigation/summarize.py [--depth 1] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

LOGS = Path(__file__).resolve().parents[2] / "app" / "tests" / "logs"
ROOT = LOGS / "ft1_investigation"  # iteration 1; --iteration repoints it
ORDER = ["mahavakyartha", "dvadasha_mahavakyartha_vicara", "moderate_layout", "dense_layout", "circular_layout"]


def load() -> dict:
    out = defaultdict(dict)  # (variant, manuscript, depth) -> {fold: summary}
    for path in ROOT.glob("*/*/fold_*/depth_*/summary.json"):
        variant, manuscript, fold, depth = path.parts[-5], path.parts[-4], path.parts[-3], int(path.parts[-2].split("_")[1])
        if variant.startswith("_"):
            continue
        out[(variant, manuscript, depth)][fold] = json.loads(path.read_text())
    return out


def micro(folds: dict) -> float:
    return sum(s["page_cer_distance"] for s in folds.values()) / sum(s["page_cer_gt_chars"] for s in folds.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, nargs="+", default=[1])
    parser.add_argument("--json")
    parser.add_argument("--iteration", type=int, default=1)
    args = parser.parse_args()
    global ROOT
    if args.iteration > 1:
        ROOT = LOGS / "recipe_iterations" / f"iteration_{args.iteration}"
    data = load()
    variants = sorted({v for v, _, _ in data if v != "base"}, key=lambda v: (v != "control", v))
    rows = []
    for depth in args.depth:
        print(f"\n== depth {depth}: change in micro Page CER from the untuned base (negative = better); folds improved / folds")
        print(f"{'manuscript':40s} {'base':>7s} " + " ".join(f"{v[:18]:>18s}" for v in variants))
        found = {m for _, m, _ in data}
        names = [m for m in ORDER if m in found] + sorted(m for m in found if m not in ORDER)
        for manuscript in names:
            # a tagged run has its own base when its folds differ (ext24); otherwise it shares the untagged one
            base = data.get(("base", manuscript, 0)) or data.get(("base", manuscript.split("__")[0], 0))
            if not base:
                continue
            cells = []
            for variant in variants:
                tuned = data.get((variant, manuscript, depth))
                if not tuned or set(tuned) - set(base):
                    cells.append(f"{'--':>18s}")
                    continue
                common = {f: base[f] for f in tuned}
                delta = micro(tuned) - micro(common)
                better = sum(micro({f: tuned[f]}) < micro({f: base[f]}) for f in tuned)
                cells.append(f"{delta:+.4f} {better}/{len(tuned):<2d}".rjust(18))
                rows.append({"manuscript_id": manuscript, "variant": variant, "depth": depth, "base": micro(common),
                             "tuned": micro(tuned), "delta": delta, "folds_improved": better, "folds": len(tuned)})
            if all(c.strip() == "--" for c in cells):
                continue
            print(f"{manuscript[:40]:40s} {micro(base):7.4f} " + " ".join(cells))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
