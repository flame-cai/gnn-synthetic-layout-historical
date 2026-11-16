"""Experiment C figures, rendered from the aggregate tables of `expc_aggregate.py`.

    python experiments/downstream_ocr/scripts/expc_figures.py app/tests/logs/expC/_aggregate

Writes, next to the tables (or to --out):

  expC_curves.{pdf,png}           Page CER and TextEdit against fine-tuning depth, per manuscript
                                  and pooled: the four predicted-layout cells with OCR fine-tuning,
                                  plus the perfect-GNN and human-layout references (both CO).
  expC_contrasts.{pdf,png}        the depth-3 contrasts with their 95% page interval, seed range,
                                  and whether they pass the "interval excludes 0 and all seeds agree"
                                  rule.
  expC_all_cells_{metric}.{pdf,png}  every cell of every arm (supplementary).

Encoding (fixed across all figures): colour = what is fine-tuned upstream of the OCR
(nothing / CRAFT / GNN / CRAFT+GNN), line style = OCR fine-tuned (solid) or not (dashed),
and each cell has its own marker. Blue, orange and aqua are the first three slots of the
dataviz reference palette, which validate all-pairs for colour-vision deficiency; the fourth
upstream state (CRAFT+GNN) is black, as the joint curve is in the paper's Figure 1. The
reference layouts are greys distinguished by dash pattern and marker. Light surface only:
these are print figures.

Curves show the mean over seeds; the seed spread and the page intervals are in the contrast
figure and in cells.csv / contrasts.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

GROUPS = [
    ("dvadasha_mahavakyartha_vicara", "Dvadasha Mahavakyartha\nVicara"),
    ("mahavakyartha", "Mahavakyartha"),
    ("moderate_layout", "Moderate Layout"),
    ("dense_layout", "Dense Layout"),
    ("circular_layout", "Circular Layout"),
    ("POOLED", "Pooled (310 test slots)"),
]
METRICS = [("page_cer", "Page CER"), ("textedit", "TextEdit")]

INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
BLUE, ORANGE, AQUA, BLACK = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b"
UPSTREAM_COLOR = {"": BLUE, "C": ORANGE, "G": AQUA, "CG": BLACK}
MARKERS = {"O": "o", "CO": "s", "GO": "^", "CGO": "D", "C": "s", "G": "^", "CG": "D", "none": "o"}

# (arm, cell) -> (label, colour, linestyle, marker, marker filled)
def style(arm: str, cell: str):
    ocr = cell.endswith("O")
    upstream = cell[:-1] if ocr else ("" if cell == "none" else cell)
    if arm == "pred":
        label = {"none": "untuned", "C": "CRAFT", "G": "GNN", "CG": "CRAFT+GNN", "O": "OCR",
                 "CO": "CRAFT+OCR", "GO": "GNN+OCR", "CGO": "CRAFT+GNN+OCR"}[cell]
        return label, UPSTREAM_COLOR[upstream], "-" if ocr else (0, (4, 2)), MARKERS[cell], ocr
    # the perfect-GNN and human arms fine-tune only CRAFT and OCR
    label = {"none": "untuned", "C": "CRAFT", "O": "OCR", "CO": "CRAFT+OCR"}[cell]
    return label, UPSTREAM_COLOR[upstream], "-" if ocr else (0, (4, 2)), MARKERS[cell], ocr


REFERENCES = [  # (arm, cell, label, colour, linestyle, marker)
    ("pgnn", "CO", "perfect GNN, CRAFT+OCR", "#8a8984", (0, (1, 1.5)), "v"),
    ("human", "CO", "human layout, CRAFT+OCR", INK_2, (0, (5, 1.5, 1, 1.5)), "P"),
]


def load_cells(path: Path) -> dict:
    cells = {}
    for r in csv.DictReader(path.open()):
        cells[(r["group"], r["arm"], r["cell"], int(r["depth"]))] = r
    return cells


def series(cells, group, arm, cell, metric):
    """Depth 0..3; every arm's depth 0 is its untuned cell."""
    xs, ys = [], []
    for depth in range(4):
        key = (group, arm, "none" if depth == 0 else cell, depth)
        if key in cells:
            xs.append(depth)
            ys.append(float(cells[key][metric]))
    return xs, ys


def _axes_style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_2, labelcolor=INK, width=0.6, length=2.5, labelsize=6.5)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _plot(ax, xs, ys, color, ls, marker, filled, lw=1.2, ms=3.6, z=3):
    ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=ms,
            markerfacecolor=color if filled else SURFACE, markeredgecolor=color, markeredgewidth=0.9,
            zorder=z)


def curves_figure(cells, out: Path):
    fig, axes = plt.subplots(2, len(GROUPS), figsize=(7.4, 3.7), facecolor=SURFACE, layout="constrained")
    main = ["O", "CO", "GO", "CGO"]
    for row, (metric, mlabel) in enumerate(METRICS):
        for col, (group, glabel) in enumerate(GROUPS):
            ax = axes[row, col]
            _axes_style(ax)
            for arm, cell, label, color, ls, marker in REFERENCES:
                xs, ys = series(cells, group, arm, cell, metric)
                _plot(ax, xs, ys, color, ls, marker, True, lw=1.0, ms=3.4, z=2)
            for cell in main:
                label, color, ls, marker, filled = style("pred", cell)
                xs, ys = series(cells, group, "pred", cell, metric)
                _plot(ax, xs, ys, color, ls, marker, filled)
            ax.set_xticks(range(4))
            ax.set_xlim(-0.2, 3.2)
            if row == 0:
                ax.set_title(glabel, fontsize=6.8, color=INK, pad=4, multialignment="center")
            if col == 0:
                ax.set_ylabel(mlabel, fontsize=7, color=INK)
            if row == 1:
                ax.set_xlabel("fine-tuning pages", fontsize=6.5, color=INK_2)
    handles = []
    for cell in main:
        label, color, ls, marker, filled = style("pred", cell)
        handles.append(Line2D([], [], color=color, linestyle=ls, marker=marker, markersize=3.6, linewidth=1.2,
                              markerfacecolor=color if filled else SURFACE, label=f"predicted layout, {label}"))
    for arm, cell, label, color, ls, marker in REFERENCES:
        handles.append(Line2D([], [], color=color, linestyle=ls, marker=marker, markersize=3.4, linewidth=1.0,
                              label=label))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=6.3, frameon=False, labelcolor=INK)
    fig.suptitle("Experiment C: OCR error after k fine-tuning pages (mean of 3 seeds, 5 folds)",
                 fontsize=7.8, color=INK)
    _save(fig, out / "expC_curves")


SHORT = {"dvadasha_mahavakyartha_vicara": "Dvadasha", "mahavakyartha": "Mahavakyartha",
         "moderate_layout": "Moderate", "dense_layout": "Dense", "circular_layout": "Circular", "POOLED": "Pooled"}

CONTRASTS = [  # (csv name, display, natural-null groups)
    ("CRAFT ft, all on", "CRAFT fine-tuning, GNN and OCR also fine-tuned:  CGO − GO", {"dvadasha_mahavakyartha_vicara"}),
    ("CRAFT ft, OCR on", "CRAFT fine-tuning, OCR also fine-tuned:  CO − O", {"dvadasha_mahavakyartha_vicara"}),
    ("GNN ft, OCR on", "GNN fine-tuning, OCR also fine-tuned:  GO − O", set()),
    ("GNN ft, CRAFT+OCR on", "GNN fine-tuning, CRAFT and OCR also fine-tuned:  CGO − CO", set()),
    ("interaction (CGO-GO)-(CO-O)", "CRAFT x GNN interaction:  (CGO − GO) − (CO − O)", {"dvadasha_mahavakyartha_vicara"}),
    ("perfect GNN vs ft GNN (CO)", "Remaining GNN gap:  CGO − perfect GNN (CO)", set()),
    ("perfect nodes add (CO)", "Remaining node gap:  perfect GNN (CO) − human layout (CO)", set()),
]


NULL_NOTE = ("\u2020 natural null: CRAFT made no edits on 4 of 5 Dvadasha folds, so both OCR models "
             "trained on identical crops; the difference is GPU nondeterminism.")
CONTRASTS_2X2 = [  # coupling 2x2 and re-cut mechanism (expc_aggregate.py --design coupling_2x2)
    ("both couplings (C's training vs A's)", "Both couplings (C's training vs A's):  CGO − CGO_indep", {"dvadasha_mahavakyartha_vicara"}),
    ("re-cut, sync off", "Re-cut, sync off:  CGO_recut − CGO_indep", {"dvadasha_mahavakyartha_vicara"}),
    ("sync, re-cut off", "Sync, re-cut off:  CGO_sync − CGO_indep", {"dvadasha_mahavakyartha_vicara"}),
    ("interaction re-cut x sync", "Re-cut x sync:  (CGO − CGO_sync) − (CGO_recut − CGO_indep)", {"dvadasha_mahavakyartha_vicara"}),
    ("re-cut, sync off, base-heatmap test crops", "Re-cut, test crops on the base heatmap:  CGO_recut_basecut − CGO_indep_basecut",
     {"dvadasha_mahavakyartha_vicara"}),
    ("interaction re-cut x test-crop heatmap", "Matching:  (CGO_recut − CGO_indep) − (CGO_recut_basecut − CGO_indep_basecut)",
     {"dvadasha_mahavakyartha_vicara"}),
    ("CRAFT ft, A's training", "CRAFT fine-tuning, A's training:  CGO_indep − GO", {"dvadasha_mahavakyartha_vicara"}),
    ("CRAFT ft, C's training", "CRAFT fine-tuning, C's training:  CGO − GO", {"dvadasha_mahavakyartha_vicara"}),
]
NULL_NOTE_2X2 = ("\u2020 natural null: CRAFT made no edits on 4 of 5 Dvadasha folds, so coupled and uncoupled models "
                 "trained on identical data (pixel-identical crops, identical graphs); the difference is GPU nondeterminism.")
# Revision 2 (--design full): CRAFT trains only after a page with node edits (the GUI's gate).
# No training page of Dvadasha folds 1-4 has one (fold 5: one page), nor of mahavakyartha fold 3.
NULL_NOTE_R2 = ("† natural null: on 4 of 5 Dvadasha folds no training page has a node edit, so CRAFT never "
                "trains and both OCR models train on identical crops; the difference is GPU nondeterminism.")
NULL_NOTE_2X2_R2 = ("† natural null: on 4 of 5 Dvadasha folds no training page has a node edit, so CRAFT never trains "
                    "and coupled and uncoupled models train on identical data; the difference is GPU nondeterminism.")


def contrasts_figure(path: Path, out: Path, depth: int = 3, contrasts=CONTRASTS, stem: str = "expC_contrasts",
                     title: str = "Experiment C contrasts", note: str = NULL_NOTE):
    rows = {(r["group"], r["contrast"]): r for r in csv.DictReader(path.open()) if int(r["depth"]) == depth}
    fig, axes = plt.subplots(len(contrasts), 2, figsize=(6.6, 1.29 * len(contrasts)), facecolor=SURFACE, sharex="row")
    ypos = list(range(len(GROUPS)))[::-1]
    for i, (name, display, nulls) in enumerate(contrasts):
        for j, (metric, mlabel) in enumerate(METRICS):
            ax = axes[i, j]
            _axes_style(ax)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=GRID, linewidth=0.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))  # avoid overlapping tick labels on narrow panels
            ax.axvline(0, color=INK_2, linewidth=0.7, zorder=1)
            for y, (group, _) in zip(ypos, GROUPS):
                r = rows[(group, name)]
                d, lo, hi = (float(r[f"{metric}_{k}"]) for k in ("diff", "lo", "hi"))
                smin, smax = float(r[f"{metric}_seed_min"]), float(r[f"{metric}_seed_max"])
                neg, n = int(r[f"{metric}_seeds_negative"]), int(r["seeds"])
                established = (hi < 0 and neg == n) or (lo > 0 and neg == 0)
                color = INK if group == "POOLED" else BLUE
                ax.plot([lo, hi], [y, y], color=color, linewidth=0.8, zorder=2, solid_capstyle="butt")
                ax.plot([smin, smax], [y, y], color=color, linewidth=3.4, alpha=0.4, zorder=3,
                        solid_capstyle="butt")
                ax.plot([d], [y], marker="o", markersize=4.2, color=color, zorder=4,
                        markerfacecolor=color if established else SURFACE, markeredgewidth=1.0)
            ax.set_yticks(ypos)
            ax.set_yticklabels([SHORT[g] + (" \u2020" if g in nulls else "") if j == 0 else "" for g, _ in GROUPS],
                               fontsize=6.3)
            ax.set_ylim(-0.6, len(GROUPS) - 0.4)
            if j == 0:
                ax.set_title(display, fontsize=6.9, color=INK, pad=3, loc="left")
            if i == len(contrasts) - 1:
                ax.set_xlabel(f"{mlabel} difference at {depth} pages", fontsize=6.6, color=INK)
    key = [
        Line2D([], [], color=BLUE, linewidth=0.8, label="95% page-clustered interval"),
        Line2D([], [], color=BLUE, linewidth=3.4, alpha=0.4, label="range over the 3 seeds"),
        Line2D([], [], color=BLUE, marker="o", linestyle="", markersize=4.2,
               label="established: interval excludes 0 and all 3 seeds agree in sign"),
        Line2D([], [], color=BLUE, marker="o", linestyle="", markersize=4.2, markerfacecolor=SURFACE,
               label="not established"),
    ]
    fig.legend(handles=key, loc="lower center", ncol=2, fontsize=6.2, frameon=False, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.012))
    fig.text(0.5, 0.0, note, fontsize=5.9, color=INK_2, ha="center", va="bottom")
    fig.suptitle(f"{title} at {depth} fine-tuning pages (a − b; negative = a is better)",
                 fontsize=7.8, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0.055, 1, 0.98), h_pad=1.1, w_pad=1.2)
    _save(fig, out / stem)


ARMS = [
    ("pred", "predicted layout", ["C", "G", "CG", "O", "CO", "GO", "CGO"]),
    ("pgnn", "perfect GNN", ["C", "O", "CO"]),
    ("human", "human layout", ["C", "O", "CO"]),
]


def all_cells_figure(cells, out: Path, metric: str, mlabel: str):
    fig, axes = plt.subplots(len(ARMS), len(GROUPS), figsize=(7.4, 5.4), facecolor=SURFACE, layout="constrained")
    for i, (arm, alabel, arm_cells) in enumerate(ARMS):
        for j, (group, glabel) in enumerate(GROUPS):
            ax = axes[i, j]
            _axes_style(ax)
            ax.plot([0], [float(cells[(group, arm, "none", 0)][metric])], marker="o", color=INK_2,
                    markersize=3.6, linestyle="", zorder=4)
            for cell in arm_cells:
                label, color, ls, marker, filled = style(arm, cell)
                xs, ys = series(cells, group, arm, cell, metric)
                _plot(ax, xs, ys, color, ls, marker, filled, lw=1.0, ms=3.2)
            ax.set_xticks(range(4))
            ax.set_xlim(-0.2, 3.2)
            if i == 0:
                ax.set_title(glabel, fontsize=6.8, color=INK, pad=4, multialignment="center")
            if j == 0:
                ax.set_ylabel(f"{alabel}\n{mlabel}", fontsize=6.8, color=INK)
            if i == len(ARMS) - 1:
                ax.set_xlabel("fine-tuning pages", fontsize=6.5, color=INK_2)
    handles = [Line2D([], [], color=INK_2, marker="o", linestyle="", markersize=3.6, label="untuned")]
    for cell in ARMS[0][2]:
        label, color, ls, marker, filled = style("pred", cell)
        handles.append(Line2D([], [], color=color, linestyle=ls, marker=marker, markersize=3.2, linewidth=1.0,
                              markerfacecolor=color if filled else SURFACE, label=label))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=6.3, frameon=False, labelcolor=INK)
    fig.suptitle(f"Experiment C, every cell: {mlabel} (mean of 3 seeds; dashed = OCR not fine-tuned; "
                 "the perfect-GNN and human arms have no GNN to fine-tune)", fontsize=7.2, color=INK)
    _save(fig, out / f"expC_all_cells_{metric}")


def _save(fig, stem: Path):
    fig.savefig(stem.with_suffix(".pdf"), facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), facecolor=SURFACE, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("aggregate", type=Path, help="directory with cells.csv and contrasts.csv")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--design", choices=("main", "coupling_2x2", "full"), default="main")
    args = ap.parse_args()
    out = args.out or args.aggregate
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    revision_2 = args.design == "full"
    if args.design in ("coupling_2x2", "full"):
        contrasts_figure(args.aggregate / "contrasts.csv", out, contrasts=CONTRASTS_2X2, stem="expC_2x2_contrasts",
                         title="Experiment C coupling 2x2", note=NULL_NOTE_2X2_R2 if revision_2 else NULL_NOTE_2X2)
    if args.design == "coupling_2x2":
        return
    cells = load_cells(args.aggregate / "cells.csv")
    curves_figure(cells, out)
    contrasts_figure(args.aggregate / "contrasts.csv", out, note=NULL_NOTE_R2 if revision_2 else NULL_NOTE)
    for metric, mlabel in METRICS:
        all_cells_figure(cells, out, metric, mlabel)


if __name__ == "__main__":
    main()
