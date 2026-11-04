"""Render the October 2026 paper outputs from the frozen results bundle (Stage 3).

Specification: experiments/downstream_ocr/OCTOBER_2026_RUN.md, "Paper outputs".
Reads only frozen results bundles written by collect_oct2026_results.py: the paper's
recipe (default results/oct2026_improved_recipe_1/) and, for the recipe-iteration
figure, every earlier recipe (default results/oct2026/, the current recipe). Every
change here re-renders in seconds with no GPU, checkpoint or API call. Entry points:
make_figures.py --run-set oct2026 and make_ablation_tables.py --run-set oct2026.

Outputs:
  figures/oct2026_finetuning_by_layout.tex         Figure 1
  figures/oct2026_extended_finetuning_dvadasha.tex Figure 2
  figures/oct2026_recipe_iteration.tex             Figure 3
  figures/oct2026_page_cer_summary.tex             Figure 4 (Page CER: hard layouts over dvadasha)
  tables/oct2026_vlm_results.tex                   Table 1
  tables/oct2026_finetuning_by_layout.tex          Table 2 (Figure 1's numbers)
  tables/oct2026_extended_finetuning_dvadasha.tex  Table 3 (Figure 2's numbers)
  tables/oct2026_recipe_iteration.tex              Table 4 (Figure 3's numbers)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from make_figures import COLORS, SERIES, VLM_COLORS

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "experiments" / "downstream_ocr" / "results"
# Figure 3: every recipe, oldest first, each bundle holding that recipe's runs; Figures
# 1-2 and Tables 1-3 use the newest (the last).
RECIPE_BUNDLES = [
    ("current_recipe", "Current recipe", RESULTS / "oct2026"),
    ("improved_recipe_1", "Improved recipe 1", RESULTS / "oct2026_improved_recipe_1"),
    ("improved_recipe_2", "Improved recipe 2", RESULTS / "oct2026_improved_recipe_2"),
    ("improved_recipe_3", "Improved recipe 3", RESULTS / "oct2026_improved_recipe_3"),
    ("improved_recipe_4", "Improved recipe 4", RESULTS / "oct2026_improved_recipe_4"),
    ("improved_recipe_5", "Improved recipe 5", RESULTS / "oct2026_improved_recipe_5"),
    ("improved_recipe_6", "Improved recipe 6", RESULTS / "oct2026_improved_recipe_6"),
]
# only recipes whose bundle has been collected: a recipe still running is left out
RECIPE_BUNDLES = [entry for entry in RECIPE_BUNDLES if (entry[2] / "manifest.json").exists()]
BUNDLE = RECIPE_BUNDLES[-1][2]
# What each recipe changes relative to the one before it (Figure 3's caption).
RECIPE_CHANGES = {
    "improved_recipe_1": "BatchNorm layers keep the parent checkpoint's statistics during fine-tuning, and each"
                         " fine-tuning step keeps 75\\% of its weight change",
    "improved_recipe_2": "each page step trains for 180 iterations instead of 60",
    "improved_recipe_3": "the learning rate is 0.4 instead of 0.2",
    "improved_recipe_4": "each page step trains for 360 iterations and keeps the mean of its second half's"
                         " iterates, and predictions use half of the newest step's weight change",
    "improved_recipe_5": "most training draws are random geometric variants of their line, every corrected line"
                         " is replayed, and predictions are decoded with a character language model of the"
                         " corrected text",
    "improved_recipe_6": "each geometric variant of a line also gets a small random grid distortion, and a step"
                         " trains for 10 iterations per previously corrected line (360 to 2880)",
}

# Panel and row titles. Purely presentational: edit freely and re-render.
DISPLAY = {
    "dvadasha_mahavakyartha_vicara": "Dvadasha Mahavakyartha Vicara",
    "moderate_layout": "Moderate Layout",
    "mahavakyartha": "Mahavakyartha",
    "dense_layout": "Dense Layout",
    "circular_layout": "Circular Layout",
}
# Table row labels may break a long name further, to keep the first column narrow.
TABLE_ROW_NAME = {
    "dvadasha_mahavakyartha_vicara": "Dvadasha\\\\Mahavakyartha\\\\Vicara",
}
# Panel titles may break a long name over two lines.
PANEL_TITLE = {
    "dvadasha_mahavakyartha_vicara": "Dvadasha Mahavakyartha\\\\Vicara",
}
# The paper's grouping (Moderate Layout moved to Hard, user decision 2026-10-26). A
# bundle records the grouping it was collected with; groups() reads that, so pooled
# rows and panels always agree with the bundle.
GROUP_TITLES = {"easy": "Easy layout", "hard": "Hard layout"}
GROUPS = [
    ("easy", "Easy layout", ("dvadasha_mahavakyartha_vicara", "mahavakyartha")),
    ("hard", "Hard layout", ("moderate_layout", "dense_layout", "circular_layout")),
]


# Figure 1 shows the hard-layout group only (user decision 2026-10-29); Table 2 keeps both.
FIGURE1_GROUP = "hard"


def groups(bundle: Path) -> list[tuple[str, str, tuple[str, ...]]]:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    recorded = manifest.get("layout_groups")
    if not recorded:
        return GROUPS
    return [(key, GROUP_TITLES[key], tuple(ms)) for key, ms in recorded.items()]
METRICS = {
    "micro_page_cer": "Page CER",
    "textedit_all_page_avg": "TextEdit",
}
TABLE1_METRICS = {
    "textedit_all_page_avg": "TextEdit",
    "micro_page_cer": "Page-CER",
}
# Table 1's model rows and names, and its decimals (the paper's earlier VLM table: two;
# the other tables keep --decimals).
TABLE1_VLM_ORDER = ("claude_e2e", "gemini_e2e", "openai_e2e", "sarvam_e2e")
VLM_TABLE_NAMES = {
    "gemini_e2e": "Gemini 4 Argon",
    "openai_e2e": "GPT 6.1 Sol",
    "claude_e2e": "Claude Sonnet 5.5",
    "sarvam_e2e": "Sarvam Vision",
}
TABLE1_DECIMALS = 2
VLM_LABELS = {
    "gemini_e2e": "Gemini",
    "openai_e2e": "ChatGPT",
    "claude_e2e": "Claude",
    "sarvam_e2e": "Sarvam Vision",
}
VLM_MODELS = {
    "gemini_e2e": "gemini-4-argon",
    "openai_e2e": "gpt-6.1-sol",
    "claude_e2e": "claude-sonnet-5-5",
    "sarvam_e2e": "sarvam-vision",
}
VLM_ORDER = tuple(VLM_LABELS)
OUTPUT_ORDER_PAGE_CER = {"sarvam_e2e"}
# The harness scores VLM transcriptions without the whitespace inside each line
# (vlm_cache.VLM_TEXT_NORMALIZATION); captions say so.
VLM_NORMALIZATION_NOTE = (
    "Its transcription is scored with the spaces inside each line removed, as the ground truth, "
    "like the manuscripts, writes words together."
)
SARVAM_NOTE = (
    "$^{*}$\\,For Sarvam Vision, Page CER is computed by treating the model's emitted HTML "
    "text-line order as the reading order, as Sarvam does not provide text-line-level "
    "bounding polygons."
)
# The two curves the figures show (user decision 2026-10-26: no single-model
# ablations): bundle series key -> make_figures.SERIES key, whose July styles they keep.
# The current-recipe bundle calls the perfect-layout series ocr_only_gt_layout (from its
# OCR-only run); index() maps it to gt_layout.
CURVES = {"joint": "joint", "gt_layout": "gt"}
CURVE_LABELS = {
    "joint": "GNN + OCR fine-tuned, predicted layout",
    "gt_layout": "OCR fine-tuned, perfect layout",
}
TABLE_CONDITIONS = [
    ("joint", "Predicted layout"),
    ("gt_layout", "Perfect layout"),
]
EXTENDED_DEPTHS = (0, 1, 2, 3, 4, 8, 16, 24)
GROUP_SEP_CM = 0.5  # horizontal gap between a groupplot's panels


# --------------------------------------------------------------------------- data

def load(stem: str, bundle: Path = BUNDLE) -> list[dict]:
    return json.loads((bundle / f"{stem}.json").read_text(encoding="utf-8"))["rows"]


def load_best(bundle: Path = BUNDLE) -> dict:
    return json.loads((bundle / "best_vlm.json").read_text(encoding="utf-8"))


SERIES_ALIASES = {"ocr_only_gt_layout": "gt_layout"}


def index(rows: list[dict]) -> dict:
    return {(r["manuscript_id"], SERIES_ALIASES.get(r["series"], r["series"]), r["depth"], r["metric"]): r for r in rows}


def curve(lookup: dict, manuscript_id: str, series: str, depths, metric: str) -> list[dict]:
    return [lookup[(manuscript_id, series, depth, metric)] for depth in depths]


def vlm_label(method_id: str, metric: str) -> str:
    star = "$^{*}$" if metric == "micro_page_cer" and method_id in OUTPUT_ORDER_PAGE_CER else ""
    return VLM_LABELS[method_id] + star


# ----------------------------------------------------------------------- figures

STYLES = r"""
\tikzset{
  drBase/.style   = {line width=1.15pt, mark size=2.3pt},
  drGnn/.style    = {drBase, color=cbGrey, densely dotted, mark=triangle*,
                     mark options={solid, draw=cbBlack, fill=cbGrey, line width=0.45pt}},
  drOcr/.style    = {drBase, color=cbBlue, mark=square*,
                     mark options={solid, draw=cbBlack, fill=cbBlue, line width=0.45pt}},
  drJoint/.style  = {drBase, color=cbBlack, mark=*,
                     mark options={solid, draw=cbBlack, fill=cbWhite, line width=0.6pt}},
  drGt/.style     = {drBase, color=cbYellow, dash pattern=on 4pt off 2.4pt, mark=diamond*,
                     mark options={solid, draw=cbBlack, fill=cbYellow, line width=0.45pt}},
  % black outline under the yellow dashes; yellow alone is illegible on white
  drGtHalo/.style = {color=cbBlack, line width=2.5pt, mark=none,
                     dash pattern=on 4pt off 2.4pt},
  % the best VLM is not fine-tuned, so it is a level: no markers, a colour and a dash
  drVlm/.style    = {line width=1.0pt, color=cbVermillion, mark=none,
                     dash pattern=on 5pt off 2.5pt},
  drVlmLabel/.style = {font=\scriptsize, text=cbBlack!80, inner sep=1.5pt},
  % 95% intervals (only with --intervals): bands along curves, capped bars for levels
  drGnnBand/.style   = {draw=none, fill=cbGrey, fill opacity=0.18},
  drOcrBand/.style   = {draw=none, fill=cbBlue, fill opacity=0.14},
  drJointBand/.style = {draw=none, fill=cbBlack, fill opacity=0.11},
  drGtBand/.style    = {draw=none, fill=cbYellow, fill opacity=0.45},
  drVlmBar/.style    = {line width=0.8pt, color=cbVermillion, mark=none, solid},
  drGutter/.style    = {draw=cbGrey!55, line width=0.4pt, mark=none, solid},
}
"""

STYLE_BY_KEY = {key: style for key, style, _ in SERIES}


def color_defs() -> str:
    used = COLORS + [c for c in VLM_COLORS if c[0] == "cbVermillion"]
    return "\n".join(f"\\definecolor{{{name}}}{{HTML}}{{{value}}}" for name, value in used)


def axis_range(values: list[float]) -> tuple[float, float, list[float]]:
    """Snap to 0.05, keep every mark off the frame (July's rule)."""
    low, high = min(values), max(values)
    # rounded before floor/ceil: (0.59 + 0.01) / 0.05 is 12.000000000000002 in floating point
    ymin = max(0.0, math.floor(round((low - 0.01) / 0.05, 9)) * 0.05)
    ymax = math.ceil(round((high + 0.01) / 0.05, 9)) * 0.05
    step = 0.1 if ymax - ymin > 0.25 else 0.05
    first = math.ceil(ymin / step - 1e-9)
    ticks = [round(i * step, 2) for i in range(first, int(math.floor(ymax / step + 1e-9)) + 1)]
    return ymin, ymax, ticks


def coords(xs, values) -> str:
    return " ".join(f"({x},{v:.4f})" for x, v in zip(xs, values))


def band(style: str, xs, lower, upper) -> str:
    ring = list(zip(xs, upper)) + list(reversed(list(zip(xs, lower))))
    return f"\\addplot[{style}, forget plot] coordinates {{{' '.join(f'({x},{v:.4f})' for x, v in ring)}}} --cycle;"


def _curve_samples(curves, nx, ny) -> list[tuple[float, float]]:
    """Points along each curve's segments (41 per segment) in panel-normalised units."""
    samples = []
    for xs, ys in curves:
        for (xa, ya), (xb, yb) in zip(zip(xs, ys), list(zip(xs, ys))[1:]):
            for i in range(41):
                t = i / 40
                samples.append((nx(xa + t * (xb - xa)), ny(ya + t * (yb - ya))))
    return samples


def place_vlm_label(label: dict, ymin: float, ymax: float, panel_cm: tuple[float, float], prefer: str) -> tuple[str, int]:
    hits, side, vertical, _ = _vlm_label_choice(label, ymin, ymax, panel_cm, prefer)
    x = label["xmax"] if side == "east" else label["xmin"]
    return f"\\node[drVlmLabel, anchor={vertical} {side}] at (axis cs:{x},{label['y']:.4f}) {{{label['text']}}};", hits


def _vlm_label_choice(label: dict, ymin: float, ymax: float, panel_cm: tuple[float, float], prefer: str):
    """Put the level's model name where it overlaps no curve.

    Tries the preferred end first, above then below the level, then the other end, and
    takes the first box that stays inside the frame and clears every curve (lines and
    markers, sampled densely); if none is clear, the box with the fewest hits, which it
    also returns so the caller can make room. Works in panel-normalised units, with the
    label size estimated from its length. Returns the hits, the side and vertical anchor,
    and the label's box (left, right, bottom, top), None if no box fits the frame.
    """
    x0, x1 = label["xmin"], label["xmax"]
    nx = lambda x: (x - x0) / (x1 - x0)
    ny = lambda y: (y - ymin) / (ymax - ymin)
    width_cm, height_cm = panel_cm
    w = (0.135 * label["chars"] + 0.12) / width_cm
    h = 0.34 / height_cm
    gap, margin = 0.015, 0.035
    samples = _curve_samples(label["curves"], nx, ny)
    y = ny(label["y"])
    sides = ["east", "west"] if prefer == "right" else ["west", "east"]
    candidates = []
    for side in sides:
        left, right = (1 - w, 1.0) if side == "east" else (0.0, w)
        for vertical, (bottom, top) in (("south", (y + gap, y + gap + h)), ("north", (y - gap - h, y - gap))):
            if bottom < 0 or top > 1:
                continue
            hits = sum(
                left - margin <= sx <= right + margin and bottom - margin <= sy <= top + margin
                for sx, sy in samples
            )
            candidates.append((hits, len(candidates), side, vertical, (left, right, bottom, top)))
    hits, _, side, vertical, box = min(candidates) if candidates else (1, 0, sides[0], "south", None)
    return hits, side, vertical, box


def panel_plots(lookup, best, manuscript_id, metric, depths, *, intervals, xmin, xmax, gutter) -> tuple[list[str], list[float], dict | None]:
    """The pgfplots body of one panel, every value the frame has to hold, and the
    best-VLM label to place once the panel's vertical range is known."""
    plots, values, label = [], [], None
    xs = list(depths)
    vlm_id = best[manuscript_id]["chosen"] if manuscript_id in best else None
    vlm = lookup.get((manuscript_id, vlm_id, None, metric)) if vlm_id else None
    if intervals:
        for series, key in CURVES.items():
            points = curve(lookup, manuscript_id, series, depths, metric)
            lower = [p["ci_lower"] for p in points]
            upper = [p["ci_upper"] for p in points]
            plots.append(band(f"{STYLE_BY_KEY[key]}Band", xs, lower, upper))
            values += lower + upper
    if vlm is not None:
        y = vlm["value"]
        values.append(y)
        plots.append(f"\\addplot[drVlm, forget plot] coordinates {{({xmin},{y:.4f}) ({gutter},{y:.4f})}};")
        text = vlm_label(vlm_id, metric)
        label = {
            "y": y, "text": text, "xmin": xmin, "xmax": gutter,
            "chars": len(text.replace("$^{*}$", "*")),
            "curves": [
                (xs, [p["value"] for p in curve(lookup, manuscript_id, series, depths, metric)])
                for series in CURVES
            ],
        }
        if intervals:
            bar_x, cap = (gutter + xmax) / 2, (xmax - gutter) * 0.18
            lo, hi = vlm["ci_lower"], vlm["ci_upper"]
            ring = [(bar_x - cap, lo), (bar_x + cap, lo), (bar_x, lo), (bar_x, hi), (bar_x - cap, hi), (bar_x + cap, hi)]
            plots.append(f"\\addplot[drVlmBar, forget plot] coordinates {{{' '.join(f'({px:.3f},{py:.4f})' for px, py in ring)}}};")
            values += [lo, hi]
    gt = curve(lookup, manuscript_id, "gt_layout", depths, metric)
    plots.append(f"\\addplot[drGtHalo, forget plot] coordinates {{{coords(xs, [p['value'] for p in gt])}}};")
    for series, key in CURVES.items():
        points = [p["value"] for p in curve(lookup, manuscript_id, series, depths, metric)]
        values += points
        plots.append(f"\\addplot[{STYLE_BY_KEY[key]}] coordinates {{{coords(xs, points)}}};")
    return plots, values, label


def legend(show_vlm: bool) -> str:
    def key(style: str, marker: bool = True) -> str:
        halo = "\\draw[drGtHalo] (0,0) -- (0.66,0);" if style == "drGt" else ""
        mark = f"\\draw[{style}, only marks] plot coordinates {{(0.33,0)}};" if marker else ""
        return f"\\tikz[baseline=-0.55ex]{{{halo}\\draw[{style}, mark=none] (0,0) -- (0.66,0);{mark}}}"

    cells = [f"{key(STYLE_BY_KEY[k])} & {CURVE_LABELS[series]}" for series, k in CURVES.items()]
    if show_vlm:
        cells.append(f"{key('drVlm', marker=False)} & Best VLM (page image only)")
    rows = [" & ".join(cells[i:i + 2]) for i in range(0, len(cells), 2)]
    return (
        "{\\small\n\\begin{tabular}{@{}c@{\\;}l@{\\quad}c@{\\;}l@{}}\n  "
        + " \\\\[2pt]\n  ".join(rows)
        + "\n\\end{tabular}}"
    )


INSET_CORNERS = ("north east", "south west", "south east", "north west")  # in order of preference
INSET_OVERHANG_CM = (0.2, 0.1)  # beyond the frame: sideways, and up at a north corner


def _inset_overhang(corner: str, column: int) -> tuple[float, float]:
    """How far an inset reaches beyond its panel's frame (x, y in cm, signed): sideways at its
    corner, except left of the first column, where the y tick labels are; up at a north
    corner, never down, where the x tick labels are."""
    vertical, side = corner.split()
    dx = 0.0 if side == "west" and column == 0 else INSET_OVERHANG_CM[0]
    dy = INSET_OVERHANG_CM[1] if vertical == "north" else 0.0
    return (dx if side == "east" else -dx) + 0.0, dy


def _inset_box(corner: str, size_cm, column: int, panel_cm) -> tuple[float, float, float, float]:
    """The part of an inset inside its panel, widened by a margin: (left, right, bottom, top)
    in panel-normalised units."""
    vertical, side = corner.split()
    dx, dy = _inset_overhang(corner, column)
    margin = 0.035
    w = (size_cm[0] + 0.05 - abs(dx)) / panel_cm[0] + margin  # 0.05: the frame around the image
    h = (size_cm[1] + 0.05 - abs(dy)) / panel_cm[1] + margin
    left, right = (1 - w, 1.0) if side == "east" else (0.0, w)
    bottom, top = (1 - h, 1.0) if vertical == "north" else (0.0, h)
    return left, right, bottom, top


def _inset_corner(lookup, best, manuscript_id, metric, depths, label, column, size_cm, *,
                  xmin, xmax, ymin, ymax, panel_cm, label_side) -> str | None:
    """The first corner (INSET_CORNERS) where an inset meets no curve, no best-VLM level
    (it spans the panel) and no level label where place_vlm_label puts it; None if none."""
    nx = lambda x: (x - xmin) / (xmax - xmin)
    ny = lambda y: (y - ymin) / (ymax - ymin)
    curves = [(list(depths), [p["value"] for p in curve(lookup, manuscript_id, series, depths, metric)]) for series in CURVES]
    samples = _curve_samples(curves, nx, ny)
    obstacles = []
    if label is not None:
        line = 0.1 / panel_cm[1]
        obstacles.append((0.0, 1.0, ny(label["y"]) - line, ny(label["y"]) + line))
        _, _, _, box = _vlm_label_choice(label, ymin, ymax, panel_cm, label_side)
        if box is not None:  # in the label's x frame (xmin to the gutter): to the panel's
            to_panel = lambda u: nx(label["xmin"] + u * (label["xmax"] - label["xmin"]))
            obstacles.append((to_panel(box[0]), to_panel(box[1]), box[2], box[3]))
    for corner in INSET_CORNERS:
        left, right, bottom, top = _inset_box(corner, size_cm, column, panel_cm)
        if any(left <= sx <= right and bottom <= sy <= top for sx, sy in samples):
            continue
        if any(not (o[1] < left or o[0] > right or o[3] < bottom or o[2] > top) for o in obstacles):
            continue
        return corner
    return None


def _inset_node(path: str, size_cm, corner: str, column: int) -> str:
    vertical, side = corner.split()
    dx, dy = _inset_overhang(corner, column)
    at = f"{1 if side == 'east' else 0},{1 if vertical == 'north' else 0}"
    return (
        f"\\node[anchor={corner}, xshift={dx:g}cm, yshift={dy:g}cm, inner sep=0.6pt, fill=white,"
        f" draw=cbBlack!75, line width=0.4pt] at (rel axis cs:{at})"
        f" {{\\includegraphics[width={size_cm[0]:g}cm,height={size_cm[1]:g}cm]{{{path}}}}};"
    )


def groupplot(*args, **kwargs) -> str:
    return f"\\begin{{tikzpicture}}\n{groupplot_env(*args, **kwargs)}\n\\end{{tikzpicture}}"


def groupplot_env(lookup, best, manuscripts, depths, *, intervals, width, height, xtick, xmin, xmax_data, label_side, xlabel, titles=None, panel_cm=(3.1, 3.3), metrics=tuple(METRICS), zerofill=False,
                  insets=None) -> str:
    """One groupplot environment: a row per metric, a column per manuscript. Its first
    panel's axis box has its lower-left corner at the picture's origin. xlabel None leaves
    the x axis unlabelled; insets maps a manuscript to an image (path, (width, height) in
    cm) drawn in a corner of its first-row panel that no curve, level or label reaches."""
    titles = PANEL_TITLE if titles is None else titles
    gutter = xmax_data
    xmax = xmax_data + (0.35 * (xmax_data - xmin) / 3.4 if intervals else 0)
    panels, by_metric = [], {}
    for metric in metrics:
        bodies, values = [], []
        for manuscript_id in manuscripts:
            body, vals, label = panel_plots(
                lookup, best, manuscript_id, metric, depths,
                intervals=intervals, xmin=xmin, xmax=xmax, gutter=gutter,
            )
            bodies.append((body, label))
            values += vals
        def collisions(lo, hi):
            return sum(place_vlm_label(label, lo, hi, panel_cm, label_side)[1] for _, label in bodies if label)

        ymin, ymax, ticks = axis_range(values)
        # make room for a level's label that would otherwise sit on a curve: raise the
        # top of the row's shared scale by 0.05 (at most twice), but only while that
        # actually clears collisions; a level among the curves is not helped by headroom
        for _ in range(2):
            current = collisions(ymin, ymax)
            if not current:
                break
            raised = axis_range(values + [ymax + 0.04])
            if collisions(raised[0], raised[1]) >= current:
                break
            ymin, ymax, ticks = raised
        corners = {}
        if insets and metric == metrics[0]:
            # each inset takes the first free corner; only a panel with none raises the
            # row's top, 0.05 at a time
            for _ in range(5):
                corners = {
                    ms: _inset_corner(lookup, best, ms, metric, depths, label, column, insets[ms][1],
                                      xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, panel_cm=panel_cm, label_side=label_side)
                    for column, (ms, (_, label)) in enumerate(zip(manuscripts, bodies)) if ms in insets
                }
                if None not in corners.values():
                    break
                ymin, ymax, ticks = axis_range(values + [ymax + 0.04])
        by_metric[metric] = (bodies, (ymin, ymax, ticks), corners)
    rows = len(metrics)
    for row, (metric, (bodies, (ymin, ymax, ticks), corners)) in enumerate(by_metric.items()):
        for column, (manuscript_id, (body, label)) in enumerate(zip(manuscripts, bodies)):
            if label is not None:
                body = body + [place_vlm_label(label, ymin, ymax, panel_cm, label_side)[0]]
            if manuscript_id in corners:
                path, size_cm = insets[manuscript_id]
                body = body + [_inset_node(path, size_cm, corners[manuscript_id] or "north east", column)]
            options = [
                f"ymin={ymin:.2f}", f"ymax={ymax:.2f}",
                f"ytick={{{','.join(f'{t:.2f}' for t in ticks)}}}",
            ]
            if row == 0:
                lines = titles.get(manuscript_id, DISPLAY[manuscript_id]).split("\\\\")
                # one \textbf per line: a \\ inside \textbf breaks the title node
                options.append("title={" + "\\\\".join(f"\\textbf{{{line}}}" for line in lines) + "}")
            if column == 0:
                options.append(f"ylabel={{{METRICS[metric]} $\\downarrow$}}")
            if xlabel and row == rows - 1 and column == len(manuscripts) // 2:
                options.append(f"xlabel={{{xlabel}}}")
            if intervals:
                body = [f"\\addplot[drGutter, forget plot] coordinates {{({gutter},{ymin:.2f}) ({gutter},{ymax:.2f})}};"] + body
            panels.append("\\nextgroupplot[\n  " + ",\n  ".join(options) + "]\n" + "\n".join(body))
    return f"""\\begin{{groupplot}}[
  group style={{
    group size={len(manuscripts)} by {rows},
    horizontal sep={GROUP_SEP_CM}cm,
    vertical sep=0.4cm,
    x descriptions at=edge bottom,
    y descriptions at=edge left,
  }},
  width={width}, height={height},
  scale only axis,
  xmin={xmin}, xmax={xmax:.3f}, xtick={{{','.join(str(t) for t in xtick)}}},
  yticklabel style={{/pgf/number format/fixed, /pgf/number format/precision=2{', /pgf/number format/fixed zerofill' if zerofill else ''}}},
  ymajorgrids, grid style={{draw=cbGrey!45, line width=0.3pt}},
  axis line style={{draw=cbBlack!70, line width=0.5pt}},
  tick align=outside, tick style={{draw=cbBlack!70}},
  title style={{align=center, yshift=1pt, font=\\small}},
  label style={{font=\\small}}, tick label style={{font=\\small}},
  clip=false,
]
{chr(10).join(panels)}
\\end{{groupplot}}"""


def _shown_vlms(best: dict, manuscripts) -> list[str]:
    return [best[m]["chosen"] for m in manuscripts if m in best]


def _vlm_caption(best: dict, manuscripts, experiment_note: str) -> str:
    shown = _shown_vlms(best, manuscripts)
    if not shown:
        return ""
    names = ", ".join(
        f"\\texttt{{{DISPLAY[m]}}}: {VLM_LABELS[best[m]['chosen']]} (\\texttt{{{VLM_MODELS[best[m]['chosen']]}}})"
        for m in manuscripts
        if m in best
    )
    candidates = sorted({c for m in manuscripts if m in best for c in best[m]["candidates"]}, key=VLM_ORDER.index)
    note = (
        f"\nThe dashed vermillion level is the best of the off-the-shelf VLMs evaluated "
        f"({', '.join(VLM_LABELS[c] for c in candidates)}), chosen per manuscript by the lowest "
        f"TextEdit over {experiment_note}, with a page the API never returned scored as empty "
        f"output; it is not fine-tuned and is given the page image only ({names}). "
        f"{VLM_NORMALIZATION_NOTE}"
    )
    if any(m in OUTPUT_ORDER_PAGE_CER for m in shown):
        note += "\n" + SARVAM_NOTE
    return note


def figure1(bundle: Path = BUNDLE, *, intervals: bool = False, label_side: str = "right") -> str:
    lookup = index(load("figure1_finetuning_by_layout", bundle))
    best = load_best(bundle).get("experiment_A", {})
    depths = (0, 1, 2, 3)
    width = "{\\dimexpr0.333\\textwidth-0.95cm\\relax}"
    manuscripts = next(ms for key, _, ms in groups(bundle) if key == FIGURE1_GROUP)
    plot = groupplot(
        lookup, best, manuscripts, depths, intervals=intervals, width=width, height="3.3cm",
        xtick=depths, xmin=-0.2, xmax_data=3.2, label_side=label_side,
        xlabel="corrected pages used for fine-tuning",
    )
    caption = (
        "Fine-tuning on one to three corrected pages, on the three hard-layout manuscripts.\n"
        "Page CER (top row) and TextEdit (bottom row) on the held-out pages of each fold, against\n"
        "the number of corrected pages used for fine-tuning (5 folds, 3 training pages per fold),\n"
        "with the OCR fine-tuning recipe of"
        f" Figure~\\ref{{fig:oct2026_recipe_iteration}} ({_recipe_name(bundle)}).\n"
        "Solid: the layout GNN and the recogniser are both fine-tuned and the held-out pages are\n"
        "read with \\emph{predicted} layout. Dashed: the held-out pages are given the\n"
        "human-corrected layout. The vertical scale is shared within each row."
        + ("\nShaded bands and capped bars are 95\\% page-clustered bootstrap intervals." if intervals else "")
        + _vlm_caption(best, manuscripts, "the same test-page slots")
        + "\nThese manuscripts' layouts are human-corrected."
    )
    return _figure_env(plot, legend(bool(best)), caption, "fig:oct2026_finetuning_by_layout")


def figure2(bundle: Path = BUNDLE, *, intervals: bool = False, label_side: str = "right") -> str:
    lookup = index(load("figure2_extended_dvadasha", bundle))
    best = load_best(bundle).get("experiment_B", {})
    manuscripts = ("dvadasha_mahavakyartha_vicara",)
    plot = groupplot(
        lookup, best, manuscripts, EXTENDED_DEPTHS, intervals=intervals,
        width="{\\dimexpr\\textwidth-1.6cm\\relax}", height="3.6cm",
        xtick=EXTENDED_DEPTHS, xmin=-0.6, xmax_data=24.6, label_side=label_side,
        xlabel="corrected pages used for fine-tuning", titles={},  # full width: one line
        panel_cm=(10.6, 3.6),
    )
    caption = (
        "Extended fine-tuning on \\texttt{Dvadasha Mahavakyartha Vicara}.\n"
        "Page CER (top) and TextEdit (bottom) against the number of corrected pages used for\n"
        "fine-tuning, evaluated at 0, 1, 2, 3, 4, 8, 16 and 24 pages on a linear axis. Each of\n"
        "5 folds draws 24 training pages and holds its other 7 pages out at every depth, so\n"
        "the curve compares like with like; the 35 test-page slots cover 24 distinct pages.\n"
        f"Series and recipe ({_recipe_name(bundle)}) as in Figure~\\ref{{fig:oct2026_finetuning_by_layout}}."
        + ("\nShaded bands and capped bars are 95\\% page-clustered bootstrap intervals." if intervals else "")
        + _vlm_caption(best, manuscripts, "this experiment's test-page slots")
    )
    return _figure_env(plot, legend(bool(best)), caption, "fig:oct2026_extended_finetuning_dvadasha")


# Figure 4 (user decision 2026-10-30): Page CER only, the hard layouts at 0-3 pages above the
# easy Dvadasha Mahavakyartha Vicara at 0-24 pages (Figure 2's run). The bottom panel is as
# wide as the top row's three panels and their two gaps.
FIGURE4_EASY = "dvadasha_mahavakyartha_vicara"
FIGURE4_TEXT_CM = 12.2  # the paper's text width, for placing labels and insets
FIGURE4_MARGIN_CM = 1.8  # y labels on the left, the insets' overhang on the right
FIGURE4_WIDTH = f"\\textwidth-{FIGURE4_MARGIN_CM}cm"
FIGURE4_HEIGHT_CM = 3.3
FIGURE4_ROW_GAP_CM = 1.7  # top row's axes to the bottom panel's: tick labels, a clear gap, title
# Each panel's inset (user decisions 2026-10-30): one page of the manuscript, cropped to the
# inset's shape around a centre (fractions of the page's width and height), in a corner of
# the panel and overhanging its frame (INSET_CORNERS, INSET_OVERHANG_CM). Landscape pages get
# a 2:1 inset; the portrait Circular Layout page is shown whole and upright, at about the
# same area. write_thumbnails crops them from app/input_manuscripts; the committed JPEGs keep
# the figure renderable without it.
INSET_LANDSCAPE_CM = (1.7, 0.85)
INSET_PORTRAIT_CM = (1.0, 1.33)  # 3:4
THUMBNAIL_PAGES = {
    "moderate_layout": ("233_0006", (0.0, 0.5), INSET_LANDSCAPE_CM),  # from the left edge: its marginal notes
    "dense_layout": ("23", (0.5, 0.5), INSET_LANDSCAPE_CM),
    "circular_layout": ("56", (0.5, 0.5), INSET_PORTRAIT_CM),
    "dvadasha_mahavakyartha_vicara": ("2148_0004", (0.5, 0.5), INSET_LANDSCAPE_CM),
}
THUMBNAIL_DIR = "oct2026_thumbnails"  # beside the figure files
THUMBNAIL_PX_PER_CM = 300


def _pages(count: int) -> str:
    return "1 page" if count == 1 else f"{count} pages"


def _first_depth_at_or_below(points: list[dict], depths, level: float) -> int | None:
    """The fewest corrected pages (not 0, the untuned system) at which a curve is at or below a level."""
    return next((depth for depth, point in zip(depths, points) if depth > 0 and point["value"] <= level), None)


def _figure4_findings(lookup_a, best_a, hard, lookup_b, best_b, metric: str) -> str:
    """The caption's reading of the figure, computed from the bundle: where fine-tuning on
    predicted layout reaches the best VLM, and how close the two layouts' curves are on the
    easy manuscript."""
    depths = (0, 1, 2, 3)
    reached, missed = [], []
    for ms in hard:
        vlm_id = best_a[ms]["chosen"]
        level = lookup_a[(ms, vlm_id, None, metric)]["value"]
        joint = curve(lookup_a, ms, "joint", depths, metric)
        depth = _first_depth_at_or_below(joint, depths, level)
        name, vlm = f"\\texttt{{{DISPLAY[ms]}}}", VLM_LABELS[vlm_id]
        if depth is not None:
            reached.append(f"{name} (from {_pages(depth)})")
            continue
        perfect = _first_depth_at_or_below(curve(lookup_a, ms, "gt_layout", depths, metric), depths, level)
        missed.append(
            f"on {name} it stays above {vlm} ({joint[-1]['value']:.3f} against {level:.3f} at {_pages(depths[-1])})"
            + (f", and only the human-corrected layout reaches it (from {_pages(perfect)})" if perfect
               else ", even with the human-corrected layout")
        )
    vlms = {VLM_LABELS[best_a[ms]["chosen"]] for ms in hard}
    target = f"{vlms.pop()}'s" if len(vlms) == 1 else "the best VLM's"
    text = "\nTop (hard layouts): "
    if reached:
        text += (f"{len(depths) - 1} corrected pages are enough for the predicted-layout system to reach {target}"
                 f" Page CER on {' and '.join(reached)}")
        text += "; " + "; ".join(missed) + "." if missed else "."
    else:
        sentence = "; ".join(missed)
        text += sentence[0].upper() + sentence[1:] + "."

    vlm_id = best_b[FIGURE4_EASY]["chosen"]
    level = lookup_b[(FIGURE4_EASY, vlm_id, None, metric)]["value"]
    joint = curve(lookup_b, FIGURE4_EASY, "joint", EXTENDED_DEPTHS, metric)
    perfect = curve(lookup_b, FIGURE4_EASY, "gt_layout", EXTENDED_DEPTHS, metric)
    depth = _first_depth_at_or_below(joint, EXTENDED_DEPTHS, level)
    text += f"\nBottom (easy layout): on \\texttt{{{DISPLAY[FIGURE4_EASY]}}} the predicted-layout system "
    if depth is None:
        text += f"stays above {VLM_LABELS[vlm_id]}'s Page CER ({level:.3f}) up to {_pages(EXTENDED_DEPTHS[-1])}."
    else:
        before = EXTENDED_DEPTHS[EXTENDED_DEPTHS.index(depth) - 1]
        value = {d: p["value"] for d, p in zip(EXTENDED_DEPTHS, joint)}
        text += (f"reaches {VLM_LABELS[vlm_id]}'s Page CER by {_pages(depth)} ({value[before]:.3f} at"
                 f" {_pages(before)} and {value[depth]:.3f} at {depth}, against {level:.3f}).")
    gap = max(abs(j["value"] - p["value"]) for d, j, p in zip(EXTENDED_DEPTHS, joint, perfect) if d > 0)
    gap = math.ceil(round(gap * 1000, 6)) / 1000  # rounded up, but 0.001 stays 0.001 despite float error
    text += (f" Its two curves nearly coincide (at most {gap:.3f} apart from 1 page on):"
             "\nthe GNN's predicted layout of this single-column manuscript is mostly correct, leaving very"
             "\nlittle for the human to correct (its ground-truth layout is the GNN's prediction, checked by a human).")
    return text


def write_thumbnails(output_dir: Path) -> None:
    """Crop Figure 4's page insets. A page that is not on this machine keeps its JPEG."""
    from PIL import Image

    folder = output_dir / THUMBNAIL_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for manuscript_id, (page, (cx, cy), size_cm) in THUMBNAIL_PAGES.items():
        aspect = size_cm[0] / size_cm[1]
        source = REPO / "app" / "input_manuscripts" / manuscript_id / "images_resized" / f"{page}.jpg"
        target = folder / f"{manuscript_id}.jpg"
        if not source.exists():
            print(f"{'kept' if target.exists() else 'MISSING'} {target}: {source} is not on this machine")
            continue
        with Image.open(source) as image:
            width, height = image.size
            w = min(width, round(height * aspect))
            h = round(w / aspect)
            x0 = min(max(0, round(cx * width - w / 2)), width - w)
            y0 = min(max(0, round(cy * height - h / 2)), height - h)
            pixels = tuple(round(side * THUMBNAIL_PX_PER_CM) for side in size_cm)
            crop = image.convert("RGB").crop((x0, y0, x0 + w, y0 + h)).resize(pixels, Image.LANCZOS)
            crop.save(target, quality=88, optimize=True)
        print(f"wrote {target}")


def figure4(bundle: Path = BUNDLE, *, intervals: bool = False, label_side: str = "right") -> str:
    metric = "micro_page_cer"
    hard = next(ms for key, _, ms in groups(bundle) if key == FIGURE1_GROUP)
    lookup_a = index(load("figure1_finetuning_by_layout", bundle))
    lookup_b = index(load("figure2_extended_dvadasha", bundle))
    best_a = load_best(bundle).get("experiment_A", {})
    best_b = load_best(bundle).get("experiment_B", {})
    common = dict(intervals=intervals, label_side=label_side, metrics=(metric,), height=f"{FIGURE4_HEIGHT_CM}cm",
                  zerofill=True,  # equal tick-label widths keep the two rows' y labels aligned
                  insets={ms: (f"\\octfigdir {THUMBNAIL_DIR}/{ms}.jpg", size) for ms, (_, _, size) in THUMBNAIL_PAGES.items()})
    full_cm = FIGURE4_TEXT_CM - FIGURE4_MARGIN_CM
    # three panels and two gaps fill exactly the bottom panel's width; one x label, under it
    top = groupplot_env(
        lookup_a, best_a, hard, (0, 1, 2, 3), xtick=(0, 1, 2, 3), xmin=-0.2, xmax_data=3.2, xlabel=None,
        width=f"{{\\dimexpr({FIGURE4_WIDTH}-{(len(hard) - 1) * GROUP_SEP_CM}cm)/{len(hard)}\\relax}}",
        panel_cm=((full_cm - (len(hard) - 1) * GROUP_SEP_CM) / len(hard), FIGURE4_HEIGHT_CM), **common,
    )
    bottom = groupplot_env(
        lookup_b, best_b, (FIGURE4_EASY,), EXTENDED_DEPTHS, xtick=EXTENDED_DEPTHS, xmin=-0.6, xmax_data=24.6,
        xlabel="corrected pages used for fine-tuning",
        width=f"{{\\dimexpr{FIGURE4_WIDTH}\\relax}}", titles={},  # full width: one line
        panel_cm=(full_cm, FIGURE4_HEIGHT_CM), **common,
    )
    # each groupplot's first axis box sits with its lower-left corner at the origin, so a
    # shifted scope lines the two rows' left edges up exactly
    plot = (
        f"\\begin{{tikzpicture}}\n{top}\n"
        f"\\begin{{scope}}[yshift=-{FIGURE4_HEIGHT_CM + FIGURE4_ROW_GAP_CM:.1f}cm]\n{bottom}\n\\end{{scope}}\n"
        "\\end{tikzpicture}"
    )
    best = {**{ms: best_a[ms] for ms in hard if ms in best_a}, **{ms: best_b[ms] for ms in (FIGURE4_EASY,) if ms in best_b}}
    caption = (
        "Page CER against the number of corrected pages used for fine-tuning, with the OCR\n"
        f"fine-tuning recipe of Figure~\\ref{{fig:oct2026_recipe_iteration}} ({_recipe_name(bundle)}).\n"
        "Top: the three hard-layout manuscripts, 0 to 3 pages (5 folds, 3 training pages per fold),\n"
        "on a vertical scale shared across the row. Bottom: the easy-layout\n"
        f"\\texttt{{{DISPLAY[FIGURE4_EASY]}}}, 0 to 24 pages on a linear axis (5 folds, 24 training\n"
        "pages per fold, the same 7 held-out pages per fold at every depth).\n"
        "The inset in a corner of each panel shows a page of that manuscript.\n"
        "Solid black: the layout GNN and the recogniser are both fine-tuned and the held-out pages\n"
        "are read with \\emph{predicted} layout. Dashed yellow: the held-out pages are given the\n"
        "human-corrected layout."
        + ("\nShaded bands and capped bars are 95\\% page-clustered bootstrap intervals." if intervals else "")
        + _vlm_caption(best, (*hard, FIGURE4_EASY), "each panel's test-page slots")
        + _figure4_findings(lookup_a, best_a, hard, lookup_b, best_b, metric)
    )
    return (
        "% The insets need \\usepackage{graphicx} and are read from \\octfigdir oct2026_thumbnails/;\n"
        "% \\octfigdir defaults to figures/ (define it before \\input to change that).\n"
        "\\providecommand{\\octfigdir}{figures/}\n"
        + _figure_env(plot, legend(bool(best)), caption, "fig:oct2026_page_cer_summary")
    )


RECIPE_TITLES = {key: title for key, title, _ in RECIPE_BUNDLES}
_WORDS_ITER = {1: "one iteration", 2: "two iterations", 3: "three iterations", 4: "four iterations", 5: "five iterations", 6: "six iterations", 7: "seven iterations"}


def _recipe_name(bundle: Path) -> str:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    return RECIPE_TITLES.get(manifest.get("recipe", "current_recipe"), manifest.get("recipe", "current_recipe")).lower()


def _recipe_styles(count: int) -> str:
    """One style per recipe, oldest lightest: black at rising strength, so a longer
    series of recipes still reads in order, in colour and in greyscale."""
    lines = []
    for i in range(count):
        strength = 100 if count == 1 else round(30 + 70 * i / (count - 1))
        dash = "" if i == count - 1 else ", dash pattern=on 4pt off 2pt"
        lines.append(
            f"  drRecipe{i}/.style = {{drBase, color=cbBlack!{strength}, mark=*{dash},\n"
            f"                     mark options={{solid, draw=cbBlack, fill=cbBlack!{strength}, line width=0.45pt}}}},"
        )
    return "\\tikzset{\n" + "\n".join(lines) + "\n}"


def _zoom_range(values: list[float]) -> tuple[float, float, list[float]]:
    """Figure 3's y range: snapped to 0.01, not 0.05 as axis_range, to keep the recipes' gap
    legible."""
    low = max(0.0, math.floor((min(values) - 0.005) / 0.01) * 0.01)
    high = math.ceil((max(values) + 0.005) / 0.01) * 0.01
    step = 0.02 if high - low > 0.05 else 0.01
    return low, high, [round(low + k * step, 2) for k in range(int(round((high - low) / step)) + 1)
                       if low + k * step <= high + 1e-9]


def _broken_axis_plot(lookups, manuscript_id: str, vlm_id: str | None, *, intervals: bool) -> str:
    """Figure 3 with a broken vertical axis, per metric: a thin strip on top holds the
    best-VLM level (and its interval), a taller panel below zooms in on the recipe
    curves. Break marks on both sides show where the scale is cut. Without this the VLM
    level sets the scale and the gap between recipes shrinks to a couple of millimetres."""
    xs = list(EXTENDED_DEPTHS)
    xmin, xmax = -0.6, 24.6
    common = (
        f"width={{\\dimexpr\\textwidth-1.6cm\\relax}}, scale only axis, xmin={xmin}, xmax={xmax},"
        " yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},"
        " ymajorgrids, grid style={draw=cbGrey!45, line width=0.3pt},"
        " axis line style={draw=none}, tick align=outside, tick style={draw=cbBlack!70},"
        " ytick pos=left, label style={font=\\small}, tick label style={font=\\small}, clip=false"
    )
    frame = "draw=cbBlack!70, line width=0.5pt"
    blocks, previous = [], None
    for row, (metric, metric_label) in enumerate(METRICS.items()):
        curve_plots, values = [], []
        for i, (_, _, lookup) in enumerate(lookups):
            points = curve(lookup, manuscript_id, "joint", EXTENDED_DEPTHS, metric)
            ys = [p["value"] for p in points]
            values += ys
            if intervals:
                lower, upper = [p["ci_lower"] for p in points], [p["ci_upper"] for p in points]
                curve_plots.append(band("drJointBand", xs, lower, upper))
                values += lower + upper
            curve_plots.append(f"\\addplot[drRecipe{i}] coordinates {{{coords(xs, ys)}}};")
        # the zoomed panel exists to make the recipes' gap legible
        low, high, ticks = _zoom_range(values)
        main = f"m{row}"
        place = "" if previous is None else f"at={{({previous}.south west)}}, anchor=north west, yshift=-0.75cm, "
        if vlm_id:
            vlm = lookups[-1][2][(manuscript_id, vlm_id, None, metric)]
            spread = [vlm["value"]] + ([vlm["ci_lower"], vlm["ci_upper"]] if intervals else [])
            s_low = math.floor((min(spread) - 0.005) / 0.01) * 0.01
            s_high = math.ceil((max(spread) + 0.005) / 0.01) * 0.01
            strip = [f"\\addplot[drVlm, forget plot] coordinates {{({xmin},{vlm['value']:.4f}) ({xmax},{vlm['value']:.4f})}};",
                     f"\\node[drVlmLabel, anchor=south east] at (axis cs:{xmax},{vlm['value']:.4f}) {{{vlm_label(vlm_id, metric)}: {vlm['value']:.3f}}};"]
            if intervals:
                strip.append(f"\\addplot[drVlmBar, forget plot] coordinates {{(23.6,{vlm['ci_lower']:.4f}) (23.6,{vlm['ci_upper']:.4f})}};")
            strip.append(f"\\draw[{frame}] (rel axis cs:0,0) -- (rel axis cs:0,1) -- (rel axis cs:1,1) -- (rel axis cs:1,0);")
            title = f", title={{\\textbf{{{DISPLAY[manuscript_id]}}}}}, title style={{font=\\small}}" if row == 0 else ""
            blocks.append(
                f"\\begin{{axis}}[name=s{row}, {place}{common}, height=0.9cm, ymin={s_low:.2f}, ymax={s_high:.2f},"
                f" ytick={{{round((s_low + s_high) / 2, 2):.2f}}}, xtick=\\empty{title}]\n" + "\n".join(strip) + "\n\\end{axis}"
            )
            place = f"at={{(s{row}.south west)}}, anchor=north west, yshift=-0.18cm, "
        options = (
            f"name={main}, {place}{common}, height=3.0cm, ymin={low:.2f}, ymax={high:.2f},"
            f" ytick={{{','.join(f'{t:.2f}' for t in ticks)}}}, ylabel={{{metric_label} $\\downarrow$}},"
            f" xtick={{{','.join(str(t) for t in xs)}}}, xtick pos=bottom"
            + (", xlabel={corrected pages used for fine-tuning}" if row == len(METRICS) - 1 else ", xticklabels={}")
        )
        frame_path = "(rel axis cs:0,1) -- (rel axis cs:0,0) -- (rel axis cs:1,0) -- (rel axis cs:1,1)"
        if not vlm_id:
            frame_path += " -- cycle"
        blocks.append(f"\\begin{{axis}}[{options}]\n" + "\n".join(curve_plots)
                      + f"\n\\draw[{frame}] {frame_path};\n\\end{{axis}}")
        if vlm_id:
            # break marks where the scale is cut, on both sides
            for side in ("west", "east"):
                for name, corner in ((f"s{row}", f"south {side}"), (main, f"north {side}")):
                    blocks.append(f"\\draw[{frame}] ([xshift=-3pt,yshift=-1.5pt]{name}.{corner}) -- ([xshift=3pt,yshift=1.5pt]{name}.{corner});")
        previous = main
    return "\\begin{tikzpicture}\n" + "\n".join(blocks) + "\n\\end{tikzpicture}"


def _vlm_far_above_curves(lookups, manuscript_id: str, vlm_id: str | None) -> bool:
    """Whether the best-VLM level lies far above every panel's recipe curves (including it
    would stretch the panel's range by more than half), the only case for a broken axis:
    a VLM level inside or near the curves' range belongs in the panel itself, or the strip
    would show it above recipes that are worse than it."""
    if not vlm_id:
        return False
    for metric in METRICS:
        values = [p["value"] for _, _, lookup in lookups
                  for p in curve(lookup, manuscript_id, "joint", EXTENDED_DEPTHS, metric)]
        vlm = lookups[-1][2][(manuscript_id, vlm_id, None, metric)]["value"]
        low, high = min(values), max(values)
        if vlm <= high + 0.5 * (high - low):
            return False
    return True


def figure3(bundles=RECIPE_BUNDLES, *, intervals: bool = False, label_side: str = "right", axis: str = "broken") -> str:
    """Each OCR recipe's joint curve on Experiment B's 24-page folds, plus the best VLM.
    axis="broken" draws the broken axis only when the VLM level is far above the curves
    (_vlm_far_above_curves); otherwise the VLM line is drawn in the panels."""
    manuscript_id = "dvadasha_mahavakyartha_vicara"
    lookups = [(key, title, index(load("figure2_extended_dvadasha", path))) for key, title, path in bundles]
    best = load_best(bundles[-1][2]).get("experiment_B", {})
    vlm_id = best.get(manuscript_id, {}).get("chosen")
    xs = list(EXTENDED_DEPTHS)
    xmin, gutter = -0.6, 24.6
    xmax = gutter + (0.35 * (gutter - xmin) / 3.4 if intervals else 0)
    panels = []
    for row, (metric, metric_label) in enumerate(METRICS.items()):
        plots, values, curves_xy = [], [], []
        for i, (_, _, lookup) in enumerate(lookups):
            points = curve(lookup, manuscript_id, "joint", EXTENDED_DEPTHS, metric)
            ys = [p["value"] for p in points]
            values += ys
            curves_xy.append((xs, ys))
            if intervals:
                lower, upper = [p["ci_lower"] for p in points], [p["ci_upper"] for p in points]
                plots.append(band(f"drRecipe{i}Band", xs, lower, upper).replace(f"drRecipe{i}Band", "drJointBand"))
                values += lower + upper
            plots.append(f"\\addplot[drRecipe{i}] coordinates {{{coords(xs, ys)}}};")
        label = None
        if vlm_id:
            vlm = lookups[-1][2][(manuscript_id, vlm_id, None, metric)]
            values.append(vlm["value"])
            plots.insert(0, f"\\addplot[drVlm, forget plot] coordinates {{({xmin},{vlm['value']:.4f}) ({gutter},{vlm['value']:.4f})}};")
            text = vlm_label(vlm_id, metric)
            label = {"y": vlm["value"], "text": text, "xmin": xmin, "xmax": gutter,
                     "chars": len(text.replace("$^{*}$", "*")), "curves": curves_xy}
            if intervals:
                bar_x, cap = (gutter + xmax) / 2, (xmax - gutter) * 0.18
                lo, hi = vlm["ci_lower"], vlm["ci_upper"]
                ring = [(bar_x - cap, lo), (bar_x + cap, lo), (bar_x, lo), (bar_x, hi), (bar_x - cap, hi), (bar_x + cap, hi)]
                plots.append(f"\\addplot[drVlmBar, forget plot] coordinates {{{' '.join(f'({px:.3f},{py:.4f})' for px, py in ring)}}};")
                values += [lo, hi]
        ymin, ymax, ticks = _zoom_range(values)
        if label:
            plots.append(place_vlm_label(label, ymin, ymax, (10.6, 3.6), label_side)[0])
        options = [f"ymin={ymin:.2f}", f"ymax={ymax:.2f}", f"ytick={{{','.join(f'{t:.2f}' for t in ticks)}}}",
                   f"ylabel={{{metric_label} $\\downarrow$}}"]
        if row == 0:
            options.append(f"title={{\\textbf{{{DISPLAY[manuscript_id]}}}}}")
        if row == len(METRICS) - 1:
            options.append("xlabel={corrected pages used for fine-tuning}")
        panels.append("\\nextgroupplot[\n  " + ",\n  ".join(options) + "]\n" + "\n".join(plots))
    plot = f"""\\begin{{tikzpicture}}
\\begin{{groupplot}}[
  group style={{group size=1 by {len(METRICS)}, vertical sep=0.4cm, x descriptions at=edge bottom}},
  width={{\\dimexpr\\textwidth-1.6cm\\relax}}, height=3.6cm, scale only axis,
  xmin={xmin}, xmax={xmax:.3f}, xtick={{{','.join(str(t) for t in xs)}}},
  yticklabel style={{/pgf/number format/fixed, /pgf/number format/precision=2}},
  ymajorgrids, grid style={{draw=cbGrey!45, line width=0.3pt}},
  axis line style={{draw=cbBlack!70, line width=0.5pt}},
  tick align=outside, tick style={{draw=cbBlack!70}},
  title style={{align=center, yshift=1pt, font=\\small}},
  label style={{font=\\small}}, tick label style={{font=\\small}},
  clip=false,
]
{chr(10).join(panels)}
\\end{{groupplot}}
\\end{{tikzpicture}}"""

    if axis == "broken" and not _vlm_far_above_curves(lookups, manuscript_id, vlm_id):
        axis = "plain"
    if axis == "broken":
        plot = _broken_axis_plot(lookups, manuscript_id, vlm_id, intervals=intervals)

    def key(style: str, marker: bool = True) -> str:
        mark = f"\\draw[{style}, only marks] plot coordinates {{(0.33,0)}};" if marker else ""
        return f"\\tikz[baseline=-0.55ex]{{\\draw[{style}, mark=none] (0,0) -- (0.66,0);{mark}}}"

    cells = [f"{key(f'drRecipe{i}')} & {title}" for i, (_, title, _) in enumerate(lookups)]
    if vlm_id:
        cells.append(f"{key('drVlm', marker=False)} & Best VLM (page image only)")
    per_row = len(cells) if len(cells) <= 3 else 2  # more entries than fit on one line wrap two to a row
    rows = [" &\n  ".join(cells[i:i + per_row]) for i in range(0, len(cells), per_row)]
    legend_tex = (
        "{\\small\n\\begin{tabular}{@{}" + "c@{\\;}l@{\\quad}" * (per_row - 1) + "c@{\\;}l@{}}\n  "
        + " \\\\[2pt]\n  ".join(rows) + "\n\\end{tabular}}"
    )
    caption = (
        f"Improving the tool's fine-tuning recipe with an LLM and a verifier: {_WORDS_ITER.get(len(lookups) - 1, len(lookups) - 1)}.\n"
        "Page CER (top) and TextEdit (bottom) on \\texttt{Dvadasha Mahavakyartha Vicara}, with\n"
        "the layout GNN and the recogniser fine-tuned and the held-out pages read on predicted\n"
        "layout, against the number of corrected pages (5 folds of 24 training pages; the same\n"
        "7 held-out pages per fold at every depth). \\emph{Current recipe} is the October run.\n"
        "Each later recipe changes the one before it, found by an LLM-led investigation scored by\n"
        "the experiment's own evaluator: "
        + "; ".join(f"\\emph{{{title}}}: {RECIPE_CHANGES[key]}" for key, title, _ in lookups if key in RECIPE_CHANGES)
        + ". Everything else (folds, GNN recipe, evaluation) is unchanged."
        + ("\nShaded bands and capped bars are 95\\% page-clustered bootstrap intervals." if intervals else "")
        + _vlm_caption(best, [manuscript_id], "these test-page slots")
        + ("\nThe vertical axis is broken: the thin strip above each panel carries the VLM level"
           "\non its own scale, so that the gap between the recipes stays legible." if axis == "broken" and vlm_id else "")
    )
    return f"""\\begin{{figure*}}[t]
\\centering
{color_defs()}
{STYLES}
{_recipe_styles(len(lookups))}
{plot}

\\smallskip

{legend_tex}

\\caption{{
{caption}
}}
\\label{{fig:oct2026_recipe_iteration}}
\\end{{figure*}}
"""


def _figure_env(body: str, legend_tex: str, caption: str, label: str) -> str:
    return f"""\\begin{{figure*}}[t]
\\centering
{color_defs()}
{STYLES}
{body}

\\smallskip

{legend_tex}

\\caption{{
{caption}
}}
\\label{{{label}}}
\\end{{figure*}}
"""


def figure_header(stem: str, bundle: Path) -> str:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    return "\n".join([
        "% Generated by experiments/downstream_ocr/scripts/make_figures.py --run-set oct2026",
        f"% Source bundle: {bundle.relative_to(REPO) if bundle.is_relative_to(REPO) else bundle}",
        f"%   collected {manifest['collected_at_utc']} at commit {manifest['git_commit'][:12]}",
        "% Requires in the preamble:",
        "%   \\usepackage{pgfplots,subcaption}",
        "%   \\pgfplotsset{compat=1.16}",
        "%   \\usepgfplotslibrary{groupplots}",
        "", "",
    ])


def _recipe_bundles(bundle: Path) -> list:
    """RECIPE_BUNDLES with the newest recipe read from the bundle being rendered."""
    return [*RECIPE_BUNDLES[:-1], (*RECIPE_BUNDLES[-1][:2], bundle)]


def recipe_iteration_header(bundles=RECIPE_BUNDLES) -> str:
    lines = ["% Generated by experiments/downstream_ocr/scripts/make_figures.py --run-set oct2026", "% Source bundles, one per recipe:"]
    for key, _, bundle in bundles:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        where = bundle.relative_to(REPO) if bundle.is_relative_to(REPO) else bundle
        lines.append(f"%   {key}: {where}, collected {manifest['collected_at_utc']} at commit {manifest['git_commit'][:12]}")
    lines += ["% Requires in the preamble:", "%   \\usepackage{pgfplots}", "%   \\pgfplotsset{compat=1.16}",
              "%   \\usepgfplotslibrary{groupplots}", "", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------ tables

def row_name(manuscript_id: str) -> str:
    """A table row label, broken like the panel title so long names stay narrow."""
    title = TABLE_ROW_NAME.get(manuscript_id)
    return f"\\makecell[l]{{{title}}}" if title else DISPLAY[manuscript_id]


def cell(row: dict | None, decimals: int = 3, mark: str = "") -> str:
    if row is None or row["value"] is None:
        return "--"
    f = f"{{:.{decimals}f}}"
    if row.get("ci_lower") is None:
        return f"${f.format(row['value'])}{mark}$"
    return (
        f"\\makecell{{${f.format(row['value'])}{mark}$\\\\"
        f"{{\\scriptsize$[{f.format(row['ci_lower'])},\\,{f.format(row['ci_upper'])}]$}}}}"
    )


def _table1_value(row: dict, decimals: int, best: bool, mark: str) -> str:
    """One Table 1 entry: value then its 95% interval, bold when it is the manuscript's best."""
    f = f"{{:.{decimals}f}}"
    text = f"{f.format(row['value'])}\\,[{f.format(row['ci_lower'])},\\,{f.format(row['ci_upper'])}]"
    return (f"\\textbf{{{text}}}" if best else f"${text}$") + mark


def _table1_name(manuscript_id: str) -> str:
    parts = TABLE_ROW_NAME.get(manuscript_id, DISPLAY[manuscript_id]).split("\\\\")
    if len(parts) == 1:
        return f"\\texttt{{{parts[0]}}}"
    return "\\makecell[l]{" + "\\\\".join(f"\\texttt{{{part}}}" for part in parts) + "}"


def table1(bundle: Path = BUNDLE, decimals: int = TABLE1_DECIMALS) -> str:
    """Table 1: each VLM on each manuscript, grouped by layout difficulty (no pooled rows)."""
    rows = load("table1_vlm_results", bundle)
    lookup = {(r["pool"], r["series"], r["metric"]): r for r in rows}
    vlms = [m for m in TABLE1_VLM_ORDER if any(r["series"] == m for r in rows)]
    page_counts = _page_counts(bundle)
    body, failures = [], []
    for _, block_title, manuscripts in groups(bundle):
        body += ["\\midrule", f"\\multicolumn{{{2 + len(TABLE1_METRICS)}}}{{@{{}}l}}{{\\textbf{{{block_title}}}}} \\\\"]
        for manuscript_id in manuscripts:
            present = [m for m in vlms if all((manuscript_id, m, metric) in lookup for metric in TABLE1_METRICS)]
            if not present:
                continue
            best = {metric: min(lookup[(manuscript_id, m, metric)]["value"] for m in present) for metric in TABLE1_METRICS}
            body += ["\\midrule", f"% {DISPLAY[manuscript_id]}"]
            for i, method_id in enumerate(present):
                lead = f"\\multirow{{{len(present)}}}{{*}}{{{_table1_name(manuscript_id)}}}" if i == 0 else ""
                values = []
                for metric in TABLE1_METRICS:
                    row = lookup[(manuscript_id, method_id, metric)]
                    star = "\\textsuperscript{*}" if metric == "micro_page_cer" and method_id in OUTPUT_ORDER_PAGE_CER else ""
                    values.append(_table1_value(row, decimals, row["value"] == best[metric], star))
                body.append(f"{lead} &\n\\texttt{{{VLM_TABLE_NAMES[method_id]}}} &\n" + " &\n".join(values) + " \\\\")
                failed = len(lookup[(manuscript_id, method_id, "micro_page_cer")]["failed_page_ids"])
                if failed:
                    failures.append(f"{VLM_TABLE_NAMES[method_id]} on {failed} of {page_counts.get(manuscript_id, '?')} "
                                    f"\\texttt{{{DISPLAY[manuscript_id]}}} pages")
    heads = " &\n".join(f"\\textbf{{{label} $\\downarrow$}}" for label in TABLE1_METRICS.values())
    models = ", ".join(f"\\texttt{{{VLM_MODELS[m]}}}" for m in vlms)
    failed_text = (
        "A page a model never returned in a usable form is scored as empty output ("
        + "; ".join(failures) + ").\n" if failures else ""
    )
    caption = (
        "Benchmarking the performance of Multi-Modal Large Language Models using the metrics TextEdit\n"
        "and Page-CER. The models are given the page image only, without layout, and are not\n"
        "fine-tuned; they are scored on the test-page slots of the five manuscripts' folds (5 folds,\n"
        "3 training pages per fold; a page recurs across folds), with the API model ids "
        f"{models}.\n"
        "Each entry reports the metric value followed by its 95\\% confidence interval (10{,}000\n"
        "page-clustered bootstrap resamples); the lowest value per manuscript and metric is in bold.\n"
        "Lower values are better. The models' transcriptions are scored with the spaces inside\n"
        "each line removed: they divide words as modern editions do, while the ground truth, like the\n"
        "manuscripts, writes words together (TextEdit ignores spaces either way).\n" + failed_text
        + "The easy-layout manuscripts' layout ground truth is human-checked GNN prediction; the\n"
        "hard-layout manuscripts' is human-corrected.\n"
        + ("For Sarvam Vision, \\textsuperscript{*} marks Page-CER computed by treating the model's\n"
           "emitted HTML text-line order as reading order, as Sarvam does not provide text-line level\n"
           "bounding polygons.\n" if "sarvam_e2e" in vlms else "")
    )
    return f"""\\begin{{table*}}[htbp]

\\caption{{
{caption}}}
\\label{{tab:oct2026_vlm_results}}

\\centering
\\small
\\setlength{{\\tabcolsep}}{{6pt}}
\\renewcommand{{\\arraystretch}}{{1.15}}

\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}ll{'c' * len(TABLE1_METRICS)}@{{}}}}
\\toprule

\\textbf{{Manuscript}} &
\\textbf{{Multi-Modal LLM}} &
{heads} \\\\

{chr(10).join(body)}

\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}
"""


def _page_counts(bundle: Path) -> dict:
    """Distinct pages per manuscript and pool, from the curve rows' unique-page counts."""
    rows = load("figure1_finetuning_by_layout", bundle)
    per_ms = {}
    for r in rows:
        if r["series"] == "joint" and r["depth"] == 0 and r["metric"] == "micro_page_cer":
            per_ms[r["manuscript_id"]] = r["unique_page_count"]
    counts = dict(per_ms)
    for key, _, ms in groups(bundle):
        counts[f"pooled_{key}"] = sum(per_ms.get(m, 0) for m in ms)
    counts["pooled_all"] = sum(per_ms.values())
    return counts


def _finetuning_table(lookup, best, blocks, depths, *, caption, label, decimals) -> str:
    ncols = 2 + 2 * len(TABLE_CONDITIONS)
    body = []
    for block_title, manuscripts in blocks:
        if block_title:
            body.append(f"\\multicolumn{{{ncols}}}{{@{{}}l}}{{\\textbf{{{block_title}}}}} \\\\")
        for manuscript_id in manuscripts:
            for i, depth in enumerate(depths):
                lead = f"\\multirow{{{len(depths)}}}{{*}}{{{row_name(manuscript_id)}}}" if i == 0 else ""
                cells = [
                    cell(lookup.get((manuscript_id, series, depth, metric)), decimals)
                    for series, _ in TABLE_CONDITIONS
                    for metric in METRICS
                ]
                body.append(f"{lead} & {depth} & " + " & ".join(cells) + " \\\\")
            if manuscript_id in best:
                vlm_id = best[manuscript_id]["chosen"]
                parts = []
                for metric, metric_label in METRICS.items():
                    row = lookup.get((manuscript_id, vlm_id, None, metric))
                    star = "$^{*}$" if metric == "micro_page_cer" and vlm_id in OUTPUT_ORDER_PAGE_CER else ""
                    f = f"{{:.{decimals}f}}"
                    parts.append(
                        f"{metric_label}{star} ${f.format(row['value'])}\\,[{f.format(row['ci_lower'])},\\,{f.format(row['ci_upper'])}]$"
                    )
                body.append(
                    f"\\addlinespace[1pt]\n & \\multicolumn{{{ncols - 1}}}{{l}}{{\\emph{{Best VLM, not fine-tuned:}} "
                    f"{VLM_LABELS[vlm_id]} (\\texttt{{{VLM_MODELS[vlm_id]}}}) --- " + "; ".join(parts) + "} \\\\"
                )
            body.append("\\midrule")
    if body and body[-1] == "\\midrule":
        body.pop()
    heads = " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{name}}}}}" for _, name in TABLE_CONDITIONS)
    rules = " ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(TABLE_CONDITIONS)))
    sub = " & ".join(f"{label} $\\downarrow$" for _ in TABLE_CONDITIONS for label in METRICS.values())
    return f"""\\begin{{table*}}[t]
\\caption{{
{caption}
}}
\\label{{{label}}}
\\centering
\\small
\\setlength{{\\tabcolsep}}{{2.5pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}lc{'c' * (2 * len(TABLE_CONDITIONS))}@{{}}}}
\\toprule
\\multirow{{2}}{{*}}{{\\textbf{{Manuscript}}}} & \\multirow{{2}}{{*}}{{\\shortstack{{\\textbf{{Pages}}\\\\\\textbf{{fine-tuned}}}}}} & {heads} \\\\
{rules}
 & & {sub} \\\\
\\midrule
{chr(10).join(body)}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}
"""


def _table_caption(best: dict, manuscripts, opening: str) -> str:
    shown = [best[m]["chosen"] for m in manuscripts if m in best]
    text = (
        opening
        + "\nColumns are the figure's two conditions: the layout GNN and the recogniser fine-tuned,\n"
        "with the held-out pages read on predicted layout, and on human-corrected (perfect) layout.\n"
        "Values are followed by 95\\% bootstrap intervals over 10{,}000 page-clustered resamples.\n"
        "Row 0 is the untuned system. Each manuscript's last row is its best VLM (lowest TextEdit,\n"
        "page image only, not fine-tuned)."
    )
    if any(m in OUTPUT_ORDER_PAGE_CER for m in shown):
        text += "\n" + SARVAM_NOTE
    return text


def table2(bundle: Path = BUNDLE, decimals: int = 3) -> str:
    lookup = index(load("figure1_finetuning_by_layout", bundle))
    best = load_best(bundle).get("experiment_A", {})
    blocks = [(title, ms) for _, title, ms in groups(bundle)]
    caption = _table_caption(
        best, [m for _, _, ms in groups(bundle) for m in ms],
        "Fine-tuning on one to three corrected pages, by layout difficulty (5 folds, 3 training\n"
        "pages per fold); the hard-layout rows are the numbers of\n"
        "Figure~\\ref{fig:oct2026_finetuning_by_layout}.",
    )
    return _finetuning_table(lookup, best, blocks, (0, 1, 2, 3), caption=caption,
                             label="tab:oct2026_finetuning_by_layout", decimals=decimals)


def table3(bundle: Path = BUNDLE, decimals: int = 3) -> str:
    lookup = index(load("figure2_extended_dvadasha", bundle))
    best = load_best(bundle).get("experiment_B", {})
    caption = _table_caption(
        best, ["dvadasha_mahavakyartha_vicara"],
        "Extended fine-tuning on \\texttt{Dvadasha Mahavakyartha Vicara}: the numbers of\n"
        "Figure~\\ref{fig:oct2026_extended_finetuning_dvadasha} (5 folds, 24 training pages per\n"
        "fold, the same 7 held-out pages per fold at every depth).",
    )
    return _finetuning_table(lookup, best, [(None, ("dvadasha_mahavakyartha_vicara",))], EXTENDED_DEPTHS,
                             caption=caption, label="tab:oct2026_extended_finetuning_dvadasha", decimals=decimals)


def table4(bundles=RECIPE_BUNDLES, decimals: int = 3) -> str:
    """Figure 3's numbers: every recipe's joint curve at each depth, then the best VLM."""
    manuscript_id = "dvadasha_mahavakyartha_vicara"
    lookups = [(title, index(load("figure2_extended_dvadasha", path))) for _, title, path in bundles]
    best = load_best(bundles[-1][2]).get("experiment_B", {})
    body = []
    for depth in EXTENDED_DEPTHS:
        cells = [cell(lookup.get((manuscript_id, "joint", depth, metric)), decimals) for _, lookup in lookups for metric in METRICS]
        body.append(f"{depth} & " + " & ".join(cells) + " \\\\")
    if manuscript_id in best:
        vlm_id = best[manuscript_id]["chosen"]
        lookup = lookups[-1][1]
        parts = []
        for metric, metric_label in METRICS.items():
            row = lookup[(manuscript_id, vlm_id, None, metric)]
            star = "$^{*}$" if metric == "micro_page_cer" and vlm_id in OUTPUT_ORDER_PAGE_CER else ""
            f = f"{{:.{decimals}f}}"
            parts.append(f"{metric_label}{star} ${f.format(row['value'])}\\,[{f.format(row['ci_lower'])},\\,{f.format(row['ci_upper'])}]$")
        # two short lines under the recipe columns: one long line would set the table's width
        body.append(f"\\midrule\n\\emph{{Best VLM}} & \\multicolumn{{{2 * len(lookups)}}}{{c}}{{\\makecell{{"
                    f"{VLM_LABELS[vlm_id]} (\\texttt{{{VLM_MODELS[vlm_id]}}}), not fine-tuned\\\\" + "; ".join(parts) + "}} \\\\")
    heads = " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{title}}}}}" for title, _ in lookups)
    rules = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(lookups)))
    sub_heads = " & ".join(f"{label} $\\downarrow$" for _ in lookups for label in METRICS.values())
    caption = (
        "Improving the fine-tuning recipe, one iteration: the numbers of\n"
        "Figure~\\ref{fig:oct2026_recipe_iteration}. \\texttt{Dvadasha Mahavakyartha Vicara}, layout GNN\n"
        "and recogniser fine-tuned, held-out pages read on predicted layout; 5 folds of 24\n"
        "training pages, the same 7 held-out pages per fold at every depth. Values are followed by\n"
        "95\\% bootstrap intervals over 10{,}000 page-clustered resamples."
    )
    return f"""\\begin{{table*}}[t]
\\caption{{
{caption}
}}
\\label{{tab:oct2026_recipe_iteration}}
\\centering
\\small
\\setlength{{\\tabcolsep}}{{4pt}}
% shrink to the text width only if wider (more recipes, more columns)
\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{%
\\begin{{tabular}}{{@{{}}c{'c' * (2 * len(lookups))}@{{}}}}
\\toprule
\\multirow{{2}}{{*}}{{\\shortstack{{\\textbf{{Pages}}\\\\\\textbf{{fine-tuned}}}}}} & {heads} \\\\
{rules}
 & {sub_heads} \\\\
\\midrule
{chr(10).join(body)}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}
"""


def table_header(bundle: Path) -> str:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    return "\n".join([
        "% Generated by experiments/downstream_ocr/scripts/make_ablation_tables.py --run-set oct2026",
        f"% Source bundle: {bundle.relative_to(REPO) if bundle.is_relative_to(REPO) else bundle}",
        f"%   collected {manifest['collected_at_utc']} at commit {manifest['git_commit'][:12]}",
        "% Requires \\usepackage{multirow,booktabs,graphicx,makecell}.",
        "", "",
    ])


def write_figures(output_dir: Path, bundle: Path = BUNDLE, *, intervals: bool = False, label_side: str = "right",
                  figure3_axis: str = "broken") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_thumbnails(output_dir)
    targets = {"oct2026_finetuning_by_layout": (("figure1_finetuning_by_layout",), figure1),
               "oct2026_extended_finetuning_dvadasha": (("figure2_extended_dvadasha",), figure2),
               "oct2026_page_cer_summary": (("figure1_finetuning_by_layout", "figure2_extended_dvadasha"), figure4)}
    for stem, (sources, render) in targets.items():
        missing = [source for source in sources if not (bundle / f"{source}.json").exists()]
        if missing:
            print(f"skipped {stem}: {', '.join(missing)}.json not in the bundle yet")
            continue
        path = output_dir / f"{stem}.tex"
        path.write_text(figure_header(stem, bundle) + render(bundle, intervals=intervals, label_side=label_side), encoding="utf-8")
        print(f"wrote {path}")
    recipes = _recipe_bundles(bundle)
    if all((path / "figure2_extended_dvadasha.json").exists() for _, _, path in recipes):
        path = output_dir / "oct2026_recipe_iteration.tex"
        path.write_text(recipe_iteration_header(recipes) + figure3(recipes, intervals=intervals, label_side=label_side, axis=figure3_axis), encoding="utf-8")
        print(f"wrote {path}")
    else:
        print("skipped oct2026_recipe_iteration: a recipe bundle has no Experiment B rows yet")


def write_tables(output_dir: Path, bundle: Path = BUNDLE, *, decimals: int = 3) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Table 1 keeps its own decimals (TABLE1_DECIMALS)
    targets = {"oct2026_vlm_results": ("table1_vlm_results", table1, TABLE1_DECIMALS),
               "oct2026_finetuning_by_layout": ("figure1_finetuning_by_layout", table2, decimals),
               "oct2026_extended_finetuning_dvadasha": ("figure2_extended_dvadasha", table3, decimals)}
    for stem, (source, render, places) in targets.items():
        if not (bundle / f"{source}.json").exists():
            print(f"skipped {stem}: {source}.json not in the bundle yet")
            continue
        path = output_dir / f"{stem}.tex"
        path.write_text(table_header(bundle) + render(bundle, decimals=places), encoding="utf-8")
        print(f"wrote {path}")
    recipes = _recipe_bundles(bundle)
    if all((path / "figure2_extended_dvadasha.json").exists() for _, _, path in recipes):
        path = output_dir / "oct2026_recipe_iteration.tex"
        path.write_text(table_header(bundle) + table4(recipes, decimals=decimals), encoding="utf-8")
        print(f"wrote {path}")
    else:
        print("skipped oct2026_recipe_iteration: a recipe bundle has no Experiment B rows yet")
