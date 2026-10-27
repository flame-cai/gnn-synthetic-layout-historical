"""Emit the "diminishing returns" small-multiple figure as pgfplots LaTeX.

Three panels (one per manuscript), Page CER against the number of corrected
pages used for fine-tuning, shared vertical scale. Four series:

  GNN only                 -- only the layout GNN is fine-tuned
  OCR only                 -- only the recogniser is fine-tuned
  Both models              -- joint fine-tuning
  OCR only, perfect layout -- only the recogniser is fine-tuned AND the
                              evaluated pages are given ground-truth layout

Numbers are read from each canonical run's report/table_2_annotation_tool_gains.json,
so the figure cannot drift from the tables emitted by make_ablation_tables.py.

The `vlm` variant adds two off-the-shelf Gemini baselines from the dataset release,
scored on the same folds by make_vlm_baseline_metrics.py:

  Gemini                      -- the page image alone
  Gemini + layout annotations -- the page image plus the human ground-truth baselines

Neither is fine-tuned, so both are drawn as flat reference levels rather than curves.

The `gemini` variant narrows the comparison to four conditions -- joint fine-tuning,
the perfect-layout condition, and the two Gemini baselines -- and draws each Gemini
variant twice: once over every fold test-page slot and once over only the pages the
API actually returned. It is the only variant that draws confidence intervals: a
shaded band along each pipeline curve, and a capped bar in a right-hand gutter for
each returned-pages level. Every interval is the harness's own 95% cluster bootstrap
over unique pages, read from the metrics rather than computed here.

Usage:
  python experiments/downstream_ocr/scripts/make_figures.py \
      --output-dir experiments/downstream_ocr/figures

Outputs:
  diminishing_returns.tex              CER only
  diminishing_returns_textedit.tex     TextEdit only
  diminishing_returns_combined.tex     both metrics, four ablations
  diminishing_returns_combined_vlm.tex the above plus the two Gemini levels
  pipeline_vs_gemini.tex               the Gemini comparison (see `gemini` above)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LOGS = Path("app/tests/logs")

RUNS = {
    "joint": "ft_joint_gnn_ocr_5fold_no_deleted_nodes",
    "gnn_only": "ft_gnn_only_5fold_no_deleted_nodes",
    "ocr_only": "ft_ocr_only_5fold",
}

VLM_RUN = "vlm_gemini_release_5fold"

DISPLAY = [
    ("yajn", "Moderate Layout"),
    ("dense", "Dense Layout"),
    ("circle_new", "Circular Layout"),
]

METRICS = {
    "cer": ("micro_page_cer", "Page CER"),
    "textedit": ("textedit_all_page_avg", "TextEdit"),
}

# Colour-blind-safe set requested for this figure. White is the marker fill of
# the "both models" series; black doubles as the marker edge everywhere and as
# the outline of the yellow dashes, which are otherwise invisible on paper.
COLORS = [
    ("cbYellow", "FFE119"),
    ("cbBlue", "4363D8"),
    ("cbGrey", "A9A9A9"),
    ("cbWhite", "FFFFFF"),
    ("cbBlack", "000000"),
]

# Two more colour-blind-safe hues for the Gemini levels, from the Okabe-Ito and
# Tol sets. Both stay separable from cbBlue under protanopia and deuteranopia,
# and neither competes with cbYellow for the "perfect layout" role.
VLM_COLORS = [
    ("cbVermillion", "D55E00"),
    ("cbWine", "882255"),
]

# The Gemini figure needs a different pair. It draws only black, yellow and these two,
# and it draws them as thin dashed, dotted and bar strokes, where a hue collision is
# hardest to recover from. Vermillion and wine survive the four-ablation figure but not
# this one: simulated, wine goes near-neutral dark grey under deuteranopia and closes on
# the black joint curve (dE00 25), and under tritanopia vermillion and wine both go red
# (dE00 21). Slate and clay hold a worst case of 31 across normal, protan, deutan and
# tritan vision, and sit 11 L* apart so a greyscale print still tells them apart.
GEMINI_COLORS = [
    ("cbSlate", "4477AA"),
    ("cbClay", "9C3B1B"),
]

# series key -> (pgfplots style name, legend label)
SERIES = [
    ("gnn", "drGnn", "GNN only (layout correction)"),
    ("ocr", "drOcr", "OCR only (text correction)"),
    ("joint", "drJoint", "Both models"),
    ("gt", "drGt", "OCR only, perfect layout"),
]

# The Gemini baselines are constant in x, so they are a different kind of object
# from the four curves: no markers, so nothing suggests a measurement per depth.
# series key -> (style name, legend label, method id under the VLM metrics tree)
VLM_SERIES = [
    ("gemini", "drGemini", "Gemini (not fine-tuned)", "gemini_e2e"),
    ("gemini_gt", "drGeminiGt", "Gemini + layout annotations", "gemini_layout"),
]

# The same two models under the other accounting: only the pages the API returned.
# Each takes the hue of the level it belongs to, thinner and dotted, so a pair reads
# as one model counted two ways rather than as two models -- and where the two
# accountings agree the dots simply ride on the dashes.
# series key -> (style name, legend label)
VLM_RETURNED_SERIES = [
    ("gemini", "drGeminiRet", "Gemini (end to end), returned pages only"),
    ("gemini_gt", "drGeminiGtRet", "Gemini (with GT layout), returned pages only"),
]

# The Gemini-comparison figure drops the two single-model ablations and renames what
# is left, so the legend contrasts the pipeline with the VLM rather than contrasting
# the fine-tuning ablations with each other.
GEMINI_FIGURE_SERIES = ["joint", "gt"]
GEMINI_FIGURE_LABELS = {
    "joint": "Traditional Pipeline (both models fine-tuned)",
    "gt": "Traditional Pipeline (OCR only, perfect layout)",
    "gemini": "Gemini (end to end)",
    "gemini_gt": "Gemini (with GT layout annotations)",
}

XMIN = -0.2
XMAX = 3.2

# The Gemini figure carries a confidence interval for each flat level, and a flat level
# has no x to hang one on. It gets a gutter past the last measured depth instead, wide
# enough for two bars that cannot be mistaken for a fifth fine-tuning point.
GEMINI_XMAX = 3.72
GUTTER_X = 3.2
WHISKER_X = {"gemini": 3.34, "gemini_gt": 3.57}
WHISKER_CAP = 0.07


def load_rows(run: str) -> dict:
    path = LOGS / RUNS[run] / "report" / "table_2_annotation_tool_gains.json"
    payload = json.loads(path.read_text())
    return {(r["manuscript_id"], r["finetune_pages"]): r for r in payload["rows"]}


def curves(metric: str) -> tuple[dict, dict]:
    """Return {manuscript: {series: [4 values]}} and {manuscript: layout seconds}."""
    suffix, _ = METRICS[metric]
    rows = {name: load_rows(name) for name in RUNS}
    out, effort = {}, {}
    for manuscript_id, _ in DISPLAY:
        series = {
            "gnn": [rows["gnn_only"][(manuscript_id, i)][f"without_gt_layout_{suffix}"] for i in range(4)],
            "ocr": [rows["ocr_only"][(manuscript_id, i)][f"without_gt_layout_{suffix}"] for i in range(4)],
            "joint": [rows["joint"][(manuscript_id, i)][f"without_gt_layout_{suffix}"] for i in range(4)],
            "gt": [rows["ocr_only"][(manuscript_id, i)][f"with_gt_layout_{suffix}"] for i in range(4)],
        }
        out[manuscript_id] = series
        effort[manuscript_id] = rows["joint"][(manuscript_id, 0)]["layout_effort_mean_seconds_per_page"]
    return out, effort


def curve_bounds(metric: str) -> dict:
    """Return {manuscript: {series: {"lower": [4], "upper": [4]}}}.

    Read from the same rows as `curves`, so a band cannot end up drawn around a point
    it does not belong to. These are the harness's own cluster bootstrap intervals,
    already sitting in every canonical run's table: the figure computes no statistics.
    """
    suffix, _ = METRICS[metric]
    rows = {name: load_rows(name) for name in RUNS}
    # series key -> (run whose table holds it, layout condition within that table)
    spec = {"joint": ("joint", "without_gt_layout"), "gt": ("ocr_only", "with_gt_layout")}
    return {
        manuscript_id: {
            key: {
                edge: [
                    rows[run][(manuscript_id, i)][f"{prefix}_{suffix}_ci_{edge}"]
                    for i in range(4)
                ]
                for edge in ("lower", "upper")
            }
            for key, (run, prefix) in spec.items()
        }
        for manuscript_id, _ in DISPLAY
    }


def vlm_levels(metric: str, vlm_root: Path) -> dict:
    """Return {manuscript: {series: {all, failed_page_ids, manuscript_page_count}}}.

    `all` is every fold test-page slot, counting a page the API never returned as a total
    miss. That is the harness convention and the only aggregate whose page set is identical
    to the fine-tuning curves. `returned` is the same records over only the pages both
    Gemini variants returned -- a common page set, so the two variants stay comparable to
    each other, but no longer the curves' page set. The `vlm` figure draws `all` alone;
    the `gemini` figure draws both.
    """
    suffix, _ = METRICS[metric]
    out = {}
    for manuscript_id, _ in DISPLAY:
        levels = {}
        for key, _, _, method_id in VLM_SERIES:
            path = vlm_root / manuscript_id / "metrics" / method_id / "metrics.json"
            payload = json.loads(path.read_text())
            levels[key] = {
                "all": payload["aggregate"][suffix],
                "returned": payload["aggregate_returned_pages"][suffix],
                "all_ci": (
                    payload["aggregate"][f"{suffix}_ci_lower"],
                    payload["aggregate"][f"{suffix}_ci_upper"],
                ),
                "returned_ci": (
                    payload["aggregate_returned_pages"][f"{suffix}_ci_lower"],
                    payload["aggregate_returned_pages"][f"{suffix}_ci_upper"],
                ),
                "slot_count": payload["aggregate"]["page_count"],
                "returned_slot_count": payload["aggregate_returned_pages"]["page_count"],
                "excluded_page_ids": payload["returned_pages_excluded_page_ids"],
                "failed_page_ids": payload["release_contract"]["manifest"]["failed_page_ids"],
                "manuscript_page_count": payload["release_contract"]["manifest"]["page_count"],
            }
        out[manuscript_id] = levels
    return out


def axis_bounds(
    datasets: list[dict],
    vlm_datasets: list[dict] = (),
    *,
    series_keys: list[str] | None = None,
    vlm_keys: tuple[str, ...] = ("all",),
    extra: list[float] = (),
) -> tuple[float, float, list[float]]:
    """Shared vertical scale: snap to 0.05, keep every marker off the frame.

    Taking the bounds over every dataset means the combined figure shares one
    scale across all six panels -- honest here because CER and TextEdit are both
    error rates on the same [0,1] scale. Only the series a figure actually draws
    are folded in, so dropping an ablation can tighten the scale.
    """
    values = [
        v
        for data in datasets
        for series in data.values()
        for key, curve in series.items()
        if series_keys is None or key in series_keys
        for v in curve
    ]
    values += [
        level[vlm_key]
        for data in vlm_datasets
        for levels in data.values()
        for level in levels.values()
        for vlm_key in vlm_keys
    ]
    # interval ends, where the figure draws them: a band clipped by the frame would
    # read as a narrower interval than the one that was actually computed.
    values += list(extra)
    low, high = min(values), max(values)
    ymin = max(0.0, math.floor((low - 0.01) / 0.05) * 0.05)
    ymax = math.ceil((high + 0.01) / 0.05) * 0.05
    ticks = [
        round(t / 10, 2)
        for t in range(math.ceil(ymin * 10), math.floor(ymax * 10) + 1)
    ]
    return ymin, ymax, ticks


def _crossovers(data: dict) -> list[str]:
    """Manuscripts where perfect layout alone already beats every ft=3 curve."""
    return [
        display
        for manuscript_id, display in DISPLAY
        if data[manuscript_id]["gt"][0]
        < min(data[manuscript_id][key][3] for key in ("gnn", "ocr", "joint"))
    ]


def _join(names: list[str]) -> str:
    marked = [f"\\texttt{{{n}}}" for n in names]
    if len(marked) == 1:
        return marked[0]
    return " and ".join([", ".join(marked[:-1]), marked[-1]])


def crossover_note(data_by_metric: dict) -> str:
    """Only claim the crossover where the numbers actually show it."""
    per_metric = {metric: _crossovers(data) for metric, data in data_by_metric.items()}
    shared = set.intersection(*(set(v) for v in per_metric.values()))
    if not shared:
        return ""
    ordered = [display for _, display in DISPLAY if display in shared]
    both = " in both metrics" if len(per_metric) > 1 else ""
    return (
        f" On {_join(ordered)} its $x{{=}}0$ point already sits below the\n"
        f"$x{{=}}3$ point of every predicted-layout curve{both}."
    )


def coords(values: list[float]) -> str:
    return " ".join(f"({i},{v:.4f})" for i, v in enumerate(values))


def _incomplete(levels: dict) -> list[str]:
    """Manuscripts where the acquisition run lost at least one page to the API."""
    return [
        display
        for manuscript_id, display in DISPLAY
        if any(levels[manuscript_id][key]["failed_page_ids"] for key, _, _, _ in VLM_SERIES)
    ]


def vlm_note(vlm_by_metric: dict) -> str:
    """State what Gemini was given and what the run cost it, from the metrics themselves."""
    levels = next(iter(vlm_by_metric.values()))
    incomplete = _incomplete(levels)
    complete = [display for _, display in DISPLAY if display not in incomplete]

    losses = []
    for manuscript_id, display in DISPLAY:
        entry = levels[manuscript_id]
        for key, _, _, method_id in VLM_SERIES:
            failed = entry[key]["failed_page_ids"]
            if failed:
                escaped = method_id.replace("_", "\\_")
                total = entry[key]["manuscript_page_count"]
                losses.append(f"{len(failed)} of {total} for \\texttt{{{escaped}}}")

    note = (
        "\nThe two flat levels are off-the-shelf Gemini (\\texttt{gemini-3.5-flash}), drawn without\n"
        "markers because no fine-tuning moves them: one reads the page unaided, the other is handed\n"
        "the same human ground-truth baselines as the perfect-layout series and only has to\n"
        "transcribe, so it belongs against that series and not against the predicted-layout curves.\n"
        "Both are the one-shot predictions shipped in \\texttt{dataset\\_release/multi-modal-LLM-outputs},\n"
        "scored by the same evaluator on the same fold test sets."
    )
    if incomplete:
        note += (
            f"\nOn {_join(incomplete)} the acquisition run lost pages to API timeouts and errors\n"
            f"({'; '.join(losses)}); a page that never came back is scored as empty output, so both\n"
            f"levels there carry the cost of an incomplete run as well as the model's errors."
        )
    if complete:
        note += f" {_join(complete)} returned every page."
    return note


# Which pipeline condition each Gemini level is the fair comparison for: the two
# on the left are given no layout, the two on the right are given the same
# ground-truth baselines. (pipeline series key, VLM series key)
GEMINI_PAIRS = [("joint", "gemini"), ("gt", "gemini_gt")]

_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
}


def _first_below(curve: list[float], value: float) -> int | None:
    """Fewest corrected pages at which the curve drops under a flat level."""
    return next((i for i, v in enumerate(curve) if v < value), None)


def _panel_names(panels: set) -> str:
    ordered = [
        f"the {METRICS[m][1]} panel of {d}"
        for m in METRICS
        for _, d in DISPLAY
        if (m, d) in panels
    ]
    if len(ordered) == 1:
        return ordered[0]
    return " and ".join([", ".join(ordered[:-1]), ordered[-1]])


def gemini_crossings(data_by_metric: dict, vlm_by_metric: dict) -> str:
    """State where each pipeline condition overtakes its matched Gemini level.

    Read off the plotted numbers rather than asserted, so the sentence cannot
    outlive the data: a rerun that moves a level moves the claim with it.
    """
    depth, never = {}, {}
    for accounting in ("all", "returned"):
        depth[accounting], never[accounting] = [], set()
        for metric, data in data_by_metric.items():
            levels = vlm_by_metric[metric]
            for manuscript_id, display in DISPLAY:
                for curve_key, level_key in GEMINI_PAIRS:
                    crossing = _first_below(
                        data[manuscript_id][curve_key],
                        levels[manuscript_id][level_key][accounting],
                    )
                    if crossing is None:
                        never[accounting].add((metric, display))
                    else:
                        depth[accounting].append(crossing)

    panel_count = _WORDS[len(data_by_metric) * len(DISPLAY)]
    note = (
        "\nRead each pipeline condition against the Gemini level it is matched to: both\n"
        "models fine-tuned against Gemini end to end, since neither is given layout, and the\n"
        "perfect-layout condition against Gemini with layout annotations, since both are."
    )
    if not never["all"] and depth["all"]:
        note += (
            f" Counting\nevery test-page slot, the pipeline is below its matched level within "
            f"{_WORDS[max(depth['all'])]} corrected\npages in all {panel_count} panels."
        )
    if never["returned"]:
        note += (
            f" Over returned pages only that holds everywhere\nexcept {_panel_names(never['returned'])}, "
            f"where neither condition overtakes Gemini within\nthree corrected pages."
        )
    elif not never["all"] and depth["returned"]:
        note += (
            f" Over returned pages only it takes {_WORDS[max(depth['returned'])]}."
        )
    return note


def gemini_accounting_note(vlm_by_metric: dict) -> str:
    """Explain the two levels per model, with the page counts that make them differ."""
    levels = next(iter(vlm_by_metric.values()))
    note = (
        "\nEach Gemini variant carries two levels. The dashed one counts every fold test-page\n"
        "slot and scores a page the API never returned as empty output, which is the harness\n"
        "convention and keeps the page set identical to the two pipeline curves; the thin\n"
        "dotted one of the same colour drops those pages, so it is the model's accuracy on the\n"
        "pages it actually produced but no longer the curves' page set."
    )
    losses, complete = [], []
    for manuscript_id, display in DISPLAY:
        entry = levels[manuscript_id]
        excluded = entry[VLM_SERIES[0][0]]["excluded_page_ids"]
        if not excluded:
            complete.append(display)
            continue
        # backslash outside the f-string expression: older Pythons reject it inside
        escaped = {key: method_id.replace("_", "\\_") for key, _, _, method_id in VLM_SERIES}
        detail = "; ".join(
            f"{len(entry[key]['failed_page_ids'])} of "
            f"{entry[key]['manuscript_page_count']} for \\texttt{{{escaped[key]}}}"
            for key, _, _, _ in VLM_SERIES
            if entry[key]["failed_page_ids"]
        )
        losses.append(
            f"On \\texttt{{{display}}} the acquisition run lost pages to API timeouts and errors\n"
            f"({detail}); dropping them costs both variants the same {len(excluded)} pages, so the two\n"
            f"stay comparable to each other over the "
            f"{entry[VLM_SERIES[0][0]]['returned_slot_count']} slots of "
            f"{entry[VLM_SERIES[0][0]]['slot_count']} that survive."
        )
    if losses:
        note += "\n" + " ".join(losses)
    if complete:
        note += f" {_join(complete)} returned every page, so there the two levels coincide."
    return note


def interval_note(bounds_by_metric: dict, vlm_by_metric: dict) -> str:
    """Say what the intervals are, and where they do and do not settle the comparison.

    The count of clean separations is read off the plotted bounds, so it moves with the
    data: a rerun that widens a band weakens the sentence by itself.
    """
    clear = total = 0
    for metric, bounds in bounds_by_metric.items():
        levels = vlm_by_metric[metric]
        for manuscript_id, _ in DISPLAY:
            for curve_key, level_key in GEMINI_PAIRS:
                total += 1
                low, _ = levels[manuscript_id][level_key]["returned_ci"]
                if bounds[manuscript_id][curve_key]["upper"][3] < low:
                    clear += 1

    # the widest of the intervals that are deliberately not drawn, which is the reason
    # they are not: it belongs to the acquisition run more than to the model
    _, lo, hi, metric_label, model, display = max(
        (hi - lo, lo, hi, METRICS[metric][1], GEMINI_FIGURE_LABELS[key], display)
        for metric, levels in vlm_by_metric.items()
        for manuscript_id, display in DISPLAY
        for key, _, _, _ in VLM_SERIES
        for lo, hi in [levels[manuscript_id][key]["all_ci"]]
    )

    return (
        "\nBands and gutter bars are 95\\% bootstrap intervals over 10{,}000 page-clustered\n"
        "resamples, so a page shared by several non-partitioned folds counts once. A band follows\n"
        "each curve; each bar carries the matching dotted level's interval. The dashed all-pages\n"
        "levels are left bare: with an unreturned page scored as empty output, their width is set\n"
        "by how many failures a resample draws rather than by the model, reaching\n"
        f"$[{lo:.3f}, {hi:.3f}]$ in {metric_label} for {model} on \\texttt{{{display}}}. At three\n"
        f"corrected pages the pipeline band clears its matched returned-pages interval outright in\n"
        f"{_WORDS[clear]} of {_WORDS[total]} comparisons; elsewhere the intervals overlap, so any crossing\n"
        "there is in the point estimates alone. Overlap is not evidence of equivalence."
    )


def legend_key(style: str, *, marker: bool = True) -> str:
    """A standalone tikz key that reproduces the plot style exactly."""
    halo = "\\draw[drGtHalo] (0,0) -- (0.66,0);\n    " if style == "drGt" else ""
    mark = (
        f"\n    \\draw[{style}, only marks] plot coordinates {{(0.33,0)}};" if marker else ""
    )
    return (
        "\\tikz[baseline=-0.55ex]{%\n"
        f"    {halo}\\draw[{style}, mark=none] (0,0) -- (0.66,0);{mark}}}"
    )


def level(style: str, value: float, xmax: float = XMAX) -> str:
    """A Gemini baseline: constant in x, so drawn edge to edge rather than as a curve."""
    return f"\\addplot[{style}] coordinates {{({XMIN},{value:.4f}) ({xmax},{value:.4f})}};"


def band(style: str, lower: list[float], upper: list[float]) -> str:
    """A curve's interval, as one closed polygon: upper left to right, lower back."""
    ring = list(enumerate(upper)) + list(reversed(list(enumerate(lower))))
    points = " ".join(f"({i},{v:.4f})" for i, v in ring)
    return f"\\addplot[{style}, forget plot] coordinates {{{points}}} --cycle;"


def gutter_rule(ymin: float, ymax: float) -> str:
    """The line past which the panel stops being a function of x.

    Without it the bars sit in open space and can be read as a fifth, unlabelled
    fine-tuning depth; with it they are plainly outside the measured range.
    """
    return (
        f"\\addplot[drGutter, forget plot] "
        f"coordinates {{({GUTTER_X},{ymin:.2f}) ({GUTTER_X},{ymax:.2f})}};"
    )


def whisker(style: str, x: float, low: float, high: float) -> str:
    """A flat level's interval, as a capped bar standing in the gutter.

    One polyline rather than three: the path retraces half of each cap on its way
    through, which lays down no ink that is not already there and keeps the whole
    interval to a single \\addplot.
    """
    left, right = x - WHISKER_CAP, x + WHISKER_CAP
    ring = [(left, low), (right, low), (x, low), (x, high), (left, high), (right, high)]
    points = " ".join(f"({px:.2f},{py:.4f})" for px, py in ring)
    return f"\\addplot[{style}, forget plot] coordinates {{{points}}};"


def figure(
    data_by_metric: dict,
    effort: dict,
    metrics: list[str],
    vlm_by_metric: dict | None = None,
    *,
    gemini_focus: bool = False,
    bounds_by_metric: dict | None = None,
) -> str:
    """Emit one figure. `gemini_focus` narrows the series to the pipeline conditions
    that have a Gemini counterpart, renames them accordingly, draws each Gemini
    variant under both accountings, and puts a confidence interval on everything
    whose interval is about the model rather than about the acquisition run."""
    vlm_by_metric = vlm_by_metric or {}
    bounds_by_metric = bounds_by_metric or {}
    with_vlm = bool(vlm_by_metric)
    series_keys = GEMINI_FIGURE_SERIES if gemini_focus else None
    labels = GEMINI_FIGURE_LABELS if gemini_focus else {}
    series_defs = [s for s in SERIES if series_keys is None or s[0] in series_keys]
    xmax = GEMINI_XMAX if gemini_focus else XMAX
    # the frame has to hold the intervals, not just the points they surround
    extra = []
    if gemini_focus:
        extra += [
            v
            for bounds in bounds_by_metric.values()
            for series in bounds.values()
            for key in series_keys
            for edge in ("lower", "upper")
            for v in series[key][edge]
        ]
        extra += [
            v
            for levels in vlm_by_metric.values()
            for entry in levels.values()
            for key, _, _ in VLM_RETURNED_SERIES
            for v in entry[key]["returned_ci"]
        ]
    ymin, ymax, ticks = axis_bounds(
        list(data_by_metric.values()),
        list(vlm_by_metric.values()),
        series_keys=series_keys,
        vlm_keys=("all", "returned") if gemini_focus else ("all",),
        extra=extra,
    )
    rows = len(metrics)
    panel_height = "4.3" if rows == 1 else "3.5"

    panels = []
    for row, metric in enumerate(metrics):
        data = data_by_metric[metric]
        levels = vlm_by_metric.get(metric, {})
        _, metric_label = METRICS[metric]
        panels.append(f"% ---- row {row + 1}: {metric_label} " + "-" * 46)
        for column, (manuscript_id, display) in enumerate(DISPLAY):
            series = data[manuscript_id]
            options = []
            if row == 0:  # column identity is inherited by the rows below
                options.append(
                    f"title={{\\textbf{{{display}}}\\\\[1pt]"
                    f"\\scriptsize layout correction {effort[manuscript_id]:.0f}\\,s\\,/\\,page}}"
                )
            if column == 0:  # each row carries its own metric on the y axis
                options.append(f"ylabel={{{metric_label} $\\downarrow$}}")
            if row == rows - 1 and column == 1:
                options.append("xlabel={corrected pages used for fine-tuning}")
            plots = []
            if gemini_focus:
                plots.append(gutter_rule(ymin, ymax))
                # before the curves, so a band never sits on top of the line it belongs to
                plots += [
                    band(
                        f"{style}Band",
                        bounds_by_metric[metric][manuscript_id][key]["lower"],
                        bounds_by_metric[metric][manuscript_id][key]["upper"],
                    )
                    for key, style, _ in series_defs
                ]
            if levels:
                # behind the curves: these are reference levels, not the subject.
                # The returned-pages level goes down first, so where the two
                # accountings coincide its dots show through the gaps in the dashes
                # above rather than being hidden under a thicker line.
                if gemini_focus:
                    plots += [
                        level(style, levels[manuscript_id][key]["returned"], xmax)
                        for key, style, _ in VLM_RETURNED_SERIES
                    ]
                plots += [
                    level(style, levels[manuscript_id][key]["all"], xmax)
                    for key, style, _, _ in VLM_SERIES
                ]
            if gemini_focus:
                # on top of the dotted line it belongs to, and passing through it at the
                # point estimate, so no separate marker is needed to tie the two together
                plots += [
                    whisker(
                        f"{style}Bar",
                        WHISKER_X[key],
                        *levels[manuscript_id][key]["returned_ci"],
                    )
                    for key, style, _ in VLM_RETURNED_SERIES
                ]
            if any(key == "gt" for key, _, _ in series_defs):
                plots.append(
                    "\\addplot[drGtHalo, forget plot] coordinates {%s};" % coords(series["gt"])
                )
            plots += [
                f"\\addplot[{style}] coordinates {{{coords(series[key])}}};"
                for key, style, _ in series_defs
            ]
            head = "\\nextgroupplot[\n  " + ",\n  ".join(options) + "]" if options else "\\nextgroupplot"
            panels.append(head + "\n" + "\n".join(plots))

    if rows == 1:
        metric_sentence = METRICS[metrics[0]][1]
        label_suffix = "" if metrics[0] == "cer" else f"_{metrics[0]}"
        scale_sentence = (
            "All panels share one vertical scale, so panel height is comparable\ndifficulty."
        )
    else:
        placement = ["top", "middle", "bottom"] if rows == 3 else ["top", "bottom"]
        metric_sentence = " and ".join(
            f"{METRICS[m][1]} ({placement[i]} row)" for i, m in enumerate(metrics)
        )
        label_suffix = "_combined"
        scale_sentence = (
            "All panels share one vertical scale --- both metrics are error rates on\n"
            "the same range --- so panel height is comparable difficulty."
        )
    if with_vlm and not gemini_focus:
        label_suffix += "_vlm"
    # the Gemini figure is a different comparison, not another cut of the sweep
    fig_label = (
        "fig:pipeline_vs_gemini" if gemini_focus else f"fig:diminishing_returns{label_suffix}"
    )

    # two rows of two: four entries on one line overflow \textwidth. The Gemini figure
    # goes further and gives the label columns a fixed width, so its longer entries wrap
    # onto a second line inside the figure instead of running into the margin of a
    # narrower template. \raggedright keeps the wrapped lines from being stretched, and
    # rows then have to end with \tabularnewline, because \raggedright has taken \\ over.
    lead = "\\raggedright " if gemini_focus else ""
    cells = [
        f"{legend_key(style)} & {lead}{labels.get(key, label)}"
        for key, style, label in series_defs
    ]
    if with_vlm:
        cells += [
            f"{legend_key(style, marker=False)} & {lead}{labels.get(key, label)}"
            for key, style, label, _ in VLM_SERIES
        ]
    if gemini_focus:
        cells += [
            f"{legend_key(style, marker=False)} & {lead}{label}"
            for _, style, label in VLM_RETURNED_SERIES
        ]
    if gemini_focus:
        # 2*(key + \; + width) + one inter-column \tabcolsep pair has to fit \textwidth
        label_column = "p{\\dimexpr0.5\\textwidth-1.2cm\\relax}"
        legend_spec = f"@{{}}c@{{\\;}}{label_column}c@{{\\;}}{label_column}@{{}}"
        row_sep, legend_end = " \\tabularnewline[3pt]\n  ", ""
    else:
        legend_spec = "@{}c@{\\;}l@{\\qquad}c@{\\;}l@{}"
        row_sep, legend_end = " \\\\[2pt]\n  ", " \\\\"
    keys = row_sep.join(
        " &\n  ".join(cells[i : i + 2]) for i in range(0, len(cells), 2)
    ) + legend_end

    # the two figures that carry Gemini levels do not share a palette; see GEMINI_COLORS
    vlm_palette = GEMINI_COLORS if gemini_focus else VLM_COLORS
    color_defs = "\n".join(
        f"\\definecolor{{{name}}}{{HTML}}{{{value}}}" for name, value in COLORS
        + (vlm_palette if with_vlm else [])
    )
    # A plain string, not an f-string: TeX braces stay single.
    vlm_styles = (
        """
  % The two Gemini baselines do not move with x, so they carry no markers: only a
  % colour and a dash pattern, which keeps them legible as levels rather than curves.
  drGemini/.style   = {line width=1.0pt, color=cbVlmHueA, mark=none,
                     dash pattern=on 5pt off 2.5pt},
  drGeminiGt/.style = {line width=1.0pt, color=cbVlmHueB, mark=none,
                     dash pattern=on 5.5pt off 2pt on 1.2pt off 2pt},"""
        if with_vlm
        else ""
    )
    # A plain string, not an f-string: TeX braces stay single.
    vlm_styles += (
        """
  % The other accounting of the same two models -- only the pages the API returned.
  % Same hue as the level it belongs to, thinner and dotted, so the pair reads as one
  % model counted two ways; where the two agree the dots ride on the dashes.
  drGeminiRet/.style   = {line width=0.75pt, color=cbVlmHueA, mark=none,
                     densely dotted},
  drGeminiGtRet/.style = {line width=0.75pt, color=cbVlmHueB, mark=none,
                     densely dotted},
  % 95% intervals. A curve is a function of x, so its interval is a band along it;
  % a level is not, so its interval is a capped bar standing in the right-hand gutter.
  drJointBand/.style      = {draw=none, fill=cbBlack, fill opacity=0.11},
  drGtBand/.style         = {draw=none, fill=cbYellow, fill opacity=0.45},
  drGeminiRetBar/.style   = {line width=0.8pt, color=cbVlmHueA, mark=none, solid},
  drGeminiGtRetBar/.style = {line width=0.8pt, color=cbVlmHueB, mark=none, solid},
  drGutter/.style         = {draw=cbGrey!55, line width=0.4pt, mark=none, solid},"""
        if gemini_focus
        else ""
    )
    for placeholder, (colour, _) in zip(("cbVlmHueA", "cbVlmHueB"), vlm_palette):
        vlm_styles = vlm_styles.replace(placeholder, colour)
    vlm_caption = vlm_note(vlm_by_metric) if with_vlm and not gemini_focus else ""
    provenance = (
        "All fine-tuning values come from the canonical runs"
        if with_vlm
        else "All values come from the canonical runs"
    ) + (
        "\n(\\texttt{gnn\\_finetuning\\_no\\_deleted\\_nodes.yaml}), 5 folds, 3 training pages\nper fold."
    )

    if gemini_focus:
        caption_text = (
            f"""A fine-tuned pipeline against an off-the-shelf VLM.
{metric_sentence} on the held-out pages of each fold, against the number of
corrected pages used for fine-tuning. {scale_sentence} Two conditions of the
traditional pipeline are shown: both models fine-tuned and evaluated on
\\emph{{predicted}} layout, and the recogniser fine-tuned alone with every evaluated
page given ground-truth layout. The second is not an oracle --- it is the condition
bought by paying the per-page layout-correction cost stated in each panel subtitle on
every page read, rather than on three training pages only. Against them sit
off-the-shelf Gemini (\\texttt{{gemini-3.5-flash}}), drawn flat and without markers
because no fine-tuning moves it: one variant reads the page unaided, the other is
handed the same human ground-truth baselines as the perfect-layout condition and only
has to transcribe. Both are the one-shot predictions shipped in
\\texttt{{dataset\\_release/multi-modal-LLM-outputs}}, scored by the same evaluator on the
same fold test sets."""
            + gemini_accounting_note(vlm_by_metric)
            + gemini_crossings(data_by_metric, vlm_by_metric)
            + interval_note(bounds_by_metric, vlm_by_metric)
        )
    else:
        caption_text = f"""Diminishing returns arrive at different speeds.
{metric_sentence} on the held-out pages of each fold, against the number of
corrected pages used for fine-tuning. {scale_sentence} The first three series are evaluated on
\\emph{{predicted}} layout: fine-tuning only the layout GNN, only the recogniser,
or both. The fourth adds the layout the annotator would produce anyway --- the
recogniser is fine-tuned alone, but every evaluated page is given ground-truth
layout. That series is not an oracle: it is the condition bought by paying the
per-page layout-correction cost stated in each panel subtitle on every page read,
rather than on three training pages only. Its gap to the solid blue curve is the
recurring value of layout correction.{crossover_note(data_by_metric)}{vlm_caption}"""

    return f"""\\begin{{figure*}}[t]
\\centering

% ---- colour-blind-safe palette ---------------------------------------------
{color_defs}

% ---- series styles ---------------------------------------------------------
% Distinguished by colour, dash pattern and marker at once, so the panels stay
% readable in greyscale and under any colour-vision deficiency. Defined with
% \\tikzset (not \\pgfplotsset) so the same styles drive the plots and the
% hand-built legend keys below.
\\tikzset{{
  drBase/.style   = {{line width=1.15pt, mark size=2.3pt}},
  drGnn/.style    = {{drBase, color=cbGrey, densely dotted, mark=triangle*,
                     mark options={{solid, draw=cbBlack, fill=cbGrey, line width=0.45pt}}}},
  drOcr/.style    = {{drBase, color=cbBlue, mark=square*,
                     mark options={{solid, draw=cbBlack, fill=cbBlue, line width=0.45pt}}}},
  drJoint/.style  = {{drBase, color=cbBlack, mark=*,
                     mark options={{solid, draw=cbBlack, fill=cbWhite, line width=0.6pt}}}},
  drGt/.style     = {{drBase, color=cbYellow, dash pattern=on 4pt off 2.4pt, mark=diamond*,
                     mark options={{solid, draw=cbBlack, fill=cbYellow, line width=0.45pt}}}},
  % black outline under the yellow dashes; yellow alone is illegible on white
  drGtHalo/.style = {{color=cbBlack, line width=2.5pt, mark=none,
                     dash pattern=on 4pt off 2.4pt}},{vlm_styles}
}}

\\begin{{tikzpicture}}
\\begin{{groupplot}}[
  group style={{
    group size=3 by {rows},
    horizontal sep=0.5cm,
    vertical sep=0.4cm,
    y descriptions at=edge left,
    x descriptions at=edge bottom,
  }},
  % panel width follows \\textwidth, so the figure fits any two-column template;
  % the subtracted 0.95cm pays for the shared y label and tick labels
  width={{\\dimexpr0.333\\textwidth-0.95cm\\relax}}, height={panel_height}cm,
  scale only axis,
  xmin={XMIN}, xmax={xmax}, xtick={{0,1,2,3}},
  ymin={ymin:.2f}, ymax={ymax:.2f}, ytick={{{','.join(f'{t:.2f}' for t in ticks)}}},
  yticklabel style={{/pgf/number format/fixed, /pgf/number format/precision=2}},
  ymajorgrids, grid style={{draw=cbGrey!45, line width=0.3pt}},
  axis line style={{draw=cbBlack!70, line width=0.5pt}},
  tick align=outside, tick style={{draw=cbBlack!70}},
  title style={{align=center, yshift=1pt}},
  label style={{font=\\small}}, tick label style={{font=\\small}},
  clip=false,
]
{chr(10).join(panels)}
\\end{{groupplot}}
\\end{{tikzpicture}}

\\smallskip

{{\\small
\\begin{{tabular}}{{{legend_spec}}}
  {keys}
\\end{{tabular}}}}

\\caption{{
{caption_text}
{provenance}
}}
\\label{{{fig_label}}}

\\end{{figure*}}
"""


def build_header(
    vlm_root: Path | None,
    runs: list[str] | None = None,
    *,
    intervals: bool = False,
) -> str:
    used = runs if runs is not None else list(RUNS)
    lines = [
        "% Generated by experiments/downstream_ocr/scripts/make_figures.py",
        "% Sources:",
        *[f"%   {name:9s}: {LOGS / RUNS[name]}" for name in used],
    ]
    if vlm_root is not None:
        lines += [
            f"%   {'gemini':9s}: {vlm_root}",
            "% Gemini levels are the released one-shot predictions scored by",
            "% experiments/downstream_ocr/scripts/make_vlm_baseline_metrics.py;",
            "% they are not fine-tuned and are shown for comparison only.",
        ]
    if intervals:
        lines += [
            "% Confidence intervals are the harness's own 95% cluster bootstrap over",
            "% unique pages (experiments/downstream_ocr/reporting.py, 10,000 resamples,",
            "% seed 42); none is computed in this script.",
        ]
    lines += [
        "% Canonical GNN recipe (deleted-node supervision disabled);",
        "% see experiments/downstream_ocr/GNN_SUPERVISION_FINDINGS.md.",
        "% Requires in the preamble:",
        "%   \\usepackage{pgfplots}",
        "%   \\pgfplotsset{compat=1.16}",
        "%   \\usepgfplotslibrary{groupplots}",
        "",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--figure",
        choices=["cer", "textedit", "combined", "vlm", "gemini", "all"],
        default="all",
        help=(
            "combined = both metrics as two rows of one figure; "
            "vlm = combined plus the two Gemini levels; "
            "gemini = joint and perfect-layout only, against both Gemini accountings "
            "(default: all five)"
        ),
    )
    parser.add_argument(
        "--vlm-root",
        default=str(LOGS / VLM_RUN),
        help="Metrics tree written by make_vlm_baseline_metrics.py, read by the vlm figure.",
    )
    parser.add_argument(
        "--run-set",
        choices=["july", "oct2026"],
        default="july",
        help=(
            "july = the published July figures (default); oct2026 = Figures 1 and 2 of "
            "OCTOBER_2026_RUN.md, read from the frozen results bundle only (--figure and "
            "--vlm-root are then ignored)"
        ),
    )
    parser.add_argument("--bundle", help="oct2026 only: results bundle (default: results/oct2026).")
    parser.add_argument(
        "--intervals", action="store_true",
        help="oct2026 only: draw 95%% bands on the curves and capped bars on the VLM levels.",
    )
    parser.add_argument(
        "--vlm-label-side", choices=["left", "right"], default="right",
        help="oct2026 only: which end of the best-VLM level carries its model name.",
    )
    parser.add_argument(
        "--figure3-axis", choices=["broken", "full"], default="broken",
        help="oct2026 only: Figure 3 with a broken y axis (VLM level in a strip above) or one full scale.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.run_set == "oct2026":
        import oct2026_outputs

        oct2026_outputs.write_figures(
            output_dir,
            Path(args.bundle) if args.bundle else oct2026_outputs.BUNDLE,
            intervals=args.intervals,
            label_side=args.vlm_label_side,
            figure3_axis=args.figure3_axis,
        )
        return

    # {output stem: metrics stacked as rows}
    wanted = {
        "cer": {"diminishing_returns": ["cer"]},
        "textedit": {"diminishing_returns_textedit": ["textedit"]},
        "combined": {"diminishing_returns_combined": ["cer", "textedit"]},
        "vlm": {"diminishing_returns_combined_vlm": ["cer", "textedit"]},
        "gemini": {"pipeline_vs_gemini": ["cer", "textedit"]},
    }
    if args.figure == "all":
        targets = {k: v for group in wanted.values() for k, v in group.items()}
    else:
        targets = wanted[args.figure]

    effort_by_metric = {}
    data_by_metric = {}
    bounds_by_metric = {}
    for metric in METRICS:
        data_by_metric[metric], effort_by_metric[metric] = curves(metric)
        bounds_by_metric[metric] = curve_bounds(metric)

    vlm_root = Path(args.vlm_root)
    gemini_stems = set(wanted["gemini"])
    vlm_stems = set(wanted["vlm"]) | gemini_stems
    vlm_by_metric = (
        {metric: vlm_levels(metric, vlm_root) for metric in METRICS}
        if vlm_stems & set(targets)
        else {}
    )

    for stem, metrics in targets.items():
        path = output_dir / f"{stem}.tex"
        subset = {m: data_by_metric[m] for m in metrics}
        vlm_subset = {m: vlm_by_metric[m] for m in metrics} if stem in vlm_stems else None
        body = figure(
            subset,
            effort_by_metric[metrics[0]],
            metrics,
            vlm_subset,
            gemini_focus=stem in gemini_stems,
            bounds_by_metric={m: bounds_by_metric[m] for m in metrics},
        )
        # the Gemini figure drops the GNN-only ablation, so it does not read that run
        header = build_header(
            vlm_root if stem in vlm_stems else None,
            ["joint", "ocr_only"] if stem in gemini_stems else None,
            intervals=stem in gemini_stems,
        )
        path.write_text(header + body, encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
