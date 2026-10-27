"""Emit the LaTeX result tables for the joint, GNN-only, and OCR-only conditions.

Reads each run's report/table_2_annotation_tool_gains.json. Writes the joint
table (a drop-in replacement for tab:traditional_pipeline) and the two ablation
tables, all from the canonical runs so their ft=0 rows agree.

Usage:
  python experiments/downstream_ocr/scripts/make_ablation_tables.py \
      --output-dir experiments/downstream_ocr/tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LOGS = Path("app/tests/logs")

RUNS = {
    "joint": "ft_joint_gnn_ocr_5fold_no_deleted_nodes",
    "gnn_only": "ft_gnn_only_5fold_no_deleted_nodes",
    "ocr_only": "ft_ocr_only_5fold",
}

# manuscript id -> display name used in the paper
DISPLAY = [
    ("yajn", "Moderate Layout"),
    ("dense", "Dense Layout"),
    ("circle_new", "Circular Layout"),
]

FIELDS = [
    ("without_gt_layout_micro_page_cer", "CER, no layout post-correction"),
    ("with_gt_layout_micro_page_cer", "CER, with layout post-correction"),
    ("without_gt_layout_textedit_all_page_avg", "TextEdit, no layout post-correction"),
    ("with_gt_layout_textedit_all_page_avg", "TextEdit, with layout post-correction"),
]


def load_rows(run_dir: Path) -> dict:
    payload = json.loads((run_dir / "report" / "table_2_annotation_tool_gains.json").read_text())
    return {(r["manuscript_id"], r["finetune_pages"]): r for r in payload["rows"]}


def cell(row: dict, field: str) -> str:
    value = row[field]
    lower = row[f"{field}_ci_lower"]
    upper = row[f"{field}_ci_upper"]
    return f"${value:.4f}\\,[{lower:.4f},\\,{upper:.4f}]$"


def effort_sentences(rows: dict) -> str:
    parts = []
    for manuscript_id, display in DISPLAY:
        row = rows[(manuscript_id, 0)]
        parts.append(
            f"For \\texttt{{{display}}}, the GT layout time is\n"
            f"${row['layout_effort_mean_seconds_per_page']:.1f}\\,"
            f"[{row['layout_effort_ci_lower']:.1f},\\,"
            f"{row['layout_effort_ci_upper']:.1f}]\\,\\mathrm{{s}}$."
        )
    return "\n".join(parts)


def table(rows: dict, *, caption: str, label: str) -> str:
    body = []
    for index, (manuscript_id, display) in enumerate(DISPLAY):
        if index:
            body.append("\\midrule\n")
        body.append(
            f"% {'-' * 75}\n% {display}\n% {'-' * 75}\n\n"
            f"\\multirow{{4}}{{*}}{{\\texttt{{{display}}}}} &\n"
        )
        for pages in range(4):
            row = rows[(manuscript_id, pages)]
            prefix = "" if pages == 0 else "&\n"
            cells = " &\n".join(cell(row, field) for field, _ in FIELDS)
            body.append(f"{prefix}{pages} &\n{cells} \\\\\n\n")
    return f"""\\begin{{table*}}[t]

\\caption{{
{caption}
}}
\\label{{{label}}}

\\centering
\\small
\\setlength{{\\tabcolsep}}{{2.5pt}}
\\renewcommand{{\\arraystretch}}{{1.15}}

\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}lccc@{{\\hspace{{5pt}}}}cc@{{}}}}
\\toprule

\\multirow{{2}}{{*}}{{\\textbf{{Manuscript}}}} &
\\multirow{{2}}{{*}}{{\\shortstack{{\\textbf{{Pages}}\\\\\\textbf{{Fine-tuned}}}}}} &
\\multicolumn{{2}}{{c}}{{\\textbf{{CER $\\downarrow$}}}} &
\\multicolumn{{2}}{{c}}{{\\textbf{{TextEdit $\\downarrow$}}}} \\\\

\\cmidrule(lr){{3-4}}
\\cmidrule(lr){{5-6}}

& &
\\shortstack{{\\textbf{{No Layout}}\\\\\\textbf{{Post-correction}}}} &
\\shortstack{{\\textbf{{With Layout}}\\\\\\textbf{{Post-correction}}}} &
\\shortstack{{\\textbf{{No Layout}}\\\\\\textbf{{Post-correction}}}} &
\\shortstack{{\\textbf{{With Layout}}\\\\\\textbf{{Post-correction}}}} \\\\

\\midrule

{''.join(body)}\\bottomrule
\\end{{tabular}}%
}}

\\end{{table*}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--run-set",
        choices=["july", "oct2026"],
        default="july",
        help=(
            "july = the published July tables (default); oct2026 = Tables 1-3 of "
            "OCTOBER_2026_RUN.md, read from the frozen results bundle only"
        ),
    )
    parser.add_argument("--bundle", help="oct2026 only: results bundle (default: results/oct2026).")
    parser.add_argument("--decimals", type=int, default=3, help="oct2026 only: decimals per value.")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    if args.run_set == "oct2026":
        import oct2026_outputs

        oct2026_outputs.write_tables(
            output_dir,
            Path(args.bundle) if args.bundle else oct2026_outputs.BUNDLE,
            decimals=args.decimals,
        )
        return

    joint_rows = load_rows(LOGS / RUNS["joint"])
    gnn_rows = load_rows(LOGS / RUNS["gnn_only"])
    ocr_rows = load_rows(LOGS / RUNS["ocr_only"])

    ft0_note = (
        "Row \\texttt{0} is the same untuned system in all three fine-tuning tables\n"
        "(pretrained layout GNN with the base recognition checkpoint); differences below\n"
        "$0.001$ across those tables are floating-point nondeterminism across GPUs, not an\n"
        "effect of the ablation.\n"
    )

    joint_caption = (
        "Traditional-pipeline OCR performance across manuscripts for different\n"
        "numbers of fine-tuning pages (CER and TextEdit). Both the layout GNN and the\n"
        "recognition model are fine-tuned on the same corrected pages. For each metric, the\n"
        "first column reports performance without layout post-correction, and the second\n"
        "reports performance with layout post-correction. Metric values are followed by\n"
        "their 95\\% confidence intervals in brackets. Lower values are better for CER and\n"
        "TextEdit. GT layout time is omitted as a separate column.\n"
        + ft0_note
        + effort_sentences(joint_rows)
    )
    gnn_caption = (
        "Traditional-pipeline OCR performance when \\emph{only the layout GNN} is\n"
        "fine-tuned; the recognition model is held at its base checkpoint at every\n"
        "fine-tuning depth. Columns follow Table~\\ref{tab:traditional_pipeline}: for each\n"
        "metric, the first column reports performance without layout post-correction and\n"
        "the second with layout post-correction. Metric values are followed by their 95\\%\n"
        "confidence intervals in brackets. Lower is better for CER and TextEdit.\n"
        "Because the recognition model is never fine-tuned, the two\n"
        "\\textbf{With Layout Post-correction} columns are constant by construction:\n"
        "human-corrected layout is fed through the same base checkpoint at every depth, so\n"
        "those rows repeat one measurement and should be read as a reference line rather\n"
        "than a trend; their confidence intervals differ only in the fourth decimal because\n"
        "the bootstrap is seeded per method. GT layout time is omitted as a separate\n"
        "column.\n"
        + ft0_note
        + effort_sentences(gnn_rows)
    )
    ocr_caption = (
        "Traditional-pipeline OCR performance when \\emph{only the recognition model} is\n"
        "fine-tuned; the layout GNN is held at its pretrained checkpoint, so the predicted\n"
        "held-out layout is identical at every fine-tuning depth. Columns follow\n"
        "Table~\\ref{tab:traditional_pipeline}: for each metric, the first column reports\n"
        "performance without layout post-correction and the second with layout\n"
        "post-correction. Metric values are followed by their 95\\% confidence intervals in\n"
        "brackets. Lower is better for CER and TextEdit. GT layout time is omitted as a\n"
        "separate column.\n" + ft0_note + effort_sentences(ocr_rows)
    )

    def header(*names: str) -> str:
        lines = ["% Generated by experiments/downstream_ocr/scripts/make_ablation_tables.py",
                 "% Sources:"]
        lines += [f"%   {n:9s}: {LOGS / RUNS[n]}" for n in names]
        lines += ["% Canonical GNN recipe (deleted-node supervision disabled);",
                  "% see experiments/downstream_ocr/GNN_SUPERVISION_FINDINGS.md.",
                  "% Requires \\usepackage{multirow,booktabs,graphicx}.", "", ""]
        return "\n".join(lines)

    output_dir.mkdir(parents=True, exist_ok=True)
    joint_path = output_dir / "joint_results.tex"
    joint_path.write_text(
        header("joint")
        + table(joint_rows, caption=joint_caption, label="tab:traditional_pipeline"),
        encoding="utf-8",
    )
    ablation_path = output_dir / "ablation_results.tex"
    ablation_path.write_text(
        header("gnn_only", "ocr_only")
        + table(gnn_rows, caption=gnn_caption, label="tab:traditional_pipeline_gnn_only")
        + "\n\n"
        + table(ocr_rows, caption=ocr_caption, label="tab:traditional_pipeline_ocr_only"),
        encoding="utf-8",
    )
    print(f"wrote {joint_path}")
    print(f"wrote {ablation_path}")


if __name__ == "__main__":
    main()
