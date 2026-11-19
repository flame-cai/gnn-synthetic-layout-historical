"""Experiment D crop figure: per crop cell, the evaluation page's line polygon over the map it was
cut on, and the OCR crop the reader saw (``ocr_prepared_pages/.../test/word_*.png``).

    python experiments/downstream_ocr/scripts/expd_crop_figure.py app/tests/logs/expD/<run>
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELLS = ["crop_real_heatmap", "crop_real_label", "crop_missed_ink_heatmap", "crop_missed_ink_label"]


def polygon(xml_path: Path) -> list[tuple[int, int]]:
    """The (last) TextLine's Coords polygon, image px."""
    out = []
    for line in ET.parse(xml_path).getroot().iter():
        if line.tag.endswith("TextLine"):
            for child in line:
                if child.tag.endswith("Coords"):
                    out = [tuple(int(v) for v in p.split(",")) for p in child.get("points", "").split()]
    return out


def main(run: Path) -> Path:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    page = manifest["eval_page"]
    rows = {}
    for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["kind"] == "crop" and r["decoder"] == "greedy":
            rows[r["cell"]] = r
    panels = []
    x0, y0, x1, y1 = 240, 190, 400, 290  # image px window around the toy line
    scale = 4
    noto = Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf")  # readings are Devanagari
    font = ImageFont.truetype(str(noto), 14) if noto.exists() else ImageFont.load_default()
    for cell in CELLS:
        cell_dir = run / "cells" / cell / "manuscript"
        if not cell_dir.exists():
            continue
        image = Image.open(cell_dir / "images_resized" / f"{page}.jpg").convert("RGB") if (cell_dir / "images_resized" / f"{page}.jpg").exists() else None
        heat = Image.open(cell_dir / "heatmaps" / f"{page}.jpg").convert("L").resize(image.size if image else (1640, 664))
        base = Image.blend(image, Image.merge("RGB", (heat, Image.new("L", heat.size), Image.new("L", heat.size))), 0.45) if image else heat.convert("RGB")
        view = base.crop((x0, y0, x1, y1)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.NEAREST)
        draw = ImageDraw.Draw(view)
        poly = polygon(cell_dir / "layout_analysis_output" / "page-xml-format" / f"{page}.xml")
        if poly:
            draw.line([((x - x0) * scale, (y - y0) * scale) for x, y in poly + poly[:1]], fill=(0, 255, 0), width=2)
        crops = sorted((run / "cells" / cell / "ocr_prepared_pages").glob(f"{page}/finetune_dataset/test/word_*.png"))
        crop = Image.open(crops[0]).convert("RGB") if crops else Image.new("RGB", (10, 10))
        crop = crop.resize((crop.width * 3, crop.height * 3), Image.NEAREST)
        r = rows.get(cell, {})
        label = f"{cell}: read {' | '.join(r.get('text', []))!r}  Page CER {r.get('page_cer', float('nan')):.3f}"
        panel = Image.new("RGB", (max(view.width, crop.width) + 20, view.height + crop.height + 50), "white")
        ImageDraw.Draw(panel).text((10, 5), label, fill="black", font=font)
        panel.paste(view, (10, 25))
        panel.paste(crop, (10, 35 + view.height))
        panels.append(panel)
    width = max(p.width for p in panels)
    sheet = Image.new("RGB", (width, sum(p.height for p in panels)), "white")
    y = 0
    for p in panels:
        sheet.paste(p, (0, y))
        y += p.height
    out = run / "crop_cells.png"
    sheet.save(out)
    return out


if __name__ == "__main__":
    print(main(Path(sys.argv[1]).resolve()))
