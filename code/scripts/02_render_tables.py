"""Step 2: render TAT-QA tables to images + save EXACT cell boxes (no OCR needed).

Run (quick test, 50 docs):   python scripts/02_render_tables.py --split train --max_docs 50
Run (everything):            python scripts/02_render_tables.py --split train --max_docs 0
Repeat with --split dev and --split test.

Outputs in data/rendered/<split>/:
  <uid>.png   table image
  <uid>.json  cells (row, col, text, normalized box), questions, paragraphs
Also writes data/rendered/preview_boxes.png so you can check boxes visually.
"""
import argparse, json, os
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k):
        return x

FILES = {"train": "tatqa_dataset_train.json",
         "dev": "tatqa_dataset_dev.json",
         "test": "tatqa_dataset_test_gold.json"}
FONT_SIZE, PAD_X, PAD_Y, MAX_COL_W, MARGIN = 18, 10, 6, 360, 12
LINE_H = FONT_SIZE + 4


def get_font(size):
    for name in ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for w in text.split(" "):
        t = (cur + " " + w).strip()
        if cur and draw.textlength(t, font=font) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    return lines


def render_table(table, font):
    n_rows = len(table)
    n_cols = max(len(r) for r in table)
    # collapse newlines/tabs/multiple spaces: some TAT-QA cells contain "\n"
    grid = [[" ".join(str(r[c]).split()) if c < len(r) else "" for c in range(n_cols)]
            for r in table]

    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    wrapped = [[wrap(probe, grid[r][c], font, MAX_COL_W) for c in range(n_cols)]
               for r in range(n_rows)]
    col_w = [int(max(max(probe.textlength(l, font=font) for l in wrapped[r][c])
                     for r in range(n_rows))) + 2 * PAD_X for c in range(n_cols)]
    row_h = [max(len(wrapped[r][c]) for c in range(n_cols)) * LINE_H + 2 * PAD_Y
             for r in range(n_rows)]

    W, H = sum(col_w) + 2 * MARGIN, sum(row_h) + 2 * MARGIN
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    cells, y = [], MARGIN
    for r in range(n_rows):
        x = MARGIN
        for c in range(n_cols):
            x0, y0, x1, y1 = x, y, x + col_w[c], y + row_h[r]
            d.rectangle([x0, y0, x1, y1], outline=(200, 200, 200))  # light grid
            for i, line in enumerate(wrapped[r][c]):
                d.text((x0 + PAD_X, y0 + PAD_Y + i * LINE_H), line, fill="black", font=font)
            cells.append({
                "id": len(cells), "row": r, "col": c, "text": grid[r][c],
                "empty": grid[r][c].strip() == "",
                "box": [round(x0 / W, 5), round(y0 / H, 5), round(x1 / W, 5), round(y1 / H, 5)],
            })
            x = x1
        y += row_h[r]
    return img, cells, (W, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=FILES)
    ap.add_argument("--max_docs", type=int, default=50, help="0 = all")
    a = ap.parse_args()

    data = json.load(open(os.path.join("data", FILES[a.split])))
    types = Counter(q["answer_type"] for d in data for q in d["questions"])
    total = sum(types.values())
    print(f"[{a.split}] answer types over ALL {total} questions:")
    for k, v in types.most_common():
        print(f"   {k:12s} {v:6d}  ({100 * v / total:.1f}%)")

    if a.max_docs:
        data = data[:a.max_docs]
    out = os.path.join("data", "rendered", a.split)
    os.makedirs(out, exist_ok=True)
    font = get_font(FONT_SIZE)

    n_cells = []
    for i, doc in enumerate(tqdm(data, desc="rendering")):
        uid = doc["table"]["uid"]
        img, cells, (W, H) = render_table(doc["table"]["table"], font)
        img.save(os.path.join(out, f"{uid}.png"))
        n_cells.append(len(cells))
        meta = {
            "uid": uid, "width": W, "height": H, "cells": cells,
            "paragraphs": [p["text"] for p in doc.get("paragraphs", [])],
            "questions": [{k: q.get(k) for k in
                           ["uid", "question", "answer", "answer_type", "scale", "derivation"]}
                          for q in doc["questions"]],
        }
        json.dump(meta, open(os.path.join(out, f"{uid}.json"), "w"))

        if i == 0:  # preview with boxes drawn on top
            pv = img.copy()
            pd = ImageDraw.Draw(pv)
            for c in cells:
                b = c["box"]
                pd.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline="red", width=2)
            pv.save(os.path.join("data", "rendered", "preview_boxes.png"))

    avg = sum(n_cells) / len(n_cells)
    print(f"\nRendered {len(n_cells)} tables -> {out}")
    print(f"Cells per table: avg {avg:.1f}, min {min(n_cells)}, max {max(n_cells)}")
    print("Preview: data/rendered/preview_boxes.png")


if __name__ == "__main__":
    main()
