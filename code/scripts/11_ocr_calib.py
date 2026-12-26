"""OCR calibration on the rendered tables (CPU, ~5 min for 12 tables).

Question: if we replace gold cell text with real OCR output, how much text
survives? This calibrates the synthetic corruption levels and tells us whether
a "realistic OCR" experiment is meaningful at all.

  apt-get -qq install -y tesseract-ocr
  pip install -q pytesseract rapidfuzz
  python scripts/11_ocr_calib.py --split dev --max_docs 12

Outputs data/ocr_calib.json + a per-level table:
  token_recall  fraction of gold cell tokens still present (order-insensitive)
  cer           1 - character similarity of the concatenated table text
  sec           OCR wall time per table
"""
import argparse, difflib, io, json, os, re, time
from collections import Counter

from PIL import Image, ImageFilter

LEVELS = [
    # name       scale  jpeg_quality  blur
    ("clean",     1.00,  95,           0.0),
    ("mild",      0.70,  75,           0.0),
    ("moderate",  0.50,  55,           0.4),
    ("severe",    0.35,  35,           0.8),
]


def norm_text(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def norm_tokens(s):
    return [t for t in (re.sub(r"[^a-z0-9.]", "", w.lower()) for w in s.split()) if t]


def degrade(img, scale, quality, blur):
    if scale != 1.0:
        w, h = img.size
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def cer(gold, pred):
    a, b = norm_text(gold), norm_text(pred)
    if not a:
        return 1.0
    if not b:
        return 1.0
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b) / len(a)
    except ImportError:
        return 1.0 - difflib.SequenceMatcher(None, a, b).ratio()


def token_recall(gold, pred):
    g, p = Counter(norm_tokens(gold)), Counter(norm_tokens(pred))
    if not g:
        return 1.0
    return sum((g & p).values()) / sum(g.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max_docs", type=int, default=12)
    ap.add_argument("--out", default="data/ocr_calib.json")
    a = ap.parse_args()

    import pytesseract
    print("tesseract:", pytesseract.get_tesseract_version(), flush=True)

    metas = []
    for f in sorted(__import__("glob").glob(f"data/rendered/{a.split}/*.json")):
        m = json.load(open(f))
        if os.path.isfile(f"data/rendered/{a.split}/{m['uid']}.png"):
            metas.append(m)
        if len(metas) >= a.max_docs:
            break
    if not metas:
        raise SystemExit("no rendered tables found; run 02_render_tables.py first")

    rows = []
    for m in metas:
        uid = m["uid"]
        gold = " ".join(c["text"] for c in m["cells"])
        img = Image.open(f"data/rendered/{a.split}/{uid}.png").convert("RGB")
        for name, scale, q, blur in LEVELS:
            im = degrade(img, scale, q, blur)
            t0 = time.time()
            txt = pytesseract.image_to_string(im, config="--psm 3")
            sec = time.time() - t0
            r = dict(uid=uid, level=name, scale=scale, jpeg=q, blur=blur,
                     token_recall=round(token_recall(gold, txt), 4),
                     cer=round(cer(gold, txt), 4), sec=round(sec, 3),
                     ocr_chars=len(txt))
            rows.append(r)
            print(f"{uid:12s} {name:8s} recall {r['token_recall']:.3f} "
                  f"cer {r['cer']:.3f} {sec:.2f}s", flush=True)

    print("\n=== mean by level ===")
    summary = {}
    for name, *_ in LEVELS:
        rs = [r for r in rows if r["level"] == name]
        rec = sum(r["token_recall"] for r in rs) / len(rs)
        ce = sum(r["cer"] for r in rs) / len(rs)
        sec = sum(r["sec"] for r in rs) / len(rs)
        summary[name] = dict(token_recall=round(rec, 4), cer=round(ce, 4),
                             sec=round(sec, 3), n=len(rs))
        print(f"{name:8s} token_recall {rec:.3f}  cer {ce:.3f}  {sec:.2f}s/table")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(split=a.split, levels=LEVELS, summary=summary, rows=rows),
              open(a.out, "w"), indent=1)
    print("saved:", a.out)


if __name__ == "__main__":
    main()
