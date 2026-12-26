"""Phase E — parse TAT-DQA pages into a TAT-QA-style cache + page layout graphs.

CPU only. Two modes:
  clean : provided word text, page rendered from the PDF at 200 dpi
  --ocr : render each page from the PDF (PyMuPDF, 200 dpi), run Tesseract once,
          align OCR tokens to the provided word boxes using geometry + order
          only (per block, visual-line y-bands, left-to-right x order; clean
          word text is never used to pick tokens), replacing word text while
          keeping the provided word boxes as the layout. Pages with achieved
          OCR CER > 0.50 are dropped and counted (whole document is dropped if
          any of its pages is dropped). No synthetic noise.

It also runs the pre-registered TAT-DQA pipeline gate (PRE_REGISTRATION.md §6)
and writes a small JSON report:
  1. >= 95% of questions have every block_mapping block resolved
  2. >= 90% of span/multi-span answer strings appear in the parsed evidence
  3. >= 90% of table lines split into >= 2 cells

Examples (Kaggle, data attached as a dataset):
  python scripts/12_parse_tatdqa.py --split dev  --max_pages 50 \
      --out_root data/tatdqa --gate_out results/tatdqa_gate_dev50.json
  python scripts/12_parse_tatdqa.py --split dev  --ocr --max_pages 50 \
      --out_root data/tatdqa --gate_out results/tatdqa_ocr_gate_dev50.json
  # full cache for training (Cell 3/4 of the training notebooks)
  python scripts/12_parse_tatdqa.py --split train --out_root data/tatdqa
  python scripts/12_parse_tatdqa.py --split train --ocr --out_root data/tatdqa

Source discovery: pass --qa and --docs (zip or extracted dir), or let it find
tatdqa_dataset_<split>.json and tatdqa_docs_<split>.zip under /kaggle/input
or ./data/tatdqa_src.
"""
import argparse, difflib, glob, json, math, os, re, statistics, sys, zipfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CUR = {"$", "€", "£", "¥"}
NUMISH = re.compile(r"[-+(]?[\d.,]+[)%]?$")
NUM_TOKEN = re.compile(r"[-+(]?[\d.,]+[)%]?$")
REL = {"RIGHT": 0, "DOWN": 1, "LEFT": 2, "UP": 3, "HEADER_SPAN": 4}
ANGLE = {0: 0.0, 1: 90.0, 2: 180.0, 3: 270.0}
DELTA, DMAX, EPS = 15.0, 0.5, 0.005

CTX_PREFIX = "Page:\n"               # must stay identical in 13_train_page.py


# ------------------------------------------------------------------ source
def find_qa(split):
    for root in ["/kaggle/input", "data/tatdqa_src", "data", "."]:
        if not os.path.isdir(root):
            continue
        hits = [p for p in sorted(glob.glob(os.path.join(root, "**", f"tatdqa_dataset_{split}.json"),
                                           recursive=True))]
        if hits:
            return hits[0]
    return None


def find_docs(split, qa_list):
    """Return ('zip', path) or ('dir', path) with per-document JSONs/PDFs/PNGs."""
    first_uid = (qa_list[0].get("doc") or qa_list[0].get("table"))["uid"]
    for root in ["/kaggle/input", "data/tatdqa_src", "data", "."]:
        if not os.path.isdir(root):
            continue
        zips = sorted(glob.glob(os.path.join(root, "**", f"tatdqa_docs_{split}.zip"), recursive=True))
        if zips:
            return "zip", zips[0]
        for d in sorted(glob.glob(os.path.join(root, "**", f"tatdqa_docs_{split}"), recursive=True)):
            if os.path.isdir(d):
                return "dir", d
        hits = sorted(glob.glob(os.path.join(root, "**", f"{first_uid}.json"), recursive=True))
        if hits:
            return "dir", os.path.dirname(hits[0])
    return None, None


class DocSource:
    def __init__(self, path, kind):
        self.kind = kind
        self.path = path
        self.zf = None
        self.jsons, self.pdfs, self.pngs = {}, {}, {}
        if kind == "zip":
            self.zf = zipfile.ZipFile(path)
            for n in self.zf.namelist():
                base = n.rsplit("/", 1)[-1]
                if base.endswith(".json"):
                    self.jsons[base[:-5]] = n
                elif base.endswith(".pdf"):
                    self.pdfs[base[:-4]] = n
                elif base.endswith(".png"):
                    m = re.match(r"(.+)_(\d+)\.png$", base)
                    if m:
                        self.pngs.setdefault(m.group(1), {})[int(m.group(2))] = n
        else:
            for root, _, files in os.walk(path):
                for f in files:
                    p = os.path.join(root, f)
                    if f.endswith(".json"):
                        self.jsons[f[:-5]] = p
                    elif f.endswith(".pdf"):
                        self.pdfs[f[:-4]] = p
                    elif f.endswith(".png"):
                        m = re.match(r"(.+)_(\d+)\.png$", f)
                        if m:
                            self.pngs.setdefault(m.group(1), {})[int(m.group(2))] = p

    def has(self, uid):
        return uid in self.jsons

    def read(self, mapping, key):
        p = mapping.get(key)
        if p is None:
            return None
        if self.zf is not None:
            return self.zf.read(p)
        with open(p, "rb") as f:
            return f.read()


# ------------------------------------------------------------------ geometry
def centroid(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def adiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def edge_attr(boxes, i, j):
    ci, cj = centroid(boxes[i]), centroid(boxes[j])
    wi, hi = boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]
    wj, hj = boxes[j][2] - boxes[j][0], boxes[j][3] - boxes[j][1]
    dx, dy = cj[0] - ci[0], cj[1] - ci[1]
    aligned = 1.0 if (abs(dx) < EPS or abs(dy) < EPS) else 0.0
    return [round(v, 5) for v in (dx, dy, wj / max(wi, 1e-9), hj / max(hi, 1e-9),
                                  math.hypot(dx, dy), aligned)]


def build_page_graph(nodes, W, H):
    """Directional layout graph over table-cell + paragraph-block nodes.

    Reuses the TAT-QA graph rules (03_build_graph.py): four ray-casting cones
    (RIGHT/DOWN/LEFT/UP) over all page nodes, HEADER_SPAN only between table
    cells so paragraphs never act as headers.
    """
    boxes = [n["box"] for n in nodes]
    kinds = [n["kind"] for n in nodes]
    N = len(boxes)
    cs = [centroid(b) for b in boxes]
    edges = []
    for i in range(N):
        best = {r: (None, 1e9) for r in ANGLE}
        for j in range(N):
            if i == j:
                continue
            dx, dy = cs[j][0] - cs[i][0], cs[j][1] - cs[i][1]
            dist = math.hypot(dx, dy)
            if dist > DMAX:
                continue
            ang = math.degrees(math.atan2(dy * H, dx * W)) % 360
            y_ov = min(boxes[i][3], boxes[j][3]) - max(boxes[i][1], boxes[j][1]) > 0
            x_ov = min(boxes[i][2], boxes[j][2]) - max(boxes[i][0], boxes[j][0]) > 0
            for r, a0 in ANGLE.items():
                ok = y_ov if r in (0, 2) else x_ov
                if ok and adiff(ang, a0) <= DELTA and dist < best[r][1]:
                    best[r] = (j, dist)
        edges += [(i, j, r) for r, (j, _) in best.items() if j is not None]
    # HEADER_SPAN only between table cells
    cell_idx = [i for i in range(N) if kinds[i] == "cell"]
    for i in cell_idx:
        bi = boxes[i]
        below = [j for j in cell_idx if j != i and boxes[j][1] >= bi[3] - 1e-6
                 and bi[0] <= boxes[j][0] + 1e-6 and bi[2] >= boxes[j][2] - 1e-6]
        if len(below) < 2:
            continue
        top = min(boxes[j][1] for j in below)
        band = [j for j in below if boxes[j][1] <= top + 1e-6]
        xs = sorted(cs[j][0] for j in band)
        if len(band) >= 2 and xs[-1] - xs[0] > EPS:
            edges += [(i, j, REL["HEADER_SPAN"]) for j in band]
    edge_index = [[e[0] for e in edges], [e[1] for e in edges]]
    edge_type = [e[2] for e in edges]
    attrs = [edge_attr(boxes, e[0], e[1]) for e in edges]
    return {"edge_index": edge_index, "edge_type": edge_type, "edge_attr": attrs}


# ------------------------------------------------------------------ text / cells
def _union(bs):
    return [min(b[0] for b in bs), min(b[1] for b in bs),
            max(b[2] for b in bs), max(b[3] for b in bs)]


def split_cells(words, boxes):
    """Split one page line block into cells from word boxes.

    Boundary = gap > 1.5 * median word height, plus a forced boundary before a
    currency group after non-normal spacing; currency prefixes are merged with
    the following numeric token and trailing %/percent with the previous token.
    Returns list of {"text","box","n_words"} (empty if < 2 words).
    """
    n = len(words)
    if n == 0 or len(boxes) != n:
        return []
    hs = [max(1.0, float(b[3] - b[1])) for b in boxes]
    h = statistics.median(hs)
    thr = 1.5 * h
    groups = []          # list of (tokens, boxes, starts_with_currency)
    i = 0
    while i < n:
        toks, bs = [words[i]], [boxes[i]]
        if words[i] in CUR and i + 1 < n and (NUMISH.match(words[i + 1]) or
                                              any(ch.isdigit() for ch in words[i + 1])):
            i += 1
            toks.append(words[i]); bs.append(boxes[i])
            while i + 1 < n and words[i + 1] in ("%", "percent", ")"):
                i += 1; toks.append(words[i]); bs.append(boxes[i])
        elif i + 1 < n and words[i + 1] in ("%", "percent", ")"):
            while i + 1 < n and words[i + 1] in ("%", "percent", ")"):
                i += 1; toks.append(words[i]); bs.append(boxes[i])
        groups.append((toks, bs, toks[0] in CUR))
        i += 1
    cells = []
    cur = []
    for g in groups:
        if cur:
            prev_box = cur[-1][1][-1]
            next_box = g[1][0]
            gap = next_box[0] - prev_box[2]
            if gap > thr or (g[2] and gap > 0.6 * h):
                cells.append(cur); cur = []
        cur.append(g)
    if cur:
        cells.append(cur)
    out = []
    for cell in cells:
        words_in = [w for g in cell for w in g[0]]
        boxes_in = [b for g in cell for b in g[1]]
        out.append({"text": " ".join(words_in), "box": _union(boxes_in),
                    "n_words": len(words_in)})
    return out


def normalize_answer_text(s):
    return re.sub(r"[^a-z0-9.%\-]", "", str(s).lower())


def _norm_ocr(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _tokens_ocr(s):
    return [t for t in re.sub(r"[^a-z0-9.]", " ", str(s).lower()).split() if t]


# ------------------------------------------------------------------ OCR
def render_pdf_pages(pdf_bytes, n_pages, dpi):
    import fitz
    from PIL import Image
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if len(doc) < n_pages:
        raise ValueError(f"PDF has {len(doc)} pages, expected {n_pages}")
    imgs = []
    for i in range(n_pages):
        pix = doc[i].get_pixmap(dpi=dpi)
        imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    doc.close()
    return imgs


def load_fallback_pngs(src, uid, n_pages):
    from PIL import Image
    import io
    imgs = []
    for pi in range(1, n_pages + 1):
        raw = src.zf.read(src.pngs[uid][pi]) if src.zf is not None else open(src.pngs[uid][pi], "rb").read()
        imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return imgs


def _bbox_dist(box, x, y):
    dx = max(box[0] - x, 0.0, x - box[2])
    dy = max(box[1] - y, 0.0, y - box[3])
    return dx * dx + dy * dy


def _assign_tokens_to_blocks(block_boxes, toks):
    """Assign each OCR token to one block using token centre / block boxes only.

    Returns one list of (token_index, text, box) per block, in Tesseract order.
    """
    bbs = []
    for boxes in block_boxes:
        if boxes:
            bbs.append([min(b[0] for b in boxes), min(b[1] for b in boxes),
                        max(b[2] for b in boxes), max(b[3] for b in boxes)])
        else:
            bbs.append(None)
    out = [[] for _ in block_boxes]
    for ti, (txt, tb) in enumerate(toks):
        cx = (tb[0] + tb[2]) / 2.0
        cy = (tb[1] + tb[3]) / 2.0
        hits = [bi for bi, bb in enumerate(bbs)
                if bb is not None and bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]]
        if len(hits) == 1:
            bi = hits[0]
        else:
            cand = hits if hits else [bi for bi, bb in enumerate(bbs) if bb is not None]
            if not cand:
                continue
            # Prefer the block whose own words are closest (not just its bbox).
            def nearest_word(bi):
                return min(_bbox_dist(b, cx, cy) for b in block_boxes[bi])
            bi = min(cand, key=nearest_word)
        out[bi].append((ti, txt, tb))
    return out


def _bands_of_block(clean_boxes, btoks, y_frac=0.35):
    """Split one block's clean words + OCR tokens into visual line bands.

    Uses only box y-centres; returns (clean [(idx, box)], OCR [(idx, text, box)])
    lists sorted left-to-right inside each band.
    """
    boxes = list(clean_boxes) + [tb for _, _, tb in btoks]
    if not boxes:
        return []
    hmed = statistics.median([max(1.0, b[3] - b[1]) for b in boxes])
    tol = max(2.0, y_frac * hmed)
    pts = [((b[1] + b[3]) / 2.0, 0, i) for i, b in enumerate(clean_boxes)]
    pts += [((tb[1] + tb[3]) / 2.0, 1, ti) for ti, _, tb in btoks]
    pts.sort(key=lambda p: (p[0], p[1], p[2]))
    bands, cur, prev = [], [], None
    for p in pts:
        if prev is not None and p[0] - prev > tol:
            bands.append(cur)
            cur = []
        cur.append(p)
        prev = p[0]
    if cur:
        bands.append(cur)
    oc_map = {ti: (txt, tb) for ti, txt, tb in btoks}
    out = []
    for band in bands:
        cl = sorted([(i, clean_boxes[i]) for _, k, i in band if k == 0],
                    key=lambda t: ((t[1][0] + t[1][2]) / 2.0, t[0]))
        oc = sorted([(ti, oc_map[ti][0], oc_map[ti][1]) for _, k, ti in band if k == 1],
                    key=lambda t: ((t[2][0] + t[2][2]) / 2.0, t[0]))
        if cl or oc:
            out.append((cl, oc))
    return out


def _align_band(cl, oc):
    """Monotonic one-to-one text assignment inside one visual band.

    Equal counts -> left-to-right zip (robust to the horizontal drift between
    the provided PDF boxes and Tesseract's tight glyph boxes). Unequal counts ->
    weighted LCS using only relative x positions; unmatched words become "".
    """
    if not cl:
        return {}
    if not oc:
        return {i: "" for i, _ in cl}
    n, m = len(cl), len(oc)
    if n == m:
        return {cl[k][0]: oc[k][1] for k in range(n)}
    allx = ([b[0] for _, b in cl] + [b[2] for _, b in cl] +
            [tb[0] for _, _, tb in oc] + [tb[2] for _, _, tb in oc])
    x0, x1 = min(allx), max(allx)
    span = max(1e-6, x1 - x0)
    rc = [((b[0] + b[2]) / 2.0 - x0) / span for _, b in cl]
    ro = [((tb[0] + tb[2]) / 2.0 - x0) / span for _, _, tb in oc]
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, back = dp[i - 1][j], 1          # skip this clean word
            if dp[i][j - 1] > best:
                best, back = dp[i][j - 1], 2      # skip this OCR token
            score = dp[i - 1][j - 1] + 1.0 + 0.05 * max(0.0, 1.0 - abs(rc[i - 1] - ro[j - 1]))
            if score > best:
                best, back = score, 3             # match
            dp[i][j], bt[i][j] = best, back
    res = {}
    i, j = n, m
    while i > 0 and j > 0:
        b = bt[i][j]
        if b == 3:
            res[cl[i - 1][0]] = oc[j - 1][1]
            i -= 1
            j -= 1
        elif b == 1:
            res[cl[i - 1][0]] = ""
            i -= 1
        else:
            j -= 1
    while i > 0:
        res[cl[i - 1][0]] = ""
        i -= 1
    return res


def _align_block_words(clean_boxes, btoks):
    """Align one block's clean word boxes to its OCR tokens; returns texts in input order."""
    res = {}
    for cl, oc in _bands_of_block(clean_boxes, btoks):
        res.update(_align_band(cl, oc))
    return [res.get(i, "") for i in range(len(clean_boxes))]


def ocr_page(img, blocks):
    """Return (per-block OCR word texts aligned to provided word boxes, raw OCR text)."""
    import pytesseract
    from pytesseract import Output
    data = pytesseract.image_to_data(img, output_type=Output.DICT, config="--psm 3")
    toks = []
    for k, txt in enumerate(data.get("text", [])):
        t = (txt or "").strip()
        if not t:
            continue
        x, y, w, h = data["left"][k], data["top"][k], data["width"][k], data["height"][k]
        if w <= 0 or h <= 0:
            continue
        toks.append((t, [float(x), float(y), float(x + w), float(y + h)]))
    raw_text = " ".join(t for t, _ in toks)
    block_boxes = [list(b["words"]["bbox_list"]) for b in blocks]
    per_block = _assign_tokens_to_blocks(block_boxes, toks)
    out_blocks = [_align_block_words(boxes, btoks)
                  for boxes, btoks in zip(block_boxes, per_block)]
    return out_blocks, raw_text


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["train", "dev"])
    ap.add_argument("--ocr", action="store_true", help="replace word text with real Tesseract OCR text")
    ap.add_argument("--max_pages", type=int, default=0, help="only the first N pages of docs (0 = all)")
    ap.add_argument("--qa", default="", help="path to tatdqa_dataset_<split>.json")
    ap.add_argument("--docs", default="", help="path to tatdqa_docs_<split>.zip or extracted dir")
    ap.add_argument("--out_root", default="data/tatdqa")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--gate_out", default="")
    ap.add_argument("--skip_images", action="store_true",
                    help="debug/parser-only: no page rendering or PNG output (do not use for training)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    qa_path = a.qa or find_qa(a.split)
    if not qa_path or not os.path.isfile(qa_path):
        sys.exit("ERROR: TAT-DQA QA json not found. Attach the tatdqa-data dataset or pass --qa.")
    qa = json.load(open(qa_path))
    if a.docs:
        kind = "zip" if a.docs.endswith(".zip") else "dir"
        src = DocSource(a.docs, kind)
    else:
        kind, dpath = find_docs(a.split, qa)
        if not dpath:
            sys.exit("ERROR: TAT-DQA docs not found. Attach tatdqa_docs_<split>.zip or pass --docs.")
        src = DocSource(dpath, kind)
    print(f"source: qa={qa_path}  docs={src.path} ({src.kind})  split={a.split}  ocr={a.ocr}", flush=True)
    if not a.skip_images:
        try:
            import PIL  # noqa
            if not a.ocr:
                import fitz  # noqa
        except Exception as e:
            sys.exit(f"ERROR: missing image dependency ({e}). pip install pymupdf pillow; "
                     f"for --ocr also pytesseract + apt-get install tesseract-ocr")
    if a.ocr:
        try:
            import pytesseract  # noqa
            import fitz  # noqa
        except Exception as e:
            sys.exit(f"ERROR: --ocr needs pymupdf and pytesseract+tesseract ({e})")

    suffix = "_ocr" if a.ocr else ""
    rendered_dir = os.path.join(a.out_root, f"rendered{suffix}", a.split)
    graph_dir = os.path.join(a.out_root, f"graphs{suffix}")
    os.makedirs(rendered_dir, exist_ok=True)
    os.makedirs(graph_dir, exist_ok=True)
    graph_path = os.path.join(graph_dir, f"{a.split}.jsonl")
    gate_path = a.gate_out or os.path.join(
        "results", f"tatdqa{'_ocr' if a.ocr else ''}_gate_{a.split}"
                   f"{'_' + str(a.max_pages) + 'p' if a.max_pages else ''}.json")
    ocr_log_path = os.path.join(os.path.dirname(gate_path) or ".",
                                f"tatdqa_ocr_pages_{a.split}.jsonl")
    ocr_page_records = []

    # page-bounded selection (for the 50-page pipeline gate)
    selected = []
    pages_acc = 0
    for one in qa:
        uid = (one.get("doc") or one.get("table"))["uid"]
        if not src.has(uid):
            continue
        raw = src.read(src.jsons, uid)
        try:
            dj = json.loads(raw)
        except Exception:
            continue
        npages = len(dj.get("pages", []))
        if a.max_pages and pages_acc + npages > a.max_pages:
            break
        selected.append((one, uid, dj))
        pages_acc += npages
        if a.max_pages and pages_acc >= a.max_pages:
            break
    print(f"selected {len(selected)} docs / {pages_acc} pages", flush=True)

    # gate counters
    q_total = q_resolved = 0
    ev_strings_total = ev_strings_found = 0
    cand_lines = split_ok = 0
    num3_lines = num3_split = 0
    ocr_stats = dict(pages=0, pages_dropped=0, docs_dropped=0, cer=[], raw_cer=[], token_recall=[])
    images_failed = 0
    written_docs = written_pages = 0
    g_out = open(graph_path, "w")

    for di, (one, uid, dj) in enumerate(selected):
        pages = dj.get("pages", [])
        if not pages:
            continue
        page_imgs = []
        image_error = None
        if not a.skip_images:
            pdf_raw = src.read(src.pdfs, uid)
            try:
                if pdf_raw is not None:
                    page_imgs = render_pdf_pages(pdf_raw, len(pages), a.dpi)
                elif uid in src.pngs:
                    page_imgs = load_fallback_pngs(src, uid, len(pages))
                    image_error = "no PDF; using provided PNG images"
                else:
                    raise ValueError("no PDF/PNG for document")
            except Exception as e:
                image_error = str(e)
                try:
                    if uid in src.pngs:
                        page_imgs = load_fallback_pngs(src, uid, len(pages))
                        image_error = f"pdf render failed ({e}); using provided PNGs"
                except Exception as e2:
                    image_error = f"pdf render failed ({e}); png fallback failed ({e2})"
                print(f"WARN {uid}: {image_error}; using page bbox canvas", flush=True)
        if not a.skip_images and any(im is None for im in page_imgs):
            print(f"WARN {uid}: no page image for "
                  f"{sum(im is None for im in page_imgs)} page(s); doc skipped for both models",
                  flush=True)
            images_failed += 1
            continue
        if not page_imgs or a.skip_images:
            # page canvas in page-bbox units; used only for mapping boxes
            page_imgs = [None] * len(pages)

        # composite page layout
        dims = []
        for pi, pg in enumerate(pages):
            bb = pg.get("bbox", [0, 0, 1000, 1000])
            pw = float(bb[2] - bb[0]); ph = float(bb[3] - bb[1])
            if page_imgs[pi] is not None:
                iw, ih = page_imgs[pi].size
            else:
                iw, ih = max(1.0, pw), max(1.0, ph)
            dims.append((iw, ih, bb, pw, ph))
        Wc = int(max(d[0] for d in dims))
        Hc = int(sum(d[1] for d in dims))
        offsets = []
        y = 0
        for d in dims:
            offsets.append(y); y += d[1]

        if not a.skip_images:
            from PIL import Image
            canvas = Image.new("RGB", (Wc, Hc), "white")
            for pi, img in enumerate(page_imgs):
                if img is not None:
                    canvas.paste(img, (0, int(offsets[pi])))

        def to_comp(box, pi):
            iw, ih, bb, pw, ph = dims[pi]
            lx0 = (box[0] - bb[0]) / max(pw, 1e-9); lx1 = (box[2] - bb[0]) / max(pw, 1e-9)
            ly0 = (box[1] - bb[1]) / max(ph, 1e-9); ly1 = (box[3] - bb[1]) / max(ph, 1e-9)
            x0 = max(0.0, min(1.0, lx0)) * iw / Wc
            x1 = max(0.0, min(1.0, lx1)) * iw / Wc
            y0 = (max(0.0, min(1.0, ly0)) * ih + offsets[pi]) / Hc
            y1 = (max(0.0, min(1.0, ly1)) * ih + offsets[pi]) / Hc
            return [round(max(0.0, min(1.0, v)), 5) for v in (x0, y0, x1, y1)]

        # ---------------- OCR replacement per page
        page_ocr_words = None
        if a.ocr:
            occ_stats_ok = True
            page_ocr_words = []
            for pi, pg in enumerate(pages):
                blocks_pg = sorted(pg.get("blocks", []), key=lambda b: b.get("order", 0))
                if page_imgs[pi] is None:
                    sys.exit(f"ERROR: --ocr needs rendered pages but {uid} page {pi+1} failed")
                iw, ih, bb, pw, ph = dims[pi]
                sx, sy = iw / max(pw, 1e-9), ih / max(ph, 1e-9)
                blocks_scaled = []
                for b in blocks_pg:
                    wl = b["words"]["word_list"]; bl = b["words"]["bbox_list"]
                    bl_s = [[(x0 - bb[0]) * sx, (y0 - bb[1]) * sy,
                             (x2 - bb[0]) * sx, (y2 - bb[1]) * sy] for x0, y0, x2, y2 in bl]
                    blocks_scaled.append({"words": {"word_list": wl, "bbox_list": bl_s}})
                got_blocks, raw_ocr_text = ocr_page(page_imgs[pi], blocks_scaled)
                for b, got in zip(blocks_pg, got_blocks):
                    got = [g if any(ch.isalnum() for ch in g) else "" for g in got]
                    b["_ocr_words"] = got
                clean_words = [w for b in blocks_pg for w in b["words"]["word_list"]]
                ocr_words = [w for b in blocks_pg for w in b.get("_ocr_words", [])]
                clean_s, ocr_s = " ".join(clean_words), " ".join(ocr_words)
                a_n, b_n = _norm_ocr(clean_s), _norm_ocr(ocr_s)
                cer = 1.0 - difflib.SequenceMatcher(None, a_n, b_n).ratio() if a_n else 1.0
                r_n = _norm_ocr(raw_ocr_text)
                raw_cer = 1.0 - difflib.SequenceMatcher(None, a_n, r_n).ratio() if a_n else 1.0
                g_tok, p_tok = Counter(_tokens_ocr(clean_s)), Counter(_tokens_ocr(ocr_s))
                rec = sum((g_tok & p_tok).values()) / max(1, sum(g_tok.values()))
                dropped = cer > 0.50
                ocr_stats["pages"] += 1
                ocr_stats["cer"].append(cer); ocr_stats["raw_cer"].append(raw_cer)
                ocr_stats["token_recall"].append(rec)
                ocr_page_records.append({
                    "uid": uid, "page": pi + 1, "n_pages": len(pages),
                    "cer": round(cer, 4), "raw_cer": round(raw_cer, 4),
                    "token_recall": round(rec, 4),
                    "n_clean_tokens": sum(g_tok.values()),
                    "n_ocr_tokens": sum(p_tok.values()),
                    "dropped": bool(dropped),
                    "image_error": image_error,
                })
                if dropped:
                    occ_stats_ok = False
                    ocr_stats["pages_dropped"] += 1
                page_ocr_words.append({b["uuid"]: b.get("_ocr_words", []) for b in blocks_pg})
            if not occ_stats_ok:
                ocr_stats["docs_dropped"] += 1
                if not a.quiet:
                    print(f"[ocr] drop {uid}: page CER > 0.50 (doc dropped, counted)", flush=True)
                continue

        # ---------------- blocks -> nodes + serialization
        nodes, blocks_meta, blocks_by_uuid = [], [], {}
        text_parts = []
        cursor = 0
        for pi, pg in enumerate(pages):
            blocks_pg = sorted(pg.get("blocks", []), key=lambda b: b.get("order", 0))
            for b in blocks_pg:
                wl = list(b["words"]["word_list"]); bl = list(b["words"]["bbox_list"])
                if a.ocr:
                    wl = page_ocr_words[pi].get(b["uuid"], wl)
                orig_text = b.get("text", "")
                cells = split_cells(wl, bl) if len(wl) >= 2 and len(bl) == len(wl) else []
                # independent table-line candidate: at least one big gap
                is_cand = False
                if len(bl) == len(wl) and len(bl) >= 2:
                    hmed = statistics.median([max(1.0, bb[3] - bb[1]) for bb in bl])
                    gaps = [bl[i + 1][0] - bl[i][2] for i in range(len(bl) - 1)]
                    is_cand = bool(gaps) and max(gaps) > 1.5 * hmed
                nnum = sum(bool(NUM_TOKEN.match(str(w))) for w in wl)
                if is_cand:
                    cand_lines += 1
                    split_ok += int(len(cells) >= 2)
                if nnum >= 3:
                    num3_lines += 1
                    num3_split += int(len(cells) >= 2)

                if len(cells) >= 2:
                    kind = "table"
                    block_nodes = []
                    for ci, cell in enumerate(cells):
                        box_c = to_comp(cell["box"], pi)
                        node = {"id": len(nodes), "kind": "cell", "block_uuid": b["uuid"],
                                "page": pi, "order": b.get("order", 0),
                                "part": ci, "text": cell["text"], "box": box_c}
                        nodes.append(node); block_nodes.append(node)
                    ser = " | ".join(cell["text"] for cell in cells)
                    block_text = " ".join((" | ".join(c["text"] for c in cells)).split())
                else:
                    kind = "para"
                    box_p = to_comp(b.get("bbox", [0, 0, dims[pi][3], dims[pi][4]]), pi)
                    para_text = (" ".join(w for w in wl if w) if a.ocr else orig_text)
                    node = {"id": len(nodes), "kind": "para", "block_uuid": b["uuid"],
                            "page": pi, "order": b.get("order", 0), "part": 0,
                            "text": para_text, "box": box_p}
                    nodes.append(node); block_nodes = [node]
                    ser = para_text
                    block_text = para_text
                if text_parts:
                    text_parts.append("\n"); cursor += 1
                start = cursor
                for ni, node in enumerate(block_nodes):
                    if ni:
                        # account for separators inside the block serialization
                        pass
                # compute precise per-node span inside serialization `ser`
                pieces = []
                if kind == "table":
                    pos = 0
                    for ci, cell in enumerate(cells):
                        pieces.append((block_nodes[ci], pos, pos + len(cell["text"])))
                        pos += len(cell["text"]) + 3          # " | "
                else:
                    pieces.append((block_nodes[0], 0, len(ser)))
                text_parts.append(ser)
                for node, s0, e0 in pieces:
                    node["span"] = [start + s0, start + e0]
                    node.setdefault("text", ser[s0:e0])
                cursor += len(ser)
                uuid = b["uuid"]
                blocks_by_uuid[uuid] = {"uuid": uuid, "page": pi, "order": b.get("order", 0),
                                        "kind": kind, "n_cells": len(cells) if kind == "table" else 1,
                                        "text": block_text}
                blocks_meta.append(blocks_by_uuid[uuid])

        page_text = "".join(text_parts)
        # ---------------- graph
        graph = build_page_graph(nodes, Wc, Hc)
        graph["uid"] = uid
        g_out.write(json.dumps(graph) + "\n")

        # doc json + png
        questions = [{k: q.get(k) for k in
                      ["uid", "order", "question", "answer", "answer_type", "scale",
                       "derivation", "facts", "block_mapping"]}
                     for q in one.get("questions", [])]
        doc_meta = {"uid": uid, "pages": len(pages), "width": Wc, "height": Hc,
                    "text": page_text, "nodes": nodes, "blocks": blocks_meta,
                    "questions": questions}

        # gate bookkeeping (clean == OCR for gate only when asked; report both)
        for q in questions:
            q_total += 1
            bm = q.get("block_mapping") or []
            ok = True
            for mp in bm:
                for bu in mp.keys():
                    if bu not in blocks_by_uuid:
                        ok = False
            q_resolved += int(ok)
            if q.get("answer_type") in ("span", "multi-span"):
                ev = " ".join(blocks_by_uuid[bu]["text"] for mp in bm for bu in mp.keys()
                              if bu in blocks_by_uuid)
                evn = normalize_answer_text(ev)
                ans = q.get("answer")
                ans_list = ans if isinstance(ans, list) else [ans]
                for x in ans_list:
                    ev_strings_total += 1
                    ev_strings_found += int(normalize_answer_text(x) in evn)

        json.dump(doc_meta, open(os.path.join(rendered_dir, f"{uid}.json"), "w"))
        if not a.skip_images:
            canvas.save(os.path.join(rendered_dir, f"{uid}.png"))
        written_docs += 1
        written_pages += len(pages)
        if not a.quiet and (di + 1) % 50 == 0:
            print(f"  parsed {di + 1}/{len(selected)} docs ({written_docs} kept, {written_pages} pages)", flush=True)

    g_out.close()
    resolved_pct = 100.0 * q_resolved / max(1, q_total)
    evidence_pct = 100.0 * ev_strings_found / max(1, ev_strings_total)
    split_pct = 100.0 * split_ok / max(1, cand_lines)
    num3_pct = 100.0 * num3_split / max(1, num3_lines)
    gate = {
        "split": a.split, "ocr": bool(a.ocr), "max_pages": a.max_pages,
        "docs_kept": written_docs, "pages_kept": written_pages,
        "docs_skipped_no_image": images_failed,
        "questions": q_total,
        "block_mapping_resolved_pct": round(resolved_pct, 2),
        "answer_strings_in_evidence_pct": round(evidence_pct, 2),
        "table_lines_split_pct": round(split_pct, 2),
        "table_line_candidates": cand_lines,
        "numeric3_lines_split_pct": round(num3_pct, 2),
        "numeric3_lines": num3_lines,
        "gate_1_ge_95": resolved_pct >= 95.0,
        "gate_2_ge_90": evidence_pct >= 90.0,
        "gate_3_ge_90": split_pct >= 90.0,
        "pass": bool(resolved_pct >= 95.0 and evidence_pct >= 90.0 and split_pct >= 90.0),
    }
    if a.ocr:
        ces = ocr_stats["cer"] or [0.0]; recs = ocr_stats["token_recall"] or [0.0]
        rc = ocr_stats["raw_cer"] or [0.0]
        gate["ocr_stats"] = {
            "pages_processed": ocr_stats["pages"],
            "pages_dropped_cer_gt_0.50": ocr_stats["pages_dropped"],
            "docs_dropped": ocr_stats["docs_dropped"],
            "mean_cer": round(sum(ces) / len(ces), 4),
            "median_cer": round(statistics.median(ces), 4),
            "mean_raw_cer": round(sum(rc) / len(rc), 4),
            "median_raw_cer": round(statistics.median(rc), 4),
            "mean_token_recall": round(sum(recs) / len(recs), 4),
            "median_token_recall": round(statistics.median(recs), 4),
            "per_page_log": ocr_log_path,
        }
    print("\nPIPELINE GATE" + (" (OCR)" if a.ocr else "") + ":")
    print(f"  block_mapping resolved        {resolved_pct:6.2f}%  (>=95 {'PASS' if gate['gate_1_ge_95'] else 'FAIL'})  n={q_total}")
    print(f"  span/multi-span in evidence   {evidence_pct:6.2f}%  (>=90 {'PASS' if gate['gate_2_ge_90'] else 'FAIL'})  strings={ev_strings_total}")
    print(f"  table lines split >=2 cells   {split_pct:6.2f}%  (>=90 {'PASS' if gate['gate_3_ge_90'] else 'FAIL'})  lines={cand_lines}")
    print(f"  [diagnostic] numeric>=3 split {num3_pct:6.2f}%  lines={num3_lines}")
    if a.ocr:
        print(f"  OCR pages {gate['ocr_stats']['pages_processed']}  dropped {gate['ocr_stats']['pages_dropped_cer_gt_0.50']} "
              f"(docs {gate['ocr_stats']['docs_dropped']})  mean CER {gate['ocr_stats']['mean_cer']:.3f}  "
              f"token recall {gate['ocr_stats']['mean_token_recall']:.3f}")
    print(f"PASS: {gate['pass']}   docs={written_docs} pages={written_pages} -> {rendered_dir}  graph={graph_path}", flush=True)

    os.makedirs(os.path.dirname(gate_path) or ".", exist_ok=True)
    json.dump(gate, open(gate_path, "w"), indent=1)
    if a.ocr:
        with open(ocr_log_path, "w") as fh:
            for r in ocr_page_records:
                fh.write(json.dumps(r) + "\n")
        print(f"  per-page OCR log: {ocr_log_path} ({len(ocr_page_records)} pages)", flush=True)
    print("saved gate:", gate_path, flush=True)


if __name__ == "__main__":
    main()
