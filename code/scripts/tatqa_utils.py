"""Shared helpers: safe formula evaluation + 'CALC:' targets for arithmetic questions."""
import ast, operator, random, zlib

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def normalize_formula(expr):
    e = str(expr).replace("[", "(").replace("]", ")")
    return " ".join(e.split())


def safe_eval(expr):
    """Evaluate + - * / and parentheses only (no code execution). None if not possible."""
    e = normalize_formula(expr).replace(",", "").replace("$", "").replace("%", "")
    e = e.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    if not e:
        return None
    try:
        tree = ast.parse(e, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        raise ValueError
    try:
        return ev(tree)
    except Exception:
        return None


def _close(v, gold):
    return abs(round(v, 2) - gold) < 0.011


def make_train_target(q):
    """Target text for an arithmetic question: 'CALC: <formula> | scale'. None if the
    derivation can't be verified against the gold answer (such questions skip training)."""
    f = normalize_formula(q.get("derivation") or "")
    v = safe_eval(f)
    try:
        gold = float(q["answer"])
    except (TypeError, ValueError):
        return None
    if v is None:
        return None
    scale = q.get("scale") or ""
    if _close(v, gold):
        formula = f
    elif _close(v * 100, gold):
        formula = f"({f}) * 100"
    else:
        return None
    return f"CALC: {formula}" + (f" | {scale}" if scale else "")


def finalize_prediction(text):
    """If the model wrote 'CALC: formula | scale', compute it with Python -> 'number | scale'."""
    t = text.strip()
    if not t.startswith("CALC:"):
        return t
    formula, _, scale = t[len("CALC:"):].partition("|")
    v = safe_eval(formula)
    if v is None:
        return ""                      # unparsable formula = wrong answer
    num = str(round(v, 2))
    scale = scale.strip()
    return f"{num} | {scale}" if scale else num


# OCR-like character confusions. Substitution keeps the glyph class where it can,
# so "503.6" can become "5O3.6" but not "qwx".
_CONFUSABLE = {
    "0": "O", "O": "0", "o": "0", "1": "l", "l": "1", "I": "1", "5": "S",
    "S": "5", "8": "B", "B": "8", "2": "Z", "Z": "2", "6": "G", "G": "6",
    "9": "g", "g": "9", ",": ".", ".": ",",
}


def _subst(ch, rng):
    if ch in _CONFUSABLE:
        return _CONFUSABLE[ch]
    pool = ("0123456789" if ch.isdigit() else
            "abcdefghijklmnopqrstuvwxyz" if ch.islower() else
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch.isupper() else ".,%")
    pool = pool.replace(ch, "")
    return rng.choice(pool) if pool else ch


def corrupt_text(text, rate, key):
    """Deterministic OCR-like corruption of one string (identical for both trainers).

    `rate` is the target character error rate over the whole string (spaces are
    kept, so the per-non-space rate is scaled up to compensate); the achieved CER
    is measured on the clean/corrupted pair and printed by both trainers at
    startup. Keying by (uid, cell id) means the same table text is corrupted
    identically in every seed and every model.
    """
    text = str(text)
    if rate <= 0 or not text:
        return text
    n_ns = sum(not c.isspace() for c in text)
    if not n_ns:
        return text
    eff = min(1.0, rate * len(text) / n_ns)
    rng = random.Random(zlib.crc32(f"{key}".encode("utf-8")))
    out = []
    for ch in text:
        if ch.isspace() or rng.random() >= eff:
            out.append(ch)
            continue
        op = rng.random()
        if op < 0.70:
            out.append(_subst(ch, rng))
        elif op < 0.85:
            continue
        else:
            out.append(ch)
            out.append(rng.choice("0123456789.,%"))
    s = "".join(out)
    return s if any(not c.isspace() for c in s) else text


def apply_noise(meta, rate):
    """Corrupt a table's cells and paragraphs in place. Answers are never touched."""
    if rate <= 0:
        return meta
    uid = meta.get("uid", "")
    for c in meta.get("cells", []):
        c["text"] = corrupt_text(c["text"], rate, f"{uid}|cell|{c.get('id')}")
    meta["paragraphs"] = [corrupt_text(p, rate, f"{uid}|par|{i}")
                          for i, p in enumerate(meta.get("paragraphs", []))]
    return meta


def keep_uid(uid, frac):
    """Deterministic low-data subset, identical across seeds and both models."""
    if frac >= 1.0:
        return True
    return (zlib.crc32(str(uid).encode("utf-8")) % 10000) < int(frac * 10000)


def cell_text(c, mode="structured"):
    """Cell text as written into the prompt; shuffle_rc prefixes original row/col."""
    if mode == "shuffle_rc":
        return f"[r{c['row']}c{c['col']}] {c['text']}"
    return c["text"]


def ordered_rows(cells, mode="structured", uid=""):
    """Row/cell order used by BOTH trainers.

    structured  rows sorted by row id, cells by (col, text) -> the original prompt
    flat        same order; the caller drops all row/column separators
    shuffle     deterministic per-table permutation (identical in both trainers)
    shuffle_rc  same permutation as shuffle; cell_text() prefixes original row/col
    """
    rows = {}
    for c in cells:
        rows.setdefault(c["row"], []).append(c)
    keys = sorted(rows)
    if mode in ("shuffle", "shuffle_rc"):
        rng = random.Random(zlib.crc32(str(uid).encode("utf-8")))
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(rows[k])
    else:
        for k in keys:
            rows[k].sort(key=lambda c: (c["col"], c["text"]))
    return [(k, rows[k]) for k in keys]
