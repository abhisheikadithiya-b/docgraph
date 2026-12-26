"""Step 3b: can TAT-QA 'derivation' strings be evaluated to reproduce the gold answers?
Run: python scripts/05_check_derivations.py --split train
"""
import argparse, ast, json, operator, os
from collections import Counter

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_eval(expr):
    """Evaluate + - * / and parentheses only. Returns None if it can't."""
    e = str(expr).replace(",", "").replace("$", "").replace("%", "")
    e = e.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/").strip()
    if not e:
        return None
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError:
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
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


def classify(q):
    v = safe_eval(q.get("derivation") or "")
    if v is None:
        return "no_parse"
    try:
        gold = float(q["answer"])
    except (TypeError, ValueError):
        return "gold_not_number"
    if abs(round(v, 2) - gold) < 0.011 or abs(v - gold) < 0.011 * max(1, abs(gold)) * 0.01:
        return "match_direct"
    if abs(round(v * 100, 2) - gold) < 0.011:
        return "match_x100"
    return "mismatch"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    fn = {"train": "tatqa_dataset_train.json", "dev": "tatqa_dataset_dev.json",
          "test": "tatqa_dataset_test_gold.json"}[a.split]
    data = json.load(open(os.path.join("data", fn)))
    qs = [q for d in data for q in d["questions"] if q["answer_type"] == "arithmetic"]
    cnt, ex, by_scale = Counter(), {}, Counter()
    for q in qs:
        c = classify(q)
        cnt[c] += 1
        by_scale[(q.get("scale") or "none", c)] += 1
        ex.setdefault(c, []).append(q)
    print(f"[{a.split}] arithmetic questions: {len(qs)}")
    for k, v in cnt.most_common():
        print(f"  {k:16s} {v:5d}  ({100*v/len(qs):.1f}%)")
    print("\nby scale:")
    for (sc, c), v in sorted(by_scale.items()):
        print(f"  scale={sc:9s} {c:16s} {v}")
    for c in ["match_direct", "match_x100", "no_parse", "mismatch"]:
        print(f"\n--- examples: {c} ---")
        for q in ex.get(c, [])[:6]:
            print(f"  Q: {q['question'][:90]}\n     derivation: {q.get('derivation')!r}  answer: {q['answer']!r}  scale: {q.get('scale')!r}")
