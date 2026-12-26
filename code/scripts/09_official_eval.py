"""Official TAT-QA scorer over a saved eval JSON (CPU only).

Every job ends with this, so the paper never reports the simplified scorer again.

  python scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
      --eval out/j01/eval_dev.json

  # paired comparison (same questions): McNemar + paired bootstrap
  python scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
      --eval out/j01/eval_dev.json --eval2 out/j02/eval_dev.json

The official files are downloaded once from the TAT-QA repo at a pinned commit
and cached in scripts/.official/ (needs internet the first time).
"""
import argparse, json, math, os, random, re, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL = os.path.join(HERE, ".official")
SHA = "870accc41953dcde885aabeb963d94aabdc0fbc3"   # NExTplusplus/TAT-QA master, 2024-12-09
FILES = ["tatqa_eval.py", "tatqa_metric.py", "tatqa_utils.py"]
SCALES = ["thousand", "million", "billion", "percent"]


def ensure_official():
    os.makedirs(OFFICIAL, exist_ok=True)
    for f in FILES:
        p = os.path.join(OFFICIAL, f)
        if not os.path.isfile(p):
            url = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{SHA}/{f}"
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, p)
    sys.path.insert(0, OFFICIAL)


def norm_scale(s):
    s = (s or "").strip().lower()
    for k in SCALES:
        if k in s:
            return k
    return ""


def parse_pred(text):
    text = text or ""          # null/None prediction from a JSON file
    ans, _, sc = text.partition("|")
    parts = [p.strip() for p in ans.split(";") if p.strip()]
    if not parts:
        answer = ""            # empty prediction: official metric scores it EM 0 / F1 0
    elif len(parts) == 1:
        answer = parts[0]
    else:
        answer = parts
    return answer, norm_scale(sc)


def ans_to_text(ans, scale):
    a = " ; ".join(str(x) for x in ans) if isinstance(ans, list) else str(ans)
    return a + (f" | {scale}" if scale else "")


def load_gold(path):
    gold = json.load(open(path))
    by_uid = {}
    by_text = {}
    order = []

    def table_uid(doc):
        return (doc.get("table") or doc.get("doc") or {}).get("uid")

    for doc in sorted(gold, key=table_uid):
        for q in doc["questions"]:
            by_uid[q["uid"]] = q
            by_text.setdefault((q["question"], ans_to_text(q["answer"], q.get("scale"))), []).append(q)
            order.append(q["uid"])
    return gold, by_uid, by_text, order


def _order_ok(samples, by_uid, order):
    if len(samples) != len(order):
        return False
    for i, s in enumerate(samples):
        q = by_uid[order[i]]
        if s.get("q") != q["question"]:
            return False
        if "gold" in s and s["gold"] != ans_to_text(q["answer"], q.get("scale")):
            return False
    return True


def predictions(samples, by_uid, by_text, order):
    out = {}
    if samples and not all(s.get("uid") in by_uid for s in samples):
        # Normal eval JSONs store the question uid. Old-format files have no
        # uid, and v2 DocGraph files before 2026-12-16 stored the TABLE uid;
        # match those by verified question order so (q, gold) duplicates
        # are not dropped.
        if _order_ok(samples, by_uid, order):
            print("samples have no question uid; using verified question order")
            for i, s in enumerate(samples):
                a, sc = parse_pred(s["pred"])
                out[order[i]] = [a, sc]
            return out
    ambiguous = missing = 0
    for s in samples:
        uid = s.get("uid")
        if uid not in by_uid:
            cands = by_text.get((s["q"], s["gold"]), [])
            if len(cands) != 1:
                ambiguous += len(cands) > 1
                missing += len(cands) == 0
                continue
            uid = cands[0]["uid"]
        a, sc = parse_pred(s["pred"])
        out[uid] = [a, sc]
    if ambiguous or missing:
        print(f"WARNING: {ambiguous} ambiguous, {missing} unmatched samples skipped", flush=True)
    return out


def run_metric(gold, preds):
    from tatqa_metric import TaTQAEmAndF1
    m = TaTQAEmAndF1()
    for doc in gold:
        for q in doc["questions"]:
            a, sc = preds.get(q["uid"], ["", ""])
            m(ground_truth=q, prediction=a, pred_scale=sc)
    rows = m._details
    em = 100 * sum(r["em"] for r in rows) / len(rows)
    f1 = 100 * sum(r["f1"] for r in rows) / len(rows)
    by = {}
    for r in rows:
        t = r["answer_type"]
        d = by.setdefault(t, [0, 0.0, 0.0])
        d[0] += 1; d[1] += r["em"]; d[2] += r["f1"]
    print(f"\nOFFICIAL  EM {em:.2f}  F1 {f1:.2f}  n={len(rows)}")
    for t, (n, e, f) in by.items():
        print(f"  {t:11s} n={n:5d}  EM {100*e/n:6.2f}  F1 {100*f/n:6.2f}")
    return rows, dict(EM=round(em, 2), F1=round(f1, 2), n=len(rows),
                      by_type={t: dict(n=n, EM=round(100*e/n, 2), F1=round(100*f/n, 2))
                               for t, (n, e, f) in by.items()})


def paired(rows1, rows2, name1, name2):
    a = [r["em"] for r in rows1]
    b = [r["em"] for r in rows2]
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = n01 + n10
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    diff = 100 * (sum(b) - sum(a)) / len(a)
    rng = random.Random(0)
    idx = list(range(len(a)))
    boot = []
    for _ in range(10000):
        smp = [rng.choice(idx) for _ in idx]
        boot.append(sum(b[i] - a[i] for i in smp) / len(smp))
    boot.sort()
    print(f"\nPAIRED {name2} - {name1}: {diff:+.2f} pp")
    print(f"  {name2}-only {n01} | {name1}-only {n10} | McNemar exact p={p:.4f}")
    print(f"  bootstrap 95% CI [{100*boot[250]:+.2f}, {100*boot[9749]:+.2f}]  "
          f"P(diff>0)={sum(x > 0 for x in boot)/len(boot):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/tatqa_dataset_dev.json")
    ap.add_argument("--eval", required=True, help="eval JSON from 04 or 07")
    ap.add_argument("--eval2", default="", help="optional second eval JSON for a paired test")
    ap.add_argument("--out", default="", help="where to write the official JSON summary")
    a = ap.parse_args()

    ensure_official()
    gold, by_uid, by_text, order = load_gold(a.gold)
    samples = json.load(open(a.eval))["samples"]
    preds = predictions(samples, by_uid, by_text, order)
    rows1, summary = run_metric(gold, preds)

    if a.eval2:
        samples2 = json.load(open(a.eval2))["samples"]
        preds2 = predictions(samples2, by_uid, by_text, order)
        rows2, summary2 = run_metric(gold, preds2)
        paired(rows1, rows2, os.path.basename(a.eval), os.path.basename(a.eval2))

    out = a.out or os.path.splitext(a.eval)[0] + ".official.json"
    json.dump({"eval": a.eval, "gold": a.gold, "summary": summary},
              open(out, "w"), indent=1)
    print("saved:", out)


if __name__ == "__main__":
    main()
