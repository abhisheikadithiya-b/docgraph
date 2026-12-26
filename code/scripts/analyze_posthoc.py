#!/usr/bin/env python3
"""Paired official-EM analysis for the post-hoc baseline controls (j80, j81).

Re-scores eval JSON files with the official TAT-QA metric through
09_official_eval.py, then reports for each comparison:
  - per-model official EM / F1 / n
  - the paired EM difference in percentage points
  - the discordant counts (n01 = second only, n10 = first only)
  - exact two-sided McNemar p-value on per-question correctness
  - a 10,000-resample paired bootstrap 95% CI over questions
  - a 10,000-resample table-clustered paired bootstrap 95% CI (resamples tables)

Usage (from the repository root):
  python code/scripts/analyze_posthoc.py \
      --gold data/tatqa_dataset_dev.json \
      --model j00e=results/anchors/j00e_base_structured_s0/eval_dev.json \
      --model j00f=results/anchors/j00f_dg_structured_s0/eval_dev.json \
      --model j22=results/anchors/j22_base_shuffle_s0/eval_dev.json \
      --model j20=results/anchors/j20_dg_shuffle_s0/eval_dev.json \
      --model j80=results/j80_coord_text_s0/eval_dev.json \
      --model j81=results/j81_capacity_s0/eval_dev.json \
      --pair j00e,j81 --pair j81,j00f --pair j22,j80 --pair j80,j20 \
      --out results/posthoc_paired_stats.json

If --gold is omitted it defaults to the path downloaded by
01_download_tatqa.py (data/tatqa_dataset_dev.json). The official metric files
are fetched once into code/scripts/.official/ by 09_official_eval.py.
"""
import argparse
import importlib.util
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_official_eval():
    path = os.path.join(HERE, "09_official_eval.py")
    spec = importlib.util.spec_from_file_location("official_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bootstrap_ci(diffs, n_boot=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    out = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        out.append(100.0 * s / n)
    out.sort()
    lo = out[int(0.025 * n_boot)]
    hi = out[int(0.975 * n_boot) - 1]
    return round(lo, 2), round(hi, 2)


def bootstrap_ci_clustered(diffs, clusters, n_boot=10000, seed=0):
    rng = random.Random(seed)
    k = len(clusters)
    out = []
    for _ in range(n_boot):
        idx = [rng.randrange(k) for _ in range(k)]
        total = 0.0
        count = 0
        for c in idx:
            total += clusters[c][0]
            count += clusters[c][1]
        out.append(100.0 * total / count)
    out.sort()
    return round(out[int(0.025 * n_boot)], 2), round(out[int(0.975 * n_boot) - 1], 2)


def paired_stats(name_a, name_b, rows_a, rows_b, order, table_of):
    em_a = [int(rows_a[u]["em"]) for u in order]
    em_b = [int(rows_b[u]["em"]) for u in order]
    n = len(order)
    n01 = sum(1 for a, b in zip(em_a, em_b) if a == 0 and b == 1)  # b only
    n10 = sum(1 for a, b in zip(em_a, em_b) if a == 1 and b == 0)  # a only
    m = n01 + n10
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / 2.0 ** m) if m else 1.0
    if m and p < 1e-4:
        # scientific-notation string, computed in log space to avoid underflow
        logp = (math.log10(2.0) + math.log10(sum(math.comb(m, i) for i in range(k + 1)))
                - m * math.log10(2.0))
        p_sci = f"{10 ** (logp - math.floor(logp)):.1f}e{int(math.floor(logp))}"
    else:
        p_sci = str(round(p, 4))
    diffs = [b - a for a, b in zip(em_a, em_b)]
    diff = 100.0 * sum(diffs) / n

    # clusters: one per table, containing the summed difference and question count
    by_table = {}
    for u, d in zip(order, diffs):
        t = table_of[u]
        s, c = by_table.get(t, (0, 0))
        by_table[t] = (s + d, c + 1)
    clusters = list(by_table.values())

    out = {
        "comparison": f"{name_b} - {name_a}",
        "em_a": round(100.0 * sum(em_a) / n, 2),
        "em_b": round(100.0 * sum(em_b) / n, 2),
        "diff_pp": round(diff, 2),
        "n01_b_only": n01,
        "n10_a_only": n10,
        "mcnemar_p": round(p, 4),
        "mcnemar_p_sci": p_sci,
        "ci95_questions": list(bootstrap_ci(diffs)),
        "ci95_table_clustered": list(bootstrap_ci_clustered(diffs, clusters)),
        "n_tables": len(by_table),
        "n_questions": n,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="")
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH",
                    help="named eval JSON; repeat for each model")
    ap.add_argument("--pair", action="append", default=[], metavar="A,B",
                    help="ordered comparison B - A; repeat for each pair")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not args.model:
        ap.error("at least one --model NAME=PATH is required")
    models = {}
    for spec in args.model:
        name, eq, path = spec.partition("=")
        if not eq or not name or not path:
            ap.error(f"bad --model value: {spec}")
        if not os.path.isfile(path):
            ap.error(f"missing eval JSON for {name}: {path}")
        models[name] = path

    official = load_official_eval()
    official.ensure_official()
    gold_path = args.gold or "data/tatqa_dataset_dev.json"
    gold, by_uid, by_text, order = official.load_gold(gold_path)
    table_of = {}
    for doc in sorted(gold, key=lambda d: (d.get("table") or d.get("doc") or {}).get("uid")):
        tuid = (doc.get("table") or doc.get("doc") or {}).get("uid")
        for q in doc["questions"]:
            table_of[q["uid"]] = tuid

    rows = {}
    summaries = {}
    for name, path in models.items():
        samples = json.load(open(path))["samples"]
        preds = official.predictions(samples, by_uid, by_text, order)
        r, summary = official.run_metric(gold, preds)
        rows[name] = {x["uid"]: x for x in r}
        summaries[name] = summary
        print(f"{name}: EM {summary['EM']:.2f}  F1 {summary['F1']:.2f}  n={summary['n']}")

    if not args.pair and {"j00e", "j00f", "j22", "j20", "j80", "j81"} <= set(models):
        args.pair = ["j00e,j81", "j81,j00f", "j22,j80", "j80,j20", "j22,j20", "j00e,j00f"]
    comparisons = []
    for spec in args.pair:
        a, comma, b = spec.partition(",")
        if not comma or a not in rows or b not in rows:
            ap.error(f"bad --pair value (or missing model): {spec}")
        s = paired_stats(a, b, rows[a], rows[b], order, table_of)
        comparisons.append(s)
        print(json.dumps(s))

    result = {
        "gold": gold_path,
        "models": {name: {"path": models[name], "summary": summaries[name]} for name in models},
        "comparisons": comparisons,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=1)
        print("saved:", args.out)


if __name__ == "__main__":
    main()
