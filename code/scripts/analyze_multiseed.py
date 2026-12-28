#!/usr/bin/env python3
"""Multi-seed paired official-EM analysis (v5.3).

Re-scores eval JSON files with the official TAT-QA metric through
09_official_eval.py, then reports for each group of runs (same system,
seed-ordered seed 0..k):

  - per-seed official EM / F1 / n and the group mean and sample SD

and for each requested pair of groups A,B (B - A, paired by seed index):

  - per-seed paired EM difference, discordant counts, exact two-sided
    McNemar p-value, paired bootstrap 95% CI over questions and
    table-clustered 95% CI
  - the mean of the per-seed differences with a t-interval over seeds
    (df = n_seeds - 1)
  - the pooled estimate (per-question mean difference over seeds) with
    paired bootstrap CIs over questions and over tables

Bootstrap convention: numpy default_rng(0), 10,000 resamples, percentile
interval (2.5th and 97.5th percentiles), matching Appendix K.3. The exact
McNemar p-values are identical to analyze_posthoc.py.

Usage (from the repository root):
  python code/scripts/analyze_multiseed.py \
      --gold data/tatqa_dataset_dev.json \
      --group base_struct=results/anchors/j00e_base_structured_s0/eval_dev.json,... \
      --group dg_struct=... \
      --pair base_struct,dg_struct \
      --out results/multiseed_paired_stats.json
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

N_BOOT = 10000
BOOT_SEED = 0


def load_official_eval():
    path = os.path.join(HERE, "09_official_eval.py")
    spec = importlib.util.spec_from_file_location("official_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pct(sorted_vals):
    lo = sorted_vals[int(0.025 * N_BOOT)]
    hi = sorted_vals[int(0.975 * N_BOOT) - 1]
    return [round(float(lo), 2), round(float(hi), 2)]


def bootstrap_ci_questions(diffs, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired bootstrap over questions (numpy default_rng, percentile)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        out[i] = d[idx].mean()
    out *= 100.0
    out.sort()
    return _pct(out)


def bootstrap_ci_tables(diffs, table_ids, n_boot=N_BOOT, seed=BOOT_SEED,
                        return_tails=False):
    """Table-clustered paired bootstrap (resample tables with replacement)."""
    d = np.asarray(diffs, dtype=np.float64)
    uniq = {}
    cluster_idx = []
    for t in table_ids:
        if t not in uniq:
            uniq[t] = len(uniq)
        cluster_idx.append(uniq[t])
    cidx = np.asarray(cluster_idx, dtype=np.int64)
    k = len(uniq)
    cl_sum = np.bincount(cidx, weights=d, minlength=k)
    cl_cnt = np.bincount(cidx, minlength=k)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, k, k)
        out[i] = cl_sum[idx].sum() / cl_cnt[idx].sum()
    out *= 100.0
    out.sort()
    if return_tails:
        n_le = int((out <= 0).sum())
        n_ge = int((out >= 0).sum())
        p2 = min(1.0, 2.0 * min(n_le, n_ge) / n_boot)
        return _pct(out), k, round(p2, 4), n_le, n_ge
    return _pct(out), k


def t_interval(values, confidence=0.95):
    """Student-t interval for the mean of per-seed differences."""
    k = len(values)
    if k < 2:
        return None
    mean = sum(values) / k
    var = sum((v - mean) ** 2 for v in values) / (k - 1)
    sd = math.sqrt(var)
    try:
        from scipy.stats import t as student_t
        tcrit = float(student_t.ppf(0.5 + confidence / 2.0, k - 1))
    except Exception:
        table = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305,
                 4: 2.776445105, 5: 2.570581836, 6: 2.446911851,
                 7: 2.364624252, 8: 2.306004135, 9: 2.262157163,
                 10: 2.228138852}
        tcrit = table[k - 1]
    half = tcrit * sd / math.sqrt(k)
    return [round(mean - half, 2), round(mean + half, 2)]


def mcnemar(n01, n10):
    m = n01 + n10
    if m == 0:
        return 1.0, "1.0"
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / 2.0 ** m)
    if p < 1e-4:
        logp = (math.log10(2.0) + math.log10(sum(math.comb(m, i) for i in range(k + 1)))
                - m * math.log10(2.0))
        p_sci = f"{10 ** (logp - math.floor(logp)):.1f}e{int(math.floor(logp))}"
    else:
        p_sci = str(round(p, 4))
    return round(p, 4), p_sci


def paired_block(rows_a, rows_b, order, table_of):
    em_a = [int(rows_a[u]["em"]) for u in order]
    em_b = [int(rows_b[u]["em"]) for u in order]
    n = len(order)
    n01 = sum(1 for a, b in zip(em_a, em_b) if a == 0 and b == 1)  # b only
    n10 = sum(1 for a, b in zip(em_a, em_b) if a == 1 and b == 0)  # a only
    p, p_sci = mcnemar(n01, n10)
    diffs = [b - a for a, b in zip(em_a, em_b)]
    table_ids = [table_of[u] for u in order]
    ci_q = bootstrap_ci_questions(diffs)
    ci_t, k_tables = bootstrap_ci_tables(diffs, table_ids)
    diff_exact = 100.0 * sum(diffs) / n
    return {
        "em_a": round(100.0 * sum(em_a) / n, 2),
        "em_b": round(100.0 * sum(em_b) / n, 2),
        "diff_pp": round(diff_exact, 2),
        "n01_b_only": n01,
        "n10_a_only": n10,
        "mcnemar_p": p,
        "mcnemar_p_sci": p_sci,
        "ci95_questions": ci_q,
        "ci95_table_clustered": ci_t,
        "n_tables": k_tables,
        "consistency_ok": abs(100.0 * (n01 - n10) / n - diff_exact) < 1e-9,
        "_diffs": diffs,
        "_diff_exact": diff_exact,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/tatqa_dataset_dev.json")
    ap.add_argument("--group", action="append", default=[],
                    metavar="NAME=PATH0,PATH1,...",
                    help="named group of seed-ordered eval JSON files")
    ap.add_argument("--pair", action="append", default=[], metavar="A,B",
                    help="ordered comparison of groups B - A (paired by seed index)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not args.group:
        ap.error("at least one --group NAME=PATH0,PATH1,... is required")

    groups = {}
    for spec in args.group:
        name, eq, paths = spec.partition("=")
        if not eq or not name or not paths:
            ap.error(f"bad --group value: {spec}")
        plist = [p for p in paths.split(",") if p]
        for p in plist:
            if not os.path.isfile(p):
                ap.error(f"missing eval JSON for group {name}: {p}")
        groups[name] = plist

    official = load_official_eval()
    official.ensure_official()
    gold, by_uid, by_text, order = official.load_gold(args.gold)
    table_of = {}
    for doc in sorted(gold, key=lambda d: (d.get("table") or d.get("doc") or {}).get("uid")):
        tuid = (doc.get("table") or doc.get("doc") or {}).get("uid")
        for q in doc["questions"]:
            table_of[q["uid"]] = tuid

    all_rows = {}
    out_groups = {}
    row_order = None  # question order returned by run_metric (canonical pipeline order)
    for name, plist in groups.items():
        seed_entries = []
        ems, f1s = [], []
        for seed, path in enumerate(plist):
            samples = json.load(open(path))["samples"]
            preds = official.predictions(samples, by_uid, by_text, order)
            r, summary = official.run_metric(gold, preds)
            key = f"{name}:{seed}"
            all_rows[key] = {x["uid"]: x for x in r}
            if row_order is None:
                row_order = [x["uid"] for x in r]
            seed_entries.append({
                "seed": seed,
                "path": path,
                "em": round(summary["EM"], 2),
                "f1": round(summary["F1"], 2),
                "n": summary["n"],
            })
            ems.append(summary["EM"])
            f1s.append(summary["F1"])
            print(f"{name} seed {seed}: EM {summary['EM']:.2f}  F1 {summary['F1']:.2f}  n={summary['n']}")
        mean_em = sum(ems) / len(ems)
        sd_em = (sum((x - mean_em) ** 2 for x in ems) / (len(ems) - 1)) ** 0.5 if len(ems) > 1 else 0.0
        mean_f1 = sum(f1s) / len(f1s)
        sd_f1 = (sum((x - mean_f1) ** 2 for x in f1s) / (len(f1s) - 1)) ** 0.5 if len(f1s) > 1 else 0.0
        out_groups[name] = {
            "paths": plist,
            "seeds": seed_entries,
            "mean_em": round(mean_em, 2),
            "sd_em": round(sd_em, 2),
            "mean_f1": round(mean_f1, 2),
            "sd_f1": round(sd_f1, 2),
        }

    # Correctness-count histogram per group: hist[k] = number of questions
    # answered correctly in exactly k of the seeds.
    for name, plist in groups.items():
        k = len(plist)
        hist = [0] * (k + 1)
        for u in row_order:
            c = sum(int(all_rows[f"{name}:{s}"][u]["em"]) for s in range(k))
            hist[c] += 1
        out_groups[name]["correct_count_hist"] = hist

    pairs_out = []
    for spec in args.pair:
        a, comma, b = spec.partition(",")
        if not comma or a not in groups or b not in groups:
            ap.error(f"bad --pair value (or missing group): {spec}")
        if len(groups[a]) != len(groups[b]):
            ap.error(f"groups {a} and {b} have different numbers of seeds")
        k = len(groups[a])
        per_seed = []
        seed_diffs = []
        pooled = [0.0] * len(row_order)
        for seed in range(k):
            ra = all_rows[f"{a}:{seed}"]
            rb = all_rows[f"{b}:{seed}"]
            blk = paired_block(ra, rb, row_order, table_of)
            diffs = blk.pop("_diffs")
            seed_diffs.append(blk.pop("_diff_exact"))
            for i, d in enumerate(diffs):
                pooled[i] += d / k
            blk["seed"] = seed
            per_seed.append(blk)
        table_ids = [table_of[u] for u in row_order]
        pooled_mean = 100.0 * sum(pooled) / len(row_order)
        ci_q = bootstrap_ci_questions(pooled)
        ci_t, k_tables, cluster_p2, n_le, n_ge = bootstrap_ci_tables(
            pooled, table_ids, return_tails=True)
        mean_seed = sum(seed_diffs) / k
        sd_seed = ((sum((x - mean_seed) ** 2 for x in seed_diffs) / (k - 1)) ** 0.5
                   if k > 1 else 0.0)
        out_pair = {
            "comparison": f"{b} - {a}",
            "group_a": a,
            "group_b": b,
            "n_seeds": k,
            "em_a_mean": out_groups[a]["mean_em"],
            "em_b_mean": out_groups[b]["mean_em"],
            "per_seed": per_seed,
            "mean_diff_pp": round(mean_seed, 2),
            "sd_seed_diff_pp": round(sd_seed, 2),
            "t_interval_seed_95": t_interval(seed_diffs),
            "pooled_diff_pp": round(pooled_mean, 2),
            "pooled_ci95_questions": ci_q,
            "pooled_ci95_table_clustered": ci_t,
            "n_tables": k_tables,
            "pooled_table_cluster_p_two_sided": cluster_p2,
            "pooled_table_boot_n_le_zero": n_le,
            "pooled_table_boot_n_ge_zero": n_ge,
        }
        pairs_out.append(out_pair)
        print(json.dumps({k2: v for k2, v in out_pair.items() if k2 != "per_seed"}))

    result = {"gold": args.gold, "groups": out_groups, "comparisons": pairs_out}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=1)
        print("saved:", args.out)


if __name__ == "__main__":
    main()
