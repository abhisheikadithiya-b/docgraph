"""CPU-only check: the DocGraph prompt cache must match the baseline tokenization exactly.

Run after rendering + graph building, before training:
  python scripts/08_check_cache.py --max_docs 5
  python scripts/08_check_cache.py --max_docs 20 --modes structured flat shuffle

It compares the cached context token ids with 04_baseline_text.py's
"Table:\\n" + linearized table + "\\nText:\\n" + paragraphs, truncated to max_ctx.
No model, GPU or image loading is needed.
"""
import argparse, glob, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from transformers import AutoTokenizer
from tatqa_utils import ordered_rows, corrupt_text, cell_text

# module names cannot start with a digit, so load 07_train_docgraph.py by path
_spec = importlib.util.spec_from_file_location(
    "docgraph_train", os.path.join(HERE, "07_train_docgraph.py"))
_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train)
load_metas, load_graphs, build_table_cache = (
    _train.load_metas, _train.load_graphs, _train.build_table_cache)


def baseline_linearize(meta, mode="structured"):
    rows = ordered_rows(meta["cells"], mode, meta.get("uid", ""))
    if mode == "flat":
        return " ".join(cell_text(c, mode) for _, cells in rows for c in cells)
    return "\n".join(" | ".join(cell_text(c, mode) for c in cells) for _, cells in rows)


def _lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def measure_noise(rate, max_tables=20):
    """Achieved character error rate of corrupt_text on the real dev cells."""
    pairs = []
    for f in sorted(glob.glob("data/rendered/dev/*.json"))[:max_tables]:
        m = json.load(open(f))
        for c in m.get("cells", []):
            key = f"{m.get('uid', '')}|cell|{c.get('id')}"
            pairs.append((str(c["text"]), corrupt_text(c["text"], rate, key)))
    if not pairs:
        return None
    err = tot = 0
    for clean, noisy in pairs:
        tot += len(clean)
        err += _lev(clean, noisy)
    return err / tot if tot else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max_docs", type=int, default=5, help="tables per split; 0 = all")
    ap.add_argument("--max_ctx", type=int, default=900)
    ap.add_argument("--modes", nargs="+", default=["structured"],
                    choices=["structured", "flat", "shuffle", "shuffle_rc"])
    ap.add_argument("--noise_cer", type=float, default=0.0,
                    help="check the prompt gate under the same OCR-like corruption as training")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    if a.noise_cer:
        meas = measure_noise(a.noise_cer)
        if meas is None:
            print(f"corruption: nominal CER {a.noise_cer} (no dev cells for calibration)")
        else:
            print(f"corruption: nominal CER {a.noise_cer} -> measured CER {meas:.3f}")
    grand_total = grand_pass = 0
    for mode in a.modes:
        total = passed = 0
        for split in ["train", "dev"]:
            try:
                metas, graphs = load_metas(split, a.noise_cer), load_graphs(split)
            except SystemExit as e:
                print(e)
                sys.exit(1)
            uids = [u for u in sorted(metas) if u in graphs]
            if a.max_docs:
                uids = uids[:a.max_docs]
            if not uids:
                print(f"[{mode}/{split}] no rendered tables + graphs found; run the data cells first")
                continue

            ok = 0
            for uid in uids:
                m, g = metas[uid], graphs[uid]
                par = "\n".join(m.get("paragraphs", []))
                ctx_text = "Table:\n" + baseline_linearize(m, mode) + \
                           (("\nText:\n" + par) if par else "")
                expected = tok(ctx_text, add_special_tokens=False).input_ids[:a.max_ctx]
                cache = build_table_cache(m, g, tok, True, a.max_ctx, 64, mode)

                same_ids = cache["ctx_ids"] == expected
                same_len = len(cache["node_map"]) == len(cache["ctx_ids"])
                if same_ids and same_len:
                    ok += 1
                else:
                    print(f"[{mode}/{split}] FAIL {uid}: ids={same_ids} lengths="
                          f"{len(cache['ctx_ids'])}/{len(expected)} "
                          f"node_map={len(cache['node_map'])}")
                    if not same_ids:
                        for k, (x, y) in enumerate(zip(cache["ctx_ids"], expected)):
                            if x != y:
                                print("  first diff at token", k, x, y)
                                break

                mapped = sum(n >= 0 for n in cache["node_map"])
                if mapped == 0:
                    print(f"[{mode}/{split}] WARN {uid}: no context token mapped to a cell")
            total += len(uids)
            passed += ok
            print(f"[{mode}/{split}] {ok}/{len(uids)} tables match baseline tokenization")

        if passed != total:
            sys.exit(f"FAIL ({mode}): cache tokenization differs from the baseline; do not train yet.")
        grand_total += total
        grand_pass += passed
        print(f"[{mode}] PASS {passed}/{total}")
    print(f"PASS: {grand_pass}/{grand_total} checked tables have exactly the baseline context tokens.")


if __name__ == "__main__":
    main()
