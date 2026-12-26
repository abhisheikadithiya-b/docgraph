"""TAT-DQA data audit (CPU, no GPU).

Checks that the provided page JSON is usable as a layout dataset:
  * every question's `block_mapping` block exists
  * every [start,end) word span is inside that page's word list
  * the answer string is recoverable from the mapped evidence
  * how many line blocks look like table rows

  python scripts/12_tatdqa_audit.py --qa /path/tatdqa_dataset_dev.json \
      --docs /path/tatdqa_docs_dev --out results/tatdqa_dev_audit.json

The official TAT-DQA archive contains `tatdqa_dataset_dev.json` and a
`tatdqa_docs_dev/` folder with one JSON per document plus page images/PDFs.
"""
import argparse, glob, json, os, re
from collections import Counter, defaultdict


def norm(s):
    return re.sub(r"[^a-z0-9.%\-]", "", str(s).lower())


def table_uid(doc):
    return (doc.get("table") or doc.get("doc") or {}).get("uid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", default="results/tatdqa_dev_audit.json")
    a = ap.parse_args()

    qa = json.load(open(a.qa))
    docs = {}
    for p in glob.glob(os.path.join(a.docs, "**", "*.json"), recursive=True):
        d = json.load(open(p))
        docs[os.path.basename(p)[:-5]] = d

    n_q = resolved = ranges_resolved = bad_range = ans_checked = ans_found = 0
    missing_blocks = 0
    pages = Counter()
    words_per_page = []
    table_lines = 0
    line_blocks = 0
    types = Counter()
    missing_docs = 0

    for doc in qa:
        uid = table_uid(doc)
        if uid not in docs:
            missing_docs += 1
            continue
        pages[len(docs[uid]["pages"])] += 1

        # page word lists + block -> page map
        page_words = []
        block_page = {}
        block_text = {}
        for pi, pg in enumerate(docs[uid]["pages"]):
            words = []
            for b in pg["blocks"]:
                block_page[b["uuid"]] = pi
                block_text[b["uuid"]] = b["text"]
                words.extend(b.get("words", {}).get("word_list", []))
                line_blocks += 1
                if sum(bool(re.fullmatch(r"[-+(]?[\d.,]+[)%]?", w)) for w in b["text"].split()) >= 3:
                    table_lines += 1
            page_words.append(words)
            words_per_page.append(len(words))

        for q in doc["questions"]:
            n_q += 1
            types[q["answer_type"]] += 1
            ok = True
            ranges_ok = True
            evidence = []
            for mp in q.get("block_mapping") or []:
                for bu, rng in mp.items():
                    if bu not in block_page:
                        ok = False
                        missing_blocks += 1
                        continue
                    evidence.append(block_text[bu])
                    pi = block_page[bu]
                    wl = page_words[pi]
                    s, e = rng
                    if not (0 <= s < e <= len(wl)):
                        bad_range += 1
                        ranges_ok = False
            if ok:
                resolved += 1
            if ok and ranges_ok:
                ranges_resolved += 1
            if q["answer_type"] in ("span", "multi-span", "count"):
                ans_checked += 1
                ev = " ".join(evidence)
                answers = q["answer"] if isinstance(q["answer"], list) else [q["answer"]]
                if all(norm(x) in norm(ev) for x in answers):
                    ans_found += 1

    out = dict(
        questions=n_q, documents=len(docs), missing_docs=missing_docs,
        pages_per_doc={str(k): v for k, v in sorted(pages.items())},
        avg_words_per_page=round(sum(words_per_page) / max(1, len(words_per_page)), 1),
        max_words_per_page=max(words_per_page or [0]),
        block_mapping_resolved=round(100 * resolved / max(1, n_q), 2),
        word_ranges_in_bounds=round(100 * ranges_resolved / max(1, n_q), 2),
        bad_word_ranges=bad_range,
        missing_blocks=missing_blocks,
        answer_in_evidence=round(100 * ans_found / max(1, ans_checked), 2),
        answer_checked=ans_checked,
        line_blocks=line_blocks, table_like_lines=table_lines,
        answer_types=dict(types),
    )
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved:", a.out)


if __name__ == "__main__":
    main()
