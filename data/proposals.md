# Part 8 — Proposals only (NOT applied)

Date: 2026-12-25. **Status: PROPOSALS ONLY.** No repository file was edited, no patch was applied, `docgraph-vlm-v2.zip` was not rebuilt, and no training/Kaggle job was launched. The only execution done was a read-only dry run of proposed code in copies under `/tmp/opencode/proposal_test/` (repo untouched), reported in (a).

## (a) Text baseline with cell coordinates

### Where the prompt-building code lives

- `tatqa_utils.py:151-170` — `ordered_rows(cells, mode, uid)`: builds rows keyed by `c["row"]`; `structured` sorts rows and cells by `(col, text)`; `flat` uses the same order; `shuffle` shuffles row keys and cells within each row with `random.Random(zlib.crc32(str(uid)))`.
- `04_baseline_text.py:21-26` — `linearize(meta, mode)`: calls `ordered_rows(...)`; `flat` joins all cell texts with `" "`; other modes join cells with `" | "` and rows with `"\n"`. `encode()` at `04_baseline_text.py:61-67` wraps this as `"Table:\n" + table + ("\nText:\n" + par)` and adds the head/question tail. `--serialize` choices are at `04_baseline_text.py:114`.
- `07_train_docgraph.py:64-90` — `table_text_with_spans(meta, mode)`: mirrors `linearize()` and records a character span per cell id; `build_table_cache()` at `07_train_docgraph.py:92-157` tokenizes that exact context and builds `node_map` from the spans; `replace_chunks` ordering is built at `07_train_docgraph.py:133-146`. `--serialize` choices are at `07_train_docgraph.py:231`.
- `08_check_cache.py:27-32` — `baseline_linearize(meta, mode)` independently mirrors `04_baseline_text.py:linearize()`; `--modes` choices are at `08_check_cache.py:68-69`; the gate compares `cache["ctx_ids"] == expected` at `08_check_cache.py:101-108`.

### Proposed mode

- **New flag value:** `--serialize shuffle_rc` (training/rendering script: `04_baseline_text.py`; DocGraph mirror: `07_train_docgraph.py`; gate: `--modes ... shuffle_rc` in `08_check_cache.py`).
- **Order:** identical deterministic permutation to `shuffle` (same `ordered_rows` branch and same `random.Random(zlib.crc32(...))` seed), so shuffled order is kept.
- **Serialization:** identical separators to `shuffle`/`structured` (`" | "` between cells, `"\n"` between rows), but **every cell** in `meta["cells"]` — including cells whose `text` is `""` — is prefixed with `[r{row}c{col}] ` using the original 0-based `row` and `col` values stored in the rendered JSON (`02_render_tables.py` writes `row`/`col` starting at 0). The cell's own text is unchanged after the prefix; paragraph text is unchanged; graph node features (`cell_text_ids`) still tokenize the raw cell text without the prefix.
- **Span handling in `07_train_docgraph.py`:** `text = cell_text(c, mode)` is assigned before `start = pos`; therefore the recorded span covers prefix + cell text, and prefix tokens map to the cell node in `node_map` (useful for `--cell_mode add`).
- **Assumption / format choice:** prefix format is `[r{row}c{col}] ` (example `[r4c1] `, `[r0c2] 2019`). If you want 1-based indices or a different format such as `(row,col)`, only the f-string in `cell_text()` changes. If you want structured order with coordinates rather than shuffled order, that is a different mode name than `shuffle_rc`; say before applying.

Example output on dev table `uid=001e29d7-77e9-4434-9a3d-f72ef640fa79` (first 5 rows from a temp dry run of the proposed code):

```text
[r4c1]  | [r4c2] 24.9 | [r4c3] 25.4 | [r4c0] Total
[r0c1]  | [r0c0]  | [r0c3] 2018 | [r0c2] 2019
[r3c0] Ireland | [r3c3] 0.5 | [r3c1]  | [r3c2] 0.4
[r2c2] 24.5 | [r2c0] UK | [r2c3] 24.9 | [r2c1] 
[r1c1] Note | [r1c2] £m | [r1c3] £m | [r1c0] 
```

### Full diff

```diff
--- a/tatqa_utils.py
+++ b/tatqa_utils.py
@@ -148,18 +148,26 @@
     return (zlib.crc32(str(uid).encode("utf-8")) % 10000) < int(frac * 10000)
 
 
+def cell_text(c, mode="structured"):
+    """Cell text as written into the prompt; shuffle_rc prefixes original row/col."""
+    if mode == "shuffle_rc":
+        return f"[r{c['row']}c{c['col']}] {c['text']}"
+    return c["text"]
+
+
 def ordered_rows(cells, mode="structured", uid=""):
     """Row/cell order used by BOTH trainers.
 
     structured  rows sorted by row id, cells by (col, text) -> the original prompt
     flat        same order; the caller drops all row/column separators
     shuffle     deterministic per-table permutation (identical in both trainers)
+    shuffle_rc  same permutation as shuffle; cell_text() prefixes original row/col
     """
     rows = {}
     for c in cells:
         rows.setdefault(c["row"], []).append(c)
     keys = sorted(rows)
-    if mode == "shuffle":
+    if mode in ("shuffle", "shuffle_rc"):
         rng = random.Random(zlib.crc32(str(uid).encode("utf-8")))
         rng.shuffle(keys)
         for k in keys:
--- a/04_baseline_text.py
+++ b/04_baseline_text.py
@@ -14,15 +14,15 @@
 os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
 from collections import Counter, defaultdict
 from tatqa_utils import (make_train_target, finalize_prediction, ordered_rows,
-                         apply_noise, keep_uid)
+                         apply_noise, keep_uid, cell_text)
 
 
 # ---------------- data ----------------
 def linearize(meta, mode="structured"):
     rows = ordered_rows(meta["cells"], mode, meta.get("uid", ""))
     if mode == "flat":
-        return " ".join(c["text"] for _, cells in rows for c in cells)
-    return "\n".join(" | ".join(c["text"] for c in cells) for _, cells in rows)
+        return " ".join(cell_text(c, mode) for _, cells in rows for c in cells)
+    return "\n".join(" | ".join(cell_text(c, mode) for c in cells) for _, cells in rows)
 
 
 def ans_to_text(ans, scale):
@@ -111,7 +111,7 @@
     ap.add_argument("--no_paragraphs", action="store_true")
     ap.add_argument("--no_calc", action="store_true", help="arithmetic: answer directly (no formula)")
     ap.add_argument("--max_ctx", type=int, default=900)
-    ap.add_argument("--serialize", choices=["structured", "flat", "shuffle"],
+    ap.add_argument("--serialize", choices=["structured", "flat", "shuffle", "shuffle_rc"],
                     default="structured", help="how the table is written into the prompt")
     ap.add_argument("--seed", type=int, default=0, help="model init / dropout / data order")
     ap.add_argument("--noise_cer", type=float, default=0.0,
--- a/07_train_docgraph.py
+++ b/07_train_docgraph.py
@@ -27,7 +27,7 @@
 
 sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
 from tatqa_utils import (make_train_target, finalize_prediction, ordered_rows,
-                         apply_noise, keep_uid)
+                         apply_noise, keep_uid, cell_text)
 from docgraph_model import EGPRE, FrozenSigLIP
 
 
@@ -75,7 +75,7 @@
     parts, spans, pos = [], {}, 0
     for ri, (_, items) in enumerate(rows):
         for k, c in enumerate(items):
-            text = c["text"]
+            text = cell_text(c, mode)
             start = pos
             parts.append(text)
             pos += len(text)
@@ -228,7 +228,7 @@
     ap.add_argument("--zero_boxes", action="store_true", help="post-hoc: zero cell boxes before EGPRE")
     ap.add_argument("--cell_mode", choices=["add", "replace"], default="add")
     ap.add_argument("--max_ctx", type=int, default=900, help="token budget for table + paragraphs")
-    ap.add_argument("--serialize", choices=["structured", "flat", "shuffle"],
+    ap.add_argument("--serialize", choices=["structured", "flat", "shuffle", "shuffle_rc"],
                     default="structured", help="how the table is written into the prompt")
     ap.add_argument("--seed", type=int, default=0, help="model init / dropout / data order")
     ap.add_argument("--noise_cer", type=float, default=0.0,
--- a/08_check_cache.py
+++ b/08_check_cache.py
@@ -13,7 +13,7 @@
 HERE = os.path.dirname(os.path.abspath(__file__))
 sys.path.insert(0, HERE)
 from transformers import AutoTokenizer
-from tatqa_utils import ordered_rows, corrupt_text
+from tatqa_utils import ordered_rows, corrupt_text, cell_text
 
 # module names cannot start with a digit, so load 07_train_docgraph.py by path
 _spec = importlib.util.spec_from_file_location(
@@ -27,8 +27,8 @@
 def baseline_linearize(meta, mode="structured"):
     rows = ordered_rows(meta["cells"], mode, meta.get("uid", ""))
     if mode == "flat":
-        return " ".join(c["text"] for _, cells in rows for c in cells)
-    return "\n".join(" | ".join(c["text"] for c in cells) for _, cells in rows)
+        return " ".join(cell_text(c, mode) for _, cells in rows for c in cells)
+    return "\n".join(" | ".join(cell_text(c, mode) for c in cells) for _, cells in rows)
 
 
 def _lev(a, b):
@@ -66,7 +66,7 @@
     ap.add_argument("--max_docs", type=int, default=5, help="tables per split; 0 = all")
     ap.add_argument("--max_ctx", type=int, default=900)
     ap.add_argument("--modes", nargs="+", default=["structured"],
-                    choices=["structured", "flat", "shuffle"])
+                    choices=["structured", "flat", "shuffle", "shuffle_rc"])
     ap.add_argument("--noise_cer", type=float, default=0.0,
                     help="check the prompt gate under the same OCR-like corruption as training")
     a = ap.parse_args()
```

### Files touched / not touched

| File | Change |
|---|---|
| `tatqa_utils.py` | add `cell_text()` helper; treat `shuffle_rc` as `shuffle` in `ordered_rows()` |
| `04_baseline_text.py` | import/use `cell_text()` in `linearize()`; add `shuffle_rc` to `--serialize` choices |
| `07_train_docgraph.py` | import/use `cell_text()` in `table_text_with_spans()`; add `shuffle_rc` to `--serialize` choices |
| `08_check_cache.py` | import/use `cell_text()` in `baseline_linearize()`; add `shuffle_rc` to `--modes` choices |
| `docgraph-vlm-v2.zip` (packaging artifact) | rebuild the code dataset zip from the patched `scripts/` and upload as a new private dataset version so notebook Cell 1 copies patched code (not done here) |

Not touched: `15_benchmark.py` (its baseline systems are hard-coded to `structured`/`flat`; `--docgraph_serialize` only feeds DocGraph systems, so benchmarking the new baseline mode through `15_benchmark.py` would need a separate change); `finqa-code-v1/scripts/` (separate FinQA copies, not TAT-QA); `docgraph-vlm/scripts/` (old step-5 copy). No new script is required for the coordinate baseline: only these edits to existing scripts.

### Prompt-consistency gate confirmation

`08_check_cache.py` computes `expected` from `baseline_linearize(m, mode)` (`08_check_cache.py:101-103`) and compares it to `build_table_cache(m, g, tok, True, max_ctx, 64, mode)` (`08_check_cache.py:104-108`), which calls `table_text_with_spans(meta, mode)`. With the diff above:

- both serializers call the same `ordered_rows(..., "shuffle_rc")` (same shuffle permutation) and the same `cell_text(c, mode)` prefix, so the context strings are identical;
- `table_text_with_spans` counts the prefix in `pos`, so `node_map` length still equals `len(ctx_ids)`.

**Dry-run confirmation (temp copy only, repo untouched):** patched copies of the four files were placed in `/tmp/opencode/proposal_test/new_scripts/`; only `docgraph_model` was stubbed (this local machine has no torch installed) so `07` could be imported for the gate. Using the local `Qwen/Qwen2.5-0.5B-Instruct` tokenizer snapshot (`7ae557604adf67be50417f59c2c2f167def9a775`), 20 tables per split (train/dev), and the proposed gate command:

```text
08_check_cache.py --max_docs 20 --modes structured flat shuffle shuffle_rc
[structured] PASS 40/40
[flat] PASS 40/40
[shuffle] PASS 40/40
[shuffle_rc] PASS 40/40
PASS: 160/160 checked tables have exactly the baseline context tokens.
```

Existing modes are byte-for-byte unchanged (40/40 each); `shuffle_rc` passes 40/40. On Kaggle the real gate should be rerun after rebuilding the code zip (`08_check_cache.py --max_docs 20 --modes structured flat shuffle shuffle_rc`), which requires the actual patched package and tokenizer.

**Caveat for `07_train_docgraph.py --cell_mode replace`:** in `replace` mode each cell is replaced by one `z_i` token (`07_train_docgraph.py:133-146`); the diff only makes the ordering follow `shuffle_rc` (same as `shuffle`). It does **not** emit coordinate-prefix tokens in `replace` mode. The text baseline uses `04_baseline_text.py` (text prompt), and the `08` gate compares `ctx_ids` from the add-style table text, so this does not affect the proposed baseline or the gate.

## (b) Capacity-matched baseline

### Which flag sets LoRA rank

- `04_baseline_text.py:125`: `ap.add_argument("--rank", type=int, default=16)`.
- `04_baseline_text.py:157-159`: `LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])`. Target modules are hard-coded, not a flag. `lora_alpha` automatically becomes `2 * rank`.
- `j00e` evidence: `results_small.zip` member `results_small/j00e_base_lr2e4_s0/args.json` has `"rank": 16`; `full_text_outputs.zip` member `out/j00e_base_lr2e4_s0/adapter_config.json` has `"r": 16`, `"lora_alpha": 32`, `"target_modules": ["down_proj","gate_proj","o_proj","q_proj","up_proj","v_proj","k_proj"]`, `"bias": "none"`, `"modules_to_save": null`.

### Arithmetic from Qwen2.5-0.5B shapes

Shape source: local cached Qwen2.5-0.5B-Instruct snapshot `config.json` (`/home/adithiya/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775/config.json`): `hidden_size=896`, `intermediate_size=4864`, `num_hidden_layers=24`, `num_attention_heads=14`, `num_key_value_heads=2`, `vocab_size=151936`, `tie_word_embeddings=true`. `head_dim` is not a key in this config; it is derived as `896 / 14 = 64`; K/V width = `2 * 64 = 128`. (This derivation is validated below by reproducing the logged r=16 parameter count exactly.)

For LoRA rank `r`, each adapted linear layer with `in_features = i`, `out_features = o` has `r*i` A parameters + `o*r` B parameters = `r*(i+o)`.

| Module | in×out | LoRA params |
|---|---:|---:|
| `q_proj` | 896×896 | `r*(896+896) = 1,792r` |
| `k_proj` | 896×128 | `r*(896+128) = 1,024r` |
| `v_proj` | 896×128 | `r*(896+128) = 1,024r` |
| `o_proj` | 896×896 | `r*(896+896) = 1,792r` |
| `gate_proj` | 896×4864 | `r*(896+4864) = 5,760r` |
| `up_proj` | 896×4864 | `r*(896+4864) = 5,760r` |
| `down_proj` | 4864×896 | `r*(4864+896) = 5,760r` |
| **per layer** | | **22,912r** |
| **24 layers** | | **549,888r** |

Validation at `r=16`: `549,888 * 16 = 8,798,208` trainable parameters. This exactly matches the logs: `j20-docgraph-shuffle.log` and `j56-notebook.log` print `trainable params: 8,798,208 || all params: 502,830,976 || trainable%: 1.7497`; `benchmark.json` reports `params_trainable: 8798208` for both `structured` and `flat` baseline systems. It also matches `j00e`'s `adapter_config.json` (`r=16`, 7 target modules, no bias/modules_to_save).

DocGraph capacity target: `paper_outputs_bundle_2026-12-22/j78_efficiency/benchmark.json` → `systems` entry `docgraph` has `params_trainable: 31229569` (31,229,569 ≈ 31.2M); `j20-docgraph-shuffle.log` prints `EGPRE + RGAT params: 22.4 M`. Exact non-LoRA trainable = `31,229,569 - 8,798,208 = 22,431,361` (the EGPRE/RGAT part). A baseline with LoRA only has `549,888 * r` trainable parameters:

- target rank `r = 31,229,569 / 549,888 = 56.7926...`
- `r = 56`: `549,888 * 56 = 30,793,728` (−435,841 vs 31,229,569; −1.40%)
- `r = 57`: `549,888 * 57 = 31,343,616` (+114,047 vs 31,229,569; +0.37%)

**Recommended rank: 57** (closest integer rank to 31.2M; 31.34M trainable). Rank 57 also sets `lora_alpha = 2 * 57 = 114` via `04_baseline_text.py:158`; target modules, dropout, bias and all other settings stay identical.

### Exact `args.json` changes from j00e

`j00e` `args.json` (from `results_small.zip` member `results_small/j00e_base_lr2e4_s0/args.json`) has 22 fields. Only these **two** fields change:

| Field | j00e value | capacity-matched value |
|---|---|---|
| `rank` | `16` | `57` |
| `out` | `"/kaggle/working/out/j00e_base_lr2e4_s0"` | new output dir, e.g. `"/kaggle/working/out/jXX_base_rank57_s0"` (replace `jXX` with the assigned job id) |

All other 20 fields remain exactly as in j00e: `adapter: ""`, `bs: 2`, `epochs: 2`, `eval_bs: 16`, `eval_only: false`, `eval_split: "dev"`, `grad_accum: 8`, `grad_ckpt: false`, `lr: 0.0002`, `max_ctx: 900`, `max_eval: 0`, `max_train: 0`, `model: "Qwen/Qwen2.5-0.5B-Instruct"`, `no_calc: false`, `no_paragraphs: false`, `noise_cer: 0.0`, `save_every: 200`, `seed: 0`, `serialize: "structured"`, `train_frac: 1.0`, `train_split: "train"`. (That is 20 unchanged + 2 changed = 22 fields; `lora_alpha` is not in `args.json`.)

## (c) Notebook cells for both runs

Following the existing job-notebook contract in `RUN_V2.md:44-138` / `j20-docgraph-shuffle.json` (Cells 1–6: find/copy code package, deps, data prep, prompt gate, one training command, official score + small zip). Both runs use **GPU T4 x2** and **Internet: On** per `RUN_V2.md:140-142`. Both notebooks attach the **rebuilt** `docgraph-v2-code` dataset containing the (a) patch; run B needs no script change for `--rank`, but using the same rebuilt package keeps code identical between runs.

No new script is required for either run. The only prerequisite outside the cells is approval to apply the (a) diff to the active scripts, rebuild `docgraph-vlm-v2.zip`, and upload it as a new private Kaggle dataset version. I have not done that and will not launch anything. If you later want a helper script that does not exist (for example a separate script to build the zip or compare args), I will ask before creating it.

Replace `jXX` in output paths/zip names with the assigned job IDs before saving/running.

### Notebook A — text baseline with cell coordinates (`shuffle_rc`)

```python
# Cell 1 — find the code package in /kaggle/input (any dataset slug)
import glob, os, shutil
print("mounted inputs:", sorted(os.listdir("/kaggle/input")))

def find_pkg(root):
    good = []
    for c in sorted(glob.glob(root + "/**/09_official_eval.py", recursive=True)):
        scripts = os.path.dirname(c)
        pkg = os.path.dirname(scripts)
        if os.path.basename(scripts) != "scripts":
            continue
        if os.path.isdir(os.path.join(pkg, "data")) or os.path.isdir(os.path.join(pkg, "out")):
            continue
        if not os.path.isfile(os.path.join(scripts, "04_baseline_text.py")):
            continue
        good.append(pkg)
    return good

pkgs = find_pkg("/kaggle/input")
print("package candidates:", pkgs)
if not pkgs:
    zips = sorted(glob.glob("/kaggle/input/**/docgraph-vlm-v2*.zip", recursive=True))
    print("zip candidates:", zips)
    if zips:
        shutil.rmtree("/kaggle/working/code_unzip", ignore_errors=True)
        shutil.unpack_archive(zips[0], "/kaggle/working/code_unzip")
        pkgs = find_pkg("/kaggle/working/code_unzip")
        print("package candidates after unzip:", pkgs)

assert pkgs, "code package not found — attach docgraph-v2-code (Input -> Datasets)"
src = pkgs[0]
dst = "/kaggle/working/docgraph-vlm-v2"
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(src, dst, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("data", "out", "*.zip"))
os.chdir(dst)
_scorer = open("scripts/09_official_eval.py").read()
_trainer = open("scripts/07_train_docgraph.py").read()
_base = open("scripts/04_baseline_text.py").read()
_gate = open("scripts/08_check_cache.py").read()
assert "if not parts:" in _scorer and "_order_ok" in _scorer, \
    "old scorer: update docgraph-v2-code to the new version"
assert 'qid=q["uid"]' in _trainer and 'e.get("qid"' in _trainer, \
    "old trainer: update docgraph-v2-code to the new version"
assert '"shuffle_rc"' in _base and '"shuffle_rc"' in _trainer and '"shuffle_rc"' in _gate, \
    "old package: rebuild docgraph-vlm-v2.zip with the shuffle_rc patch from proposals.md"
print("cwd:", os.getcwd())
print("files:", sorted(os.listdir("scripts"))[:20])
```

```python
# Cell 2 — deps
!pip install -q -U "transformers>=4.44" peft accelerate
```

```python
# Cell 3 — data prep (~10 min)
!python scripts/01_download_tatqa.py
!python scripts/02_render_tables.py --split train --max_docs 0
!python scripts/02_render_tables.py --split dev --max_docs 0
!python scripts/03_build_graph.py --split train --max_docs 0
!python scripts/03_build_graph.py --split dev --max_docs 0
```

```python
# Cell 4 — prompt gate (must PASS 160/160 for 4 modes x 20 tables x 2 splits)
!python scripts/08_check_cache.py --max_docs 20 --modes structured flat shuffle shuffle_rc
```

```python
# Cell 5 — coordinate baseline (shuffle order + original row/col prefix)
!python scripts/04_baseline_text.py --serialize shuffle_rc --lr 2e-4 --seed 0 --epochs 2 \
    --bs 2 --grad_accum 8 --eval_bs 16 --out /kaggle/working/out/jXX_base_shuf_rc_s0
```

```python
# Cell 6 — official score + small results zip (JSONs only)
!python scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
    --eval /kaggle/working/out/jXX_base_shuf_rc_s0/eval_dev.json
!cd /kaggle/working && zip -qr jXX_base_shuf_rc_s0_small.zip \
    out/jXX_base_shuf_rc_s0/args.json \
    out/jXX_base_shuf_rc_s0/eval_dev.json \
    out/jXX_base_shuf_rc_s0/eval_dev.official.json
```

### Notebook B — capacity-matched baseline (LoRA rank 57)

```python
# Cell 1 — find the code package in /kaggle/input (any dataset slug)
import glob, os, shutil
print("mounted inputs:", sorted(os.listdir("/kaggle/input")))

def find_pkg(root):
    good = []
    for c in sorted(glob.glob(root + "/**/09_official_eval.py", recursive=True)):
        scripts = os.path.dirname(c)
        pkg = os.path.dirname(scripts)
        if os.path.basename(scripts) != "scripts":
            continue
        if os.path.isdir(os.path.join(pkg, "data")) or os.path.isdir(os.path.join(pkg, "out")):
            continue
        if not os.path.isfile(os.path.join(scripts, "04_baseline_text.py")):
            continue
        good.append(pkg)
    return good

pkgs = find_pkg("/kaggle/input")
print("package candidates:", pkgs)
if not pkgs:
    zips = sorted(glob.glob("/kaggle/input/**/docgraph-vlm-v2*.zip", recursive=True))
    print("zip candidates:", zips)
    if zips:
        shutil.rmtree("/kaggle/working/code_unzip", ignore_errors=True)
        shutil.unpack_archive(zips[0], "/kaggle/working/code_unzip")
        pkgs = find_pkg("/kaggle/working/code_unzip")
        print("package candidates after unzip:", pkgs)

assert pkgs, "code package not found — attach docgraph-v2-code (Input -> Datasets)"
src = pkgs[0]
dst = "/kaggle/working/docgraph-vlm-v2"
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(src, dst, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("data", "out", "*.zip"))
os.chdir(dst)
_scorer = open("scripts/09_official_eval.py").read()
_trainer = open("scripts/07_train_docgraph.py").read()
_base = open("scripts/04_baseline_text.py").read()
_gate = open("scripts/08_check_cache.py").read()
assert "if not parts:" in _scorer and "_order_ok" in _scorer, \
    "old scorer: update docgraph-v2-code to the new version"
assert 'qid=q["uid"]' in _trainer and 'e.get("qid"' in _trainer, \
    "old trainer: update docgraph-v2-code to the new version"
assert '"shuffle_rc"' in _base and '"shuffle_rc"' in _trainer and '"shuffle_rc"' in _gate, \
    "old package: rebuild docgraph-vlm-v2.zip with the shuffle_rc patch from proposals.md"
print("cwd:", os.getcwd())
print("files:", sorted(os.listdir("scripts"))[:20])
```

```python
# Cell 2 — deps
!pip install -q -U "transformers>=4.44" peft accelerate
```

```python
# Cell 3 — data prep (~10 min)
!python scripts/01_download_tatqa.py
!python scripts/02_render_tables.py --split train --max_docs 0
!python scripts/02_render_tables.py --split dev --max_docs 0
!python scripts/03_build_graph.py --split train --max_docs 0
!python scripts/03_build_graph.py --split dev --max_docs 0
```

```python
# Cell 4 — prompt gate (must PASS 120/120 before training)
!python scripts/08_check_cache.py --max_docs 20 --modes structured flat shuffle
```

```python
# Cell 5 — capacity-matched baseline (LoRA rank 57; same target modules as j00e)
!python scripts/04_baseline_text.py --rank 57 --serialize structured --lr 2e-4 --seed 0 \
    --epochs 2 --bs 2 --grad_accum 8 --eval_bs 16 \
    --out /kaggle/working/out/jXX_base_rank57_s0
```

```python
# Cell 6 — official score + small results zip (JSONs only)
!python scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
    --eval /kaggle/working/out/jXX_base_rank57_s0/eval_dev.json
!cd /kaggle/working && zip -qr jXX_base_rank57_s0_small.zip \
    out/jXX_base_rank57_s0/args.json \
    out/jXX_base_rank57_s0/eval_dev.json \
    out/jXX_base_rank57_s0/eval_dev.official.json
```
