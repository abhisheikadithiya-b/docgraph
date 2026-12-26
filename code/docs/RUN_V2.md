# Run v2 — seeds, serialization modes, official scoring

This is the code package for the pre-registered plan (`PRE_REGISTRATION.md`).
It is backward compatible with the step-5 runs: the default
`--serialize structured --seed 0` reproduces the old prompt exactly.

Phase J (local RTX 4070 7B reference) is separate and runs strictly after
Phase I (test split) and all Kaggle work; its Linux/WSL2 commands are in
`RUN_PHASEJ.md` and its script is `scripts/17_phasej_7b.py`.

## What changed vs step 5

- `--seed` in `04_baseline_text.py` and `07_train_docgraph.py` (model init,
  dropout, data order). Old runs were unseeded.
- `--serialize {structured,flat,shuffle}` in both trainers. `flat` removes
  `|` and newlines from the table string; `shuffle` permutes rows/cells with a
  per-table deterministic seed. The cell boxes, graph and image never change.
- `08_check_cache.py --modes structured flat shuffle` checks all three modes
  token-for-token against the baseline before training; with `--noise_cer` it
  also prints the **measured** CER on real dev cells.
- `--noise_cer` and `--train_frac` in both trainers. Corruption is keyed by
  `(uid, cell id)`, so both models and every seed see the exact same text.
- `09_official_eval.py` re-scores an eval JSON with the official TAT-QA metric
  (pinned commit), prints per-type EM/F1, and does McNemar + paired bootstrap
  when given two files. Empty model outputs (`""`, `" | million"`) are scored
  EM 0 / F1 0 instead of crashing the parser (fixed 2026-12-16). When the
  sample `uid`s are not question uids (old-format files, or DocGraph v2 files
  that stored the table uid), it matches by **verified question order**
  (every question and gold string must match) instead of silently dropping
  duplicate `(q, gold)` samples (fixed 2026-12-16).
- `07_train_docgraph.py` now stores the **question uid** in eval JSON samples
  (it previously stored the table uid, which caused 6 ambiguous samples to be
  skipped by the official scorer; fixed 2026-12-16).
- Eval JSONs now store every sample (the old baseline saved only 200) and
  include `uid`; every run writes `args.json`.
- `11_ocr_calib.py` measures real Tesseract quality on degraded renders.

## 1. Upload the code once

Upload `docgraph-vlm-v2.zip` as a **new** Kaggle dataset, title
`docgraph-v2-code`, Private. Do not overwrite the step-5 dataset; the running
ablation commit still uses it.

## 2. Job notebook contract

Every job is one committed notebook (Save & Run All) with these cells:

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
            continue  # notebook-output copy, not the code dataset
        if not os.path.isfile(os.path.join(scripts, "04_baseline_text.py")):
            continue
        good.append(pkg)
    return good

pkgs = find_pkg("/kaggle/input")
print("package candidates:", pkgs)
if not pkgs:  # dataset uploaded as an unextracted zip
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
shutil.rmtree(dst, ignore_errors=True)   # fresh copy; never copies data/ or out/
shutil.copytree(src, dst, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("data", "out", "*.zip"))
os.chdir(dst)
_scorer = open("scripts/09_official_eval.py").read()
assert "if not parts:" in _scorer and "_order_ok" in _scorer, \
    "old scorer: update docgraph-v2-code to the new version"
print("cwd:", os.getcwd())
print("files:", sorted(os.listdir("scripts"))[:20])
```

```python
# Cell 2 — deps
!pip install -q -U "transformers>=4.44" peft accelerate
```

```python
# Cell 3 — data (train + dev, ~10 min)
!python scripts/01_download_tatqa.py
!python scripts/02_render_tables.py --split train --max_docs 0
!python scripts/02_render_tables.py --split dev --max_docs 0
!python scripts/03_build_graph.py --split train --max_docs 0
!python scripts/03_build_graph.py --split dev --max_docs 0
```

```python
# Cell 4 — prompt gate (must PASS before training)
!python scripts/08_check_cache.py --max_docs 20 --modes structured flat shuffle
```

For a noisy job, repeat the gate with the same rate; it prints the measured CER:

```python
!python scripts/08_check_cache.py --max_docs 20 --modes structured --noise_cer 0.10
```

```python
# Cell 5 — the job (one command)
!python scripts/07_train_docgraph.py --seed 1 --epochs 2 \
    --bs 2 --grad_accum 8 --no_grad_ckpt --eval_bs 16 --log_every 50 \
    --out /kaggle/working/out/j01_dg_clean_s1
```

```python
# Cell 6 — official score + small results zip (JSONs only)
!python scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
    --eval /kaggle/working/out/j01_dg_clean_s1/eval_dev.json
!cd /kaggle/working && zip -qr j01_dg_clean_s1_small.zip \
    out/j01_dg_clean_s1/args.json \
    out/j01_dg_clean_s1/eval_dev.json \
    out/j01_dg_clean_s1/eval_dev.official.json
```

Do **not** zip the whole `out/<job>` folder: it contains adapter weights,
EGPRE weights and optimizer state (hundreds of MB). Only the three small JSONs
(`args.json`, `eval_dev.json`, `eval_dev.official.json`, < 1 MB total) are
needed for the paper and paired statistics. The full folder stays in the
notebook's Kaggle output if the weights are ever needed.

Use **GPU T4 x2** and **Internet: On**. At most **two** GPU notebooks on the
same account at once (Kaggle's concurrent-session limit; each session bills
1 quota hour per wall-clock hour, so two parallel sessions burn 2 h/h —
`PARALLEL_PLAN.md`). Every notebook is run by the person who owns that Kaggle
account; logins are never shared.

## 3. First jobs: LR fairness sweep, then seeds

The LR sweep runs first because the baseline must get the same tuning budget as
DocGraph. Do not launch seed jobs until `LR_FREEZE.md` is written.

### A0 — LR sweep, seed 0, structured (owners A2–A5, 7.5 h total)

All three grid points are rerun under v2 seed handling. The old unseeded 2e-4
runs are pilots only and are **not** used for the freeze.

```python
# j00a — baseline, lr 1e-4 (A2, ~0.8 h)
!python scripts/04_baseline_text.py --lr 1e-4 --seed 0 --epochs 2 \
    --bs 2 --grad_accum 8 --eval_bs 16 --out /kaggle/working/out/j00a_base_lr1e4_s0
```

```python
# j00b — baseline, lr 4e-4 (A3, ~0.8 h)
!python scripts/04_baseline_text.py --lr 4e-4 --seed 0 --epochs 2 \
    --bs 2 --grad_accum 8 --eval_bs 16 --out /kaggle/working/out/j00b_base_lr4e4_s0
```

```python
# j00c — DocGraph, lr 1e-4, lr_egpre tied (A4, ~1.7 h)
!python scripts/07_train_docgraph.py --lr 1e-4 --lr_egpre 1e-4 --seed 0 --epochs 2 \
    --bs 2 --grad_accum 8 --no_grad_ckpt --eval_bs 16 --log_every 50 \
    --out /kaggle/working/out/j00c_dg_lr1e4_s0
```

```python
# j00d — DocGraph, lr 4e-4, lr_egpre tied (A5, ~1.7 h)
!python scripts/07_train_docgraph.py --lr 4e-4 --lr_egpre 4e-4 --seed 0 --epochs 2 \
    --bs 2 --grad_accum 8 --no_grad_ckpt --eval_bs 16 --log_every 50 \
    --out /kaggle/working/out/j00d_dg_lr4e4_s0
```

```python
# j00e — baseline, lr 2e-4 (A2, ~0.8 h)
!python scripts/04_baseline_text.py --lr 2e-4 --seed 0 --epochs 2 \
    --bs 2 --grad_accum 8 --eval_bs 16 --out /kaggle/working/out/j00e_base_lr2e4_s0
```

```python
# j00f — DocGraph, lr 2e-4, lr_egpre tied (A3, ~1.7 h)
!python scripts/07_train_docgraph.py --lr 2e-4 --lr_egpre 2e-4 --seed 0 --epochs 2 \
    --bs 2 --grad_accum 8 --no_grad_ckpt --eval_bs 16 --log_every 50 \
    --out /kaggle/working/out/j00f_dg_lr2e4_s0
```

Each job ends with the official scorer (Cell 6 pattern above). Freeze per model:
highest official dev EM, ties to the lower LR. The winning seed-0 run is also
the clean seed-0 result; only seeds 1–2 remain.

### A0 rescore (only if Cell 6 crashed in `parse_pred`)

If a finished job's Cell 6 died with `IndexError: list index out of range` in
`parse_pred`, the trained output is fine — do **not** retrain. The scorer now
maps empty predictions to `""` (official metric: EM 0 / F1 0). Rescore the
saved `eval_dev.json` in a small CPU notebook:

1. Update the `docgraph-v2-code` dataset to the fixed zip (new version).
2. New notebook `rescore_a0`, Accelerator **None**, Internet **On**.
   Inputs: `docgraph-v2-code` plus the finished job notebooks
   (Add Input → Your Work → Notebooks; their version outputs mount under
   `/kaggle/input/`).
3. Cells 1–2 are the same code/data cells as §2 (Cell 1 includes the scorer
   assert; Cell 2 is `!python scripts/01_download_tatqa.py`), then:

```python
# Cell 3 — score every eval_dev.json found in the mounted outputs
import glob, os, subprocess
evals = sorted(glob.glob("/kaggle/input/**/eval_dev.json", recursive=True))
print("found", len(evals), "eval files")
for ev in evals:
    job = os.path.basename(os.path.dirname(ev))
    outdir = f"/kaggle/working/rescore/{job}"
    os.makedirs(outdir, exist_ok=True)
    print(f"\n===== {job}  ({ev}) =====", flush=True)
    subprocess.run(["python", "scripts/09_official_eval.py",
                    "--gold", "data/tatqa_dataset_dev.json",
                    "--eval", ev, "--out", f"{outdir}/official.json"])
```

```python
# Cell 4 — zip
!cd /kaggle/working && zip -qr rescore_a0.zip rescore
```

No training happens. Send the `OFFICIAL EM ...` blocks and `rescore_a0.zip`.

### Exporting small result JSONs (CPU notebook, ~1 min)

If a finished job only has the full output (or its zip is huge), make a CPU
notebook `export_small`, Accelerator **None**, and attach the finished job
notebooks under **Add Input → Your Work → Notebooks** (committed versions).
Cells 1–2:

```python
# Cell 1 — collect only args.json, eval_dev.json, eval_dev.official.json
import glob, os, shutil, zipfile

WANT = {"eval_dev.json", "eval_dev.official.json", "args.json"}
out = "/kaggle/working/results_small"
shutil.rmtree(out, ignore_errors=True)
found = set()

def save(job, base, src_path=None, data=None):
    d = os.path.join(out, job)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, base)
    if data is not None:
        with open(dst, "wb") as fh:
            fh.write(data)
    else:
        shutil.copy2(src_path, dst)
    print(f"{job}/{base}  {os.path.getsize(dst)} bytes")

for pat in ["/kaggle/input/**/out/*/eval_dev.json",
            "/kaggle/input/**/out/*/eval_dev.official.json",
            "/kaggle/input/**/out/*/args.json"]:
    for f in sorted(glob.glob(pat, recursive=True)):
        job = os.path.basename(os.path.dirname(f))
        base = os.path.basename(f)
        if (job, base) in found:
            continue
        save(job, base, src_path=f)
        found.add((job, base))

# Fallback: attached .zip datasets — read only the small JSON members
for z in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True)):
    try:
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                base = os.path.basename(n)
                parts = n.replace("\\", "/").split("/")
                if base not in WANT or "out" not in parts:
                    continue
                i = len(parts) - 1 - parts[::-1].index("out")
                if i + 2 != len(parts) - 1:
                    continue
                job = parts[i + 1]
                if (job, base) in found:
                    continue
                save(job, base, data=zf.read(n))
                found.add((job, base))
    except zipfile.BadZipFile:
        pass

print("\njobs exported:", sorted({j for j, _ in found}))
```

```python
# Cell 2 — zip (typically < 2 MB for several jobs)
!cd /kaggle/working && zip -qr results_small.zip results_small
!ls -lh /kaggle/working/results_small.zip
```

### j03 — OCR calibration (owner A4, CPU, ~10 min)

Only dev renders are needed:

```python
!apt-get -qq install -y tesseract-ocr
!pip install -q pytesseract rapidfuzz
!python scripts/02_render_tables.py --split dev --max_docs 0
!python scripts/11_ocr_calib.py --split dev --max_docs 12
```

### J01 / J02 — clean seeds, after the freeze

Use the frozen LR. If 2e-4 won, these are exactly:

```python
# j01 — DocGraph clean, seed 1 (A2, ~1.7 h)
!python scripts/07_train_docgraph.py --seed 1 --epochs 2 \
    --bs 2 --grad_accum 8 --no_grad_ckpt --eval_bs 16 --log_every 50 \
    --out /kaggle/working/out/j01_dg_clean_s1

# j02 — baseline clean, seed 1 (A3, ~0.8 h)
!python scripts/04_baseline_text.py --seed 1 --epochs 2 \
    --bs 2 --grad_accum 8 --eval_bs 16 \
    --out /kaggle/working/out/j02_base_clean_s1
```

If a different LR won, add `--lr <frozen>` (and `--lr_egpre <frozen>` for
DocGraph) and rerun the affected seed-0 run as well.

## 4. What to paste back

- A0 jobs: the `OFFICIAL EM ...` block for each of the six runs, and each
  version's total duration. These are the LR-freeze evidence.
- J01/J02: the final `=== ... ===` block, the `OFFICIAL EM ...` block, and the
  version's total duration.
- J03: the `=== mean by level ===` table and `data/ocr_calib.json`.
- Noisy jobs: the `measured CER ...` line printed by Cell 4.
- If a job fails: the last ~30 lines of the traceback, not the whole log.
