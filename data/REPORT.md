# DocGraph paper — data collection report

Date: 2026-12-25. Source repository: `/home/adithiya/Downloads/doc` (read-only; no repository file was edited). No training/Kaggle job was launched and nothing was submitted. All local CPU-only scratch work was done under `/tmp/opencode/`. The only new files in the repository are inside `./paper_data_for_claude/` and the final `./paper_data_for_claude.zip`.

The output folder contains: `REPORT.md`, `runtimes.csv`, `versions.json`, `truncation.csv`, `preprocessing_cost.csv`, `licences.csv`, `references_check.csv`, `tatdqa_summaries.csv`, `proposals.md`. A hidden `.directory` file was auto-created by the desktop environment in this folder (contents: `[Desktop Entry]\nIcon=/home/adithiya/FolderIcons/icons/img29.png`); it was not deleted and is excluded from the zip.

## Status table

| Part | Status | What is missing |
|---|---|---|
| 1. Runtimes and compute (`runtimes.csv`) | PARTIAL | 16 of 54 jobs have UNKNOWN runtime/start/end/GPU (older account jobs and FinQA pilot; no log found). GPU type is explicit only for j49 and j78 (`Tesla T4 x2`); all others UNKNOWN. 19 jobs are archive-derived, not log-derived (see notes). |
| 2. Package versions (`versions.json`) | PARTIAL | Requested examples: j20 log exists but prints no versions; j00f, j00e and j22 logs are missing. No fetched log prints pandas, numpy or scipy. Closest documented DocGraph training/post-hoc logs: j66/j67/j74/j75/j76/j77/j79 (torch, transformers, peft only) and j56 (adds accelerate, PIL); baseline logs j38/j39/j39b print only pymupdf/tesseract. |
| 3. Prompt truncation (`truncation.csv`) | DONE | None. Exact prompt functions imported; tokenizer loaded locally; all 9 split×mode rows and 9 dev tercile rows computed. |
| 4. Preprocessing cost (`preprocessing_cost.csv`) | DONE | None. Timed on 278 dev tables, 3 repeats each, local CPU-only machine (NOT Kaggle). |
| 5. Licences (`licences.csv`) | PARTIAL | TAT-DQA repository has no code licence file (GitHub API license=null; README only states the dataset licence CC BY 4.0). Exact licence string for TAT-DQA code is UNKNOWN. |
| 6. Reference check (`references_check.csv`) | DONE | None for verification. Entry 4 is a MISMATCH: "RobuT" is the system name, not an author; venue was missing (correct: Zhao et al., ACL 2023 Long Papers, pp. 6064–6081). |
| 7. TAT-DQA summaries (`tatdqa_summaries.csv`) | DONE | None. Read directly from six `results/phaseE/*/eval_dev.official.json`; nothing rescored. |
| 8. Proposals (`proposals.md`) | DONE (proposals only, not applied) | Nothing applied or launched. Rebuilding/uploading `docgraph-vlm-v2.zip` and assigned job IDs/out dirs require your approval before any run. |

## Part 1 — Runtimes and compute

File: `runtimes.csv` (54 job rows + 3 total rows). Method: attempts used `kaggle kernels list --mine`, `kaggle kernels status <slug>`, `kaggle kernels output <slug> -p <dir>` (logs saved under `/tmp/opencode/kaggle_logs*`), plus saved small/full archives under `/home/adithiya/Downloads/` and repository records. For logs, the log JSON per-line timestamp is elapsed seconds since kernel start (epoch 0); start/end are reported as log-relative `+HH:MM:SS.ss`, and runtime = last minus first timestamp (`derived from log timestamps`). When no log exists but a zip archive has internal timestamps, runtime is last minus first archive timestamp (`derived from archive timestamps`, naive archive times without asserted timezone). Planned hours were never mixed in. `version-page/log` values: only quoted log timing lines (j48) are separated into `quoted_timing_value`/`quoted_timing_hours`; the primary row value is still the log-span derivation.

Summary:
- Log-derived: 19 rows, total **36.1636 h**.
- Archive-derived: 19 rows, total **28.7910 h**.
- UNKNOWN: 16 rows (j00a–j00f, j01, j02, j04, j05, j68, j73, x00–x03).
- Total over all 38 rows with a value: **64.9546 h** (excludes the 16 UNKNOWN rows; no planned values included).

Job table (full per-row `source_detail`, `gpu_source_note`, quoted timing and zip-interval cross-checks are in `runtimes.csv`):

| job | GPU type | start | end | runtime (h) | value class | source (full detail in runtimes.csv) |
|---|---|---|---|---|---|---|
| j00a | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j00b | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j00c | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j00d | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j00e | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j00f | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j01 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j02 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j04 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j05 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j06 | UNKNOWN | 2026-12-17 04:03:08 | 2026-12-17 05:36:00 | 1.5478 | derived from archive timestamps | /home/adithiya/Downloads/j06_dg_flat_s0_small.zip |
| j07 | UNKNOWN | 2026-12-17 04:07:12 | 2026-12-17 05:40:26 | 1.5539 | derived from archive timestamps | /home/adithiya/Downloads/j07_dg_flat_s1_small.zip |
| j08 | UNKNOWN | 2026-12-17 05:53:56 | 2026-12-17 07:26:24 | 1.5411 | derived from archive timestamps | /home/adithiya/Downloads/j08_dg_flat_s2_small.zip |
| j09 | UNKNOWN | 2026-12-17 05:56:26 | 2026-12-17 07:11:34 | 1.2522 | derived from archive timestamps | /home/adithiya/Downloads/j09_base_flat_s0_small.zip |
| j10 | UNKNOWN | 2026-12-17 06:08:46 | 2026-12-17 07:19:02 | 1.1711 | derived from archive timestamps | /home/adithiya/Downloads/j10_base_flat_s1_small.zip |
| j11 | UNKNOWN | 2026-12-17 06:12:56 | 2026-12-17 07:27:22 | 1.2406 | derived from archive timestamps | /home/adithiya/Downloads/j11_base_flat_s2_small.zip |
| j12 | UNKNOWN | 2026-12-18 00:44:26 | 2026-12-18 02:33:54 | 1.8244 | derived from archive timestamps | /home/adithiya/Downloads/j12_dg_char10_s0_small.zip |
| j13 | UNKNOWN | 2026-12-18 00:39:10 | 2026-12-18 02:29:08 | 1.8328 | derived from archive timestamps | /home/adithiya/Downloads/j13_dg_char10_s1_small.zip |
| j14 | UNKNOWN | 2026-12-18 00:52:10 | 2026-12-18 02:19:00 | 1.4472 | derived from archive timestamps | /home/adithiya/Downloads/j14_base_char10_s0_small.zip |
| j15 | UNKNOWN | 2026-12-18 00:54:38 | 2026-12-18 02:23:12 | 1.4761 | derived from archive timestamps | /home/adithiya/Downloads/j15_base_char10_s1_small.zip |
| j16 | UNKNOWN | +00:00:08.83 | +01:53:28.98 | 1.8889 | derived from log timestamps | /tmp/opencode/kaggle_logs/j16-docgraph-char20.log |
| j17 | UNKNOWN | +00:00:09.18 | +01:53:06.42 | 1.8826 | derived from log timestamps | /tmp/opencode/kaggle_logs/j17-docgraph-char20.log |
| j18 | UNKNOWN | 2026-12-18 02:29:34 | 2026-12-18 04:04:58 | 1.5900 | derived from archive timestamps | /home/adithiya/Downloads/j18_base_char20_s0_small.zip |
| j19 | UNKNOWN | 2026-12-18 02:30:28 | 2026-12-18 04:04:44 | 1.5711 | derived from archive timestamps | /home/adithiya/Downloads/j19_base_char20_s1_small.zip |
| j20 | UNKNOWN | +00:00:08.05 | +01:37:53.92 | 1.6294 | derived from log timestamps | /tmp/opencode/kaggle_logs/j20-docgraph-shuffle.log |
| j21 | UNKNOWN | +00:00:08.38 | +01:38:35.79 | 1.6409 | derived from log timestamps | /tmp/opencode/kaggle_logs/j21-docgraph-shuffle.log |
| j22 | UNKNOWN | 2026-12-18 04:13:24 | 2026-12-18 05:28:18 | 1.2483 | derived from archive timestamps | /home/adithiya/Downloads/j22_base_shuf_s0_small.zip |
| j23 | UNKNOWN | 2026-12-18 04:14:48 | 2026-12-18 05:30:42 | 1.2650 | derived from archive timestamps | /home/adithiya/Downloads/j23_base_shuf_s1_small.zip |
| j24 | UNKNOWN | 2026-12-18 06:30:34 | 2026-12-18 07:58:22 | 1.4633 | derived from archive timestamps | /home/adithiya/Downloads/j24_dg_flat_nograph_s0_small.zip |
| j25 | UNKNOWN | 2026-12-18 06:31:58 | 2026-12-18 07:53:36 | 1.3606 | derived from archive timestamps | /home/adithiya/Downloads/j25_dg_flat_novision_s0_small.zip |
| j26 | UNKNOWN | +00:00:14.08 | +01:32:50.95 | 1.5436 | derived from log timestamps | /tmp/opencode/kaggle_logs/j26-docgraph-flat.log |
| j36 | UNKNOWN | 2026-12-18 08:51:48 | 2026-12-18 11:34:32 | 2.7122 | derived from archive timestamps | /home/adithiya/Downloads/j36_dg_tatdqa_s0_small.zip |
| j37 | UNKNOWN | 2026-12-18 11:34:34 | 2026-12-18 14:11:24 | 2.6139 | derived from archive timestamps | /home/adithiya/Downloads/j37_dg_tatdqa_s1_small.zip |
| j38 | UNKNOWN | +00:00:13.24 | +02:03:21.20 | 2.0522 | derived from log timestamps | /tmp/opencode/kaggle_logs/j38-base-tatdqa-s0.log |
| j39 | UNKNOWN | +00:00:07.15 | +01:54:39.71 | 1.9090 | derived from log timestamps | /tmp/opencode/kaggle_logs/j39-base-tatdqa-s1.log |
| j39b | UNKNOWN | +00:00:08.36 | +04:06:28.72 | 4.1057 | derived from log timestamps | /tmp/opencode/kaggle_logs/j39b-a-n5.log |
| j39c | UNKNOWN | +00:00:08.96 | +05:03:06.75 | 5.0494 | derived from log timestamps | /tmp/opencode/kaggle_logs/notebook-b-j39c.log |
| j48 | UNKNOWN | +00:00:06.51 | +02:47:51.46 | 2.7958 | derived from log timestamps | /home/adithiya/Downloads/j48_manual/notebook-b.log |
| j49 | Tesla T4 x2 | 2026-12-19 16:03:48 | 2026-12-19 16:08:34 | 0.0794 | derived from archive timestamps | /home/adithiya/Downloads/j49_efficiency_small.zip |
| j66 | UNKNOWN | +00:00:06.83 | +01:35:23.15 | 1.5879 | derived from log timestamps | /tmp/opencode/kaggle_logs/j66-dg-shuf-nograph-s0-posthoc.log |
| j67 | UNKNOWN | +00:00:08.42 | +01:29:38.03 | 1.4916 | derived from log timestamps | /tmp/opencode/kaggle_logs/j67-dg-shuf-novision-s0-posthoc.log |
| j68 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j73 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j74 | UNKNOWN | +00:00:08.34 | +01:35:28.09 | 1.5888 | derived from log timestamps | /tmp/opencode/kaggle_logs/j74-dg-shuf-novision-s1-posthoc.log |
| j75 | UNKNOWN | +00:00:07.75 | +01:31:44.02 | 1.5267 | derived from log timestamps | /tmp/opencode/kaggle_logs/j75-dg-shuf-nograph-novision-s1-posthoc.log |
| j76 | UNKNOWN | +00:00:08.98 | +01:39:59.88 | 1.6641 | derived from log timestamps | /tmp/opencode/kaggle_logs/j76-dg-struct-nograph-s0-posthoc.log |
| j77 | UNKNOWN | +00:00:08.76 | +01:33:58.73 | 1.5639 | derived from log timestamps | /tmp/opencode/kaggle_logs/j77-dg-struct-novision-s0-posthoc.log |
| j79 | UNKNOWN | +00:00:12.43 | +01:32:15.33 | 1.5341 | derived from log timestamps | /tmp/opencode/kaggle_logs/j79-dg-shuf-zerobox-s0-posthoc.log |
| j78 | Tesla T4 x2 | +00:00:07.95 | +00:27:54.62 | 0.4630 | derived from log timestamps | /tmp/opencode/kaggle_logs/notebook1512010331.log |
| x00 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| x01 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| x02 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| x03 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN: tried kaggle kernels list --mine, kaggle kernels status/output, local logs/archives |
| j56 | UNKNOWN | +00:00:07.23 | +00:14:52.76 | 0.2460 | derived from log timestamps | /tmp/opencode/kaggle_logs/j56-notebook.log |
| **TOTAL_LOG_DERIVED** |  |  |  | **36.1636** | sum of 19 log-derived rows |  |
| **TOTAL_ARCHIVE_DERIVED** |  |  |  | **28.7910** | sum of 19 archive-derived rows |  |
| **TOTAL_ALL_VALUED** |  |  |  | **64.9546** | sum of 38 valued rows |  |

Special notes (all recorded in `runtimes.csv`):
- **j48:** fetched `/home/adithiya/Downloads/j48_manual/notebook-b.log` has timestamp span 6.51s→10071.46s = 10064.95s = 2.7958 h. `results/phaseG/SUMMARY.md:27-28` quotes the notebook log line "Successfully ran in 10071.9s" = 2 h 47 m 51.9 s = 2.7978 h; that line is not present in the fetched log, so it is kept in the separate quoted-timing columns. Zip interval 9948s = 2.7633 h.
- **j79:** full log span 12.43s→5515.33s = 5502.90s = 1.5341 h; `ROADMAP.md:419-420` gives approximate internal ~4,778s train + 411s eval = 5,189s (~1.44 h), kept only in quoted-timing columns.
- **j78:** final run log is `/tmp/opencode/kaggle_logs/notebook1512010331.log` (span 7.95s→1674.62s = 0.4630 h; Tesla T4 x2). The earlier attempt `notebook8e98797259` (span 1821.91s = 0.5061 h) is noted in `source_detail` but not used. Zip timestamp 2026-12-22 00:32:58; benchmark meta timestamp_utc 2026-12-22T00:08:39Z.
- **j49:** fetched log is empty (0 bytes); runtime is archive-derived (286s = 0.0794 h), GPU from `benchmark.json` meta (`Tesla T4`, `gpu_count=2`).
- **j39b / j39c:** log spans include a ~2.3–2.4 h parse gap; the zip intervals cover training+eval only (1.7806 h and 2.6233 h respectively). Primary value follows the requested log timestamp method.
- **j68 / j73:** no log; zips have no usable run interval (uniform/16s re-zip), so UNKNOWN.
- **FinQA pilot x00–x03:** ran on Account B; no log or timing line found locally; download mtimes are not run times.
- **GPU type:** not printed in fetched logs except j49/j78; `ROADMAP.md:104` states Kaggle T4 x2 generally, which is not used to fill row values.

## Part 2 — Package versions of the training jobs

File: `versions.json`. Sources: fetched notebook log JSONs and benchmark metadata; each value has its source path in the JSON.

Requested examples:
- **j20 (DocGraph training):** `/tmp/opencode/kaggle_logs/j20-docgraph-shuffle.log` exists, but its setup cell only runs `!pip install -q -U "transformers>=4.44" peft accelerate` and prints no versions. All seven requested packages are `UNKNOWN: not printed in j20 log`.
- **j00f (DocGraph):** log missing (checked `/tmp/opencode/kaggle_logs*`, local archive, `kaggle kernels list --mine`); all packages UNKNOWN.
- **j00e and j22 (baseline):** logs missing; all packages UNKNOWN. j00e exists only as `args.json`/adapter outputs.

Available logs that do print versions:
- DocGraph post-hoc training logs **j66, j67, j74, j75, j76, j77, j79** print `2.11.0+cu130 True 5.20.2 0.21.2` → torch `2.11.0+cu130`, torch.cuda.is_available `True`, transformers `5.20.2`, peft `0.21.2`; accelerate/pandas/numpy/scipy UNKNOWN (not printed).
- **j56** (test evaluation) prints `torch 2.11.0+cu130 | transformers 5.20.2 | peft 0.21.2 | accelerate 1.15.0 | PIL 13.0.0`; pandas/numpy/scipy UNKNOWN.
- **j78** (benchmark) log prints `2.11.0+cu130 cuda True | transformers 5.20.2 | peft 0.21.2`; its `benchmark.json` meta adds torch 2.11.0+cu130, cuda 13.0, transformers 5.20.2, peft 0.21.2, python 3.13.16, gpu Tesla T4 ×2.
- **j49** log is empty; `benchmark.json` meta (inside `j49_efficiency_small.zip`) reports torch 2.11.0+cu130, cuda 13.0, transformers **5.27.1**, peft **0.22.0**, python 3.13.16 — this is benchmark metadata, not a training log.
- Baseline TAT-DQA logs **j38, j39, j39b** and VLM log **j48** print only `pymupdf 2.3 | tesseract 5.3.4`; none prints the requested packages.
- Logs found without package version prints: j16, j17, j20, j21, j26, j38, j39, j39b, j39c, j48.
- Missing logs (34): j00a–j00f, j01, j02, j04–j15, j18, j19, j22–j25, j36, j37, j68, j73, x00–x03.

Python and CUDA: no fetched training log prints an explicit Python version line (logs contain `/usr/local/lib/python3.13/dist-packages/...` path evidence only). Explicit Python 3.13.16 and CUDA 13.0 appear only in the j49 and j78 `benchmark.json` meta. Torch wheels are `2.11.0+cu130` and j66 etc. print cuda available `True`. No fetched log prints pandas, numpy or scipy.

## Part 3 — Prompt truncation and prompt length

File: `truncation.csv`. Output JSON/log: `/tmp/opencode/truncation_results.json`, `/tmp/opencode/truncation_run.log`.

Method: the script `/tmp/opencode/run_truncation.py` imported the actual functions from the repository:
- `04_baseline_text.py`: `linearize`, `load_examples`, `encode`;
- `07_train_docgraph.py`: `table_text_with_spans`, `build_table_cache`, `load_examples` (only `docgraph_model` was stubbed locally because torch is not installed; no prompt code was rewritten);
- `tatqa_utils.py`: `ordered_rows`.
Verification in `/tmp/opencode/truncation_results.json`: for all 9 split×mode combinations `text_mismatch=0` (04 `linearize` vs 07 `table_text_with_spans`) and `qids_match=true`; on dev, `cache_mismatch=0` over 278 tables × 3 modes comparing `build_table_cache` `ctx_ids` to `04` tokenization at `max_ctx=900`.

Tokenizer: local cached `Qwen/Qwen2.5-0.5B-Instruct` tokenizer snapshot `7ae557604adf67be50417f59c2c2f167def9a775` (`Qwen2Tokenizer`, tokenizer length 151665, head prompt length 23 tokens). Data: raw TAT-QA train/dev/test JSONs downloaded to `/tmp/opencode/tatqa_raw/` (dev sha256 `8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5`, identical to `.official/tatqa_dataset_dev.json`) and rendered to `/tmp/opencode/rendered_all/` with the repository rendering/graph scripts. Counts: train 2201 tables / 13,215 questions; dev 278 tables / 1,668 questions; test 277 tables / 1,663 questions. The statistics use all 13,215 train questions (`train_mode=False`); actual training also skips 59 unverifiable arithmetic questions (`04_baseline_text.py:50-53`), leaving 13,156 (`n_questions_train_mode` column).

Definitions: `max_ctx=900`. "Prompt tokens" = length of `encode(..., with_target=False)` = 23-token head + context truncated to `max_ctx` + question/answer tail. "Truncated" = untruncated context (`Table:\n` + serialized table + optional paragraph text) exceeds 900 tokens. Context stats and DocGraph add-mode prompt lengths (`head + 16 global tokens + min(ctx,900) + tail`) are also in `truncation.csv`.

Command (from CSV): `PYTHONPATH=/tmp/opencode/pydeps /home/adithiya/Downloads/doc/.venv/bin/python /tmp/opencode/run_truncation.py`. Code path: `04_baseline_text.py: linearize/load_examples/encode; 07_train_docgraph.py: table_text_with_spans/build_table_cache/load_examples; tatqa_utils.py: ordered_rows`.

Split × serialize (all questions):

| split | serialize | tables | questions | truncated n | fraction | mean prompt tok | median | p95 |
|---|---|---|---|---|---|---|---|---|
| train | structured | 2201 | 13215 | 1352 | 0.102308 | 528.73 | 485.00 | 948.00 |
| train | flat | 2201 | 13215 | 1166 | 0.088233 | 497.89 | 452.00 | 947.00 |
| train | shuffle | 2201 | 13215 | 1340 | 0.101400 | 525.98 | 481.00 | 948.00 |
| dev | structured | 278 | 1668 | 192 | 0.115108 | 526.41 | 476.00 | 948.00 |
| dev | flat | 278 | 1668 | 168 | 0.100719 | 496.60 | 444.00 | 947.00 |
| dev | shuffle | 278 | 1668 | 186 | 0.111511 | 523.58 | 471.50 | 947.65 |
| test | structured | 277 | 1663 | 162 | 0.097414 | 517.91 | 481.00 | 947.00 |
| test | flat | 277 | 1663 | 132 | 0.079375 | 487.79 | 437.00 | 944.00 |
| test | shuffle | 277 | 1663 | 162 | 0.097414 | 515.33 | 478.00 | 947.00 |

Dev truncation broken down by table size terciles (raw table rows: ≤7, 8–11, >11; 123/78/77 tables, 738/468/462 questions):

| serialize | row tercile | tables | questions | truncated n | fraction | mean prompt tok | median | p95 |
|---|---|---|---|---|---|---|---|---|
| structured | <=7 | 123 | 738 | 42 | 0.056911 | 460.76 | 403.00 | 939.15 |
| structured | 8-11 | 78 | 468 | 42 | 0.089744 | 494.28 | 426.50 | 943.65 |
| structured | >11 | 77 | 462 | 108 | 0.233766 | 663.82 | 614.50 | 951.95 |
| flat | <=7 | 123 | 738 | 36 | 0.048780 | 440.80 | 382.50 | 937.00 |
| flat | 8-11 | 78 | 468 | 42 | 0.089744 | 463.83 | 395.00 | 943.00 |
| flat | >11 | 77 | 462 | 90 | 0.194805 | 618.95 | 561.00 | 951.00 |
| shuffle | <=7 | 123 | 738 | 42 | 0.056911 | 459.63 | 403.00 | 939.15 |
| shuffle | 8-11 | 78 | 468 | 42 | 0.089744 | 491.02 | 421.00 | 943.00 |
| shuffle | >11 | 77 | 462 | 102 | 0.220779 | 658.73 | 611.00 | 951.95 |

Context token stats (untruncated) and DocGraph add-mode prompt means, from `truncation.csv`:

| split | serialize | mean ctx tok (untruncated) | median | p95 | mean prompt tok DocGraph add-mode |
|---|---|---|---|---|---|
| train | structured | 517.55 | 438.00 | 1126.00 | 544.73 |
| train | flat | 481.53 | 404.00 | 1081.00 | 513.89 |
| train | shuffle | 514.35 | 434.00 | 1123.00 | 541.98 |
| dev | structured | 520.72 | 427.50 | 1128.25 | 542.41 |
| dev | flat | 485.13 | 396.50 | 1076.50 | 512.60 |
| dev | shuffle | 517.10 | 424.00 | 1117.20 | 539.58 |
| test | structured | 501.48 | 434.00 | 1081.30 | 533.91 |
| test | flat | 465.49 | 388.00 | 1033.20 | 503.79 |
| test | shuffle | 498.32 | 430.00 | 1071.50 | 531.33 |

## Part 4 — Preprocessing cost

File: `preprocessing_cost.csv`. Scratch dirs `/tmp/opencode/preproc_run/rep{1,2,3}` (outside the repo; repo `data/` untouched), input copied from `/tmp/opencode/tatqa_raw/tatqa_dataset_dev.json` (same sha256 as `.official/tatqa_dataset_dev.json`). Command per repeat: `CUDA_VISIBLE_DEVICES='' /home/adithiya/Downloads/2b/.venv/bin/python /home/adithiya/Downloads/doc/02_render_tables.py --split dev --max_docs 0` (and `03_build_graph.py` likewise). Each repeat produced 278 JSON, 278 PNG and 278 graph rows. Timings are subprocess wall time including Python startup/imports.

| script | repeat | tables | total s | mean ms/table | stdev s | sum of 3 s |
|---|---|---|---|---|---|---|
| 02_render_tables.py | 1 | 278 | 2.7599 | 9.928 |  |  |
| 02_render_tables.py | 2 | 278 | 2.9176 | 10.495 |  |  |
| 02_render_tables.py | 3 | 278 | 2.9339 | 10.554 |  |  |
| 02_render_tables.py | mean_of_3 | 278 | 2.8705 | 10.325 | 0.0961 | 8.6114 |
| 03_build_graph.py | 1 | 278 | 0.4854 | 1.746 |  |  |
| 03_build_graph.py | 2 | 278 | 0.5404 | 1.944 |  |  |
| 03_build_graph.py | 3 | 278 | 0.5265 | 1.894 |  |  |
| 03_build_graph.py | mean_of_3 | 278 | 0.5174 | 1.861 | 0.0286 | 1.5523 |

Machine (columns repeated on every CSV row): CPU `AMD Ryzen 5 PRO 5650U with Radeon Graphics`; 6 cores / 12 threads (1 socket, 2 threads per core); RAM 14Gi total (swap 14Gi, `free -h`); OS `CachyOS` (`PRETTY_NAME="CachyOS"`), Linux 7.3.9-1-cachyos x86_64; Python `3.14.10 (main, Dec  8 2026, 12:11:07) [GCC 16.2.1 20261122]`; libraries PIL 13.0.0, tqdm 4.70.1, numpy 2.5.4.

**This is NOT the Kaggle host:** it is a local Linux workstation, CPU-only (`CUDA_VISIBLE_DEVICES=""`).

## Part 5 — Licences

File: `licences.csv`. All pages fetched 2026-12-25 (UTC). Exact licence strings are quoted as written.

| item | type | exact licence string | licence URL | access date | non-commercial/research-only restriction |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | Hugging Face model | apache-2.0 | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE | 2026-12-25 | None stated in fetched model card or LICENSE (no non-commercial or research-only wording found). |
| google/siglip-base-patch16-512 | Hugging Face model | apache-2.0 | https://huggingface.co/google/siglip-base-patch16-512 | 2026-12-25 | None stated in fetched model card (no non-commercial or research-only wording found). |
| HuggingFaceTB/SmolVLM-500M-Instruct | Hugging Face model | apache-2.0 | https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct | 2026-12-25 | None stated in fetched model card (no non-commercial or research-only wording found). README has a "Misuse and Out-of-scope Use" section listing prohibited uses (evaluating/scoring individuals, critical automated decision-making, generating unreliable factual content, spam generation, disinformation campaigns, harassment or abuse, unauthorized surveillance); this is not a non-commercial/research-only licence restriction. |
| Qwen/Qwen2-VL-2B-Instruct | Hugging Face model | apache-2.0 | https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/blob/main/LICENSE | 2026-12-25 | None stated in fetched model card or LICENSE (no non-commercial or research-only wording found). |
| FinQA repository (github.com/czyssrs/FinQA) | GitHub repository | MIT | https://github.com/czyssrs/FinQA/blob/main/LICENSE | 2026-12-25 | None stated in LICENSE or README (no non-commercial or research-only wording found). |
| TAT-QA repository (github.com/NExTplusplus/TAT-QA) — code | GitHub repository code | MIT | https://github.com/NExTplusplus/TAT-QA/blob/master/LICENSE | 2026-12-25 | None stated in LICENSE or README (no non-commercial or research-only wording found). |
| TAT-QA repository (github.com/NExTplusplus/TAT-QA) — dataset | GitHub repository dataset | Creative Commons (CC BY) Attribution 4.0 International | https://creativecommons.org/licenses/by/4.0/ | 2026-12-25 | None stated in README (no non-commercial or research-only wording found). |
| TAT-DQA repository (github.com/NExTplusplus/TAT-DQA) — dataset | GitHub repository dataset | Creative Commons (CC BY) Attribution 4.0 International | https://creativecommons.org/licenses/by/4.0/ | 2026-12-25 | None stated in README (no non-commercial or research-only wording found). |
| TAT-DQA repository (github.com/NExTplusplus/TAT-DQA) — code/licence file | GitHub repository code | UNKNOWN: no LICENSE file in repository; GitHub API license=null; README states only the dataset licence (CC BY 4.0) | UNKNOWN: https://github.com/NExTplusplus/TAT-DQA/tree/master (contents: .gitignore, README.md, docs; no LICENSE/LICENSE.md/LICENSE.txt) | 2026-12-25 | None stated in README for code (no non-commercial or research-only wording found). |

Restrictions summary:
- No fetched model card, LICENSE file, README or repository licence contains a non-commercial or research-only restriction.
- `HuggingFaceTB/SmolVLM-500M-Instruct` README has a "Misuse and Out-of-scope Use" section listing prohibited uses (e.g., evaluating/scoring individuals, critical automated decisions); this is a use-policy section, not a non-commercial/research-only licence clause (exact wording is in `licences.csv` `evidence`).
- `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2-VL-2B-Instruct` have a `LICENSE` file (Apache License 2.0); `google/siglip-base-patch16-512` and `HuggingFaceTB/SmolVLM-500M-Instruct` have `license: apache-2.0` in the model card and no LICENSE file (raw LICENSE 404 / file list only README).
- `TAT-QA`: repository code is MIT (`LICENSE`); the dataset is "Creative Commons (CC BY) Attribution 4.0 International" per the README.
- `TAT-DQA`: dataset is "Creative Commons (CC BY) Attribution 4.0 International" per the README; the repository has no code licence file (GitHub API `license=null`, root contains only `.gitignore`, `README.md`, `docs`, LICENSE URLs 404) → **UNKNOWN** for code.
- `FinQA`: MIT (`LICENSE`; GitHub API spdx `MIT`).

## Part 6 — Reference check

File: `references_check.csv`. Verified 2026-12-25 against arXiv API, ACL Anthology, Crossref API, and the ICLR 2019 poster page (saved responses under `/tmp/opencode/refs/`). Exact details and source URLs per row are in the CSV.

| # | exact title | full author list | venue | year | pages / arXiv id | DOI | URL | status vs user entry |
|---|---|---|---|---|---|---|---|---|
| 1 | Relational Graph Attention Networks | Dan Busbridge; Dane Sherburn; Pietro Cavallo; Nils Y. Hammerla | arXiv preprint (no journal/conference venue in arXiv metadata) | 2019 | arXiv:1904.05811v1 (pages: n/a) | none in arXiv metadata | https://arxiv.org/abs/1904.05811 | MATCH |
| 2 | Decoupled Weight Decay Regularization | Ilya Loshchilov; Frank Hutter | ICLR 2019 (Poster) | 2019 | arXiv:1711.05101v3 (pages: n/a) | none in ICLR/arXiv metadata | https://iclr.cc/virtual/2019/poster/935 | MATCH |
| 3 | Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages | Quinn McNemar | Psychometrika | 1947 | Psychometrika 12(2):153-157 (June 1947) | 10.1007/BF02295996 | https://doi.org/10.1007/BF02295996 | MATCH |
| 4 | RobuT: A Systematic Study of Table QA Robustness Against Human-Annotated Adversarial Perturbations | Yilun Zhao; Chen Zhao; Linyong Nan; Zhenting Qi; Wenlin Zhang; Xiangru Tang; Boyu Mi; Dragomir Radev | Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (ACL 2023), Toronto, Canada | 2023 | pp. 6064-6081; arXiv:2306.14321v1 | 10.18653/v1/2023.acl-long.334 | https://aclanthology.org/2023.acl-long.334/ | MISMATCH: "RobuT" is the system name, not an author; venue was missing from the entry. Title and arXiv id match. |
| 5 | Modeling Relational Data with Graph Convolutional Networks | Michael Schlichtkrull; Thomas N. Kipf; Peter Bloem; Rianne van den Berg; Ivan Titov; Max Welling | The Semantic Web - 15th International Conference, ESWC 2018, Heraklion, Crete, Greece, June 3-7, 2018, Proceedings (Lecture Notes in Computer Science), Springer International Publishing | 2018 | pp. 593-607; arXiv:1703.06103v4 | 10.1007/978-3-319-93417-4_38 | https://doi.org/10.1007/978-3-319-93417-4_38 | MATCH |
| 6 | Representation Learning with Contrastive Predictive Coding | Aaron van den Oord; Yazhe Li; Oriol Vinyals | arXiv preprint (no journal/conference venue in arXiv metadata) | 2018 | arXiv:1807.03748v2 (pages: n/a; v1 2018-07-10, v2 updated 2019-01-22) | none in arXiv metadata | https://arxiv.org/abs/1807.03748 | MATCH |
| 7 | LayoutLM: Pre-training of Text and Layout for Document Image Understanding | Yiheng Xu; Minghao Li; Lei Cui; Shaohan Huang; Furu Wei; Ming Zhou | KDD '20: Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (Virtual Event, CA, USA), ACM | 2020 | pp. 1192-1200; arXiv:1912.13318v5 | 10.1145/3394486.3403172 | https://doi.org/10.1145/3394486.3403172 | MATCH |

Mismatch detail for entry 4: the user entry `RobuT, A Systematic Study of Table QA Robustness...` omits the authors and venue and treats `RobuT` as an author. Authoritative ACL Anthology record: **Yilun Zhao; Chen Zhao; Linyong Nan; Zhenting Qi; Wenlin Zhang; Xiangru Tang; Boyu Mi; Dragomir Radev**, "RobuT: A Systematic Study of Table QA Robustness Against Human-Annotated Adversarial Perturbations", Proceedings of ACL 2023 (Volume 1: Long Papers), pp. 6064–6081, DOI `10.18653/v1/2023.acl-long.334`, URL https://aclanthology.org/2023.acl-long.334/, arXiv:2306.14321.

All other six entries are MATCH. Minor notes: McNemar's publisher title is title-case ("Sampling Error", "Difference Between") while the user entry is lower-case; entries 1 and 6 are arXiv-only with no DOI/journal_ref in arXiv metadata; entry 2 is ICLR 2019 Poster (`https://iclr.cc/virtual/2019/poster/935`, OpenReview `Bkg6RiCqY7`, arXiv:1711.05101v3); entry 5 Crossref venue is "The Semantic Web" (ESWC 2018), pp. 593–607, DOI `10.1007/978-3-319-93417-4_38`; entry 7 KDD '20, pp. 1192–1200, DOI `10.1145/3394486.3403172`.

## Part 7 — TAT-DQA gold and per-type

File: `tatdqa_summaries.csv`. Read directly from `results/phaseE/<run>/eval_dev.official.json` (six files); nothing was rescored. Gold field in each JSON: `data/tatdqa_src/tatdqa_dataset_dev.json`. All runs n=1644; by-type support is identical across all six runs: multi-span 216, arithmetic 706, span 690, count 32.

| job | EM | F1 | n | multi-span (n / EM / F1) | arithmetic (n / EM / F1) | span (n / EM / F1) | count (n / EM / F1) |
|---|---|---|---|---|---|---|---|
| j36 | 60.04 | 66.37 | 1644 | 216 / 75.46 / 83.8 | 706 / 60.76 / 60.76 | 690 / 55.07 / 67.55 | 32 / 46.88 / 46.88 |
| j37 | 60.22 | 66.97 | 1644 | 216 / 75.46 / 83.19 | 706 / 61.9 / 61.9 | 690 / 54.49 / 68.16 | 32 / 43.75 / 43.75 |
| j38 | 58.7 | 65.59 | 1644 | 216 / 69.91 / 79.38 | 706 / 62.89 / 62.89 | 690 / 51.59 / 65.04 | 32 / 43.75 / 43.75 |
| j39 | 58.58 | 65.53 | 1644 | 216 / 74.54 / 83.05 | 706 / 61.76 / 61.76 | 690 / 50.87 / 64.76 | 32 / 46.88 / 46.88 |
| j39b | 53.71 | 60.87 | 1644 | 216 / 67.13 / 78.79 | 706 / 54.11 / 54.11 | 690 / 49.42 / 62.82 | 32 / 46.88 / 46.88 |
| j39c | 54.44 | 61.28 | 1644 | 216 / 68.52 / 79.56 | 706 / 52.55 / 52.55 | 690 / 53.19 / 66.03 | 32 / 28.12 / 28.12 |

## Part 8 — Proposals only (NOT applied)

File: `proposals.md`. No repository file was edited, no patch applied, no code dataset rebuilt/uploaded, no job launched. Only a dry run of the proposed code was done on copies under `/tmp/opencode/proposal_test/` (repo untouched).

- **(a) Text baseline with cell coordinates.** New flag value `--serialize shuffle_rc` for `04_baseline_text.py` and `07_train_docgraph.py`, gate mode `--modes ... shuffle_rc` for `08_check_cache.py`. `ordered_rows` keeps the exact `shuffle` permutation; a new `cell_text()` helper prefixes every cell (including empty-text cells) with `[r{row}c{col}] ` using original 0-based row/col. Full unified diff touches `tatqa_utils.py`, `04_baseline_text.py`, `07_train_docgraph.py`, `08_check_cache.py`; the packaged `docgraph-vlm-v2.zip` must be rebuilt and uploaded as a new dataset version (not done). Dry-run gate on patched copies passed `160/160` tables (`structured`, `flat`, `shuffle`, `shuffle_rc`; 20 tables × train/dev each) with `cache_mismatch=0`; existing modes unchanged. `15_benchmark.py` is not touched (baseline paths hard-code structured/flat). Caveat: `--cell_mode replace` follows `shuffle_rc` ordering but does not emit coordinate-prefix tokens.
- **(b) Capacity-matched baseline.** `04_baseline_text.py:125` `--rank` sets LoRA rank; `LoraConfig` (`:157-159`) uses `lora_alpha=2*rank` and fixed target modules q/k/v/o/gate/up/down. Qwen2.5-0.5B shapes (local snapshot `config.json`): hidden 896, intermediate 4864, 24 layers, 14 heads, 2 KV heads, head_dim derived 896/14=64, KV width 128. Per layer LoRA params per rank = 1792+1024+1024+1792+5760+5760+5760 = 22,912; ×24 layers = 549,888·r. r=16 gives 8,798,208, matching j20/j56 logs (`trainable params: 8,798,208`) and benchmark structured/flat `params_trainable=8798208`. DocGraph target from j78 `benchmark.json`: `params_trainable=31229569` (31,229,569; EGPRE/RGAT ≈22.4M printed in j20 log). 31,229,569 / 549,888 = 56.79 → **r=57** gives 31,343,616 (+114,047, +0.37%); r=56 gives 30,793,728 (−1.40%). Recommended rank **57**; `lora_alpha` becomes 114 automatically. Exact `args.json` deltas from j00e: only `"rank": 16 → 57` and `"out": "/kaggle/working/out/j00e_base_lr2e4_s0" → <new output dir>`; all other 20 fields unchanged (listed in `proposals.md`).
- **(c) Notebook cells for both runs.** Six-cell notebooks (find/copy code package + assertions, deps, data prep, prompt gate, one training command, official score + small zip) following `RUN_V2.md:44-138` and the existing `j20`/`j56`/`j66` notebooks are included in `proposals.md` for Notebook A (`shuffle_rc` baseline) and Notebook B (rank-57 capacity-matched baseline). Job IDs/output dirs are `jXX` placeholders; GPU T4 x2, Internet On; no new script is needed; any new script will be asked about first. Nothing was launched.

## Files and verification

- Output files: `REPORT.md`, `runtimes.csv` (57 rows incl. 3 totals), `versions.json`, `truncation.csv` (18 data rows), `preprocessing_cost.csv` (8 data rows), `licences.csv` (9 rows), `references_check.csv` (7 rows), `tatdqa_summaries.csv` (6 rows), `proposals.md`.
- `paper_data_for_claude.zip` contains the same files; the auto-created hidden `.directory` is excluded and left in place.
- All CSV/JSON files were parsed/validated after writing (row counts and numeric totals checked).

## Assumptions and limitations

- Archive timestamps are naive internal zip times and are labeled `derived from archive timestamps`; they are not log timestamps and are not pooled with log-derived values except in the explicitly mixed grand total.
- Log timestamps are elapsed seconds since kernel start, not wall-clock; start/end are shown as `+HH:MM:SS.ss`.
- Job GPU types were not inferred from ROADMAP; only explicit log/benchmark fields are reported. Where a value was not found it is `UNKNOWN: <what was tried>` as required.
- Part 3 truncation counts use all loaded questions; 59 unverifiable arithmetic train questions are skipped only in actual `train_mode` (13,156 vs 13,215).
- Part 4 timings are single-machine local wall-clock measurements including Python startup; they are not Kaggle host timings.
- Part 5 TAT-DQA code licence cannot be stated because no licence file exists in the repository.
- Part 8 is design/proposal only; the diff and notebooks have not been applied or executed against Kaggle.
