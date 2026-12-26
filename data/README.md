# Research records

Supporting research records for the DocGraph manuscript, copied from the
`paper_data_for_claude/` working directory (v5.1 release) without editing their
bytes.

**Historical snapshot.** These files record the state as of 2026-12-25, before
the two post-hoc baseline controls (j80, j81) were run. In particular,
`REPORT.md`, `proposals.md` and `runtimes.csv` describe 54 jobs and 64.95 h and
call the two controls proposals only; that is no longer the current state. The
v5.2 manuscript, `results/README.md`, `results/posthoc_paired_stats.json` and
`results/runtimes_posthoc.csv` record the subsequent runs. The original bytes in
this directory are kept unchanged for provenance.

| File | Contents |
|---|---|
| `REPORT.md` | Full data-collection report: methods, caveats, and what remains UNKNOWN. |
| `runtimes.csv` | Run-time records for the 54 job rows in v5.1 (plus 3 total rows); source for Appendix D. Rows for the post-hoc jobs j80 and j81 are in `results/runtimes_posthoc.csv` (see `results/README.md`). |
| `proposals.md` | Original proposal for the two post-hoc controls (coordinate-text baseline and capacity-matched baseline). Kept for provenance; the implemented patch lives in `code/scripts/`. |
| `truncation.csv` | Prompt-truncation counts by split, mode, and row tercile. |
| `preprocessing_cost.csv` | Local CPU preprocessing timing on 278 dev tables (not Kaggle/GPU). |
| `references_check.csv` | Reference metadata check (one mismatch is noted in the file). |
| `tatdqa_summaries.csv` | TAT-DQA per-type summary numbers read from stored official evaluation files. |
| `versions.json` | Package-version records for selected jobs, with UNKNOWN where logs do not print versions. |
| `licences.csv` | Exact third-party licence strings, sources, and evidence, accessed 2026-12-25. |

These files contain local paths from the author's machine and local scratch
paths, but no credentials or API keys.
