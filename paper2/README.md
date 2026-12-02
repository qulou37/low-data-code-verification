# Paper 2: Binary Verification for Text-to-SQL — Comparing Per-Task Selection and Cross-Task Corpus Admission Under a Shared Budget

**Author:** Jingchao Zhu (Independent Researcher)  
**Zenodo Preprint (v1 DOI):** [10.5281/zenodo.24739831](https://doi.org/10.5281/zenodo.24739831) ([Record](https://zenodo.org/records/24739831) | Concept DOI: `10.5281/zenodo.24739830`)  
**Preprint PDF:** [Download Full Paper (16 pages, PDF)](paper2_preprint_JingchaoZhu.pdf)

Companion reproducibility archive accompanying *Binary Verification for Text-to-SQL: Comparing Per-Task Selection and Cross-Task Corpus Admission Under a Shared Budget*.

> **Scope & Benchmark Integrity:** This folder releases the compiled 16-page preprint PDF, all four publication figures, the path-redacted retired `Eval-24` confirmatory report (`eval24_confirmatory_report_redacted.json`), the pre-registered branch verdict summary (`branch_verdict_summary.json`), the automated table/figure generator (`generate_paper2_assets.py`), and the complete SHA256 cryptographic governance ledger (`EVAL24_SHA256_GOVERNANCE_LEDGER.json`). Raw benchmark SQLite databases and gold SQL queries from Spider and BIRD are intentionally omitted to prevent benchmark contamination. Full Phase A trajectories and `EVAL24_RETIRED.flag` follow the phased archival schedule noted in the manuscript.

---

## Key Empirical Verdict (`Eval-24` — Branch 3, Permanently Retired)

Evaluated on a fixed queue spanning **24 independent databases** (16 Spider, 8 BIRD; 192 tasks, 1,536 raw candidate slots per full-coverage model) across six open-source models (`Qwen2.5-3B/7B/14B`, `StarCoder2-3B/7B`, plus 12-DB `Qwen2.5-Coder-7B`), scored under the pre-registered Phase B v1.2 deterministic resource-limit amendment (`SQLite 3.54.1`, `MAX_VM_OPS = 250,000,000`, `0` VM-limit hits):

- **Joint Primary Gate (`H1`: `UnifiedVoI` $U$ vs. `RRProbe` $R$ on `Qwen2.5-7B`, shared $2N$ budget): Not Met (Branch 3)**
  - `AURC`: **$-4.63$ percentage points** (two-sided 95% paired cluster-bootstrap CI $[-8.53, -1.50]$) — passed both thresholds.
  - `C50` (50%-coverage admission contamination): **$-1.32$ points** ($[-8.05, +2.61]$) — moved favorably but missed the $-4$-point gate and crossed zero.
- **Prespecified Early-Stopping Control (`ES_RRProbe`, $E$):**
  - Captured **$92.6\%$** ($+4.29 / +4.63$) of the observed `AURC` point reduction on `Qwen2.5-7B` at roughly one-third the scheduler wall-clock cost ($2.08\text{ s}$ vs. $5.97\text{ s}$), leaving inconclusive primary residual gaps ($U - E$: $-0.66\ [-3.98, +2.18]$ on `C50`; $-0.34\ [-0.84, +0.09]$ on `AURC`).
- **Online vs. Offline Decoupling (`H3`: `Online_SoftES` $S$ vs. $U$):**
  - Online per-task selection (`OnRisk`) passed non-inferiority ($+0.41$ points, one-sided 95% upper bound $+0.92 < +1.50$) using **$45.1\%$** of the query budget ($173/384$, cross-DB one-sided upper bound $0.494 \le 0.50$).
  - Joint `H3` offline `C50` contrast crossed zero ($U - S$: $-2.94\ [-9.50, +1.44]$).

---

## Visual Summaries

![Same Feedback, Two Decisions](figures/fig1_two_decisions.png)
![Primary Confirmatory Contrasts and Five-Model Replication](figures/fig2_primary_contrasts.png)
![Online vs. Offline Decoupling Mechanism](figures/fig3_decoupling_mechanism.png)
![Abstention Frontier, Prefix Timing, and Cost Accounting](figures/fig4_boundary_and_cost.png)

---

## Cryptographic SHA256 Governance Ledger (`Eval-24` Retired `2026-12-02T02:10:05Z`)

| Artifact | SHA256 |
|---|---|
| `ORIG_MANIFEST_SHA256` (49-file preflight manifest) | `f63d64dcd811f81fb2e48a47d76eddec73da96e56a386158540489639b493011` |
| `COMMIT_SHA256` (Immutable Phase A trajectories & rosters) | `dff61741c42880c6598db8fae1dffee19d2239e1309e5884976619faf268a5ae` |
| `AUDIT_PREFIX_SHA256` (Original 6-line append-only log, 2,269 B) | `b6632e65eecd972f64f651893137c9ce057057d310863fc47651daf045a7ef86` |
| `AMENDMENT_V2_MANIFEST_SHA256` (Phase B v1.2 VM-ops amendment) | `8bc8e4549efc6af55c583e5d2d5c266ee545df911715e8e4580165cc648e95ad` |
| `REPORT_SHA256` (Final retired confirmatory report) | `5be140a36658d0d25226e5cf2bece1f764410a3d12031b16c87dc37e6896e6c7` |
| `paper2_preprint_JingchaoZhu.pdf` (16-page compiled preprint) | `60139b0edee8a7f902834e6acb31a57143f86ba0538682635e6280a48bd71cef` |

## Directory Map

- `paper2_preprint_JingchaoZhu.pdf` — Compiled 16-page Zenodo preprint PDF.
- `figures/` — All four publication figures (`fig1`–`fig4`, PNG).
- `artifacts/eval24_confirmatory_report_redacted.json` — Complete retired `Eval-24` confirmatory JSON report (host executable path redacted).
- `artifacts/branch_verdict_summary.json` — Automated pre-registered branch decision ledger (Branch 3).
- `artifacts/generate_paper2_assets.py` — Automated LaTeX table & figure generation script (note: full confirmatory mode additionally requires `EVAL24_RETIRED.flag`, and Table 5 relies on the Phase A trajectory file scheduled for phased release).
- `artifacts/EVAL24_SHA256_GOVERNANCE_LEDGER.json` — Machine-readable governance manifest of all frozen digests.
