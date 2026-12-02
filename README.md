# Low-Data Verification & Corpus Curation — Preprints & Reproducibility Archives

**Author:** Jingchao Zhu (Independent Researcher)  
**Contact:** `2829657779@qq.com`

This repository hosts the companion preprints, audit toolkits, figures, and frozen evaluation ledgers for our research series on verification-guided low-data learning and corpus admission:

| Paper | Title | Zenodo DOI | Preprint PDF & Artifacts |
|---|---|---|---|
| **Paper 1** | *When Does Verification Help Low-Data Code Learning? Target Quality and Transfer Across Four Studies* | [10.5281/zenodo.24732163](https://doi.org/10.5281/zenodo.24732163) | [PDF](paper/paper1_preprint_JingchaoZhu.pdf) · [Audit Toolkit (`M1–M4`)](toolkit/) · [Figures](figures/) |
| **Paper 2** | *Binary Verification for Text-to-SQL: Comparing Per-Task Selection and Cross-Task Corpus Admission Under a Shared Budget* | [10.5281/zenodo.24739831](https://doi.org/10.5281/zenodo.24739831) | [Paper 2 Folder (`paper2/`)](paper2/) · [PDF](paper2/paper2_preprint_JingchaoZhu.pdf) · [Retired Eval-24 Report & Scripts](paper2/artifacts/) |

---

## Paper 2 Highlight: Binary Verification for Text-to-SQL (`paper2/`)

- **Zenodo Preprint (v1 DOI):** [10.5281/zenodo.24739831](https://doi.org/10.5281/zenodo.24739831) (Concept DOI: `10.5281/zenodo.24739830`)
- **Full Documentation, Figures, Retired `Eval-24` Report & SHA256 Governance Ledger:** See [`paper2/README.md`](paper2/README.md)
- **Summary (Branch 3):** Across 24 independent databases (16 Spider, 8 BIRD) and 6 open-source models, the pre-registered joint primary gate (`H1`: `UnifiedVoI` vs. `RRProbe` on `Qwen2.5-7B`) was not met (`AURC` $-4.63$ pts $[-8.53, -1.50]$ passed; `C50` $-1.32$ pts $[-8.05, +2.61]$ missed). The prespecified early-stopping control (`ES_RRProbe`) captured $92.6\%$ of the `AURC` gain at one-third scheduler wall-clock cost ($2.08\text{ s}$ vs. $5.97\text{ s}$), while disagreement-only `Online_SoftES` met online non-inferiority ($+0.41$, upper bound $+0.92 < +1.50$) using $45.1\%$ of queries ($173/384$).

---

# Paper 1: When Does Verification Help Low-Data Code Learning? Target Quality and Transfer Across Four Studies

**Author:** Jingchao Zhu (Independent Researcher)  
**Zenodo DOI:** [10.5281/zenodo.24732163](https://doi.org/10.5281/zenodo.24732163)  
**Preprint PDF:** [Download Full Paper (16 pages, PDF)](paper/paper1_preprint_JingchaoZhu.pdf)

Official audit toolkit (`M1`–`M4`) and summary documentation accompanying *When Does Verification Help Low-Data Code Learning? Target Quality and Transfer Across Four Studies*.

> **Scope & Benchmark Integrity:** This repository releases our pre-GPU anti-shortcut verification suite (`toolkit/anti_shortcut_audit.py`), air-gapped commit-before-unseal lockbox harness (`toolkit/airgap_lockbox.py`), and publication figures. Raw hidden evaluation test oracles for public benchmarks (`MBPP+`, `HumanEval+`, `BigCodeBench`) are intentionally omitted to prevent benchmark contamination.

### Key Visual Summaries
![Two-Track Paired Experimental Design](figures/fig1_v2_paired_design.png)
![Intervention Dose, Target Quality, and Unseen Transfer](figures/fig2_v2_target_vs_transfer.png)
![Auxiliary Gradient Decomposition, Frozen Baselines, and Endpoint Reversal](figures/fig3_v2_aux_and_endpoints.png)

---

# Low-Data Verified Code Learning — Open-Source Audit & Evaluation Toolkit (`M1–M4`)

Companion artifact for ***When Does Verification Help Low-Data Code Learning? Target Quality and Transfer Across Four Studies*** (Paper 1 v2).

## Included Methodological Assets

1. **`M1` — Pre-GPU Anti-Shortcut & Integrity Audit Suite (`anti_shortcut_audit.py`)**:
   Six zero-GPU checks designed to catch benchmark shortcuts and data leakage *before* spending GPU compute:
   - **Rule 1 (`check_witness_copy_balance`)**: Verifies balanced witness-to-label polarity ($P(\text{wit}=y) \approx 0.50$).
   - **Rule 2 (`check_surface_linear_probe`)**: Fits ridge/logistic & 1D decision-stump probes on surface features to catch non-semantic cues.
   - **Rule 3 (`check_sentinel_leakage`)**: Flags high-mutual-information sentinel values (e.g., `-999`) or constant-token leaks.
   - **Rule 4 (`check_dual_semantic_dedup`)**: Verifies zero semantic collision between train/demo and test sets under *both* query-pool fingerprints and an independent witness universe.
   - **Rule 5 (`check_shuffle_invariance`)**: Checks that a selector's decision distribution is invariant to candidate/pool permutation (catches index-0 bias bugs).
   - **Rule 6 (`check_neighbor_refutation_coverage`)**: Verifies 100% refutation of semantically distinct 1-clause mutations before sampling a test split.

2. **`M2` — Air-Gapped Commit-Before-Unseal Lockbox Protocol (`airgap_lockbox.py`)**:
   - Physically separates public prompts (uploaded to GPU host with non-semantic randomized IDs) from sealed test oracles (retained strictly on local disk).
   - Commits SHA256 hashes of lockbox, scorer, and all received predictions into an independent **append-only** `.jsonl` audit log *before* unsealing.
   - Uses OS-level atomic lock creation (`os.O_CREAT | os.O_EXCL`) prior to reading the first oracle byte so any mid-run crash permanently retires the split with zero re-submission window.
   - Allows empty or syntactically broken predictions as valid failure records (no quality-based retry).

3. **`M3` — Intervention-Dose & Denominator Funnel Schema**:
   Tracks `raw_tasks -> syntactically_valid -> weak_teachable -> strong_support -> changed_target_tasks -> changed_sft_rows (q) -> heldout_target_audit (ΔA)` separately from unseen student evaluation (`ΔG`), preventing high coverage from masking small intervention doses (e.g., `90.1%` coverage vs. `26/432 = 6.02%` changed self-generated rows in Study 4).

4. **`M4` — Transparent Retracted-Claims & Procedural Deviation Ledger**:
   Documents all five internal findings overturned or revised by our audits plus verbatim procedural disclosures for Study 2 (fixed-prediction evaluator revision + 3-rule replay) and Study 4 (automated continuation, two RTX 6000D instances, pre-commit oracle ID loading).

## Exact Four-Study Artifact Map

- **Study 1 (`V4 IG-96` Synthetic DSL, permanently retired)**: `exp_r8/step12_v4_lockbox/`, `exp_r8/step12_cloud_received/` (`35` prediction files, `3,360` predictions, append-only audit hashes).
- **Study 2 (`MBPP+ 224`, 207 clusters, permanently retired + P0 closed)**: `exp_p1_study2/local_sealed_oracle/study2_committed_rescore_report.json` (`92` committed files across `Qwen2.5-3B/7B/14B` & `StarCoder2-7B`) and `exp_p1_p0_closure_audit/p0_4_study2_3rule_sensitivity_replay.json` (`17,024` 3-rule sensitivity evaluations).
- **Study 3 (`HumanEval+ 164`, P0 closed)**: `exp_p1_study3_mechanism/local_sealed_oracle/study3_humaneval_plus_report.json` (`70` scored files), `p0_3_study3_two_layer_format_ledger.json`, and `p0_5_weakfb_96step_batch_anatomy.json`.
- **Study 4 (`BigCodeBench-SafeSci 191`, 177 clusters, permanently retired)**: `exp_p1_study4_p1_p2/local_sealed_oracle/study4_stage1_decision.json`, `study4_p1_p2_confirmatory_report.json`, and `STUDY4_APPEND_ONLY_AUDIT.jsonl` (`29` pre-committed prediction files across `P1` 7B and `P2` 3B).
- **Manuscript & Overleaf Bundle**: `paper1_latex/main.tex`, `paper1_latex/references.bib`, `paper1_latex/figures_v2/`, `paper1_latex/paper1_preview.pdf`, and `paper1_overleaf_bundle.zip`.
