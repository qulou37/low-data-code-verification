# Low-Data Adaptation, Verification & Geometric Generalization — Four-Paper Preprint & Reproducibility Archive

**Author:** Jingchao Zhu (Independent Researcher / Zhejiang Yuexiu University)  
**ORCID:** [0009-0003-1195-5662](https://orcid.org/0009-0003-1195-5662)  
**Contact:** 2234282@stu.zyufl.edu.cn / 2829657779@qq.com

This repository hosts the companion preprints (native TMLR LaTeX PDFs + full Overleaf source bundles), audit toolkits, figures, and frozen evaluation ledgers for our four-paper empirical series on finite-corpus efficient learning:

| Paper | Title | Zenodo DOI | Preprint PDF & Artifacts |
|---|---|---|---|
| **Paper 1 (v2)** | *When Does Verification Help Low-Data Code Learning? Target Quality and Transfer Across Four Studies* | [10.5281/zenodo.24799036](https://doi.org/10.5281/zenodo.24799036) (v1: [24732163](https://doi.org/10.5281/zenodo.24732163)) | [PDF](paper1_preprint_JingchaoZhu.pdf) · [LaTeX Source](paper1_overleaf_bundle_v2.zip) · [Audit Suite](anti_shortcut_audit.py) · [Lockbox Harness](airgap_lockbox.py) |
| **Paper 2 (v2)** | *Binary Verification for Text-to-SQL: Comparing Per-Task Selection and Cross-Task Corpus Admission Under a Shared Budget* | [10.5281/zenodo.24799111](https://doi.org/10.5281/zenodo.24799111) (v1: [24739831](https://doi.org/10.5281/zenodo.24739831)) | [Folder (paper2/)](paper2/) · [PDF](paper2/paper2_preprint_JingchaoZhu.pdf) · [LaTeX Source](paper2/paper2_overleaf_bundle_v2.zip) |
| **Paper 3 (v1)** | *When Premature Compression Hurts: Pre-Question Clause Distillation vs. Raw Retrieval in Legal Contract Inference* | [10.5281/zenodo.24799206](https://doi.org/10.5281/zenodo.24799206) | [Folder (paper3/)](paper3/) · [PDF](paper3/paper3_preprint_JingchaoZhu.pdf) · [LaTeX Source](paper3/paper3_overleaf_bundle.zip) |
| **Paper 4 (v1)** | *Beyond Tangent Interpolation: Off-Tangent Geometry and Generalization in Few-Shot Low-Rank Adaptation* | [10.5281/zenodo.24799355](https://doi.org/10.5281/zenodo.24799355) | [Folder (paper4/)](paper4/) · [PDF](paper4/paper4_preprint_JingchaoZhu.pdf) · [LaTeX Source](paper4/paper4_overleaf_bundle.zip) |

---

## Series Highlights

### Paper 1 (v2): Execution-Verified Low-Data Code Learning (Root)
- Isolates execution-filtered target selection vs. auxiliary pass/fail verdict gradients across four pure-BF16 LoRA studies (V4 IG-96 DSL, MBPP+, HumanEval+, BigCodeBench-SafeSci; 3B–14B, Qwen2.5 & StarCoder2).
- Documents **coverage illusion and dose collapse** (90.1% strong coverage yet only 5.94% changed task–seed selections), **SFT auxiliary gradient rescue without RL clipping** (-4.03 pts CaseErr vs. ZeroLoss), and **all-pass vs. per-case endpoint reversals**.
- Includes open-source M1–M4 audit toolkit ([nti_shortcut_audit.py](anti_shortcut_audit.py), [irgap_lockbox.py](airgap_lockbox.py)).

### Paper 2 (v2): Budgeted Binary Verification for Text-to-SQL (paper2/)
- Evaluates 24 independent databases (16 Spider, 8 BIRD) across 6 open-source models under a shared 2N query budget (Eval-24).
- Global scheduling (UnifiedVoI) reduces AURC by -4.63 pts ([-8.53, -1.50]) on Qwen2.5-7B while C50 (-1.32 pts) misses its -4-pt gate (H1 unmet); simple early stopping (ES_RRProbe) captures 92.6% of the AURC reduction at one-third CPU wall-clock (2.08 s vs. 5.97 s); disagreement-only Online_SoftES meets online non-inferiority (+0.41 pts) at 45.1% query budget.

### Paper 3 (v1): Pre-Question Clause Distillation vs. Raw Retrieval in Legal NLI (paper3/)
- Evaluates 156 blindly distilled clause cards across 542 spans on the ContractNLI 8-contract diagnostic split (136 queries, frozen Qwen2.5-14B-Instruct).
- Pre-question cards (Pack+Cards, 95/136) cost 190.6 s/contract offline and do not improve over zero-offline equal-budget BM25 raw retrieval (98/136, 16/16 Contradiction recall; -2.21 pts, CI crosses zero), while serving exact cited raw spans (Pack+CitedRaw, +139 extra tokens) ties BM25 at 98/136 with a 10-for-10 recall-vs.-NotMentioned specificity split.
- Discusses implications for **LLM memory systems** (why pointers to verbatim source spans beat premature pre-question discrete summaries; pointer break-even requires 314–342 queries/contract).

### Paper 4 (v1): Off-Tangent Geometry and Generalization in Few-Shot LoRA (paper4/)
- Dissects final-layer self_attn.o_proj adaptation on Qwen2.5-1.5B and Qwen2.5-3B across 8 development rule families (8-shot) and 8 pre-registered bag-of-words-matched rule graphs (12-shot).
- Derives an exact SVD energy decomposition for minimum-norm tangent interpolation X_* (36.8x / 96.0x median norm inflation) and solves convex budget-optimal tangent fitting X_B(R) to KKT < 10^-14 (p4b_tangent_math.py), showing dense-supervision tangent fits trail OffTan-LoRA by +20.70 / +15.62 pts, PiSSA relies heavily on its 6.2% / 18.3% off-tangent energy share, and OffTan-LoRA passes the primary 3B rule-graph contrast (+5.86 pts) while mapping the single-layer capability boundary (joint gate unmet; AnchorKL preserves 100% of fixed 3B anchors).

---

### Paper 1 Key Visual Summaries
![Two-Track Paired Experimental Design](fig1_v2_paired_design.png)
![Intervention Dose, Target Quality, and Unseen Transfer](fig2_v2_target_vs_transfer.png)
![Auxiliary Gradient Decomposition, Frozen Baselines, and Endpoint Reversal](fig3_v2_aux_and_endpoints.png)
