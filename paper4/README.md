# Paper 4: Beyond Tangent Interpolation: Off-Tangent Geometry and Generalization in Few-Shot Low-Rank Adaptation

**Author:** Jingchao Zhu (Independent Researcher)

Companion preprint, figures, Overleaf LaTeX source bundle, exact FP64 convex budget-optimal tangent solver, and frozen confirmation ledger for our last-layer `self_attn.o_proj` geometric study (`Qwen2.5-1.5B` & `Qwen2.5-3B`).

## Contents
- `paper4_preprint_JingchaoZhu.pdf` — Native TMLR LaTeX preprint PDF
- `paper4_overleaf_bundle.zip` — Complete LaTeX source bundle (`main.tex`, `references.bib`, `tmlr.sty`, `tmlr.bst`, vector PDF figures)
- `fig1_p4_3d_counterexample_and_setup.png` — Last-layer tangent geometry & 3D counterexample
- `fig2_p4_budget_curve_and_rect_spectrum.png` — Budget curves (`0.5x`–`10x`, `X_*`) & rectangular `(r, k)` norm spectrum
- `fig3_p4_three_arm_tangent_ablation.png` — `OffTan-LoRA` / `LoRA` / `PiSSA` off-tangent energy share & ablation
- `fig4_p4_blind8_per_family_and_controls.png` — Pre-registered `8`-graph `3B` confirmation & controls
- `p4b_tangent_math.py` — Exact FP64 SVD energy decomposition and convex budget-optimal tangent solver `X_B(R)` (KKT `< 1e-14`)
- `p4b_routeA_step4_3b_blind_confirmation.json` — Frozen `8`-graph `3B` confirmation ledger
