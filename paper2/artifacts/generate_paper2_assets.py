#!/usr/bin/env python3
"""
Paper 2 Automated Table, Figure & Outcome-Branch Pipeline
=========================================================
Strictly implements Astra's Paper 2 Blueprint (`ASTRA_P2_PAPER_BLUEPRINT_AND_REBUTTAL_PREP.md`):
  - Evaluates H1, secondary U-E writing rule, and H3 strictly from unrounded `raw` fields.
  - Emits exact LaTeX tables: T1, T2, T3, T4, A1, A2, A3.
  - Emits publication-grade vector (PDF) + raster (300-DPI PNG) figures: Fig. 1, Fig. 2, Fig. 3, Fig. 4.
  - Enforces strict separation between `--mode dev7_dryrun` (writes to `dryrun_dev7/` with watermarks)
    and `--mode eval24_confirmatory` (verifies `EVAL24_RETIRED.flag` & `report["mode"] == "eval24"`).

NEVER reads or modifies any sealed Eval-24 inputs during dry-run.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np


# Okabe-Ito colorblind-safe palette
PALETTE = {
    "U": "#0072B2",        # Blue - UnifiedVoI
    "E": "#E69F00",        # Orange - ES_RRProbe
    "R": "#D55E00",        # Vermilion - RRProbe
    "S": "#009E73",        # Bluish green - Online_SoftES
    "B": "#CC79A7",        # Reddish purple - BoundaryVoI
    "SC": "#56B4E9",       # Sky blue - SlotCountProbe
    "NP": "#7F7F7F",       # Neutral gray - NoProbe / B1
    "DARK": "#222222",
    "LIGHT": "#F4F6F8",
}

MODEL_LABELS = {
    "qwen7b": "Qwen2.5-7B (Primary)",
    "qwen14b": "Qwen2.5-14B",
    "qwen3b": "Qwen2.5-3B",
    "starcoder2_7b": "StarCoder2-7B",
    "starcoder2_3b": "StarCoder2-3B",
    "qwen_coder_7b": "Qwen2.5-Coder-7B (12 DBs)",
}

FIVE_FULL_MODELS = ["qwen7b", "qwen14b", "qwen3b", "starcoder2_7b", "starcoder2_3b"]

ARM_METADATA = [
    # (arm_key, display_name, pool, budget_spec, cap_spec)
    # Verified strictly against frozen `05_eval24_locked_oneshot.py:865-901`:
    ("B2_Rand_DDL_3seed", "B2: Rand-DDL (3-seed)", "Rand-DDL", "2N", "2"),
    ("B3p_DomFix_NoProbe", "B3+: DomFix-NoProbe", "DomFix", "2N", "2"),
    ("B3p_DomFix_RRProbe", "B3+: DomFix-RRProbe", "DomFix", "2N", "4"),
    ("B3p_DomFix_UnifiedVoI", "B3+: DomFix-UnifiedVoI", "DomFix", "2N", "4"),
    ("B4_SQLDiff_NoProbe", "B4: SQLDiff-NoProbe", "SQLDiff-Dom", "2N", "2"),
    ("B4_SQLDiff_RRProbe", "R: B4-RRProbe", "SQLDiff-Dom", "2N", "4"),
    ("B4_SQLDiff_ES_RRProbe", "E: B4-ES-RRProbe", "SQLDiff-Dom", "2N", "4"),
    ("B4_SQLDiff_SlotCountProbe", "B4-SlotCountProbe", "SQLDiff-Dom", "2N", "4"),
    ("B4_SQLDiff_ES_SlotCountProbe", "B4-ES-SlotCountProbe", "SQLDiff-Dom", "2N", "4"),
    ("B4_SQLDiff_UnifiedVoI", "U: B4-UnifiedVoI", "SQLDiff-Dom", "2N", "4"),
    ("B4_SQLDiff_BoundaryVoI_C50", "B4-BoundaryVoI (C50)", "SQLDiff-Dom", "2N", "4"),
    ("B4_SQLDiff_BoundaryVoI_Cap4", "B4-BoundaryVoI (Cap4)", "SQLDiff-Dom", "2N", "4"),
    ("DDLOnly_UnifiedVoI", "DDL-Only UnifiedVoI", "SQLDiff-DDL", "2N", "4"),
    ("Ours_Online_SoftES", "S: Online-SoftES", "SQLDiff-Dom", "Online", "2"),
]


def tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
        .replace("$", r"\$")
    )


def fmt_f(val: Optional[float], decimals: int = 2, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "NA"
    if signed:
        return f"{val:+.{decimals}f}"
    return f"{val:.{decimals}f}"


def fmt_ci(lo: float, hi: float, decimals: int = 2) -> str:
    return f"[{lo:+.{decimals}f}, {hi:+.{decimals}f}]"


def fmt_int(val: Any) -> str:
    if val is None:
        return "NA"
    return f"{int(val):,}"


def get_raw_metric(arm_dict: Dict[str, Any], key: str) -> float:
    raw = arm_dict.get("raw")
    if isinstance(raw, dict) and key in raw:
        return float(raw[key])
    return float(arm_dict[key])


def get_boot_raw(boot_metric: Dict[str, Any]) -> Dict[str, Any]:
    raw = boot_metric.get("raw")
    if isinstance(raw, dict):
        return raw
    return boot_metric


def compute_branch_verdict(report: Dict[str, Any]) -> Dict[str, Any]:
    """Classify outcome strictly from unrounded `raw` fields per Astra blueprint Section 2."""
    h1 = report["h1_primary_verdict"]
    h1_c50 = get_boot_raw(h1["bootstrap"]["metrics"]["global_contam_50pct"])
    h1_aurc = get_boot_raw(h1["bootstrap"]["metrics"]["global_aurc_pct"])

    cond_c50_pt = float(h1_c50["diff_a_minus_b"]) <= -4.0
    cond_c50_ci = float(h1_c50["ci95"][1]) < 0.0
    cond_aurc_pt = float(h1_aurc["diff_a_minus_b"]) <= -2.0
    cond_aurc_ci = float(h1_aurc["ci95"][1]) < 0.0
    h1_pass_recomputed = cond_c50_pt and cond_c50_ci and cond_aurc_pt and cond_aurc_ci

    es = report["secondary_es_rr_comparison"]
    es_c50 = get_boot_raw(es["bootstrap"]["metrics"]["global_contam_50pct"])
    es_aurc = get_boot_raw(es["bootstrap"]["metrics"]["global_aurc_pct"])
    u_minus_e_clear = (
        float(es_c50["diff_a_minus_b"]) < 0.0
        and float(es_c50["ci95"][1]) < 0.0
        and float(es_aurc["diff_a_minus_b"]) < 0.0
        and float(es_aurc["ci95"][1]) < 0.0
    )

    if h1_pass_recomputed and u_minus_e_clear:
        branch = 1
        branch_label = "Branch 1: H1 PASSED & U clearly outperforms E on both C50 and AURC"
    elif h1_pass_recomputed:
        branch = 2
        branch_label = "Branch 2: H1 PASSED, but U vs E is close, inconclusive, split, or E wins"
    else:
        branch = 3
        branch_label = "Branch 3: H1 DID NOT PASS pre-registered joint gate"

    # Descriptive ES gain share arithmetic: f = (R - E) / (R - U)
    q7 = report["models"]["qwen7b"]["equal_budget_2N_1bit"]
    r_c50 = get_raw_metric(q7["B4_SQLDiff_RRProbe"], "global_contam_50pct")
    e_c50 = get_raw_metric(q7["B4_SQLDiff_ES_RRProbe"], "global_contam_50pct")
    u_c50 = get_raw_metric(q7["B4_SQLDiff_UnifiedVoI"], "global_contam_50pct")
    r_aurc = get_raw_metric(q7["B4_SQLDiff_RRProbe"], "global_aurc_pct")
    e_aurc = get_raw_metric(q7["B4_SQLDiff_ES_RRProbe"], "global_aurc_pct")
    u_aurc = get_raw_metric(q7["B4_SQLDiff_UnifiedVoI"], "global_aurc_pct")

    def share_calc(r_v: float, e_v: float, u_v: float) -> Dict[str, Any]:
        num = r_v - e_v
        den = r_v - u_v
        u_minus_e = u_v - e_v
        if den <= 1e-6:
            return {"numerator_r_minus_e": num, "denominator_r_minus_u": den, "u_minus_e": u_minus_e, "share": None}
        return {"numerator_r_minus_e": num, "denominator_r_minus_u": den, "u_minus_e": u_minus_e, "share": num / den}

    # H3 verification strictly from raw fields
    h3 = report["h3_decoupling_verdict"]
    s_u_onrisk = get_boot_raw(h3["soft_minus_unified_bootstrap"]["metrics"]["online_top1_risk_pct"])
    s_u_qratio = get_boot_raw(h3["soft_minus_unified_bootstrap"]["query_ratio_a_over_b"])
    u_s_c50 = get_boot_raw(h3["unified_minus_soft_bootstrap"]["metrics"]["global_contam_50pct"])

    s_tot_q = float(q7["Ours_Online_SoftES"]["total_queries"])
    u_tot_q = float(q7["B4_SQLDiff_UnifiedVoI"]["total_queries"])
    fixed_q_ratio = s_tot_q / max(1.0, u_tot_q)

    h3_c1 = float(s_u_onrisk["upper95_onesided"]) < 1.5
    h3_c2_fixed = fixed_q_ratio <= 0.50
    h3_c2_pop = float(s_u_qratio["upper95_onesided"]) <= 0.50
    h3_c3 = float(u_s_c50["ci95"][1]) < 0.0
    h3_full_fixed = h3_c1 and h3_c2_fixed and h3_c3

    return {
        "report_mode": report.get("mode"),
        "branch": branch,
        "branch_label": branch_label,
        "h1_reported_pass": bool(h1["pass"]),
        "h1_recomputed_pass": h1_pass_recomputed,
        "h1_conditions": {
            "c50_diff_le_neg4": cond_c50_pt,
            "c50_ci95_hi_lt_0": cond_c50_ci,
            "aurc_diff_le_neg2": cond_aurc_pt,
            "aurc_ci95_hi_lt_0": cond_aurc_ci,
            "c50_raw": h1_c50,
            "aurc_raw": h1_aurc,
        },
        "secondary_u_minus_e": {
            "clear_advantage_both": u_minus_e_clear,
            "c50_raw": es_c50,
            "aurc_raw": es_aurc,
            "es_gain_share_c50": share_calc(r_c50, e_c50, u_c50),
            "es_gain_share_aurc": share_calc(r_aurc, e_aurc, u_aurc),
        },
        "h3_decoupling": {
            "reported_full_fixed_pass": bool(h3["full_h3_fixed_queue_pass"]),
            "recomputed_full_fixed_pass": h3_full_fixed,
            "onrisk_noninf_pass": h3_c1,
            "fixed_queue_query_ratio": fixed_q_ratio,
            "fixed_queue_query_ratio_pass": h3_c2_fixed,
            "population_query_ratio_ci_pass": h3_c2_pop,
            "offline_c50_superiority_pass": h3_c3,
            "s_minus_u_onrisk_raw": s_u_onrisk,
            "s_over_u_qratio_raw": s_u_qratio,
            "u_minus_s_c50_raw": u_s_c50,
        },
    }


def _header_comment(mode: str, table_name: str) -> str:
    if mode == "dev7_dryrun":
        return (
            f"% AUTO-GENERATED {table_name} — [DEV-7 DRY-RUN SCHEMA VERIFICATION ONLY — NOT EVAL-24]\n"
            f"% Do NOT include dry-run numbers in formal Eval-24 manuscript tables.\n"
        )
    return f"% AUTO-GENERATED {table_name} — CONFIRMATORY EVAL-24 REPORT (unrounded raw gate evaluation)\n"


# ==============================================================================
# TABLE GENERATORS (T1-T4, A1-A3)
# ==============================================================================

def write_t1(report: Dict[str, Any], out_dir: Path, mode: str) -> None:
    lines = [
        _header_comment(mode, "Table T1 (Samples & Auditor Coverage)"),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Sample coverage and independent-auditor denominators by model coverage set and benchmark source. "
        r"The five full-coverage models share the same tasks and databases (not independent tasks across models); "
        r"\texttt{Qwen2.5-Coder-7B} is reported separately on its 12-database subset of Eval-24, excluded from the five-model mean.}",
        r"\label{tab:t1_samples}",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Model / Split & Source & DBs & Tasks & Raw/Q & Total Gen & Exec Slots & Zero-Exec & Inv.\ Oracle \\",
        r"\midrule",
    ]
    for idx, mname in enumerate(FIVE_FULL_MODELS + ["qwen_coder_7b"]):
        if mname not in report["models"]:
            continue
        if mname == "qwen_coder_7b":
            lines.append(r"\midrule")
        md = report["models"][mname]
        b1 = md["B1_Cons"]
        label = MODEL_LABELS.get(mname, mname)
        n_dbs_tot = sum(v["n_dbs"] for v in md["actual_strata_denominator"].values())
        raw_per_q = md["n_raw_slots"] // max(1, md["n_questions"])
        lines.append(
            f"{tex_escape(label)} & All & {n_dbs_tot} & {md['n_questions']} & {raw_per_q} & "
            f"{fmt_int(b1['n_total_gen_slots'])} & {fmt_int(b1['n_exec_slots'])} & "
            f"{b1['zero_exec_qs']} & {md['invalid_oracle_qs']} \\\\"
        )
        for src in ("spider", "bird"):
            if src in md["by_stratum"]:
                st = md["by_stratum"][src]
                ref_arm = next(iter(st["arms"].values()))
                lines.append(
                    f"\\quad \\textit{{{src.upper()}}} & {src.upper()} & {st['n_dbs']} & {st['n_questions']} & {raw_per_q} & "
                    f"{fmt_int(ref_arm['n_total_gen_slots'])} & {fmt_int(ref_arm['n_exec_slots'])} & "
                    f"{ref_arm['zero_exec_qs']} & {ref_arm['invalid_oracle_qs']} \\\\"
                )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (out_dir / "t1_samples_and_auditor.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_t2(report: Dict[str, Any], verdict: Dict[str, Any], out_dir: Path, mode: str) -> None:
    md = report["models"]["qwen7b"]
    n_q = md["n_questions"]
    budget_2n = 2 * n_q
    q7 = md["equal_budget_2N_1bit"]

    arms_panel_a = [
        ("B1: No-Query Cons.", md["B1_Cons"], 0),
        ("R: RRProbe", q7["B4_SQLDiff_RRProbe"], budget_2n),
        ("E: ES-RRProbe", q7["B4_SQLDiff_ES_RRProbe"], budget_2n),
        ("U: UnifiedVoI", q7["B4_SQLDiff_UnifiedVoI"], budget_2n),
    ]

    lines = [
        _header_comment(mode, "Table T2 (Primary Model Offline Admission & Contrasts)"),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Primary model (\texttt{Qwen2.5-7B}) offline corpus admission results under a shared $2N$ query budget, "
        r"paired contrasts for the pre-registered primary endpoint ($\text{H1}: U - R$) and secondary early-stop control ($U - E$). "
        r"Lower C50 and AURC are better; differences are reported in percentage points with two-sided paired 95\% stratified cluster-bootstrap CIs ($10{,}000$ resamples).}",
        r"\label{tab:t2_primary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{10}{l}{\textbf{Panel A: Policy Performance, Admission Diversity, and All-Candidate Clean Yield}} \\",
        r"\midrule",
        r"Policy & C50 ($\downarrow$) & AURC ($\downarrow$) & Q / Bud & ERR & Adm.\ $k$ & Tasks & DBs & Uniq.\ SQL & Clean Yield (\%) \\",
        r"\midrule",
    ]
    for name, a, bud in arms_panel_a:
        m_exec = int(a["n_exec_slots"])
        k_adm = max(1, int(round(0.5 * m_exec))) if m_exec > 0 else 0
        q_str = f"{a['total_queries']}/{bud}" if bud > 0 else "0/0"
        lines.append(
            f"{tex_escape(name)} & {fmt_f(a['global_contam_50pct'])} & {fmt_f(a['global_aurc_pct'])} & "
            f"{q_str} & {a['failed_oracle_exec']} & {fmt_int(k_adm)} & {a['c50_mother_tasks']} & "
            f"{a['c50_dbs_covered']} & {fmt_int(a['c50_unique_programs'])} & {fmt_f(a['c50_all_cand_clean_yield_pct'])} \\\\"
        )

    h1c = verdict["h1_conditions"]
    u_r_c50 = h1c["c50_raw"]
    u_r_aurc = h1c["aurc_raw"]
    u_e = verdict["secondary_u_minus_e"]
    u_e_c50 = u_e["c50_raw"]
    u_e_aurc = u_e["aurc_raw"]

    sh_c50 = u_e["es_gain_share_c50"]
    sh_aurc = u_e["es_gain_share_aurc"]
    sh_c50_str = f"{sh_c50['share']*100:.1f}\\% ({sh_c50['numerator_r_minus_e']:+.2f}/{sh_c50['denominator_r_minus_u']:+.2f})" if sh_c50["share"] is not None else "NA"
    sh_aurc_str = f"{sh_aurc['share']*100:.1f}\\% ({sh_aurc['numerator_r_minus_e']:+.2f}/{sh_aurc['denominator_r_minus_u']:+.2f})" if sh_aurc["share"] is not None else "NA"

    h1_badge = "PASS" if verdict["h1_recomputed_pass"] else "FAIL"
    h1_detail = (
        f"C50$\\le$-4:{'Y' if h1c['c50_diff_le_neg4'] else 'N'}, "
        f"CI$<$0:{'Y' if h1c['c50_ci95_hi_lt_0'] else 'N'}, "
        f"AURC$\\le$-2:{'Y' if h1c['aurc_diff_le_neg2'] else 'N'}, "
        f"CI$<$0:{'Y' if h1c['aurc_ci95_hi_lt_0'] else 'N'}"
    )

    lines.extend([
        r"\midrule",
        r"\multicolumn{10}{l}{\textbf{Panel B: Paired Contrasts (Primary H1 Gate and Secondary Early-Stop Control)}} \\",
        r"\midrule",
        r"Contrast & \multicolumn{2}{c}{$\Delta$C50 [95\% CI]} & \multicolumn{2}{c}{$\Delta$AURC [95\% CI]} & \multicolumn{5}{l}{Gate Verdict / Descriptive Early-Stop Share $(R-E)/(R-U)$} \\",
        r"\midrule",
        f"$U - R$ (Primary H1) & \\multicolumn{{2}}{{c}}{{{fmt_f(u_r_c50['diff_a_minus_b'], signed=True)} {fmt_ci(u_r_c50['ci95'][0], u_r_c50['ci95'][1])}}} & "
        f"\\multicolumn{{2}}{{c}}{{{fmt_f(u_r_aurc['diff_a_minus_b'], signed=True)} {fmt_ci(u_r_aurc['ci95'][0], u_r_aurc['ci95'][1])}}} & "
        f"\\multicolumn{{5}}{{l}}{{\\textbf{{{h1_badge}}} ({h1_detail})}} \\\\",
        f"$U - E$ (Secondary) & \\multicolumn{{2}}{{c}}{{{fmt_f(u_e_c50['diff_a_minus_b'], signed=True)} {fmt_ci(u_e_c50['ci95'][0], u_e_c50['ci95'][1])}}} & "
        f"\\multicolumn{{2}}{{c}}{{{fmt_f(u_e_aurc['diff_a_minus_b'], signed=True)} {fmt_ci(u_e_aurc['ci95'][0], u_e_aurc['ci95'][1])}}} & "
        f"\\multicolumn{{5}}{{l}}{{ES share: C50 {sh_c50_str}; AURC {sh_aurc_str}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (out_dir / "t2_primary_offline.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_t3(report: Dict[str, Any], verdict: Dict[str, Any], out_dir: Path, mode: str) -> None:
    q7 = report["models"]["qwen7b"]["equal_budget_2N_1bit"]
    s = q7["Ours_Online_SoftES"]
    u = q7["B4_SQLDiff_UnifiedVoI"]
    h3 = verdict["h3_decoupling"]

    onr = h3["s_minus_u_onrisk_raw"]
    qrat = h3["s_over_u_qratio_raw"]
    uc50 = h3["u_minus_s_c50_raw"]

    lines = [
        _header_comment(mode, "Table T3 (Online Selection vs Offline Admission H3 Decoupling)"),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Online per-task selection ($S$: \texttt{Online\_SoftES}, cap $2$/task, no unanimous probes) versus "
        r"offline corpus admission ($U$: \texttt{UnifiedVoI}, global $2N$ budget, cap $4$/task) on primary model \texttt{Qwen2.5-7B}, "
        r"with all three pre-registered H3 decoupling conditions reported separately.}",
        r"\label{tab:t3_h3_decoupling}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Policy & OnRisk ($\downarrow$) & C50 ($\downarrow$) & Total Q & Q / Task & ERR \\",
        r"\midrule",
        f"S: Online-SoftES & {fmt_f(s['online_top1_risk_pct'])} & {fmt_f(s['global_contam_50pct'])} & {s['total_queries']} & {fmt_f(s['avg_queries_per_q'])} & {s['failed_oracle_exec']} \\\\",
        f"U: UnifiedVoI & {fmt_f(u['online_top1_risk_pct'])} & {fmt_f(u['global_contam_50pct'])} & {u['total_queries']} & {fmt_f(u['avg_queries_per_q'])} & {u['failed_oracle_exec']} \\\\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{Pre-Registered H3 Contrasts (Fixed-Queue Joint Verdict: "
        + ("PASS" if h3["recomputed_full_fixed_pass"] else "FAIL")
        + r")}} \\",
        r"\midrule",
        r"Condition & Direction & Point Est. & Bound / 95\% CI & Threshold & Status \\",
        r"\midrule",
        f"(1) Online non-inferiority & $S - U$ OnRisk & {fmt_f(onr['diff_a_minus_b'], signed=True)} pts & 1-sided UB: {fmt_f(onr['upper95_onesided'], signed=True)} & $< +1.50$ & {'PASS' if h3['onrisk_noninf_pass'] else 'FAIL'} \\\\",
        f"(2a) Fixed-queue query ratio & $S / U$ Queries & {fmt_f(h3['fixed_queue_query_ratio'], 3)} & Fixed batch & $\\le 0.500$ & {'PASS' if h3['fixed_queue_query_ratio_pass'] else 'FAIL'} \\\\",
        f"(2b) Cross-DB ratio UB & $S / U$ Queries & {fmt_f(qrat.get('point_fixed_queue', h3['fixed_queue_query_ratio']), 3)} & 1-sided UB: {fmt_f(qrat['upper95_onesided'], 3)} & $\\le 0.500$ & {'PASS' if h3['population_query_ratio_ci_pass'] else 'FAIL'} \\\\",
        f"(3) Offline C50 superiority & $U - S$ C50 & {fmt_f(uc50['diff_a_minus_b'], signed=True)} pts & {fmt_ci(uc50['ci95'][0], uc50['ci95'][1])} & UB $< 0$ & {'PASS' if h3['offline_c50_superiority_pass'] else 'FAIL'} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (out_dir / "t3_online_offline_h3.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_t4(report: Dict[str, Any], out_dir: Path, mode: str) -> None:
    lines = [
        _header_comment(mode, "Table T4 (Stratified & Cross-Model Replication)"),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-model replication across all five full-coverage models, descriptive Spider/BIRD source strata "
        r"(each stratum re-ranked independently over its own executable slots), the five-model mean, and the separate "
        r"12-DB coverage set for \texttt{Qwen2.5-Coder-7B}. Stratum rows are descriptive point estimates.}",
        r"\label{tab:t4_replication}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{llrrrrrrrrrr}",
        r"\toprule",
        r"Model / Stratum & DB/Q/Exec & \multicolumn{3}{c}{C50 ($\downarrow$)} & \multicolumn{3}{c}{AURC ($\downarrow$)} & \multicolumn{2}{c}{$\Delta$C50} & \multicolumn{2}{c}{$\Delta$AURC} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
        r" & & R & E & U & R & E & U & $U{-}R$ & $U{-}E$ & $U{-}R$ & $U{-}E$ \\",
        r"\midrule",
    ]
    for mname in FIVE_FULL_MODELS:
        if mname not in report["models"]:
            continue
        md = report["models"][mname]
        q = md["equal_budget_2N_1bit"]
        r_a, e_a, u_a = q["B4_SQLDiff_RRProbe"], q["B4_SQLDiff_ES_RRProbe"], q["B4_SQLDiff_UnifiedVoI"]
        n_dbs = sum(v["n_dbs"] for v in md["actual_strata_denominator"].values())
        denom_s = f"{n_dbs}/{md['n_questions']}/{u_a['n_exec_slots']}"
        du_r_c = get_raw_metric(u_a, "global_contam_50pct") - get_raw_metric(r_a, "global_contam_50pct")
        du_e_c = get_raw_metric(u_a, "global_contam_50pct") - get_raw_metric(e_a, "global_contam_50pct")
        du_r_a = get_raw_metric(u_a, "global_aurc_pct") - get_raw_metric(r_a, "global_aurc_pct")
        du_e_a = get_raw_metric(u_a, "global_aurc_pct") - get_raw_metric(e_a, "global_aurc_pct")
        lines.append(
            f"\\textbf{{{tex_escape(MODEL_LABELS[mname])}}} & {denom_s} & "
            f"{fmt_f(r_a['global_contam_50pct'])} & {fmt_f(e_a['global_contam_50pct'])} & {fmt_f(u_a['global_contam_50pct'])} & "
            f"{fmt_f(r_a['global_aurc_pct'])} & {fmt_f(e_a['global_aurc_pct'])} & {fmt_f(u_a['global_aurc_pct'])} & "
            f"{fmt_f(du_r_c, signed=True)} & {fmt_f(du_e_c, signed=True)} & {fmt_f(du_r_a, signed=True)} & {fmt_f(du_e_a, signed=True)} \\\\"
        )
        for src in ("spider", "bird"):
            if src in md["by_stratum"]:
                st = md["by_stratum"][src]
                sr = st["arms"]["B4_SQLDiff_RRProbe"]
                se = st["arms"]["B4_SQLDiff_ES_RRProbe"]
                su = st["arms"]["B4_SQLDiff_UnifiedVoI"]
                s_denom = f"{st['n_dbs']}/{st['n_questions']}/{su['n_exec_slots']}"
                lines.append(
                    f"\\quad \\textit{{{src.upper()} (desc.)}} & {s_denom} & "
                    f"{fmt_f(sr['global_contam_50pct'])} & {fmt_f(se['global_contam_50pct'])} & {fmt_f(su['global_contam_50pct'])} & "
                    f"{fmt_f(sr['global_aurc_pct'])} & {fmt_f(se['global_aurc_pct'])} & {fmt_f(su['global_aurc_pct'])} & "
                    f"{fmt_f(get_raw_metric(su, 'global_contam_50pct') - get_raw_metric(sr, 'global_contam_50pct'), signed=True)} & "
                    f"{fmt_f(get_raw_metric(su, 'global_contam_50pct') - get_raw_metric(se, 'global_contam_50pct'), signed=True)} & "
                    f"{fmt_f(get_raw_metric(su, 'global_aurc_pct') - get_raw_metric(sr, 'global_aurc_pct'), signed=True)} & "
                    f"{fmt_f(get_raw_metric(su, 'global_aurc_pct') - get_raw_metric(se, 'global_aurc_pct'), signed=True)} \\\\"
                )

    # 5-model mean row (computed strictly from raw per-model values & single-rounded at the end!)
    full_present = [m for m in FIVE_FULL_MODELS if m in report["models"]]
    r_c50_raw = [get_raw_metric(report["models"][m]["equal_budget_2N_1bit"]["B4_SQLDiff_RRProbe"], "global_contam_50pct") for m in full_present]
    e_c50_raw = [get_raw_metric(report["models"][m]["equal_budget_2N_1bit"]["B4_SQLDiff_ES_RRProbe"], "global_contam_50pct") for m in full_present]
    u_c50_raw = [get_raw_metric(report["models"][m]["equal_budget_2N_1bit"]["B4_SQLDiff_UnifiedVoI"], "global_contam_50pct") for m in full_present]
    r_aur_raw = [get_raw_metric(report["models"][m]["equal_budget_2N_1bit"]["B4_SQLDiff_RRProbe"], "global_aurc_pct") for m in full_present]
    e_aur_raw = [get_raw_metric(report["models"][m]["equal_budget_2N_1bit"]["B4_SQLDiff_ES_RRProbe"], "global_aurc_pct") for m in full_present]
    u_aur_raw = [get_raw_metric(report["models"][m]["equal_budget_2N_1bit"]["B4_SQLDiff_UnifiedVoI"], "global_aurc_pct") for m in full_present]
    n5 = float(max(1, len(full_present)))
    m_rc, m_ec, m_uc = sum(r_c50_raw) / n5, sum(e_c50_raw) / n5, sum(u_c50_raw) / n5
    m_ra, m_ea, m_ua = sum(r_aur_raw) / n5, sum(e_aur_raw) / n5, sum(u_aur_raw) / n5
    d_ur_c5 = sum(u - r for u, r in zip(u_c50_raw, r_c50_raw)) / n5
    d_ue_c5 = sum(u - e for u, e in zip(u_c50_raw, e_c50_raw)) / n5
    d_ur_a5 = sum(u - r for u, r in zip(u_aur_raw, r_aur_raw)) / n5
    d_ue_a5 = sum(u - e for u, e in zip(u_aur_raw, e_aur_raw)) / n5

    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{5-Model Mean (Full Cov.)}} & 5 models & "
        f"{fmt_f(m_rc)} & {fmt_f(m_ec)} & {fmt_f(m_uc)} & "
        f"{fmt_f(m_ra)} & {fmt_f(m_ea)} & {fmt_f(m_ua)} & "
        f"{fmt_f(d_ur_c5, signed=True)} & {fmt_f(d_ue_c5, signed=True)} & "
        f"{fmt_f(d_ur_a5, signed=True)} & {fmt_f(d_ue_a5, signed=True)} \\\\"
    )

    if "qwen_coder_7b" in report["models"]:
        md = report["models"]["qwen_coder_7b"]
        q = md["equal_budget_2N_1bit"]
        r_a, e_a, u_a = q["B4_SQLDiff_RRProbe"], q["B4_SQLDiff_ES_RRProbe"], q["B4_SQLDiff_UnifiedVoI"]
        n_dbs = sum(v["n_dbs"] for v in md["actual_strata_denominator"].values())
        denom_s = f"{n_dbs}/{md['n_questions']}/{u_a['n_exec_slots']}"
        lines.append(r"\midrule")
        lines.append(
            f"\\textbf{{{tex_escape(MODEL_LABELS['qwen_coder_7b'])}}} & {denom_s} & "
            f"{fmt_f(r_a['global_contam_50pct'])} & {fmt_f(e_a['global_contam_50pct'])} & {fmt_f(u_a['global_contam_50pct'])} & "
            f"{fmt_f(r_a['global_aurc_pct'])} & {fmt_f(e_a['global_aurc_pct'])} & {fmt_f(u_a['global_aurc_pct'])} & "
            f"{fmt_f(get_raw_metric(u_a, 'global_contam_50pct') - get_raw_metric(r_a, 'global_contam_50pct'), signed=True)} & "
            f"{fmt_f(get_raw_metric(u_a, 'global_contam_50pct') - get_raw_metric(e_a, 'global_contam_50pct'), signed=True)} & "
            f"{fmt_f(get_raw_metric(u_a, 'global_aurc_pct') - get_raw_metric(r_a, 'global_aurc_pct'), signed=True)} & "
            f"{fmt_f(get_raw_metric(u_a, 'global_aurc_pct') - get_raw_metric(e_a, 'global_aurc_pct'), signed=True)} \\\\"
        )
        for src in ("spider", "bird"):
            if src in md["by_stratum"]:
                st = md["by_stratum"][src]
                sr = st["arms"]["B4_SQLDiff_RRProbe"]
                se = st["arms"]["B4_SQLDiff_ES_RRProbe"]
                su = st["arms"]["B4_SQLDiff_UnifiedVoI"]
                s_denom = f"{st['n_dbs']}/{st['n_questions']}/{su['n_exec_slots']}"
                lines.append(
                    f"\\quad \\textit{{{src.upper()} (desc.)}} & {s_denom} & "
                    f"{fmt_f(sr['global_contam_50pct'])} & {fmt_f(se['global_contam_50pct'])} & {fmt_f(su['global_contam_50pct'])} & "
                    f"{fmt_f(sr['global_aurc_pct'])} & {fmt_f(se['global_aurc_pct'])} & {fmt_f(su['global_aurc_pct'])} & "
                    f"{fmt_f(get_raw_metric(su, 'global_contam_50pct') - get_raw_metric(sr, 'global_contam_50pct'), signed=True)} & "
                    f"{fmt_f(get_raw_metric(su, 'global_contam_50pct') - get_raw_metric(se, 'global_contam_50pct'), signed=True)} & "
                    f"{fmt_f(get_raw_metric(su, 'global_aurc_pct') - get_raw_metric(sr, 'global_aurc_pct'), signed=True)} & "
                    f"{fmt_f(get_raw_metric(su, 'global_aurc_pct') - get_raw_metric(se, 'global_aurc_pct'), signed=True)} \\\\"
                )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (out_dir / "t4_stratified_and_replication.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_a1(report: Dict[str, Any], out_dir: Path, mode: str) -> None:
    md = report["models"]["qwen7b"]
    q7 = md["equal_budget_2N_1bit"]
    pexec = md["pool_sqlite_execs"]
    swall = md["scheduler_cpu_wall_s"]
    pool_map = {
        "Rand-DDL": pexec.get("rand_ddl"),
        "DomFix": pexec.get("dom_fixed"),
        "SQLDiff-Dom": pexec.get("sqldiff_dom"),
        "SQLDiff-DDL": pexec.get("sqldiff_ddl"),
    }

    lines = [
        _header_comment(mode, "Appendix Table A1 (Complete 14-Arm + Anchor + Oracle Inventory)"),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Complete experimental arm inventory on primary model \texttt{Qwen2.5-7B}, including all 14 query arms, "
        r"two zero-query anchors (\texttt{B0\_Rand}, \texttt{B1\_Cons}), and auditor-informed \texttt{Oracle} reference, "
        r"with witness-pool SQLite execution counts and scheduler CPU wall-clock time (excluding pool construction). "
        r"For \texttt{B2}, Actual Q is the per-seed mean ($358$) while Sched (s) covers the three-seed loop ($0.16\text{ s}$). "
        r"\texttt{BoundaryVoI (C50)} and \texttt{(Cap4)} both have max $4$ queries/task (differing in boundary slot-weight cap). "
        r"\texttt{RRProbe} and \texttt{SlotCountProbe} had identical step-by-step traces on all six models.}",
        r"\label{tab:a1_inventory}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Arm & Pool & Max Q/Task & Actual Q & ERR & Pool Execs & Sched (s) & C50 ($\downarrow$) & AURC ($\downarrow$) & OnRisk ($\downarrow$) \\",
        r"\midrule",
    ]
    for anc_key, anc_lbl in (("B0_Rand", "Anchor: B0-Rand (analytic)"), ("B1_Cons", "Anchor: B1-Cons (no query)")):
        a = md[anc_key]
        lines.append(
            f"{tex_escape(anc_lbl)} & None & 0 & 0 & 0 & 0 & 0.00 & "
            f"{fmt_f(a['global_contam_50pct'])} & {fmt_f(a['global_aurc_pct'])} & {fmt_f(a['online_top1_risk_pct'])} \\\\"
        )
    lines.append(r"\midrule")
    for arm_key, disp, pool, bud, cap in ARM_METADATA:
        if arm_key not in q7:
            continue
        a = q7[arm_key]
        lines.append(
            f"{tex_escape(disp)} & {tex_escape(pool)} & {cap} & {a['total_queries']} & {a['failed_oracle_exec']} & "
            f"{fmt_int(pool_map.get(pool))} & {fmt_f(swall.get(arm_key, 0.0))} & "
            f"{fmt_f(a['global_contam_50pct'])} & {fmt_f(a['global_aurc_pct'])} & {fmt_f(a['online_top1_risk_pct'])} \\\\"
        )
    lines.append(r"\midrule")
    orc = md["oracle"]
    lines.append(
        f"Reference: Auditor Oracle & Auditor & -- & 0 & 0 & -- & -- & "
        f"{fmt_f(orc['global_contam_50pct'])} & {fmt_f(orc['global_aurc_pct'])} & {fmt_f(orc['online_top1_risk_pct'])} \\\\"
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (out_dir / "a1_full_arm_inventory.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_a2(report: Dict[str, Any], out_dir: Path, mode: str) -> None:
    diags = report["auditor_db_diagnostics"]
    lines = [
        _header_comment(mode, "Appendix Table A2 (Per-DB Independent Auditor Diagnostics)"),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Per-database independent auditor diagnostics across all perturbed copies: table count, full-clone vs.\ bounded strided slice, "
        r"perturbed copies, distinct fingerprints, effective mutations across five operators, native SQLite FK violations (summed across perturbed copies, not unique damaged original rows), "
        r"exact SQLite-semantics fallback orphan counts, upstream FK mismatch tables, and FK mode (\texttt{native} vs.\ \texttt{per-tbl}: per-table native check plus fallback).}",
        r"\label{tab:a2_auditor_db}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\begin{tabular}{lrrrrrrrll}",
        r"\toprule",
        r"Database & Tbl & Clone & Cop. & FP & Eff. & Nat.FK & Orph. & Mismatch Tbl & Mode \\",
        r"\midrule",
    ]
    for db in sorted(diags.keys()):
        d = diags[db]
        clone_str = "Full" if d.get("is_small_full_clone") else "Slice"
        eff_sum = sum(int(v) for v in d.get("op_effective_changes", {}).values())
        tot_sum = sum(int(v) for v in d.get("op_totals", {}).values())
        nat_viol = d.get("native_fk_violations", d.get("fk_violations", 0))
        orph = d.get("orphan_fk_count", 0)
        mm_tbls = d.get("upstream_fk_mismatch_tables", [])
        mm_str = ", ".join(mm_tbls) if mm_tbls else "--"
        fmode = d.get("fk_diagnostic_mode", "native_whole_db")
        fmode_short = "native" if fmode == "native_whole_db" else "per-tbl"
        lines.append(
            f"\\texttt{{{tex_escape(db)}}} & {d.get('n_tables', 0)} & {clone_str} & {d.get('n_perturbed_copies', 0)} & "
            f"{d.get('distinct_perturbed_fingerprints', 0)} & {eff_sum}/{tot_sum} & {fmt_int(nat_viol)} & {fmt_int(orph)} & "
            f"{tex_escape(mm_str)} & {tex_escape(fmode_short)} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (out_dir / "a2_auditor_db_diagnostics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_a3(report: Dict[str, Any], out_dir: Path, mode: str) -> None:
    ts = report.get("tie_safe_stats", {})
    env = report.get("runtime_env", {})
    vm = report.get("resource_amendment_diagnostics")
    lines = [
        _header_comment(mode, "Appendix Table A3 (Tie-Safe Comparator & Resource Telemetry)"),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Tie-safe SQL result comparator telemetry (\texttt{TIE\_SAFE\_STATS}) and Phase~B v1.2 deterministic VM-callback diagnostics across all audited comparisons. "
        r"Exact row-equality matches return before invoking either tie-safe path; join-caused fallbacks are reported as NA because the frozen counter records aggregate totals only.}",
        r"\label{tab:a3_tie_safe}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{llp{6.2cm}}",
        r"\toprule",
        r"Counter / Environment Field & Observed Value & Provenance / Note \\",
        r"\midrule",
        f"\\texttt{{native\\_rank\\_checked}} & {fmt_int(ts.get('native_rank_checked', 0))} & Single-base-table strict allowlist via native SQLite \\texttt{{DENSE\\_RANK()}} \\\\",
        f"\\texttt{{strict\\_fallback\\_calls}} & {fmt_int(ts.get('strict_fallback_calls', 0))} & All conservative strict-order fallbacks (non-allowlisted SQL plus rank-check fallbacks) \\\\",
        r"Join-caused fallback subcount & NA & Frozen counter logs aggregate fallbacks only; no post-hoc rerun \\",
        f"Runtime Python / SQLite & {tex_escape(env.get('python_version', 'NA'))} / {tex_escape(env.get('sqlite_version', 'NA'))} & Pinned production environment \\\\",
    ]
    if isinstance(vm, dict):
        max_obs = vm.get("max_observed_ok_metered_vm_ops", vm.get("max_observed_ok_vm_ops"))
        lines.extend([
            r"\midrule",
            f"Metered VM ceiling (\\texttt{{max\\_vm\\_ops}}) & {fmt_int(vm.get('max_vm_ops'))} & Phase~B v1.2: step 8,000 VM ops, interrupts on callback \\#{fmt_int(vm.get('max_callbacks_interrupt_at', 31250))} \\\\",
            f"Audited true / skipped false slots & {fmt_int(vm.get('committed_true_slots_audited', 0))} / {fmt_int(vm.get('committed_false_slots_skipped', 0))} & Conditional on committed Phase~A 1.0\\,s \\texttt{{exec\\_masks}} \\\\",
            f"Max succeeding metered VM ops & {fmt_int(max_obs)} & Metered as \\texttt{{callback\\_count}} $\\times$ 8,000 across gold, cand, and tie-rank paths \\\\",
            f"Committed-True orig/pert VM hits & {fmt_int(vm.get('committed_true_orig_vm_limit_hits', 0))} / {fmt_int(vm.get('committed_true_perturbed_vm_limit_hits', 0))} & Gold VM-limit hits: {fmt_int(vm.get('gold_vm_limit_hits', 0))} \\\\",
            f"Tie-rank orig/pert hits (slots) & {fmt_int(vm.get('tie_rank_orig_vm_limit_hits', 0))} / {fmt_int(vm.get('tie_rank_perturbed_vm_limit_hits', 0))} ({fmt_int(vm.get('tie_rank_vm_limit_affected_slots', 0))}) & Conservative fallback retained; affected slots counted separately \\\\",
        ])
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (out_dir / "a3_tie_safe_audit_stats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_t5_and_a4(report: Dict[str, Any], commit_obj: Optional[Dict[str, Any]], out_dir: Path, mode: str) -> None:
    """Write Astra-approved post-hoc exploratory Table T5 (Timing x Feedback x Prefix AURC + Roster Turnover)
    and Appendix Table A4 (Same-Scheduler DDL-Only vs Domain-Populated 5-Model Raw Mean)."""
    # 1. Appendix Table A4: Same-scheduler DDLOnly_UnifiedVoI vs B4_SQLDiff_UnifiedVoI (5 full models, raw mean)
    full_present = [m for m in FIVE_FULL_MODELS if m in report["models"]]
    n5 = float(max(1, len(full_present)))
    metrics_a4 = [
        ("global_contam_25pct", "C25"),
        ("global_contam_50pct", "C50"),
        ("global_aurc_pct", "AURC"),
        ("online_top1_risk_pct", "OnRisk"),
        ("avg_queries_per_q", "Q/Task"),
    ]
    ddl_means, dom_means, diff_means = [], [], []
    for mk, _ in metrics_a4:
        d_vals = [get_raw_metric(report["models"][m]["equal_budget_2N_1bit"]["DDLOnly_UnifiedVoI"], mk) for m in full_present]
        u_vals = [get_raw_metric(report["models"][m]["equal_budget_2N_1bit"]["B4_SQLDiff_UnifiedVoI"], mk) for m in full_present]
        ddl_means.append(sum(d_vals) / n5)
        dom_means.append(sum(u_vals) / n5)
        diff_means.append(sum(dv - uv for dv, uv in zip(d_vals, u_vals)) / n5)

    a4_lines = [
        _header_comment(mode, "Appendix Table A4 (Post-Hoc Exploratory: Same-Scheduler DDL-Only vs Domain-Populated)"),
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Post-hoc exploratory same-scheduler comparison between schema-only witness construction (\texttt{DDLOnly\_UnifiedVoI}) "
        r"and domain-populated witness construction (\texttt{B4\_SQLDiff\_UnifiedVoI}), averaged over the five full-coverage models from raw per-model values (single-rounded). "
        r"Scope is strictly witness-pool construction (orig-DB executability checks, reference interface, and Phase~B auditing still access databases). "
        r"On \texttt{Qwen2.5-7B}, deterministic \texttt{C50} rosters differ by $87/613$ unique slots per side.}",
        r"\label{tab:a4_ddlonly}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Policy (5-Model Raw Mean) & C25 ($\downarrow$) & C50 ($\downarrow$) & AURC ($\downarrow$) & OnRisk ($\downarrow$) & Q / Task \\",
        r"\midrule",
        f"\\texttt{{DDLOnly\\_UnifiedVoI}} & {fmt_f(ddl_means[0])} & {fmt_f(ddl_means[1])} & {fmt_f(ddl_means[2])} & {fmt_f(ddl_means[3])} & {fmt_f(ddl_means[4])} \\\\",
        f"\\texttt{{B4\\_SQLDiff\\_UnifiedVoI}} (Domain) & {fmt_f(dom_means[0])} & {fmt_f(dom_means[1])} & {fmt_f(dom_means[2])} & {fmt_f(dom_means[3])} & {fmt_f(dom_means[4])} \\\\",
        r"\midrule",
        f"DDL-only $-$ Domain (pts / Q) & {fmt_f(diff_means[0], signed=True)} & {fmt_f(diff_means[1], signed=True)} & {fmt_f(diff_means[2], signed=True)} & {fmt_f(diff_means[3], signed=True)} & {fmt_f(diff_means[4], signed=True)} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (out_dir / "a4_ddlonly_vs_domain.tex").write_text("\n".join(a4_lines) + "\n", encoding="utf-8")

    # 2. Main-text Table T5: Post-hoc exploratory timing x feedback x prefix AURC + roster turnover
    if commit_obj is None:
        return

    def _det_c50_roster(pol_ser: Dict[str, Any]) -> set:
        # Mirrors exact frozen deterministic C50 tie-break in `05_eval24_locked_oneshot.py`:
        # sorted by (-round(conf, 9), qid, slot_idx)
        scored = []
        for qid, pdata in pol_ser.items():
            confs = pdata.get("confidences", {})
            for s_str, val in confs.items():
                scored.append((-round(float(val), 9), str(qid), int(s_str)))
        scored.sort()
        k = max(1, int(round(0.5 * len(scored)))) if scored else 0
        return {(q, s) for _, q, s in scored[:k]}

    t5_lines = [
        _header_comment(mode, "Table T5 (Post-Hoc Exploratory: Unanimous Timing, Feedback, Prefix AURC & C50 Turnover)"),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Post-hoc exploratory alignment (conditional on committed trajectories) of when unanimous probing begins (1-indexed step), "
        r"unanimous feedback observed by step $N$ for $U$ (valid non-vacuous \texttt{YES} / \texttt{NO}; $E$ had zero unanimous queries by step $N$ on all six models), "
        r"paired \texttt{AURC} difference $U - E$ after $0.5N$, $1.0N$ (from stored two-decimal prefixes), and $2.0N$ total queries (raw difference), "
        r"and deterministic \texttt{C50} slot turnover (unique slots per side / roster size $k$) between $E$ and $U$. "
        r"All values are descriptive point counts without cross-model independence claims.}",
        r"\label{tab:t5_prefix_timing}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{$\Delta$AURC ($U{-}E$)} & \\",
        r"\cmidrule(lr){4-6}",
        r"Model ($N$ tasks) & 1st Unan.\ $U/E$ & $U\le N$ (Y$_{\text{nv}}$/NO) & $0.5N$ & $1.0N$ & $2.0N$ & Unique $E/U$ \\",
        r"\midrule",
    ]
    for mname in FIVE_FULL_MODELS + ["qwen_coder_7b"]:
        if mname not in report["models"] or mname not in commit_obj.get("models", {}):
            continue
        if mname == "qwen_coder_7b":
            t5_lines.append(r"\midrule")
        md = report["models"][mname]
        cm = commit_obj["models"][mname]
        n_q = int(md["n_questions"])
        tr_u = cm["traces"]["B4_SQLDiff_UnifiedVoI"]
        tr_e = cm["traces"]["B4_SQLDiff_ES_RRProbe"]
        u_first = next((i + 1 for i, e in enumerate(tr_u) if not e["is_disagree"]), None)
        e_first = next((i + 1 for i, e in enumerate(tr_e) if not e["is_disagree"]), None)
        u_ynv_n = sum(1 for e in tr_u[:n_q] if (not e["is_disagree"]) and e["ans"] == "YES" and e["probe_non_vac"])
        u_no_n = sum(1 for e in tr_u[:n_q] if (not e["is_disagree"]) and e["ans"] == "NO")

        pref = md["common_query_prefix_curves"]
        k_half = f"K={max(1, int(round(0.5 * n_q)))}"
        k_one = f"K={max(1, int(round(1.0 * n_q)))}"
        da_half = float(pref[k_half]["B4_SQLDiff_UnifiedVoI"]["AURC"]) - float(pref[k_half]["B4_SQLDiff_ES_RRProbe"]["AURC"])
        da_one = float(pref[k_one]["B4_SQLDiff_UnifiedVoI"]["AURC"]) - float(pref[k_one]["B4_SQLDiff_ES_RRProbe"]["AURC"])
        da_two = (
            get_raw_metric(md["equal_budget_2N_1bit"]["B4_SQLDiff_UnifiedVoI"], "global_aurc_pct")
            - get_raw_metric(md["equal_budget_2N_1bit"]["B4_SQLDiff_ES_RRProbe"], "global_aurc_pct")
        )

        ros_u = _det_c50_roster(cm["policies"]["B4_SQLDiff_UnifiedVoI"])
        ros_e = _det_c50_roster(cm["policies"]["B4_SQLDiff_ES_RRProbe"])
        uniq_side = len(ros_u - ros_e)
        k_sz = len(ros_u)
        lbl = f"{MODEL_LABELS[mname]} ({n_q})" if mname != "qwen_coder_7b" else f"Qwen2.5-Coder-7B (12 DB, {n_q})"
        t5_lines.append(
            f"{tex_escape(lbl)} & {u_first or '--'} / {e_first or '--'} & {u_ynv_n} / {u_no_n} & "
            f"{fmt_f(da_half, signed=True)} & {fmt_f(da_one, signed=True)} & {fmt_f(da_two, signed=True)} & "
            f"{uniq_side}/{k_sz} \\\\"
        )
    t5_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (out_dir / "t5_exploratory_prefix_timing.tex").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")


# ==============================================================================
# FIGURE GENERATORS (Fig. 1 - Fig. 4)
# ==============================================================================

def _stamp_dryrun(fig: plt.Figure, mode: str) -> None:
    if mode == "dev7_dryrun":
        fig.text(
            0.5, 0.992,
            "DEV-7 DRY-RUN SCHEMA VERIFICATION ONLY — NOT EVAL-24 CONFIRMATORY DATA",
            ha="center", va="top", fontsize=8.5, fontweight="bold",
            color="#B22222", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF0F0", edgecolor="#B22222", lw=0.8),
        )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_two_decisions(fig_dir: Path, mode: str) -> None:
    """Fig. 1: Same Feedback, Two Decisions (Schematic illustration, not empirical data)."""
    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    ax.set_xlim(0, 102)
    ax.set_ylim(-2.2, 49)
    ax.axis("off")

    # Swimlane backgrounds start at x=21.5 so Stage 1 shared box never collides with swimlane headers
    ax.add_patch(FancyBboxPatch((21.5, 25.0), 79.0, 17.5, boxstyle="round,pad=0.5", facecolor="#EEF6FB", edgecolor="#0072B2", lw=1.0, alpha=0.55))
    ax.add_patch(FancyBboxPatch((21.5, 4.8), 79.0, 17.5, boxstyle="round,pad=0.5", facecolor="#FDF5EB", edgecolor="#D55E00", lw=1.0, alpha=0.55))
    ax.text(22.6, 40.9, "Swimlane 1 — Per-Task Online Selection (Deploy 1 SQL / task; Denom = N tasks)", fontsize=8.6, fontweight="bold", color="#005282")
    ax.text(22.6, 20.7, "Swimlane 2 — Cross-Task Corpus Admission (Admit top 50% exec; Denom = M exec slots)", fontsize=8.6, fontweight="bold", color="#9E4200")

    # Stage headers
    stages = [
        (10.2, "Stage 1\nRaw 8 Slots / Task"),
        (32.5, "Stage 2\nOrig-DB Executable"),
        (56.2, "Stage 3\nLimited Binary Queries\n(YES / NO / ERR)"),
        (86.2, "Stage 4\nFinal Action &\nIndependent Audit"),
    ]
    for x, lbl in stages:
        ax.text(x, 45.8, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#222222")

    def draw_box(x, y, w, h, text, fc="white", ec="#333333", fs=7.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.45", facecolor=fc, edgecolor=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#1A1A1A", linespacing=1.28)

    # Stage 1 box (shared across both lanes, cleanly left of swimlanes)
    draw_box(1.0, 9.5, 18.2, 27.5,
             "Toy Example (2×2)\n\n"
             "Task A: {A1, A2}\n"
             "  disagree on witness\n\n"
             "Task B: {B1, B2}\n"
             "  agree (both empty!)\n\n"
             "Fixed candidate pool\n(no retraining)",
             fc="#FFFFFF", ec="#444444", fs=7.3)

    # Stage 2 boxes
    draw_box(23.5, 26.8, 18.0, 11.8,
             "Executable Filter (Orig DB)\n"
             "≥1 exec: active task\n"
             "Zero-exec → full risk\n"
             "(kept in OnRisk denom N)",
             fc="#FFFFFF", ec="#0072B2", fs=7.2)
    draw_box(23.5, 6.6, 18.0, 11.8,
             "Executable Pool (M slots)\n"
             "Non-exec excluded from\n"
             "global rank (zero-exec\n"
             "reported in T1)",
             fc="#FFFFFF", ec="#D55E00", fs=7.2)

    # Stage 3 boxes
    draw_box(46.2, 26.8, 20.0, 11.8,
             "Online Allocation (e.g., S)\n"
             "Queries disagreements on A\n"
             "Skips unanimous B (top-1\n"
             "order cannot flip on B)",
             fc="#FFFFFF", ec="#009E73", fs=7.2)
    draw_box(46.2, 6.6, 20.0, 11.8,
             "Admission Alloc. (e.g., U/E)\n"
             "Probes unanimous B too:\n"
             "NO refutes B1 & B2 and can\n"
             "move both below top-50%",
             fc="#FFFFFF", ec="#0072B2", fs=7.2)

    # Phase A Cryptographic Commit Line (STRICTLY BEFORE Stage 4 Auditor!)
    ax.plot([70.2, 70.2], [3.6, 43.2], linestyle="--", color="#B22222", lw=1.8)
    ax.text(70.2, 1.9, "Phase A SHA256 Commit (Frozen BEFORE Auditor)", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color="#B22222",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF5F5", edgecolor="#B22222", lw=0.6))

    # Stage 4 boxes
    draw_box(73.5, 26.8, 25.5, 11.8,
             "Online Endpoint: OnRisk\n"
             "Top-1 slot per task evaluated\n"
             "on orig DB + 20 perturbed DBs\n"
             "(Equal weight over N tasks)",
             fc="#E6F4EE", ec="#009E73", fs=7.4, bold=True)
    draw_box(73.5, 6.6, 25.5, 11.8,
             "Offline Endpoints: C50 & AURC\n"
             "Global rank over M exec slots\n"
             "Error = ¬audit_unrefuted\n"
             "(Exact tie-block expectation)",
             fc="#FDECE2", ec="#D55E00", fs=7.4, bold=True)

    # Arrows
    arrow_kw = dict(arrowstyle="-|>", color="#444444", lw=1.2, mutation_scale=11)
    for y_to in (32.7, 12.5):
        ax.annotate("", xy=(23.2, y_to), xytext=(19.5, 23.2), arrowprops=arrow_kw)
        ax.annotate("", xy=(45.9, y_to), xytext=(41.8, y_to), arrowprops=arrow_kw)
        ax.annotate("", xy=(73.2, y_to), xytext=(66.5, y_to), arrowprops=arrow_kw)

    ax.text(51, -1.6, "Schematic illustration (2-task × 2-slot toy example; not empirical data). Successful oracle replies are binary (YES/NO); ERR consumes 1 query without candidate update.",
            ha="center", va="bottom", fontsize=7.4, style="italic", color="#555555")
    _stamp_dryrun(fig, mode)
    _save_fig(fig, fig_dir, "fig1_two_decisions")


def plot_fig2_primary_contrasts(report: Dict[str, Any], verdict: Dict[str, Any], fig_dir: Path, mode: str) -> None:
    """Fig. 2: Paired differences for Primary Model (Qwen2.5-7B), U-R and U-E on C50 and AURC."""
    q7 = report["models"]["qwen7b"]["equal_budget_2N_1bit"]
    r_a, e_a, u_a = q7["B4_SQLDiff_RRProbe"], q7["B4_SQLDiff_ES_RRProbe"], q7["B4_SQLDiff_UnifiedVoI"]

    h1_c50 = verdict["h1_conditions"]["c50_raw"]
    h1_aurc = verdict["h1_conditions"]["aurc_raw"]
    ue_c50 = verdict["secondary_u_minus_e"]["c50_raw"]
    ue_aurc = verdict["secondary_u_minus_e"]["aurc_raw"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    panels = [
        (axes[0], "C50 Admission Contamination Diff. (pts, lower favors U)", h1_c50, ue_c50, -4.0,
         (u_a["global_contam_50pct"], r_a["global_contam_50pct"], e_a["global_contam_50pct"])),
        (axes[1], "AURC Global Ranking Risk Diff. (pts, lower favors U)", h1_aurc, ue_aurc, -2.0,
         (u_a["global_aurc_pct"], r_a["global_aurc_pct"], e_a["global_aurc_pct"])),
    ]

    y_pos = [1.0, 0.0]
    y_labels = [
        f"U − R (Primary H1)\nQ: {u_a['total_queries']} vs {r_a['total_queries']}",
        f"U − E (Secondary ES)\nQ: {u_a['total_queries']} vs {e_a['total_queries']}",
    ]

    for ax, title, d_ur, d_ue, thresh, abs_vals in panels:
        pts = [float(d_ur["diff_a_minus_b"]), float(d_ue["diff_a_minus_b"])]
        los = [float(d_ur["ci95"][0]), float(d_ue["ci95"][0])]
        his = [float(d_ur["ci95"][1]), float(d_ue["ci95"][1])]
        colors = [PALETTE["U"], PALETTE["E"]]

        ax.axvline(0.0, color="#333333", linestyle="--", lw=1.1, zorder=1)
        # Draw H1 threshold ONLY on the U-R row (y in [0.65, 1.35])
        ax.plot([thresh, thresh], [0.62, 1.38], color="#B22222", linestyle=":", lw=1.6, zorder=2)
        ax.text(thresh, 1.42, f"H1 gate ({thresh:+.0f})", ha="center", va="bottom", fontsize=7.6, color="#B22222", fontweight="bold")

        for y, pt, lo, hi, col in zip(y_pos, pts, los, his, colors):
            ax.errorbar(
                pt, y, xerr=[[pt - lo], [hi - pt]],
                fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, markersize=7, zorder=4
            )
            ax.text(pt, y - 0.25, f"{pt:+.2f} [{lo:+.2f}, {hi:+.2f}]", ha="center", va="top", fontsize=7.8, color="#1A1A1A", fontweight="bold")

        # Annotate absolute values cleanly at bottom-left (never collides with H1 gate label at top!)
        u_v, r_v, e_v = abs_vals
        ax.text(0.02, 0.06, f"Abs: U={u_v:.2f}, R={r_v:.2f}, E={e_v:.2f}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.7))

        xmin = min(los + [thresh - 1.5, -1.0])
        xmax = max(his + [1.5])
        pad = 0.14 * max(2.0, xmax - xmin)
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(-0.68, 1.72)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=8)
        ax.set_xlabel("Paired Difference (percentage points; two-sided 95% cluster-bootstrap CI)", fontsize=8.0)
        ax.grid(axis="x", linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels, fontsize=8.4, fontweight="bold")
    fig.suptitle("Primary Model (Qwen2.5-7B): Effect of Verification Budget Allocation on Offline Admission", fontsize=10.2, fontweight="bold", y=1.01 if mode != "dev7_dryrun" else 0.94)
    fig.tight_layout(rect=[0, 0, 1, 0.92 if mode == "dev7_dryrun" else 0.98])
    _stamp_dryrun(fig, mode)
    _save_fig(fig, fig_dir, "fig2_primary_contrasts")


def plot_fig3_decoupling_mechanism(report: Dict[str, Any], fig_dir: Path, mode: str) -> None:
    """Fig. 3: Four-panel mechanism & decoupling diagnostics on Primary Model (Qwen2.5-7B)."""
    md = report["models"]["qwen7b"]
    dv = md["decision_value_counterfactual"]
    mu = md["same_trace_masked_unanimous_cf"]
    ab = md["online_abstention_curves"]

    fig = plt.figure(figsize=(11.0, 8.0))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28)

    arms3 = ["B4_SQLDiff_RRProbe", "B4_SQLDiff_ES_RRProbe", "B4_SQLDiff_UnifiedVoI"]
    lbls3 = ["R\n(RRProbe)", "E\n(ES-RR)", "U\n(UnifiedVoI)"]
    cols3 = [PALETTE["R"], PALETTE["E"], PALETTE["U"]]

    # Panel A: Top-1 flip rate
    axA = fig.add_subplot(gs[0, 0])
    flips = [dv[a]["top1_flip_rate_pct"] for a in arms3]
    tot_q = [dv[a]["total_queries"] for a in arms3]
    fl_cnt = [dv[a]["top1_flips_total"] for a in arms3]
    bars = axA.bar(range(3), flips, color=cols3, width=0.55, edgecolor="#222222", lw=0.7)
    for i, (b, f, c, q) in enumerate(zip(bars, flips, fl_cnt, tot_q)):
        axA.text(b.get_x() + b.get_width() / 2, f + 0.8, f"{f:.1f}%\n({c}/{q})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axA.set_xticks(range(3))
    axA.set_xticklabels(lbls3, fontsize=8.4)
    axA.set_ylabel("Top-1 Signature Flip Rate (% of Queries)", fontsize=8.2)
    axA.set_ylim(0, max(flips + [10.0]) * 1.28)
    axA.set_title("A. Online Top-1 Decision Flips Along Trace", fontsize=9.2, fontweight="bold")
    axA.grid(axis="y", linestyle=":", alpha=0.4)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # Panel B: C50 roster swap vs B1 (swapped-out vs swapped-in error rate)
    axB = fig.add_subplot(gs[0, 1])
    x = np.arange(3)
    w = 0.34
    out_err = [dv[a]["c50_swapped_out_err_pct"] if dv[a]["c50_slots_swapped"] > 0 else 0.0 for a in arms3]
    in_err = [dv[a]["c50_swapped_in_err_pct"] if dv[a]["c50_slots_swapped"] > 0 else 0.0 for a in arms3]
    n_sw = [dv[a]["c50_slots_swapped"] for a in arms3]
    b1 = axB.bar(x - w / 2, out_err, width=w, color="#D55E00", label="Swapped-Out Err % (evicted from B1)", edgecolor="#222222", lw=0.6)
    b2 = axB.bar(x + w / 2, in_err, width=w, color="#009E73", label="Swapped-In Err % (newly admitted)", edgecolor="#222222", lw=0.6)
    for i, n in enumerate(n_sw):
        if n == 0:
            axB.text(i, 3.0, "NA (0 swaps)", ha="center", va="bottom", fontsize=7.6, color="#555555", fontweight="bold")
        else:
            axB.text(x[i] - w / 2, out_err[i] + 1.5, f"{out_err[i]:.1f}%", ha="center", va="bottom", fontsize=7.4)
            axB.text(x[i] + w / 2, in_err[i] + 1.5, f"{in_err[i]:.1f}%", ha="center", va="bottom", fontsize=7.4)
    axB.set_xticks(x)
    axB.set_xticklabels([f"{l}\n(swaps={n})" for l, n in zip(["R", "E", "U"], n_sw)], fontsize=8.2)
    axB.set_ylabel("Audit Error Rate in Swapped Slots (%)", fontsize=8.2)
    axB.set_ylim(0, max(out_err + in_err + [20.0]) * 1.24)
    axB.set_title("B. Deterministic C50 Roster Swap vs. Common B1", fontsize=9.2, fontweight="bold")
    axB.legend(fontsize=7.3, frameon=True, loc="upper right")
    axB.grid(axis="y", linestyle=":", alpha=0.4)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # Panel C: Same-trace masked-unanimous counterfactual (full - masked)
    axC = fig.add_subplot(gs[1, 0])
    arms4 = ["B4_SQLDiff_RRProbe", "B4_SQLDiff_ES_RRProbe", "B4_SQLDiff_UnifiedVoI", "B4_SQLDiff_BoundaryVoI_C50"]
    lbls4 = ["R", "E", "U", "Boundary"]
    x4 = np.arange(4)
    dc50 = [mu[a]["unanimous_effect_c50"] for a in arms4]
    daurc = [mu[a]["unanimous_effect_aurc"] for a in arms4]
    axC.axhline(0.0, color="#333333", lw=1.0, linestyle="--")
    axC.bar(x4 - w / 2, dc50, width=w, color=PALETTE["U"], label="ΔC50 (Full − Masked Unan.)", edgecolor="#222222", lw=0.6)
    axC.bar(x4 + w / 2, daurc, width=w, color=PALETTE["SC"], label="ΔAURC (Full − Masked Unan.)", edgecolor="#222222", lw=0.6)
    for i, (vc, va) in enumerate(zip(dc50, daurc)):
        off_c = -0.35 if vc < 0 else 0.25
        va_align = "top" if vc < 0 else "bottom"
        axC.text(x4[i] - w / 2, vc + off_c, f"{vc:+.2f}", ha="center", va=va_align, fontsize=7.2)
        off_a = -0.35 if va < 0 else 0.25
        va_align2 = "top" if va < 0 else "bottom"
        axC.text(x4[i] + w / 2, va + off_a, f"{va:+.2f}", ha="center", va=va_align2, fontsize=7.2)
    axC.set_xticks(x4)
    axC.set_xticklabels(lbls4, fontsize=8.4)
    axC.set_ylabel("Full − Masked-Unanimous (pts, <0 helps)", fontsize=8.0)
    ymin_c = min(dc50 + daurc + [-1.0]) * 1.32
    ymax_c = max(dc50 + daurc + [1.8]) * 1.55
    axC.set_ylim(ymin_c, ymax_c)
    axC.set_title("C. Same-Trace Replay: Masking Unanimous Updates", fontsize=9.2, fontweight="bold")
    axC.legend(fontsize=7.3, frameon=True, loc="upper right")
    axC.grid(axis="y", linestyle=":", alpha=0.4)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    # Panel D: Online abstention expected decision loss + bottom abstention strip
    sub_gs = gs[1, 1].subgridspec(2, 1, height_ratios=[3.0, 1.15], hspace=0.10)
    axD1 = fig.add_subplot(sub_gs[0])
    axD2 = fig.add_subplot(sub_gs[1], sharex=axD1)
    costs = [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]
    cost_keys = [f"c={c:.2f}" for c in costs]
    plot_arms = [
        ("B4_SQLDiff_NoProbe", "NoProbe", PALETTE["NP"], ":"),
        ("Ours_Online_SoftES", "S (SoftES)", PALETTE["S"], "-"),
        ("B4_SQLDiff_RRProbe", "R (RRProbe)", PALETTE["R"], "--"),
        ("B4_SQLDiff_ES_RRProbe", "E (ES-RR)", PALETTE["E"], "-."),
        ("B4_SQLDiff_UnifiedVoI", "U (Unified)", PALETTE["U"], "-"),
    ]
    for akey, albl, col, ls in plot_arms:
        if akey not in ab:
            continue
        losses = [ab[akey][ck]["expected_loss_pct"] for ck in cost_keys]
        absts = [ab[akey][ck]["abstain_rate_pct"] for ck in cost_keys]
        axD1.plot(costs, losses, marker="o", markersize=4.2, color=col, linestyle=ls, lw=1.6, label=albl)
        axD2.plot(costs, absts, marker="s", markersize=3.2, color=col, linestyle=ls, lw=1.2)
    axD1.set_ylabel("Exp. Loss (%)", fontsize=8.0)
    axD1.set_title("D. Online Abstention Loss & Rate Across Tested Costs", fontsize=9.2, fontweight="bold")
    axD1.legend(fontsize=6.9, ncol=2, frameon=True, loc="lower right")
    axD1.grid(linestyle=":", alpha=0.4)
    axD1.spines["top"].set_visible(False)
    axD1.spines["right"].set_visible(False)
    plt.setp(axD1.get_xticklabels(), visible=False)

    axD2.set_ylabel("Abst. (%)", fontsize=7.6)
    axD2.set_xlabel("Pre-Registered Abstention Cost c", fontsize=8.0)
    axD2.set_xticks(costs)
    axD2.set_xticklabels([f"{c:.2f}" for c in costs], fontsize=7.4)
    axD2.set_ylim(-5, 105)
    axD2.grid(linestyle=":", alpha=0.4)
    axD2.spines["top"].set_visible(False)
    axD2.spines["right"].set_visible(False)

    fig.suptitle("Primary Model (Qwen2.5-7B): Where Per-Task Selection and Corpus Admission Decouple", fontsize=10.4, fontweight="bold", y=0.985 if mode != "dev7_dryrun" else 0.945)
    fig.subplots_adjust(top=0.90 if mode != "dev7_dryrun" else 0.87)
    _stamp_dryrun(fig, mode)
    _save_fig(fig, fig_dir, "fig3_decoupling_mechanism")


def plot_fig4_boundary_and_cost(report: Dict[str, Any], fig_dir: Path, mode: str) -> None:
    """Fig. 4: Prefix budget curves, C25/C50/C75 boundary shift, and scheduler CPU cost."""
    md = report["models"]["qwen7b"]
    pref = md["common_query_prefix_curves"]
    bsh = md["boundary_shift_C25_C50_C75"]
    swall = md["scheduler_cpu_wall_s"]
    pexec = md["pool_sqlite_execs"]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    axA, axB, axC, axD = axes.ravel()

    # Sort prefix entries by steps
    sorted_pref = sorted(pref.values(), key=lambda x: x["steps"])
    curve_specs = [
        ("B4_SQLDiff_RRProbe", "R (RRProbe)", PALETTE["R"], "--", "o"),
        ("B4_SQLDiff_ES_RRProbe", "E (ES-RR)", PALETTE["E"], "-.", "s"),
        ("B4_SQLDiff_UnifiedVoI", "U (UnifiedVoI)", PALETTE["U"], "-", "^"),
        ("B4_SQLDiff_BoundaryVoI_C50", "BoundaryVoI (C50)", PALETTE["B"], "-", "D"),
    ]

    for akey, albl, col, ls, mk in curve_specs:
        # Deduplicate points where trajectory already exhausted (keep first occurrence of actual_avgQ)
        seen_x = set()
        xs, y_c50, y_aurc = [], [], []
        for entry in sorted_pref:
            if akey not in entry:
                continue
            xq = round(float(entry[akey]["actual_avgQ"]), 4)
            if xq in seen_x:
                continue
            seen_x.add(xq)
            xs.append(xq)
            y_c50.append(float(entry[akey]["Glob50"]))
            y_aurc.append(float(entry[akey]["AURC"]))
        axA.plot(xs, y_c50, color=col, linestyle=ls, marker=mk, markersize=5.5, lw=1.8, label=albl)
        axB.plot(xs, y_aurc, color=col, linestyle=ls, marker=mk, markersize=5.5, lw=1.8, label=albl)

    axA.set_title("A. C50 at Tested Query Prefixes (No Extrapolation)", fontsize=9.2, fontweight="bold")
    axA.set_xlabel("Actual Queries / Task", fontsize=8.2)
    axA.set_ylabel("C50 Contamination (%, lower better)", fontsize=8.2)
    axA.legend(fontsize=7.6, frameon=True)
    axA.grid(linestyle=":", alpha=0.4)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    axB.set_title("B. AURC at Tested Query Prefixes (No Extrapolation)", fontsize=9.2, fontweight="bold")
    axB.set_xlabel("Actual Queries / Task", fontsize=8.2)
    axB.set_ylabel("AURC Risk (%, lower better)", fontsize=8.2)
    axB.legend(fontsize=7.6, frameon=True)
    axB.grid(linestyle=":", alpha=0.4)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # Panel C: C25 / C50 / C75 boundary shift
    tags = ["C25", "C50", "C75"]
    x3 = np.arange(3)
    b_pols = [
        ("BoundaryVoI", "BoundaryVoI (target-specific)", PALETTE["B"]),
        ("UnifiedVoI", "U (UnifiedVoI)", PALETTE["U"]),
        ("ES_RRProbe", "E (ES-RRProbe)", PALETTE["E"]),
        ("RRProbe", "R (RRProbe)", PALETTE["R"]),
        ("SlotCountProbe", "SlotCountProbe", PALETTE["SC"]),
    ]
    bw = 0.155
    for idx, (k, lbl, col) in enumerate(b_pols):
        vals = [float(bsh[t][k]) for t in tags]
        axC.bar(x3 + (idx - 2) * bw, vals, width=bw, color=col, label=lbl, edgecolor="#222222", lw=0.5)
    axC.set_xticks(x3)
    axC.set_xticklabels([f"{t}\n(qids={bsh[t]['queried_qids_count']})" for t in tags], fontsize=8.2)
    axC.set_ylabel("Target-Cutoff Contamination (%)", fontsize=8.2)
    c_vals_all = [float(bsh[t][k]) for t in tags for k, _, _ in b_pols]
    axC.set_ylim(0, max(c_vals_all + [10.0]) * 1.28)
    axC.set_title("C. Admission Contamination Across C25 / C50 / C75 Cutoffs", fontsize=9.2, fontweight="bold")
    axC.legend(fontsize=7.0, ncol=2, frameon=True, loc="upper left")
    axC.grid(axis="y", linestyle=":", alpha=0.4)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    # Panel D: Scheduler CPU wall-time + pool SQLite execs
    d_arms = [
        ("Ours_Online_SoftES", "S\nSoftES", PALETTE["S"], "sqldiff_dom"),
        ("B4_SQLDiff_RRProbe", "R\nRRProbe", PALETTE["R"], "sqldiff_dom"),
        ("B4_SQLDiff_ES_RRProbe", "E\nES-RR", PALETTE["E"], "sqldiff_dom"),
        ("B4_SQLDiff_UnifiedVoI", "U\nUnified", PALETTE["U"], "sqldiff_dom"),
        ("B4_SQLDiff_BoundaryVoI_C50", "Bound.\n(C50)", PALETTE["B"], "sqldiff_dom"),
        ("B3p_DomFix_UnifiedVoI", "B3+\nUnified", PALETTE["SC"], "dom_fixed"),
        ("DDLOnly_UnifiedVoI", "DDL\nUnified", PALETTE["NP"], "sqldiff_ddl"),
    ]
    ws = [float(swall.get(k, 0.0)) for k, _, _, _ in d_arms]
    cols_d = [c for _, _, c, _ in d_arms]
    lbls_d = [l for _, l, _, _ in d_arms]
    bars_d = axD.bar(range(len(d_arms)), ws, color=cols_d, width=0.6, edgecolor="#222222", lw=0.6)
    for b, wv, (_, _, _, pk) in zip(bars_d, ws, d_arms):
        pe = pexec.get(pk, 0)
        axD.text(b.get_x() + b.get_width() / 2, wv + max(ws + [0.5]) * 0.025,
                 f"{wv:.2f}s\n({pe:,})",
                 ha="center", va="bottom", fontsize=6.7)
    axD.set_xticks(range(len(d_arms)))
    axD.set_xticklabels(lbls_d, fontsize=7.8)
    axD.set_ylabel("Scheduler CPU Wall-Clock Time (s)", fontsize=8.2)
    axD.set_ylim(0, max(ws + [1.0]) * 1.32)
    axD.set_title("D. Scheduler Wall-Clock Cost (Pool SQLite Execs in Parens)", fontsize=9.2, fontweight="bold")
    axD.grid(axis="y", linestyle=":", alpha=0.4)
    axD.spines["top"].set_visible(False)
    axD.spines["right"].set_visible(False)

    fig.suptitle("Primary Model (Qwen2.5-7B): Query Prefix Trajectories, Admission Cutoffs, and CPU Cost", fontsize=10.4, fontweight="bold", y=0.985 if mode != "dev7_dryrun" else 0.945)
    fig.tight_layout(rect=[0, 0, 1, 0.93 if mode == "dev7_dryrun" else 0.97])
    _stamp_dryrun(fig, mode)
    _save_fig(fig, fig_dir, "fig4_boundary_and_cost")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Paper 2 LaTeX tables, figures, and branch verdict.")
    ap.add_argument("--report", required=True, help="Path to eval24_confirmatory_report.json")
    ap.add_argument("--out-dir", default=".", help="Base Paper 2 LaTeX directory")
    ap.add_argument("--mode", choices=["dev7_dryrun", "eval24_confirmatory"], required=True)
    args = ap.parse_args()

    report_path = Path(args.report).resolve()
    if not report_path.exists():
        raise FileNotFoundError(f"Report not found: {report_path}")
    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    if args.mode == "eval24_confirmatory":
        if report.get("mode") != "eval24":
            raise RuntimeError(f"REFUSED: --mode eval24_confirmatory requires report['mode']=='eval24', got {report.get('mode')!r}")
        retired_flag = report_path.parent / "EVAL24_RETIRED.flag"
        if not retired_flag.exists():
            raise RuntimeError(f"REFUSED: Missing permanent retirement flag {retired_flag}")
        target_root = Path(args.out_dir).resolve()
    else:
        target_root = Path(args.out_dir).resolve() / "dryrun_dev7"

    table_dir = target_root / "tables"
    fig_dir = target_root / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    verdict = compute_branch_verdict(report)
    verdict_path = target_root / "branch_verdict_summary.json"
    verdict_path.write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    # Tables
    commit_path = report_path.parent / "committed_trajectories_and_rosters.json"
    commit_obj = json.loads(commit_path.read_text(encoding="utf-8")) if commit_path.exists() else None
    write_t1(report, table_dir, args.mode)
    write_t2(report, verdict, table_dir, args.mode)
    write_t3(report, verdict, table_dir, args.mode)
    write_t4(report, table_dir, args.mode)
    write_a1(report, table_dir, args.mode)
    write_a2(report, table_dir, args.mode)
    write_a3(report, table_dir, args.mode)
    write_t5_and_a4(report, commit_obj, table_dir, args.mode)

    # Figures
    plot_fig1_two_decisions(fig_dir, args.mode)
    plot_fig2_primary_contrasts(report, verdict, fig_dir, args.mode)
    plot_fig3_decoupling_mechanism(report, fig_dir, args.mode)
    plot_fig4_boundary_and_cost(report, fig_dir, args.mode)

    print(f"[OK] mode={args.mode}")
    print(f"     branch={verdict['branch']} | {verdict['branch_label']}")
    print(f"     H1 recomputed={verdict['h1_recomputed_pass']} (reported={verdict['h1_reported_pass']})")
    print(f"     H3 recomputed={verdict['h3_decoupling']['recomputed_full_fixed_pass']} (reported={verdict['h3_decoupling']['reported_full_fixed_pass']})")
    print(f"     Tables written -> {table_dir}")
    print(f"     Figures written -> {fig_dir}")
    print(f"     Verdict summary -> {verdict_path}")


if __name__ == "__main__":
    main()
