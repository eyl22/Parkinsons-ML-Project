
#!/usr/bin/env python3
"""
STEP 8: Reporting / transparency pack for the PD genetic subtype project.

Purpose
-------
Turn the current analysis outputs into a submission-grade reporting bundle that
is easier to defend during manuscript review.

This step is intentionally downstream of discovery / validation. It does not
change subtype labels or scientific results. Instead, it summarizes:
- analytic cohort construction
- exact denominators for each major analysis
- variable-level missingness
- multiplicity handling (with a concrete p-value registry + BH/FDR columns)
- reporting appendices mapped to TRIPOD+AI, STREGA, and PROBAST+AI
- a manifest tying each result family to its source files

Outputs
-------
By default, writes to ./step8_reporting_outputs

Main files
----------
- discovery_analytic_flow.csv
- external_analytic_flow.csv
- discovery_analytic_flow.png
- external_analytic_flow.png
- discovery_variable_missingness.csv
- external_variable_missingness.csv
- analysis_denominators.csv
- multiplicity_plan.csv
- multiplicity_registry.csv
- reporting_manifest.csv
- tripod_ai_mapping.csv
- strega_mapping.csv
- probast_ai_self_audit.csv
- reporting_summary.txt

Notes
-----
1) Because a formal inclusion/exclusion screening file was not available, the
   flow diagram is framed as analytic cohort construction rather than protocol
   screening.
2) Denominator logic mirrors the frozen Step 4 code as closely as possible for:
   PD-only restriction, OFF-preferred longitudinal row selection, minimum
   follow-up, annual slope cohort, mixed model cohort, and predictive models.
"""

from __future__ import annotations

import argparse
import ast
import math
import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MIN_FOLLOWUP_YEARS = 1.5
ANCESTRY_PC_PREFIX = "Genetic_PRS_PC"
PREDICTION_PC_COUNT = 3


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def as_int_patno(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    return out.astype("Int64")


def read_csv_optional(path: Path, **kwargs) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return pd.read_csv(path, low_memory=False, **kwargs)


def read_text_optional(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def parse_any_date(series: pd.Series) -> pd.Series:
    s = series.astype(str).replace({"": np.nan, "nan": np.nan, "NaT": np.nan, "None": np.nan})
    out = pd.to_datetime(s, errors="coerce")
    return out


def normalize_patno(df: pd.DataFrame, candidates: Iterable[str] = ("PATNO", "Patient_ID", "IID", "ID")) -> pd.DataFrame:
    out = df.copy()
    found = None
    for c in candidates:
        if c in out.columns:
            found = c
            break
    if found is None:
        raise ValueError("No patient identifier column found.")
    if found != "PATNO":
        out = out.rename(columns={found: "PATNO"})
    out["PATNO"] = as_int_patno(out["PATNO"])
    out = out.dropna(subset=["PATNO"]).copy()
    out["PATNO"] = out["PATNO"].astype(int)
    return out


def get_pc_cols(df: pd.DataFrame) -> list[str]:
    pc_cols = [c for c in df.columns if c.startswith(ANCESTRY_PC_PREFIX)]
    def _pc_key(x: str) -> int:
        suffix = x.replace(ANCESTRY_PC_PREFIX, "")
        return int(suffix) if suffix.isdigit() else 999
    return sorted(pc_cols, key=_pc_key)


def safe_jsonish(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def bh_fdr(p_values: pd.Series | list[float] | np.ndarray) -> pd.Series:
    p = pd.to_numeric(pd.Series(p_values), errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)
    mask = p.notna()
    if not mask.any():
        return out
    valid = p.loc[mask].astype(float)
    order = np.argsort(valid.values)
    ranked = valid.values[order]
    n = len(ranked)
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        adj[i] = prev
    adj = np.clip(adj, 0.0, 1.0)
    out.loc[valid.index[order]] = adj
    return out


# ---------------------------------------------------------------------
# Step 4-style cohort helpers
# ---------------------------------------------------------------------
def get_best_visit_date_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["EXAMDT_PARSED", "EXAMDT", "INFODT_PARSED", "INFODT"]:
        if c in df.columns:
            return c
    return None


def build_exam_state(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ExamState"] = pd.Series(pd.NA, index=out.index, dtype="object")

    if "PDSTATE" in out.columns:
        pdstate = out["PDSTATE"].astype(str).str.upper()
        out.loc[pdstate == "OFF", "ExamState"] = "OFF"
        out.loc[pdstate == "ON", "ExamState"] = "ON"

    if "OFFEXAM" in out.columns:
        off = pd.to_numeric(out["OFFEXAM"], errors="coerce")
        out.loc[out["ExamState"].isna() & (off == 1), "ExamState"] = "OFF"

    if "ONEXAM" in out.columns:
        on = pd.to_numeric(out["ONEXAM"], errors="coerce")
        out.loc[out["ExamState"].isna() & (on == 1), "ExamState"] = "ON"

    return out


def choose_best_updrs3_visit_row(df: pd.DataFrame) -> pd.DataFrame:
    temp = build_exam_state(df.copy())

    if "NP3TOT" in temp.columns:
        temp["NP3TOT"] = pd.to_numeric(temp["NP3TOT"], errors="coerce")

    for c in ["OFFEXAM", "ONEXAM", "PDMEDYN"]:
        if c in temp.columns:
            temp[c] = pd.to_numeric(temp[c], errors="coerce")

    for c in ["EXAMDT", "INFODT", "EXAMDT_PARSED", "INFODT_PARSED"]:
        if c in temp.columns:
            temp[c] = parse_any_date(temp[c])

    temp["prefer_off"] = 0
    temp.loc[temp["ExamState"] == "OFF", "prefer_off"] = 2
    temp.loc[temp["ExamState"].isna(), "prefer_off"] = 1
    temp["has_np3tot"] = temp["NP3TOT"].notna().astype(int)

    date_col = get_best_visit_date_col(temp)
    temp["has_date"] = temp[date_col].notna().astype(int) if date_col else 0

    sort_cols = ["PATNO", "EVENT_ID", "prefer_off", "has_np3tot", "has_date"]
    ascending = [True, True, False, False, False]
    if date_col is not None:
        sort_cols.append(date_col)
        ascending.append(True)

    temp = temp.sort_values(sort_cols, ascending=ascending)
    temp = temp.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first").copy()
    return temp.drop(columns=["prefer_off", "has_np3tot", "has_date"])


def add_longitudinal_time(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    date_col = get_best_visit_date_col(temp)
    if date_col is None:
        raise ValueError("No usable date column found for longitudinal time.")
    temp[date_col] = parse_any_date(temp[date_col])
    temp["visit_dt"] = temp[date_col]
    temp = temp.dropna(subset=["visit_dt"]).copy()
    first_dt = temp.groupby("PATNO")["visit_dt"].transform("min")
    temp["time_years"] = (temp["visit_dt"] - first_dt).dt.days / 365.25
    return temp


def require_followup(df: pd.DataFrame, min_followup_years: float = MIN_FOLLOWUP_YEARS) -> pd.DataFrame:
    follow = df.groupby("PATNO")["time_years"].agg(["count", "max"]).reset_index()
    good_ids = follow.loc[(follow["count"] >= 2) & (follow["max"] >= min_followup_years), "PATNO"]
    return df[df["PATNO"].isin(good_ids)].copy()


def patient_slopes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for patno, g in df.dropna(subset=["NP3TOT", "time_years"]).groupby("PATNO"):
        g = g.sort_values("time_years")
        if g.shape[0] < 2:
            continue
        x = g["time_years"].to_numpy(dtype=float)
        y = pd.to_numeric(g["NP3TOT"], errors="coerce").to_numpy(dtype=float)
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        coef = np.polyfit(x, y, deg=1)[0]
        rows.append({
            "PATNO": int(patno),
            "annual_slope": float(coef),
            "n_visits": int(g.shape[0]),
            "max_followup_years": float(g["time_years"].max()),
        })
    return pd.DataFrame(rows)


def choose_duration_col(df: pd.DataFrame) -> Optional[str]:
    if "Disease_Duration_Years" in df.columns:
        return "Disease_Duration_Years"
    if "Symptom_Duration_Years" in df.columns:
        return "Symptom_Duration_Years"
    return None


def prediction_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in ["Age_BL", "Sex"]:
        if c in df.columns:
            cols.append(c)
    duration_col = choose_duration_col(df)
    if duration_col is not None:
        cols.append(duration_col)
    for c in [
        "UPDRS3_BL", "MoCA_BL", "LEDD_BL", "SCOPA_AUT_BL", "Epworth_BL", "RBD_BL", "GDS_BL",
        "UPSIT_BL", "FreezingPastWeek_BL", "FallsPastWeek_BL", "FreezingPast12M_BL", "FallsPast12M_BL"
    ]:
        if c in df.columns:
            cols.append(c)
    cols += get_pc_cols(df)[:PREDICTION_PC_COUNT]
    return list(dict.fromkeys(cols))


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------
def draw_flow_png(flow_df: pd.DataFrame, title: str, out_path: Path) -> None:
    flow_df = flow_df.sort_values("stage_order").reset_index(drop=True)
    n = len(flow_df)
    fig_h = max(3.5, 1.25 * n)
    fig, ax = plt.subplots(figsize=(11, fig_h))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n * 1.4 + 0.6)
    ax.axis("off")

    y_positions = list(reversed([0.9 + i * 1.4 for i in range(n)]))
    box_x = 1.0
    box_w = 8.0
    box_h = 0.9

    for i, (_, row) in enumerate(flow_df.iterrows()):
        y = y_positions[i]
        rect = plt.Rectangle((box_x, y), box_w, box_h, fill=False, linewidth=1.6)
        ax.add_patch(rect)
        label = f"{row['stage_label']}\nN = {int(row['n_patients'])}"
        if str(row.get("notes", "")).strip():
            label += f"\n{row['notes']}"
        ax.text(box_x + 0.2, y + box_h / 2, label, va="center", ha="left", fontsize=10)
        if i < n - 1:
            y_next = y_positions[i + 1]
            ax.annotate(
                "",
                xy=(box_x + box_w / 2, y_next + box_h),
                xytext=(box_x + box_w / 2, y),
                arrowprops=dict(arrowstyle="->", lw=1.5),
            )

    ax.set_title(title, fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# Core builders
# ---------------------------------------------------------------------
def build_discovery_flow_and_subsets(
    step2_final: pd.DataFrame,
    step2_long: pd.DataFrame,
    subtype_df: pd.DataFrame,
    status_df: Optional[pd.DataFrame],
    ancestry_group_df: Optional[pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    pd_ids: Optional[set[int]] = None
    if status_df is not None and "COHORT_DEFINITION" in status_df.columns:
        status_df = normalize_patno(status_df)
        pd_ids = set(
            status_df.loc[status_df["COHORT_DEFINITION"] == "Parkinson's Disease", "PATNO"]
            .astype(int)
            .tolist()
        )

    step2_final = normalize_patno(step2_final)
    step2_long = normalize_patno(step2_long)
    subtype_df = normalize_patno(subtype_df)

    if "Subtype" not in subtype_df.columns:
        raise ValueError("Subtype column missing from subtype file.")
    if "High_Confidence" not in subtype_df.columns:
        subtype_df["High_Confidence"] = np.nan

    discovery_all = subtype_df.copy()
    if pd_ids is not None:
        discovery_all = discovery_all[discovery_all["PATNO"].isin(pd_ids)].copy()

    final_merged = step2_final.merge(subtype_df, on="PATNO", how="inner", suffixes=("", "_sub"))
    long_merged = step2_long.merge(subtype_df, on="PATNO", how="inner", suffixes=("", "_sub"))

    if pd_ids is not None:
        final_merged = final_merged[final_merged["PATNO"].isin(pd_ids)].copy()
        long_merged = long_merged[long_merged["PATNO"].isin(pd_ids)].copy()

    long_best = choose_best_updrs3_visit_row(long_merged)
    long_best = add_longitudinal_time(long_best)
    long_best = require_followup(long_best)

    groups = None
    main_group_ids: set[int] = set()
    main_group_label = None
    if ancestry_group_df is not None and not ancestry_group_df.empty:
        groups = normalize_patno(ancestry_group_df)
        if "PC_DEFINED_ANCESTRY_GROUP" in groups.columns:
            vc = groups["PC_DEFINED_ANCESTRY_GROUP"].value_counts()
            if len(vc) > 0:
                main_group_label = vc.idxmax()
                main_group_ids = set(groups.loc[groups["PC_DEFINED_ANCESTRY_GROUP"] == main_group_label, "PATNO"].astype(int).tolist())

    def _subset_frames(mask_patnos: set[int]) -> dict[str, pd.DataFrame]:
        return {
            "subtype": discovery_all[discovery_all["PATNO"].isin(mask_patnos)].copy(),
            "final": final_merged[final_merged["PATNO"].isin(mask_patnos)].copy(),
            "long": long_best[long_best["PATNO"].isin(mask_patnos)].copy(),
        }

    all_ids = set(final_merged["PATNO"].astype(int).tolist())
    highconf_ids = set(final_merged.loc[pd.to_numeric(final_merged["High_Confidence"], errors="coerce") == 1, "PATNO"].astype(int).tolist())
    all_main_ids = all_ids & main_group_ids if main_group_ids else set()
    highconf_main_ids = highconf_ids & main_group_ids if main_group_ids else set()

    subsets = {
        "all_patients": _subset_frames(all_ids),
        "high_confidence_only": _subset_frames(highconf_ids),
    }
    if main_group_ids:
        subsets["all_patients_main_ancestry_group"] = _subset_frames(all_main_ids)
        subsets["high_confidence_only_main_ancestry_group"] = _subset_frames(highconf_main_ids)

    flow_rows = []

    if pd_ids is not None:
        flow_rows.append({
            "cohort": "discovery_main",
            "stage_order": 1,
            "stage_label": "PD-only discovery patients after Participant_Status restriction",
            "n_patients": len(all_ids),
            "notes": "Analytic cohort construction; not protocol screening",
        })
    else:
        flow_rows.append({
            "cohort": "discovery_main",
            "stage_order": 1,
            "stage_label": "Subtype-labeled discovery patients",
            "n_patients": int(subtype_df["PATNO"].nunique()),
            "notes": "No external PD-only restriction available",
        })

    flow_rows.extend([
        {
            "cohort": "discovery_main",
            "stage_order": 2,
            "stage_label": "With merged Step 2 baseline/final dataset",
            "n_patients": int(final_merged["PATNO"].nunique()),
            "notes": "Subtype labels + Step 2 clinical utility dataset",
        },
        {
            "cohort": "discovery_main",
            "stage_order": 3,
            "stage_label": "With baseline UPDRS III available",
            "n_patients": int(final_merged.loc[final_merged["UPDRS3_BL"].notna(), "PATNO"].nunique()),
            "notes": "Unadjusted baseline motor availability",
        },
        {
            "cohort": "discovery_main",
            "stage_order": 4,
            "stage_label": "With baseline and Year 2 motor outcome available",
            "n_patients": int(final_merged.loc[final_merged["Delta_UPDRS3"].notna(), "PATNO"].nunique()),
            "notes": "Year-2 delta / Fast_Progressor_Y2 candidate cohort",
        },
        {
            "cohort": "discovery_main",
            "stage_order": 5,
            "stage_label": "With longitudinal follow-up meeting Step 4 rule",
            "n_patients": int(long_best["PATNO"].nunique()),
            "notes": f">=2 visits and >= {MIN_FOLLOWUP_YEARS:.1f} years follow-up",
        },
        {
            "cohort": "discovery_main",
            "stage_order": 6,
            "stage_label": "High-confidence subtype sensitivity subset",
            "n_patients": int(len(highconf_ids)),
            "notes": "GMM-based high-confidence labels only",
        },
    ])

    if main_group_ids:
        flow_rows.extend([
            {
                "cohort": "discovery_main",
                "stage_order": 7,
                "stage_label": "Main ancestry-like subgroup",
                "n_patients": int(len(all_main_ids)),
                "notes": f"PC-defined group label {main_group_label}",
            },
            {
                "cohort": "discovery_main",
                "stage_order": 8,
                "stage_label": "High-confidence main ancestry subgroup",
                "n_patients": int(len(highconf_main_ids)),
                "notes": f"Intersection of high-confidence and ancestry group {main_group_label}",
            },
        ])

    flow_df = pd.DataFrame(flow_rows)
    return flow_df, subsets


def build_external_flow(
    external_projected_subtypes: Optional[pd.DataFrame],
    external_projected_with_clinical: Optional[pd.DataFrame],
) -> pd.DataFrame:
    rows = []
    if external_projected_subtypes is not None:
        ext_proj = normalize_patno(external_projected_subtypes)
        rows.append({
            "cohort": "external_validation",
            "stage_order": 1,
            "stage_label": "Projected external patients in locked subtype space",
            "n_patients": int(ext_proj["PATNO"].nunique()),
            "notes": "Primary locked projection cohort",
        })
    if external_projected_with_clinical is not None:
        ext_clin = normalize_patno(external_projected_with_clinical)
        rows.append({
            "cohort": "external_validation",
            "stage_order": 2,
            "stage_label": "Restricted external idiopathic PD clinical subset",
            "n_patients": int(ext_clin["PATNO"].nunique()),
            "notes": "Projected patients with merged external clinical data",
        })
        for stage_order, col, label in [
            (3, "Age_Approx", "With external demographics/age available"),
            (4, "External_UPDRS3_Total", "With external motor score available"),
            (5, "External_MoCA_Total", "With external cognitive score available"),
            (6, "External_Schwab_ADL", "With external ADL score available"),
        ]:
            if col in ext_clin.columns:
                rows.append({
                    "cohort": "external_validation",
                    "stage_order": stage_order,
                    "stage_label": label,
                    "n_patients": int(ext_clin.loc[ext_clin[col].notna(), "PATNO"].nunique()),
                    "notes": "",
                })
    return pd.DataFrame(rows)


def build_missingness_table(df: pd.DataFrame, key_vars: list[str], cohort_name: str) -> pd.DataFrame:
    rows = []
    n = int(df["PATNO"].nunique()) if "PATNO" in df.columns else int(df.shape[0])
    for col in key_vars:
        if col not in df.columns:
            rows.append({
                "cohort": cohort_name,
                "variable": col,
                "n_total": n,
                "n_nonmissing": 0,
                "n_missing": n,
                "pct_missing": 100.0,
                "dtype": "missing_column",
            })
            continue
        nonmissing = int(df[col].notna().sum())
        rows.append({
            "cohort": cohort_name,
            "variable": col,
            "n_total": n,
            "n_nonmissing": nonmissing,
            "n_missing": n - nonmissing,
            "pct_missing": 100.0 * (n - nonmissing) / n if n > 0 else np.nan,
            "dtype": str(df[col].dtype),
        })
    return pd.DataFrame(rows).sort_values(["pct_missing", "variable"], ascending=[False, True])


def denominator_row(
    analysis_set: str,
    analysis_name: str,
    subset_df: pd.DataFrame,
    required_cols: list[str],
    starting_n: int,
    notes: str,
    source_family: str,
) -> dict:
    needed = [c for c in required_cols if c in subset_df.columns]
    eligible_n = int(subset_df.dropna(subset=needed)["PATNO"].nunique()) if "PATNO" in subset_df.columns else int(subset_df.dropna(subset=needed).shape[0])
    return {
        "analysis_set": analysis_set,
        "analysis_name": analysis_name,
        "source_family": source_family,
        "starting_n": int(starting_n),
        "eligible_n": eligible_n,
        "excluded_n": int(starting_n - eligible_n),
        "required_fields": ",".join(needed),
        "notes": notes,
    }


def build_analysis_denominators(
    subsets: dict[str, dict[str, pd.DataFrame]],
    prediction_overview: Optional[pd.DataFrame],
) -> pd.DataFrame:
    rows = []

    for set_name, frames in subsets.items():
        final_df = frames["final"].copy()
        long_df = frames["long"].copy()

        start_baseline = int(final_df["PATNO"].nunique())
        start_longitudinal = int(long_df["PATNO"].nunique())

        pc_cols = get_pc_cols(final_df)[:3]
        base_covars = ["Subtype", "Age_BL", "Sex"]
        dur = choose_duration_col(final_df)
        if dur is not None:
            base_covars.append(dur)
        if "LEDD_BL" in final_df.columns:
            base_covars.append("LEDD_BL")
        base_covars += pc_cols

        rows.append(denominator_row(
            set_name, "baseline_updrs3_adjusted", final_df,
            ["UPDRS3_BL"] + base_covars,
            start_baseline,
            "Adjusted baseline motor model denominator",
            "step4_baseline",
        ))

        for outcome in [
            "MoCA_BL", "SCOPA_AUT_BL", "Epworth_BL", "RBD_BL", "GDS_BL", "UPSIT_BL",
            "FreezingPastWeek_BL", "FallsPastWeek_BL", "FreezingPast12M_BL", "FallsPast12M_BL",
        ]:
            if outcome in final_df.columns:
                rows.append(denominator_row(
                    set_name, f"baseline_{outcome}_adjusted", final_df,
                    [outcome] + base_covars,
                    start_baseline,
                    "Adjusted baseline non-motor denominator",
                    "step4_baseline",
                ))

        rows.append(denominator_row(
            set_name, "year2_delta_adjusted", final_df,
            ["Delta_UPDRS3"] + base_covars,
            start_baseline,
            "Adjusted Year 2 motor-change model denominator",
            "step4_year2",
        ))

        rows.append(denominator_row(
            set_name, "fast_progressor_y2_adjusted", final_df,
            ["Fast_Progressor_Y2"] + base_covars,
            start_baseline,
            "Adjusted Year 2 rapid-progressor model denominator",
            "step4_year2",
        ))

        slopes_df = patient_slopes(long_df)
        merge_cols = ["PATNO", "Subtype", "Age_BL", "Sex"]
        if dur is not None:
            merge_cols.append(dur)
        if "LEDD_BL" in final_df.columns:
            merge_cols.append("LEDD_BL")
        merge_cols += pc_cols
        merge_cols = [c for c in merge_cols if c in final_df.columns]
        slopes_df = slopes_df.merge(final_df[merge_cols].drop_duplicates("PATNO"), on="PATNO", how="left")

        slope_required = ["annual_slope", "Subtype", "Age_BL", "Sex"]
        if dur is not None and dur in slopes_df.columns:
            slope_required.append(dur)
        if "LEDD_BL" in slopes_df.columns:
            slope_required.append("LEDD_BL")
        slope_required += [c for c in pc_cols if c in slopes_df.columns]

        rows.append(denominator_row(
            set_name, "annual_slope_adjusted", slopes_df,
            slope_required,
            start_longitudinal,
            "Per-patient annual slope cohort after longitudinal follow-up rule",
            "step4_longitudinal",
        ))

        if not slopes_df.empty:
            slopes_df["rapid_progressor_slope"] = (pd.to_numeric(slopes_df["annual_slope"], errors="coerce") >= 3.0).astype(float)
            rows.append(denominator_row(
                set_name, "rapid_progressor_slope_adjusted", slopes_df,
                ["rapid_progressor_slope"] + [c for c in slope_required if c != "annual_slope"],
                start_longitudinal,
                "Binary slope-based rapid-progressor denominator",
                "step4_longitudinal",
            ))

        # Mixed model denominator: row-level + patient-level
        mixed_cols = ["PATNO", "NP3TOT", "time_years", "Subtype", "Age_BL", "Sex"]
        if dur is not None:
            mixed_cols.append(dur)
        if "LEDD_BL" in final_df.columns:
            mixed_cols.append("LEDD_BL")
        mixed_cols += pc_cols

        baseline_covars = [c for c in ["PATNO", "Age_BL", "Sex"] if c in final_df.columns]
        if dur is not None:
            baseline_covars.append(dur)
        if "LEDD_BL" in final_df.columns:
            baseline_covars.append("LEDD_BL")
        baseline_covars += pc_cols

        mixed_df = long_df.merge(final_df[baseline_covars].drop_duplicates("PATNO"), on="PATNO", how="left")
        mixed_df = mixed_df[[c for c in mixed_cols if c in mixed_df.columns]].copy()
        mixed_df = mixed_df.dropna(subset=[c for c in mixed_cols if c in mixed_df.columns]).copy()
        if not mixed_df.empty:
            visit_counts = mixed_df.groupby("PATNO").size()
            good_ids = visit_counts[visit_counts >= 2].index
            mixed_df = mixed_df[mixed_df["PATNO"].isin(good_ids)].copy()
        rows.append({
            "analysis_set": set_name,
            "analysis_name": "mixed_model_time_by_subtype_with_pcs",
            "source_family": "step4_mixed_model",
            "starting_n": start_longitudinal,
            "eligible_n": int(mixed_df["PATNO"].nunique()) if not mixed_df.empty else 0,
            "excluded_n": int(start_longitudinal - (mixed_df["PATNO"].nunique() if not mixed_df.empty else 0)),
            "required_fields": ",".join([c for c in mixed_cols if c in mixed_df.columns]),
            "notes": f"Mixed-model row count={int(mixed_df.shape[0]) if not mixed_df.empty else 0}",
        })

    # Prediction denominators are best taken from the saved frozen-output overview
    if prediction_overview is not None and not prediction_overview.empty:
        for _, row in prediction_overview.iterrows():
            rows.append({
                "analysis_set": str(row.get("analysis_set", row.get("analysis_set", "unknown"))),
                "analysis_name": f"prediction::{row['analysis']}",
                "source_family": "step4_incremental_prediction",
                "starting_n": int(row["n_patients"]),
                "eligible_n": int(row["n_patients"]),
                "excluded_n": 0,
                "required_fields": safe_jsonish(row.get("baseline_features", "")),
                "notes": f"Frozen prediction output denominator; comparison={row.get('comparison_model', '')}",
            })

    return pd.DataFrame(rows)


def build_multiplicity_plan() -> pd.DataFrame:
    rows = [
        {
            "family_name": "Discovery baseline phenotype comparisons",
            "analysis_scope": "All baseline motor and non-motor subtype comparisons within one analysis set",
            "procedure": "Benjamini-Hochberg FDR",
            "recommended_alpha_or_q": "q <= 0.05 (primary tables) or q <= 0.10 (sensitivity)",
            "unit_of_adjustment": "Outcome-level omnibus subtype tests",
            "notes": "Apply separately for all_patients and sensitivity sets",
        },
        {
            "family_name": "Discovery longitudinal progression comparisons",
            "analysis_scope": "Year-2 delta, rapid-progressor-Y2, annual slope, rapid-progressor-slope, mixed-model interaction",
            "procedure": "Benjamini-Hochberg FDR",
            "recommended_alpha_or_q": "q <= 0.05",
            "unit_of_adjustment": "Outcome-level omnibus subtype tests",
            "notes": "Prediction metrics should not be mixed into this family",
        },
        {
            "family_name": "Ancestry diagnostic / sensitivity tests",
            "analysis_scope": "PC-by-subtype tests and no-PC vs with-PC comparison tables",
            "procedure": "Benjamini-Hochberg FDR",
            "recommended_alpha_or_q": "q <= 0.10",
            "unit_of_adjustment": "PC-level or analysis-level p-values",
            "notes": "Sensitivity family; interpret effect sizes and stability alongside p-values",
        },
        {
            "family_name": "External validation clinical replication",
            "analysis_scope": "External baseline continuous and categorical subtype tests",
            "procedure": "Benjamini-Hochberg FDR",
            "recommended_alpha_or_q": "q <= 0.10",
            "unit_of_adjustment": "External outcome-level omnibus tests",
            "notes": "Keep projection/alignment diagnostics outside the inferential family",
        },
        {
            "family_name": "Incremental predictive value",
            "analysis_scope": "Primary and secondary prediction outcomes",
            "procedure": "Primary outcomes prespecified; secondary outcomes clearly labeled; emphasize effect sizes/calibration",
            "recommended_alpha_or_q": "No single omnibus p-value required for AUROC/Brier deltas",
            "unit_of_adjustment": "Outcome family rather than metric family",
            "notes": "Do not multiplicity-correct each metric separately; metrics describe the same prespecified outcome",
        },
    ]
    return pd.DataFrame(rows)


def scan_pvalue_file(path: Path, family_name: str, analysis_set: str = "") -> pd.DataFrame:
    df = read_csv_optional(path)
    if df is None or df.empty:
        return pd.DataFrame()

    candidate_cols = ["adj_subtype_p", "ols_subtype_p", "Subtype_P_Value", "KW_p", "Chi2_p", "kw_p", "anova_p"]
    p_col = next((c for c in candidate_cols if c in df.columns), None)
    if p_col is None:
        return pd.DataFrame()

    out = df.copy()
    out["source_file"] = path.name
    out["family_name"] = family_name
    out["analysis_set"] = analysis_set
    out["p_value"] = pd.to_numeric(out[p_col], errors="coerce")
    if "outcome" in out.columns:
        out["result_name"] = out["outcome"].astype(str)
    elif "Outcome" in out.columns:
        out["result_name"] = out["Outcome"].astype(str)
    elif "pc" in out.columns:
        out["result_name"] = out["pc"].astype(str)
    elif "analysis" in out.columns:
        out["result_name"] = out["analysis"].astype(str)
    else:
        out["result_name"] = [f"row_{i}" for i in range(len(out))]
    out["test_statistic_column"] = p_col
    keep_cols = ["family_name", "analysis_set", "source_file", "result_name", "test_statistic_column", "p_value"]
    return out[keep_cols].copy()


def build_multiplicity_registry(data_dir: Path) -> pd.DataFrame:
    specs = [
        ("step4_highconf_motor_baseline_results.csv", "Discovery baseline phenotype comparisons", "high_confidence_only"),
        ("step4_highconf_nonmotor_baseline_results.csv", "Discovery baseline phenotype comparisons", "high_confidence_only"),
        ("step4_highconf_year2_delta_results.csv", "Discovery longitudinal progression comparisons", "high_confidence_only"),
        ("step4_all_annual_slope_results.csv", "Discovery longitudinal progression comparisons", "all_patients"),
        ("step4_highconf_pc_by_subtype_tests.csv", "Ancestry diagnostic / sensitivity tests", "high_confidence_only"),
        ("step4_all_ancestry_sensitivity_comparison.csv", "Ancestry diagnostic / sensitivity tests", "all_patients"),
        ("step4_all_main_ancestry_ancestry_sensitivity_comparison.csv", "Ancestry diagnostic / sensitivity tests", "all_patients_main_ancestry_group"),
        ("external_baseline_continuous_tests.csv", "External validation clinical replication", "external_validation"),
        ("external_baseline_categorical_tests.csv", "External validation clinical replication", "external_validation"),
    ]

    chunks = []
    for fname, family, aset in specs:
        chunk = scan_pvalue_file(data_dir / fname, family, aset)
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        return pd.DataFrame(columns=["family_name", "analysis_set", "source_file", "result_name", "test_statistic_column", "p_value", "fdr_q_value"])

    reg = pd.concat(chunks, ignore_index=True)
    reg["fdr_q_value"] = np.nan

    for (family, aset), idx in reg.groupby(["family_name", "analysis_set"]).groups.items():
        reg.loc[idx, "fdr_q_value"] = bh_fdr(reg.loc[idx, "p_value"]).values

    return reg.sort_values(["family_name", "analysis_set", "fdr_q_value", "p_value"], na_position="last")


def build_reporting_manifest(data_dir: Path) -> pd.DataFrame:
    rows = [
        {
            "component": "Discovery analytic inputs",
            "source_files": "step2_clinical_utility_dataset_expanded.csv; step2_longitudinal_updrs3_dataset.csv; step3_patient_subtypes_with_confidence.csv; Participant_Status_08Mar2026.csv",
            "purpose": "Analytic cohort construction and denominator recovery",
            "reporting_outputs": "discovery_analytic_flow.csv; discovery_variable_missingness.csv; analysis_denominators.csv",
        },
        {
            "component": "Locked feature space",
            "source_files": "patient_by_gene_matrix.csv; patient_by_pathway_burden.csv; reactome_gene_to_pathway_mapping.csv",
            "purpose": "Genetics feature-space documentation for STREGA appendix",
            "reporting_outputs": "reporting_summary.txt; strega_mapping.csv",
        },
        {
            "component": "Step 4 ancestry-sensitive clinical utility",
            "source_files": "Step4_with_ancestry.py; step4_all_*.csv/txt; step4_highconf_*.csv/txt",
            "purpose": "Primary discovery outcome tables, ancestry sensitivity, mixed models, high-confidence sensitivity",
            "reporting_outputs": "analysis_denominators.csv; multiplicity_registry.csv; reporting_manifest.csv",
        },
        {
            "component": "Incremental predictive value",
            "source_files": "step4_incremental_prediction_overview.csv; step4_all_incremental_prediction_*.csv/txt",
            "purpose": "TRIPOD+AI appendix and prediction-result traceability",
            "reporting_outputs": "tripod_ai_mapping.csv; probast_ai_self_audit.csv; analysis_denominators.csv",
        },
        {
            "component": "External validation",
            "source_files": "external_validation_summary.txt; external_projected_*.csv; external_baseline_*tests.csv; feature_alignment_summary.csv",
            "purpose": "External cohort construction, alignment diagnostics, and replication appendix",
            "reporting_outputs": "external_analytic_flow.csv; external_variable_missingness.csv; multiplicity_registry.csv",
        },
    ]
    return pd.DataFrame(rows)


def build_tripod_ai_mapping() -> pd.DataFrame:
    rows = [
        ["Title/abstract", "State this is a prediction-model study and specify subtype-augmented comparison", "present_but_needs_editorial_polish", "step4_all_incremental_prediction_summary.txt", "Name the primary endpoint and baseline-vs-plus-subtype framing explicitly in the abstract."],
        ["Source of data / participants", "Describe discovery and external cohorts, dates, and analytic cohort construction", "supported_by_code_outputs", "discovery_analytic_flow.csv; external_analytic_flow.csv", "Analytic flow is recoverable even without formal screening file."],
        ["Outcome definition", "Define Fast_Progressor_Y2, rapid_progressor_slope, annual_slope, delta_UPDRS3, medication initiation", "supported_but_editorial_check_needed", "Step4_with_ancestry.py; step4_incremental_prediction_overview.csv", "Pull exact definitions into methods appendix."],
        ["Predictors", "Document baseline clinical variables, ancestry PCs, and hard subtype", "supported_by_code_outputs", "step4_incremental_prediction_overview.csv", "Feature lists are explicit in frozen outputs."],
        ["Missing data", "Report variable-level missingness and analysis-specific denominators", "generated_here", "discovery_variable_missingness.csv; analysis_denominators.csv", "State complete-case strategy used by the frozen runner."],
        ["Sample size", "Report exact N entering each model", "generated_here", "analysis_denominators.csv", "Use denominators table in manuscript supplement."],
        ["Model development / validation", "Describe repeated outer CV, nested tuning, and metrics", "supported_by_code_outputs", "step4_all_incremental_prediction_summary.txt; step4_all_incremental_prediction_metrics.csv", "Keep main text focused on primary outcomes."],
        ["Model performance", "Report discrimination, calibration, and clinical utility", "supported_by_code_outputs", "step4_all_incremental_prediction_metrics.csv; step4_all_incremental_prediction_calibration.csv; step4_all_incremental_prediction_decision_curve.csv", "Do not report AUROC alone."],
        ["Interpretation", "Separate primary from sensitivity analyses and avoid overstating small deltas", "editorial_judgment_needed", "step4_incremental_prediction_overview.csv", "Use primary/sensitivity wording consistently."],
        ["Availability / reproducibility", "Document frozen runner/config and downstream reporting step", "supported_by_code_outputs", "Step4_with_ancestry.py; step8_reporting_transparency_pack.py", "Add repository / version identifier in manuscript."],
    ]
    return pd.DataFrame(rows, columns=["tripod_ai_item", "expectation_for_paper", "status", "evidence", "notes"])


def build_strega_mapping() -> pd.DataFrame:
    rows = [
        ["Study design and setting", "Describe discovery PD cohort and external validation cohort separately", "supported_by_outputs", "discovery_analytic_flow.csv; external_analytic_flow.csv", "Use analytic cohort construction wording."],
        ["Participants", "Report exact numbers at each major analysis stage", "generated_here", "analysis_denominators.csv", "Important because no separate screening file is available."],
        ["Variables / phenotype definitions", "Define PD outcomes and baseline covariates clearly", "supported_but_editorial_check_needed", "Step4_with_ancestry.py; step2_clinical_utility_dataset_expanded.csv", "Move definitions into methods supplement."],
        ["Genotyping / genetic feature derivation", "Describe patient-by-gene and patient-by-pathway derivation plus retained mapping", "supported_by_inputs", "patient_by_gene_matrix.csv; patient_by_pathway_burden.csv; reactome_gene_to_pathway_mapping.csv", "Clarify this is pathway-level burden from targeted PD genetics panel."],
        ["Population stratification", "Report ancestry-PC adjustment and subgroup restriction analyses", "supported_by_outputs", "step4_all_extended_ancestry_summary.txt; step4_all_ancestry_sensitivity_summary.txt; step4_all_main_ancestry_ancestry_sensitivity_summary.txt", "Show clusters are not well predicted by PCs alone."],
        ["Bias / confounding", "Discuss ancestry imbalance, missingness, and post hoc cluster labeling risk", "generated_here", "probast_ai_self_audit.csv; reporting_summary.txt", "Frame as limitations plus mitigation steps."],
        ["Statistical methods", "Report multiplicity plan and adjusted p-value registry", "generated_here", "multiplicity_plan.csv; multiplicity_registry.csv", "Keep families separate."],
        ["External replication", "Report locked projection and direct external rediscovery separately", "supported_by_outputs", "external_validation_summary.txt; external_vs_training_signature_similarity.csv; external_unsupervised_k3_vs_training_signature_similarity.csv", "Do not blend them as one validation claim."],
        ["Transparency / reproducibility", "Provide code/version info and file manifest", "generated_here", "reporting_manifest.csv", "Useful for reviewers and supplement."],
    ]
    return pd.DataFrame(rows, columns=["strega_item", "expectation_for_paper", "status", "evidence", "notes"])


def build_probast_ai_audit() -> pd.DataFrame:
    rows = [
        ["Participants", "Were inclusion/exclusion and analytic sampling described clearly?", "moderate", "No formal screening file available; analytic flow reconstructed from existing datasets", "Use analytic cohort flow and state limitation explicitly."],
        ["Participants", "Could participant selection induce spectrum bias?", "moderate", "PD-only restriction plus available follow-up may enrich for better-characterized participants", "Report denominator losses by analysis."],
        ["Predictors", "Were predictors available at the intended prediction time?", "low_to_moderate", "Baseline clinical covariates, ancestry PCs, and subtype are all baseline-available in the frozen runner", "Clarify subtype derivation timing versus use."],
        ["Outcome", "Were outcomes defined consistently and blinded to predictors?", "moderate", "Outcome derivation is scripted, but clustering/subtyping preceded downstream evaluation", "Avoid implying fully prospective prediction development."],
        ["Analysis", "Was missing data handled transparently?", "moderate", "Complete-case analysis appears in the frozen workflow; this step now documents variable missingness and denominators", "State no multiple-imputation was used unless later added."],
        ["Analysis", "Was overfitting optimism handled?", "low", "Repeated outer CV with nested tuning is already in frozen outputs", "Highlight primary endpoint and avoid cherry-picking metrics."],
        ["Analysis", "Was model performance assessed broadly?", "low", "AUROC, AP, Brier, log loss, calibration, and decision-curve outputs are available", "Make calibration and clinical utility prominent in the paper."],
        ["Applicability", "Could ancestry or cohort shift limit transportability?", "moderate_to_high", "Ancestry-sensitive analyses and external validation were done, but external projection did not recover all subtype structure", "State this explicitly as a transportability limitation."],
    ]
    return pd.DataFrame(rows, columns=["probast_ai_domain", "signaling_question_or_risk", "risk_level", "evidence", "recommended_writeup"])


def make_summary_text(
    discovery_flow: pd.DataFrame,
    external_flow: pd.DataFrame,
    analysis_denominators: pd.DataFrame,
    multiplicity_registry: pd.DataFrame,
) -> str:
    lines = []
    lines.append("STEP 8 REPORTING / TRANSPARENCY PACK SUMMARY")
    lines.append("=" * 88)
    lines.append("")
    lines.append("This reporting step is downstream of the frozen analysis. It does not reassign")
    lines.append("subtypes or modify model outputs. It documents analytic cohort construction,")
    lines.append("missingness, exact denominators, multiplicity handling, and reporting standards.")
    lines.append("")
    lines.append("DISCOVERY ANALYTIC FLOW")
    lines.append("-" * 88)
    for _, row in discovery_flow.sort_values("stage_order").iterrows():
        lines.append(f"{int(row['stage_order'])}. {row['stage_label']}: N = {int(row['n_patients'])}"
                     + (f" ({row['notes']})" if str(row.get("notes", "")).strip() else ""))
    if not external_flow.empty:
        lines.append("")
        lines.append("EXTERNAL ANALYTIC FLOW")
        lines.append("-" * 88)
        for _, row in external_flow.sort_values("stage_order").iterrows():
            lines.append(f"{int(row['stage_order'])}. {row['stage_label']}: N = {int(row['n_patients'])}"
                         + (f" ({row['notes']})" if str(row.get("notes", "")).strip() else ""))
    lines.append("")
    lines.append("KEY DENOMINATOR SNAPSHOT")
    lines.append("-" * 88)
    for aset in sorted(analysis_denominators["analysis_set"].dropna().unique()):
        sub = analysis_denominators[analysis_denominators["analysis_set"] == aset].copy()
        if sub.empty:
            continue
        lines.append(f"[{aset}]")
        for _, row in sub.head(8).iterrows():
            lines.append(f"  - {row['analysis_name']}: eligible {int(row['eligible_n'])} / start {int(row['starting_n'])}")
    lines.append("")
    lines.append("MULTIPLICITY REGISTRY")
    lines.append("-" * 88)
    if multiplicity_registry.empty:
        lines.append("No p-value registry could be assembled from the available files.")
    else:
        for family, fam_df in multiplicity_registry.groupby("family_name"):
            lines.append(f"{family}: {len(fam_df)} tests registered")
    lines.append("")
    lines.append("IMPORTANT LIMITATION")
    lines.append("-" * 88)
    lines.append("No standalone protocol screening / inclusion-exclusion file was available, so")
    lines.append("the cohort figure is an analytic cohort construction diagram rather than a")
    lines.append("true screening/enrollment CONSORT-style flow.")
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the PD project reporting / transparency pack.")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--out-dir", default="step8_reporting_outputs")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    log("Loading core inputs...")
    step2_final = read_csv_optional(data_dir / "step2_clinical_utility_dataset_expanded.csv")
    step2_long = read_csv_optional(data_dir / "step2_longitudinal_updrs3_dataset.csv")
    subtype_df = read_csv_optional(data_dir / "step3_patient_subtypes_with_confidence.csv")
    status_df = read_csv_optional(data_dir / "Participant_Status_08Mar2026.csv")
    ancestry_group_df = read_csv_optional(data_dir / "step4_all_ancestry_group_labels_by_patient.csv")

    if step2_final is None or step2_long is None or subtype_df is None:
        raise FileNotFoundError("Missing one or more core files: step2 clinical, step2 longitudinal, step3 subtype-confidence.")

    discovery_flow, subsets = build_discovery_flow_and_subsets(
        step2_final=step2_final,
        step2_long=step2_long,
        subtype_df=subtype_df,
        status_df=status_df,
        ancestry_group_df=ancestry_group_df,
    )

    log("Building external flow...")
    ext_projected = read_csv_optional(data_dir / "external_projected_subtypes.csv")
    ext_with_clinical = read_csv_optional(data_dir / "external_projected_with_clinical.csv")
    external_flow = build_external_flow(ext_projected, ext_with_clinical)

    log("Building missingness tables...")
    discovery_key_vars = [
        "PATNO", "Subtype", "High_Confidence", "UPDRS3_BL", "UPDRS3_Y2", "Delta_UPDRS3", "Fast_Progressor_Y2",
        "Age_BL", "Sex", "Disease_Duration_Years", "Symptom_Duration_Years", "LEDD_BL", "MoCA_BL", "SCOPA_AUT_BL",
        "Epworth_BL", "RBD_BL", "GDS_BL", "UPSIT_BL", "FreezingPastWeek_BL", "FallsPastWeek_BL",
        "FreezingPast12M_BL", "FallsPast12M_BL", "Genetic_PRS_PC1", "Genetic_PRS_PC2", "Genetic_PRS_PC3",
    ]
    discovery_missingness = build_missingness_table(subsets["all_patients"]["final"], discovery_key_vars, "discovery_all_patients")

    external_missingness = pd.DataFrame()
    if ext_with_clinical is not None:
        ext_with_clinical = normalize_patno(ext_with_clinical)
        external_key_vars = [
            "PATNO", "Projected_Subtype", "Idiopathic_PD", "Age_Approx", "Sex", "External_UPDRS3_Total",
            "External_HY", "PDMed_Any", "External_MoCA_Total", "External_Schwab_ADL",
        ]
        external_missingness = build_missingness_table(ext_with_clinical, external_key_vars, "external_projected_idiopathic_pd")

    log("Building analysis denominators...")
    prediction_overview = read_csv_optional(data_dir / "step4_incremental_prediction_overview.csv")
    analysis_denominators = build_analysis_denominators(subsets, prediction_overview)

    log("Building multiplicity tables...")
    multiplicity_plan = build_multiplicity_plan()
    multiplicity_registry = build_multiplicity_registry(data_dir)

    log("Building standards appendices...")
    tripod_ai = build_tripod_ai_mapping()
    strega = build_strega_mapping()
    probast_ai = build_probast_ai_audit()
    manifest = build_reporting_manifest(data_dir)

    log("Saving outputs...")
    discovery_flow.to_csv(out_dir / "discovery_analytic_flow.csv", index=False)
    external_flow.to_csv(out_dir / "external_analytic_flow.csv", index=False)
    discovery_missingness.to_csv(out_dir / "discovery_variable_missingness.csv", index=False)
    if not external_missingness.empty:
        external_missingness.to_csv(out_dir / "external_variable_missingness.csv", index=False)
    analysis_denominators.to_csv(out_dir / "analysis_denominators.csv", index=False)
    multiplicity_plan.to_csv(out_dir / "multiplicity_plan.csv", index=False)
    multiplicity_registry.to_csv(out_dir / "multiplicity_registry.csv", index=False)
    manifest.to_csv(out_dir / "reporting_manifest.csv", index=False)
    tripod_ai.to_csv(out_dir / "tripod_ai_mapping.csv", index=False)
    strega.to_csv(out_dir / "strega_mapping.csv", index=False)
    probast_ai.to_csv(out_dir / "probast_ai_self_audit.csv", index=False)

    draw_flow_png(discovery_flow, "Discovery analytic cohort construction", out_dir / "discovery_analytic_flow.png")
    if not external_flow.empty:
        draw_flow_png(external_flow, "External validation analytic cohort construction", out_dir / "external_analytic_flow.png")

    summary_txt = make_summary_text(
        discovery_flow=discovery_flow,
        external_flow=external_flow,
        analysis_denominators=analysis_denominators,
        multiplicity_registry=multiplicity_registry,
    )
    (out_dir / "reporting_summary.txt").write_text(summary_txt, encoding="utf-8")

    log("Done.")
    log(f"Outputs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
