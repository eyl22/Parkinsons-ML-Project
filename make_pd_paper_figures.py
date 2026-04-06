#!/usr/bin/env python3
"""
Single-file figure builder for the Parkinson's Disease subtype paper.

What it tries to make
---------------------
1) Clinical progression figure
2) Prediction added-value figure
3) Ancestry sensitivity figure
4) AlphaGenome / regulatory summary figure
5) External validation figure

Design goals
------------
- Works from CSV outputs that already exist in the project folder.
- Autodetects likely files and columns instead of hard-coding one fragile layout.
- Produces a figure whenever possible and falls back to a table-style summary image if
  the expected plotting columns are not available.

Usage
-----
python make_pd_paper_figures.py --project-root "D:/My code in VS/Parkinsons-ML-Project"

Optional:
python make_pd_paper_figures.py --project-root . --output-dir paper_figures_generated
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# -----------------------------
# General helpers
# -----------------------------


def log(msg: str) -> None:
    print(f"[FIGURES] {msg}")



def normalize(text: object) -> str:
    s = "" if text is None else str(text)
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s



def humanize_col(col: str) -> str:
    col = str(col)
    col = re.sub(r"[_\-]+", " ", col).strip()
    return col



def safe_read_csv(path: Path) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:  # pragma: no cover - best effort IO
            last_err = e
    raise RuntimeError(f"Could not read CSV: {path}\nLast error: {last_err}")



def get_csv_index(project_root: Path) -> List[Path]:
    return sorted(project_root.rglob("*.csv"))



def choose_best_path(candidates: List[Path], preferred_tokens: Optional[Sequence[str]] = None) -> Optional[Path]:
    if not candidates:
        return None

    preferred_tokens = [normalize(t) for t in (preferred_tokens or [])]

    def score(p: Path) -> Tuple[int, int, int, str]:
        stem = normalize(p.stem)
        name = normalize(p.name)
        token_hits = sum(1 for t in preferred_tokens if t and (t in stem or t in name))
        depth_penalty = len(p.parts)
        length_penalty = len(str(p))
        return (-token_hits, depth_penalty, length_penalty, str(p).lower())

    return sorted(candidates, key=score)[0]



def find_file(project_root: Path, stem_keywords: Sequence[str], must_have_all: bool = True) -> Optional[Path]:
    keywords = [normalize(k) for k in stem_keywords if k]
    hits: List[Path] = []
    for p in get_csv_index(project_root):
        n = normalize(p.stem)
        if must_have_all:
            ok = all(k in n for k in keywords)
        else:
            ok = any(k in n for k in keywords)
        if ok:
            hits.append(p)
    return choose_best_path(hits, preferred_tokens=keywords)



def find_files(project_root: Path, stem_keywords: Sequence[str], must_have_all: bool = True) -> List[Path]:
    keywords = [normalize(k) for k in stem_keywords if k]
    hits: List[Path] = []
    for p in get_csv_index(project_root):
        n = normalize(p.stem)
        if must_have_all:
            ok = all(k in n for k in keywords)
        else:
            ok = any(k in n for k in keywords)
        if ok:
            hits.append(p)
    return sorted(hits)



def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [normalize(c) for c in out.columns]
    return out



def find_column(df: pd.DataFrame, include: Sequence[str], exclude: Sequence[str] = ()) -> Optional[str]:
    include_n = [normalize(x) for x in include]
    exclude_n = [normalize(x) for x in exclude]

    for c in df.columns:
        cn = normalize(c)
        if any(tok in cn for tok in include_n) and not any(tok in cn for tok in exclude_n):
            return c
    return None



def find_numeric_column(df: pd.DataFrame, include: Sequence[str], exclude: Sequence[str] = ()) -> Optional[str]:
    include_n = [normalize(x) for x in include]
    exclude_n = [normalize(x) for x in exclude]
    for c in df.columns:
        cn = normalize(c)
        if any(tok in cn for tok in include_n) and not any(tok in cn for tok in exclude_n):
            tmp = pd.to_numeric(df[c], errors="coerce")
            if tmp.notna().sum() > 0:
                return c
    return None



def find_id_column(df: pd.DataFrame) -> Optional[str]:
    priorities = [
        ["patno"],
        ["patient_id"],
        ["participant_id"],
        ["subject_id"],
        ["subject"],
        ["id"],
    ]
    for pats in priorities:
        c = find_column(df, pats)
        if c is not None:
            return c
    return None



def find_subtype_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        ["subtype"],
        ["cluster"],
        ["predicted_subtype"],
        ["projected_subtype"],
        ["label"],
    ]
    for pats in candidates:
        c = find_column(df, pats)
        if c is not None:
            series = df[c]
            # favor low-cardinality labels
            nunique = series.nunique(dropna=True)
            if 1 < nunique <= 12:
                return c
    return None



def coerce_series_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")



def ensure_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)



def save_figure(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved figure: {path}")



def wrap_labels(vals: Iterable[object], width: int = 24) -> List[str]:
    out: List[str] = []
    for v in vals:
        s = str(v)
        if len(s) <= width:
            out.append(s)
            continue
        words = s.replace("_", " ").split()
        lines: List[str] = []
        line = ""
        for w in words:
            if len(line) + len(w) + (1 if line else 0) <= width:
                line = f"{line} {w}".strip()
            else:
                lines.append(line)
                line = w
        if line:
            lines.append(line)
        out.append("\n".join(lines))
    return out



def maybe_map_model_label(raw: object) -> str:
    s = normalize(raw)
    if ("prob" in s and "subtype" in s) or "soft" in s:
        return "Clinical + subtype probabilities"
    if "hard" in s or ("subtype" in s and "prob" not in s and "clinical" in s):
        return "Clinical + hard subtype"
    if "clinical_only" in s or s == "clinical" or ("clinical" in s and "subtype" not in s):
        return "Clinical only"
    if s in {"baseline", "base", "covariates_only"}:
        return "Clinical only"
    return str(raw)



def infer_model_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "model",
        "model_name",
        "predictor_set",
        "feature_set",
        "comparison",
        "arm",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    # string column heuristic
    for c in df.columns:
        if df[c].dtype == object:
            vals = df[c].dropna().astype(str).head(20).tolist()
            joined = " ".join(vals).lower()
            if any(tok in joined for tok in ["clinical", "subtype", "prob"]):
                return c
    return None



def infer_outcome_column(df: pd.DataFrame) -> Optional[str]:
    for c in ["outcome", "endpoint", "target", "analysis", "metric_group"]:
        if c in df.columns:
            return c
    for c in df.columns:
        if df[c].dtype == object:
            vals = " ".join(df[c].dropna().astype(str).head(30).tolist()).lower()
            if any(tok in vals for tok in ["progressor", "updrs", "delta", "motor"]):
                return c
    return None



def render_dataframe_table(df: pd.DataFrame, title: str, path: Path, max_rows: int = 12, max_cols: int = 8) -> None:
    tbl = df.copy()
    if len(tbl) > max_rows:
        tbl = tbl.head(max_rows)
    if tbl.shape[1] > max_cols:
        tbl = tbl.iloc[:, :max_cols]

    fig_h = max(3.2, 0.48 * (len(tbl) + 2))
    fig_w = max(8.5, 1.6 * tbl.shape[1])
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=13, pad=12)

    show = tbl.copy()
    for c in show.columns:
        if pd.api.types.is_float_dtype(show[c]):
            show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")

    table = ax.table(
        cellText=show.values,
        colLabels=[humanize_col(c) for c in show.columns],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    save_figure(fig, path)


# -----------------------------
# Clinical progression figure
# -----------------------------


def load_and_merge_progression_data(project_root: Path) -> Tuple[Optional[pd.DataFrame], List[str]]:
    messages: List[str] = []

    step2 = find_file(project_root, ["step2", "updrs3", "baseline", "year2", "dataset"], must_have_all=True)
    step3 = find_file(project_root, ["step3", "patient", "subtypes"], must_have_all=True)
    slopes = find_file(project_root, ["step4", "all", "patient", "slopes"], must_have_all=True)

    if step2 is None:
        step2 = find_file(project_root, ["step2", "clinical", "utility", "dataset", "expanded"], must_have_all=True)
    if step3 is None:
        step3 = find_file(project_root, ["step3", "k3", "patient", "subtypes"], must_have_all=True)

    if step2 is None or step3 is None:
        messages.append("Missing core patient-level files for progression figure.")
        return None, messages

    df2 = normalize_columns(safe_read_csv(step2))
    df3 = normalize_columns(safe_read_csv(step3))

    id2 = find_id_column(df2)
    id3 = find_id_column(df3)
    sub_col = find_subtype_column(df3)

    if id2 is None or id3 is None or sub_col is None:
        messages.append("Could not identify ID and subtype columns for progression figure.")
        return None, messages

    keep_cols = [id3, sub_col]
    # include confidence if available
    conf_col = find_numeric_column(df3, ["prob", "confidence", "max_prob"])
    if conf_col is not None and conf_col not in keep_cols:
        keep_cols.append(conf_col)
    hf_col = find_column(df3, ["high_conf", "highconfidence", "is_high_conf"])
    if hf_col is not None and hf_col not in keep_cols:
        keep_cols.append(hf_col)

    merged = df2.merge(df3[keep_cols], left_on=id2, right_on=id3, how="left")
    if id3 != id2:
        merged = merged.drop(columns=[id3], errors="ignore")

    if slopes is not None:
        dfs = normalize_columns(safe_read_csv(slopes))
        ids = find_id_column(dfs)
        slope_col = find_numeric_column(dfs, ["annual", "slope"]) or find_numeric_column(dfs, ["slope"])
        if ids is not None and slope_col is not None:
            merged = merged.merge(dfs[[ids, slope_col]], left_on=id2, right_on=ids, how="left", suffixes=("", "_slope"))
            if ids != id2:
                merged = merged.drop(columns=[ids], errors="ignore")
            messages.append(f"Merged slopes from {slopes.name}")

    messages.append(f"Using progression base file: {step2.name}")
    messages.append(f"Using subtype file: {step3.name}")
    return merged, messages



def make_clinical_progression_figure(project_root: Path, output_dir: Path) -> Optional[Path]:
    df, messages = load_and_merge_progression_data(project_root)
    for m in messages:
        log(m)

    out_path = output_dir / "figure_clinical_progression.png"
    if df is None or df.empty:
        log("Clinical progression figure skipped: no merged patient-level table.")
        return None

    subtype_col = find_subtype_column(df)
    if subtype_col is None:
        log("Clinical progression figure skipped: subtype column not found after merge.")
        return None

    baseline_col = (
        find_numeric_column(df, ["updrs3_bl"]) or
        find_numeric_column(df, ["np3tot_bl"]) or
        find_numeric_column(df, ["baseline", "updrs"]) or
        find_numeric_column(df, ["baseline", "np3tot"]) or
        find_numeric_column(df, ["bl"], exclude=["year", "delta"])
    )

    year2_col = (
        find_numeric_column(df, ["updrs3_y2"]) or
        find_numeric_column(df, ["np3tot_y2"]) or
        find_numeric_column(df, ["year2", "updrs"]) or
        find_numeric_column(df, ["y2"], exclude=["delta"])
    )

    delta_col = (
        find_numeric_column(df, ["delta_updrs3"]) or
        find_numeric_column(df, ["delta", "updrs"]) or
        find_numeric_column(df, ["year2", "delta"]) or
        find_numeric_column(df, ["y2", "change"]) or
        find_numeric_column(df, ["change"], exclude=["year", "age"])
    )

    slope_col = (
        find_numeric_column(df, ["annual", "slope"]) or
        find_numeric_column(df, ["patient", "slope"]) or
        find_numeric_column(df, ["slope"])
    )

    if delta_col is None and baseline_col is not None and year2_col is not None:
        df["derived_delta_updrs3"] = coerce_series_numeric(df[year2_col]) - coerce_series_numeric(df[baseline_col])
        delta_col = "derived_delta_updrs3"

    available_panels: List[Tuple[str, str]] = []
    if baseline_col is not None:
        available_panels.append((baseline_col, "Baseline UPDRS III by subtype"))
    if delta_col is not None:
        available_panels.append((delta_col, "Year 2 change in UPDRS III by subtype"))
    if slope_col is not None:
        available_panels.append((slope_col, "Annualized motor slope by subtype"))

    if not available_panels:
        # fallback to summary tables if present
        fallback = find_file(project_root, ["step4", "all", "year", "delta", "results"], must_have_all=True)
        if fallback is None:
            fallback = find_file(project_root, ["step4", "all", "motor", "baseline", "results"], must_have_all=True)
        if fallback is not None:
            render_dataframe_table(normalize_columns(safe_read_csv(fallback)), "Clinical progression summary", out_path)
            return out_path
        log("Clinical progression figure skipped: could not identify baseline/delta/slope columns.")
        return None

    n_panels = len(available_panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.0 * n_panels, 5.5))
    if n_panels == 1:
        axes = [axes]

    subtypes = sorted(pd.Series(df[subtype_col]).dropna().unique().tolist())
    labels = [str(s) for s in subtypes]

    for ax, (col, title) in zip(axes, available_panels):
        clean = df[[subtype_col, col]].copy()
        clean[col] = coerce_series_numeric(clean[col])
        clean = clean.dropna()
        groups = [clean.loc[clean[subtype_col] == s, col].values for s in subtypes]

        bp = ax.boxplot(groups, labels=labels, patch_artist=False, showfliers=False)
        # overlay jittered points
        rng = np.random.default_rng(42)
        for i, vals in enumerate(groups, start=1):
            if len(vals) == 0:
                continue
            x = rng.normal(loc=i, scale=0.06, size=len(vals))
            ax.scatter(x, vals, alpha=0.35, s=16)
            ax.text(i, np.nanpercentile(vals, 97) if len(vals) else 0, f"n={len(vals)}", ha="center", va="bottom", fontsize=8)

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Subtype")
        ax.set_ylabel(humanize_col(col))
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Clinical progression relevance of the frozen genetic subtypes", fontsize=14, y=1.02)
    save_figure(fig, out_path)
    return out_path


# -----------------------------
# Prediction added-value figure
# -----------------------------


def read_prediction_metrics(project_root: Path) -> Tuple[Optional[pd.DataFrame], List[str]]:
    msgs: List[str] = []
    full_path = find_file(project_root, ["step4", "all", "incremental", "prediction", "metrics"], must_have_all=True)
    high_path = find_file(project_root, ["step4", "highconf", "incremental", "prediction", "metrics"], must_have_all=True)

    frames: List[pd.DataFrame] = []
    if full_path is not None:
        dff = normalize_columns(safe_read_csv(full_path))
        dff["cohort_label"] = "Full PD-only"
        frames.append(dff)
        msgs.append(f"Using full prediction metrics: {full_path.name}")
    if high_path is not None:
        dfh = normalize_columns(safe_read_csv(high_path))
        dfh["cohort_label"] = "High-confidence"
        frames.append(dfh)
        msgs.append(f"Using high-confidence prediction metrics: {high_path.name}")

    if not frames:
        return None, msgs
    return pd.concat(frames, ignore_index=True, sort=False), msgs



def make_prediction_added_value_figure(project_root: Path, output_dir: Path) -> Optional[Path]:
    df, msgs = read_prediction_metrics(project_root)
    for m in msgs:
        log(m)

    out_path = output_dir / "figure_prediction_added_value.png"
    if df is None or df.empty:
        log("Prediction figure skipped: metrics files not found.")
        return None

    model_col = infer_model_column(df)
    outcome_col = infer_outcome_column(df)

    # wide-format preferred path
    metric_candidates = {
        "AUROC": ["auroc", "roc_auc", "auc"],
        "AP": ["average_precision", "avg_precision", "ap"],
        "Brier": ["brier"],
        "Calibration slope": ["calibration_slope", "cal_slope"],
        "RMSE": ["rmse"],
        "MAE": ["mae"],
        "R2": ["r2", "r_squared"],
    }

    detected_metric_cols: Dict[str, Optional[str]] = {
        label: find_numeric_column(df, pats) for label, pats in metric_candidates.items()
    }

    # If the file is long-format, try to pivot.
    if all(v is None for v in detected_metric_cols.values()):
        metric_col = find_column(df, ["metric"])
        value_col = find_numeric_column(df, ["value", "score", "metric_value"]) or find_numeric_column(df, ["estimate"])
        if metric_col is not None and value_col is not None and model_col is not None:
            temp = df.copy()
            temp[metric_col] = temp[metric_col].astype(str)
            pivot = temp.pivot_table(index=[c for c in [model_col, "cohort_label", outcome_col] if c is not None],
                                     columns=metric_col, values=value_col, aggfunc="first").reset_index()
            df = normalize_columns(pivot)
            model_col = infer_model_column(df)
            outcome_col = infer_outcome_column(df)
            detected_metric_cols = {label: find_numeric_column(df, pats) for label, pats in metric_candidates.items()}

    if model_col is None:
        # last-resort fallback table
        render_dataframe_table(df, "Prediction added-value summary", out_path)
        return out_path

    work = df.copy()
    work["paper_model"] = work[model_col].map(maybe_map_model_label)

    def choose_rows(binary: bool) -> pd.DataFrame:
        temp = work.copy()
        if outcome_col is not None:
            text = temp[outcome_col].astype(str).str.lower()
            if binary:
                mask = text.str.contains("progressor|binary|class|rapid")
            else:
                mask = text.str.contains("delta|continuous|regress|updrs")
            if mask.any():
                temp = temp.loc[mask].copy()
        # keep one row per cohort/model (first non-null)
        temp = temp.sort_values(list(filter(None, ["cohort_label", outcome_col])))
        temp = temp.drop_duplicates(subset=[c for c in ["cohort_label", "paper_model"] if c in temp.columns])
        return temp

    binary_df = choose_rows(binary=True)
    continuous_df = choose_rows(binary=False)

    binary_metrics = [m for m in ["AUROC", "AP", "Brier", "Calibration slope"] if detected_metric_cols[m] is not None]
    continuous_metrics = [m for m in ["RMSE", "MAE", "R2"] if detected_metric_cols[m] is not None]

    if not binary_metrics and not continuous_metrics:
        render_dataframe_table(df, "Prediction added-value summary", out_path)
        return out_path

    fig_rows = 2 if binary_metrics and continuous_metrics else 1
    fig, axes = plt.subplots(fig_rows, 1, figsize=(12, 5.5 * fig_rows))
    if fig_rows == 1:
        axes = [axes]

    cohorts = [c for c in ["Full PD-only", "High-confidence"] if c in work["cohort_label"].astype(str).unique().tolist()]
    model_order = ["Clinical only", "Clinical + hard subtype", "Clinical + subtype probabilities"]

    def plot_metric_panel(ax, data: pd.DataFrame, metric_labels: List[str], title: str) -> None:
        if data.empty or not metric_labels:
            ax.axis("off")
            ax.set_title(title + " (not available)")
            return

        x_labels: List[str] = []
        values: Dict[str, List[float]] = {m: [] for m in metric_labels}
        for cohort in cohorts or sorted(data["cohort_label"].astype(str).unique().tolist()):
            for model in model_order:
                subset = data.loc[(data["cohort_label"].astype(str) == cohort) & (data["paper_model"].astype(str) == model)]
                if subset.empty:
                    continue
                x_labels.append(f"{cohort}\n{model.replace('Clinical + ', '+ ')}")
                row = subset.iloc[0]
                for m in metric_labels:
                    col = detected_metric_cols[m]
                    val = np.nan if col is None else pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
                    values[m].append(val)

        if not x_labels:
            ax.axis("off")
            ax.set_title(title + " (not available)")
            return

        x = np.arange(len(x_labels))
        width = 0.8 / max(1, len(metric_labels))
        for i, m in enumerate(metric_labels):
            vals = values[m]
            xpos = x - 0.4 + width / 2 + i * width
            ax.bar(xpos, vals, width=width, label=m)
            for xx, yy in zip(xpos, vals):
                if pd.notna(yy):
                    ax.text(xx, yy, f"{yy:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(wrap_labels(x_labels, width=18), fontsize=9)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=max(1, len(metric_labels)))

    panel_idx = 0
    if binary_metrics:
        plot_metric_panel(axes[panel_idx], binary_df, binary_metrics, "Primary binary endpoint: fast progression by Year 2")
        panel_idx += 1
    if continuous_metrics:
        plot_metric_panel(axes[panel_idx], continuous_df, continuous_metrics, "Secondary continuous endpoint: Year 2 motor change")

    fig.suptitle("Incremental predictive value of subtype information", fontsize=14, y=1.02)
    save_figure(fig, out_path)
    return out_path


# -----------------------------
# Ancestry sensitivity figure
# -----------------------------


def make_ancestry_sensitivity_figure(project_root: Path, output_dir: Path) -> Optional[Path]:
    out_path = output_dir / "figure_ancestry_sensitivity.png"

    preferred = [
        find_file(project_root, ["step4", "all", "ancestry", "sensitivity", "comparison"], must_have_all=True),
        find_file(project_root, ["step4", "highconf", "ancestry", "sensitivity", "comparison"], must_have_all=True),
        find_file(project_root, ["step4", "ancestry", "sensitivity", "overview"], must_have_all=True),
        find_file(project_root, ["step4", "extended", "ancestry", "overview"], must_have_all=True),
    ]
    preferred = [p for p in preferred if p is not None]

    if not preferred:
        log("Ancestry sensitivity figure skipped: no comparison/overview CSV found.")
        return None

    # Try comparison plot first from the best comparison-like file.
    comp_path = None
    for p in preferred:
        if "comparison" in normalize(p.stem):
            comp_path = p
            break

    if comp_path is None:
        render_dataframe_table(normalize_columns(safe_read_csv(preferred[0])), "Ancestry sensitivity summary", out_path)
        return out_path

    df = normalize_columns(safe_read_csv(comp_path))
    log(f"Using ancestry comparison file: {comp_path.name}")

    outcome_col = find_column(df, ["outcome", "analysis", "endpoint", "model", "test"]) or df.columns[0]

    with_p_cols = [c for c in df.columns if ("with" in normalize(c) or "pc" in normalize(c)) and ("p" in normalize(c) or "q" in normalize(c))]
    without_p_cols = [c for c in df.columns if ("without" in normalize(c) or "no_pc" in normalize(c) or "nopc" in normalize(c)) and ("p" in normalize(c) or "q" in normalize(c))]

    with_eff_cols = [c for c in df.columns if ("with" in normalize(c) or "pc" in normalize(c)) and any(t in normalize(c) for t in ["beta", "coef", "estimate", "effect"])]
    without_eff_cols = [c for c in df.columns if ("without" in normalize(c) or "no_pc" in normalize(c) or "nopc" in normalize(c)) and any(t in normalize(c) for t in ["beta", "coef", "estimate", "effect"])]

    # Heuristic fallback when explicit paired columns aren't present
    if not with_p_cols or not without_p_cols:
        p_cols = [c for c in df.columns if "p" in normalize(c) or "q" in normalize(c)]
        if len(p_cols) >= 2:
            without_p_cols = [p_cols[0]]
            with_p_cols = [p_cols[1]]
    if not with_eff_cols or not without_eff_cols:
        eff_cols = [c for c in df.columns if any(t in normalize(c) for t in ["beta", "coef", "estimate", "effect"])]
        if len(eff_cols) >= 2:
            without_eff_cols = [eff_cols[0]]
            with_eff_cols = [eff_cols[1]]

    if not with_p_cols and not with_eff_cols:
        render_dataframe_table(df, "Ancestry sensitivity summary", out_path)
        return out_path

    # Keep a focused subset of outcomes if possible.
    focus_terms = ["delta", "rapid", "mixed", "motor", "baseline", "progress"]
    if outcome_col in df.columns:
        focused = df[df[outcome_col].astype(str).str.lower().str.contains("|".join(focus_terms), na=False)].copy()
        if not focused.empty:
            df = focused.copy()
    df = df.head(8).copy()

    panels = 0
    if with_p_cols and without_p_cols:
        panels += 1
    if with_eff_cols and without_eff_cols:
        panels += 1
    fig, axes = plt.subplots(1, panels, figsize=(7 * panels, max(4.5, 0.8 * len(df) + 2)))
    if panels == 1:
        axes = [axes]

    ax_idx = 0
    y = np.arange(len(df))
    labels = wrap_labels(df[outcome_col].tolist(), width=30)

    if with_p_cols and without_p_cols:
        ax = axes[ax_idx]
        no_vals = pd.to_numeric(df[without_p_cols[0]], errors="coerce")
        yes_vals = pd.to_numeric(df[with_p_cols[0]], errors="coerce")
        # smaller p is better -> use -log10 scale for a clearer graphic
        no_plot = -np.log10(no_vals.clip(lower=1e-12))
        yes_plot = -np.log10(yes_vals.clip(lower=1e-12))
        for i in range(len(df)):
            ax.plot([no_plot.iloc[i], yes_plot.iloc[i]], [i, i], marker="o")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("-log10(p)")
        ax.set_title("Outcome signal without vs with ancestry PCs")
        ax.grid(True, axis="x", alpha=0.25)
        legend_items = [
            Line2D([0], [0], marker="o", linestyle="", label="Left point = without PCs"),
            Line2D([0], [0], marker="o", linestyle="", label="Right point = with PCs"),
        ]
        ax.legend(handles=legend_items, frameon=False, loc="lower right")
        ax_idx += 1

    if with_eff_cols and without_eff_cols:
        ax = axes[ax_idx]
        no_vals = pd.to_numeric(df[without_eff_cols[0]], errors="coerce")
        yes_vals = pd.to_numeric(df[with_eff_cols[0]], errors="coerce")
        for i in range(len(df)):
            ax.plot([no_vals.iloc[i], yes_vals.iloc[i]], [i, i], marker="o")
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Effect estimate")
        ax.set_title("Effect size stability without vs with ancestry PCs")
        ax.grid(True, axis="x", alpha=0.25)

    fig.suptitle("Ancestry sensitivity of subtype-related clinical findings", fontsize=14, y=1.02)
    save_figure(fig, out_path)
    return out_path


# -----------------------------
# AlphaGenome summary figure
# -----------------------------


def find_alphagenome_file(project_root: Path) -> Optional[Path]:
    preferred = [
        find_file(project_root, ["step6", "alphagenome", "full", "tidy", "scores"], must_have_all=True),
        find_file(project_root, ["alphagenome", "tidy"], must_have_all=True),
        find_file(project_root, ["alphagenome"], must_have_all=False),
    ]
    for p in preferred:
        if p is not None:
            return p
    return None



def make_alphagenome_summary_figure(project_root: Path, output_dir: Path) -> Optional[Path]:
    out_path = output_dir / "figure_alphagenome_regulatory_summary.png"
    path = find_alphagenome_file(project_root)
    if path is None:
        log("AlphaGenome figure skipped: no AlphaGenome CSV found.")
        return None

    df = normalize_columns(safe_read_csv(path))
    log(f"Using AlphaGenome file: {path.name}")

    subtype_col = find_subtype_column(df)
    modality_col = (
        find_column(df, ["modality"]) or
        find_column(df, ["category"]) or
        find_column(df, ["assay"]) or
        find_column(df, ["track_type"]) or
        find_column(df, ["effect_type"]) or
        find_column(df, ["output_type"]) or
        find_column(df, ["track"]) or
        find_column(df, ["task"])
    )
    score_col = (
        find_numeric_column(df, ["abs_score"]) or
        find_numeric_column(df, ["effect_score"]) or
        find_numeric_column(df, ["delta"]) or
        find_numeric_column(df, ["score"]) or
        find_numeric_column(df, ["effect"]) or
        find_numeric_column(df, ["magnitude"])
    )

    if subtype_col is None or modality_col is None or score_col is None:
        render_dataframe_table(df, "AlphaGenome regulatory summary", out_path)
        return out_path

    tmp = df[[subtype_col, modality_col, score_col]].copy()
    tmp[score_col] = pd.to_numeric(tmp[score_col], errors="coerce")
    tmp = tmp.dropna()
    if tmp.empty:
        render_dataframe_table(df, "AlphaGenome regulatory summary", out_path)
        return out_path

    # Collapse verbose modality names into paper-friendly categories.
    def collapse_modality(x: object) -> str:
        s = normalize(x)
        if any(t in s for t in ["splice", "junction", "donor", "acceptor"]):
            return "Splicing"
        if any(t in s for t in ["expression", "rna", "transcript"]):
            return "Expression"
        if any(t in s for t in ["chromatin", "access", "dnase", "atac"]):
            return "Chromatin accessibility"
        if any(t in s for t in ["histone", "h3k", "h4k"]):
            return "Histone marks"
        if any(t in s for t in ["tf", "transcription_factor", "binding"]):
            return "TF binding"
        return str(x)

    tmp["collapsed_modality"] = tmp[modality_col].map(collapse_modality)
    tmp["abs_score"] = tmp[score_col].abs()

    heat = tmp.pivot_table(index="collapsed_modality", columns=subtype_col, values="abs_score", aggfunc="mean")
    if heat.empty:
        render_dataframe_table(df, "AlphaGenome regulatory summary", out_path)
        return out_path

    heat = heat.sort_index()
    fig, ax = plt.subplots(figsize=(1.8 * max(3, heat.shape[1]) + 3, 0.8 * heat.shape[0] + 3))
    im = ax.imshow(heat.values, aspect="auto")
    ax.set_xticks(np.arange(heat.shape[1]))
    ax.set_xticklabels([f"Subtype {c}" if str(c).isdigit() else str(c) for c in heat.columns])
    ax.set_yticks(np.arange(heat.shape[0]))
    ax.set_yticklabels(wrap_labels(heat.index.tolist(), width=25))
    ax.set_title("AlphaGenome regulatory-effect summary by subtype")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean absolute effect score")

    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)

    save_figure(fig, out_path)
    return out_path


# -----------------------------
# External validation figure
# -----------------------------


def find_external_files(project_root: Path) -> Dict[str, Optional[Path]]:
    return {
        "projected_counts": choose_best_path(
            find_files(project_root, ["projected", "subtype", "counts"], must_have_all=True)
            + find_files(project_root, ["projected", "subtype", "count"], must_have_all=True),
            preferred_tokens=["biofind", "projected", "subtype", "counts"],
        ),
        "feature_alignment": find_file(project_root, ["feature", "alignment", "summary"], must_have_all=True),
        "projection_cv": find_file(project_root, ["training", "projection", "cv", "summary"], must_have_all=True),
        "alignment_summary": choose_best_path(
            find_files(project_root, ["alignment", "summary"], must_have_all=False),
            preferred_tokens=["biofind", "k3", "alignment"],
        ),
        "signature_similarity": choose_best_path(
            find_files(project_root, ["signature", "similarity"], must_have_all=False),
            preferred_tokens=["project115", "signature", "similarity"],
        ),
        "projected_patients": choose_best_path(
            find_files(project_root, ["projected", "subtypes"], must_have_all=False),
            preferred_tokens=["biofind", "external", "projected", "subtypes"],
        ),
    }



def extract_simple_counts(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    # Case 1: explicit subtype + count columns.
    subtype_col = find_subtype_column(df)
    count_col = find_numeric_column(df, ["count", "n"])
    if subtype_col is not None and count_col is not None:
        out = df[[subtype_col, count_col]].copy()
        out.columns = ["subtype", "count"]
        out["count"] = pd.to_numeric(out["count"], errors="coerce")
        out = out.dropna()
        if not out.empty:
            return out

    # Case 2: a single row where count columns are encoded in headers.
    row = df.head(1).copy()
    potential: List[Tuple[str, float]] = []
    for c in df.columns:
        cn = normalize(c)
        if any(tok in cn for tok in ["subtype_0", "subtype0", "cluster_0", "cluster0", "0"]) or re.search(r"(?:subtype|cluster)_?[0-9]", cn):
            val = pd.to_numeric(row.iloc[0][c], errors="coerce")
            if pd.notna(val):
                potential.append((c, float(val)))
    if potential:
        out = pd.DataFrame({"subtype": [p[0] for p in potential], "count": [p[1] for p in potential]})
        return out
    return None



def make_external_validation_figure(project_root: Path, output_dir: Path) -> Optional[Path]:
    out_path = output_dir / "figure_external_validation.png"
    files = find_external_files(project_root)
    found_any = any(v is not None for v in files.values())
    if not found_any:
        log("External validation figure skipped: no external summary CSVs found.")
        return None

    panels = []

    projected_counts_df: Optional[pd.DataFrame] = None
    if files["projected_counts"] is not None:
        raw = normalize_columns(safe_read_csv(files["projected_counts"]))
        projected_counts_df = extract_simple_counts(raw)
        log(f"Using projected subtype counts: {files['projected_counts'].name}")

    feature_df: Optional[pd.DataFrame] = None
    if files["feature_alignment"] is not None:
        feature_df = normalize_columns(safe_read_csv(files["feature_alignment"]))
        log(f"Using feature alignment summary: {files['feature_alignment'].name}")

    sim_df: Optional[pd.DataFrame] = None
    if files["signature_similarity"] is not None:
        sim_df = normalize_columns(safe_read_csv(files["signature_similarity"]))
        log(f"Using signature similarity summary: {files['signature_similarity'].name}")
    elif files["alignment_summary"] is not None:
        sim_df = normalize_columns(safe_read_csv(files["alignment_summary"]))
        log(f"Using alignment summary: {files['alignment_summary'].name}")

    confidence_df: Optional[pd.DataFrame] = None
    if files["projected_patients"] is not None:
        confidence_df = normalize_columns(safe_read_csv(files["projected_patients"]))
        log(f"Using projected patient-level file: {files['projected_patients'].name}")

    n_panels = sum(x is not None for x in [projected_counts_df, feature_df, sim_df])
    if n_panels == 0:
        # fallback to a table image from whichever file exists first
        first_path = next(v for v in files.values() if v is not None)
        render_dataframe_table(normalize_columns(safe_read_csv(first_path)), "External validation summary", out_path)
        return out_path

    fig, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 5.5))
    if n_panels == 1:
        axes = [axes]

    idx = 0
    if projected_counts_df is not None:
        ax = axes[idx]
        temp = projected_counts_df.copy()
        temp = temp.sort_values("subtype", key=lambda s: s.astype(str))
        ax.bar(range(len(temp)), temp["count"].values)
        ax.set_xticks(range(len(temp)))
        ax.set_xticklabels(wrap_labels(temp["subtype"].tolist(), width=12))
        ax.set_title("Projected external subtype counts")
        ax.set_ylabel("Count")
        ax.grid(True, axis="y", alpha=0.25)
        for i, v in enumerate(temp["count"].values):
            ax.text(i, v, f"{int(v)}" if float(v).is_integer() else f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        idx += 1

    if feature_df is not None:
        ax = axes[idx]
        # try to identify retained/missing/extra-style fields
        names = []
        vals = []
        first = feature_df.head(1)
        for key in ["retained", "matched", "shared", "missing", "filled", "extra", "ignored"]:
            col = find_numeric_column(feature_df, [key])
            if col is not None:
                val = pd.to_numeric(first.iloc[0][col], errors="coerce")
                if pd.notna(val):
                    names.append(humanize_col(col))
                    vals.append(float(val))
        if not vals:
            render_dataframe_table(feature_df, "Feature alignment summary", output_dir / "_tmp_feature_alignment_table.png")
            ax.axis("off")
            ax.text(0.5, 0.5, "Feature alignment summary available\nin CSV output", ha="center", va="center")
            ax.set_title("Feature alignment summary")
        else:
            ax.bar(range(len(vals)), vals)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(wrap_labels(names, width=16))
            ax.set_title("External feature-space alignment")
            ax.set_ylabel("Count")
            ax.grid(True, axis="y", alpha=0.25)
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
        idx += 1

    if sim_df is not None:
        ax = axes[idx]
        # try to pick similarity-like numeric metrics
        num_cols = []
        for c in sim_df.columns:
            if pd.to_numeric(sim_df[c], errors="coerce").notna().sum() > 0 and any(
                tok in normalize(c) for tok in ["similarity", "correlation", "ari", "nmi", "agreement", "accuracy"]
            ):
                num_cols.append(c)
        if num_cols:
            first = sim_df.head(1)
            vals = [float(pd.to_numeric(first.iloc[0][c], errors="coerce")) for c in num_cols if pd.notna(pd.to_numeric(first.iloc[0][c], errors="coerce"))]
            labs = [humanize_col(c) for c in num_cols[:len(vals)]]
            ax.bar(range(len(vals)), vals)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(wrap_labels(labs, width=18))
            ax.set_title("External signature / alignment metrics")
            ax.set_ylabel("Metric value")
            ax.grid(True, axis="y", alpha=0.25)
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        else:
            render_dataframe_table(sim_df, "External signature summary", output_dir / "_tmp_external_signature_table.png")
            ax.axis("off")
            ax.text(0.5, 0.5, "Signature/alignment summary available\nin CSV output", ha="center", va="center")
            ax.set_title("External signature / alignment metrics")

    fig.suptitle("External transportability and replication summary", fontsize=14, y=1.02)
    save_figure(fig, out_path)
    return out_path


# -----------------------------
# Run all
# -----------------------------


def build_all_figures(project_root: Path, output_dir: Path) -> List[Path]:
    ensure_output_dir(output_dir)
    created: List[Path] = []

    builders = [
        make_clinical_progression_figure,
        make_prediction_added_value_figure,
        make_ancestry_sensitivity_figure,
        make_alphagenome_summary_figure,
        make_external_validation_figure,
    ]

    for builder in builders:
        try:
            path = builder(project_root, output_dir)
            if path is not None:
                created.append(path)
        except Exception as e:
            log(f"{builder.__name__} failed: {e}")

    return created



def main() -> None:
    parser = argparse.ArgumentParser(description="Generate manuscript figures from PD project CSV outputs.")
    parser.add_argument("--project-root", type=str, default=".", help="Root folder of the Parkinsons-ML-Project")
    parser.add_argument("--output-dir", type=str, default="paper_figures_generated", help="Folder where figures will be saved")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    log(f"Project root: {project_root}")
    log(f"Output dir: {output_dir}")
    created = build_all_figures(project_root, output_dir)

    print("\nGenerated figures:")
    if created:
        for p in created:
            print(f" - {p}")
    else:
        print(" - none")
        print("Check that you are pointing to the correct project root and that the CSV files are present.")


if __name__ == "__main__":
    main()
