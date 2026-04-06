
#!/usr/bin/env python3
"""
Standalone external validation for the Parkinson's Disease genetic subtype project.

Purpose
-------
Keep external validation outside the frozen discovery pipeline while still
using the exact frozen discovery artifacts (k=3) for locked projection.

Main branches
-------------
1) LOCKED PROJECTION
   - Train a locked multiclass subtype assignment model on discovery pathways
   - Align an external pathway matrix to the frozen discovery feature space
   - Project external patients into the locked subtype space
   - Save projected subtype labels and probabilities

2) OPTIONAL EXTERNAL PATHWAY REBUILD
   - If an external pathway matrix is not available, rebuild one from an
     external patient-by-gene matrix using the frozen Reactome mapping and
     the frozen retained pathway feature set from discovery

3) OPTIONAL EXTERNAL CLINICAL REPLICATION
   - Merge projected subtype labels with available external phenotype files
   - Restrict to idiopathic PD if primary diagnosis is available
   - Produce baseline subtype summaries and simple association tests for:
       * diagnosis composition
       * screening demographics
       * UPDRS III post-dose motor total
       * PD medication use
       * MoCA
       * Modified Schwab & England ADL
       * any easily parsable PD Features columns

Outputs
-------
Creates an output directory with:
- external_projected_subtypes.csv
- external_projected_subtype_counts.csv
- external_projected_subtype_prevalence.csv
- feature_alignment_summary.csv
- training_pathway_signatures.csv
- external_projected_pathway_signatures.csv
- external_vs_training_signature_similarity.csv
- external_projected_with_clinical.csv (if phenotype files available)
- external_baseline_continuous_tests.csv (if phenotype files available)
- external_baseline_categorical_tests.csv (if phenotype files available)
- external_validation_summary.txt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE_DEFAULT = 123


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def as_patient_id_series(s: pd.Series) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce")
    mask = out.notna()
    result = pd.Series(index=s.index, dtype="object")
    result.loc[mask] = out.loc[mask].astype(int).astype(str)
    result.loc[~mask] = s.loc[~mask].astype(str).str.strip()
    return result.astype(str)


def ensure_patient_id(
    df: pd.DataFrame,
    preferred: Iterable[str] = ("Patient_ID", "PATNO", "IID", "ID"),
) -> pd.DataFrame:
    out = df.copy()
    found = None
    for c in preferred:
        if c in out.columns:
            found = c
            break
    if found is None:
        found = out.columns[0]
    if found != "Patient_ID":
        out = out.rename(columns={found: "Patient_ID"})
    out["Patient_ID"] = as_patient_id_series(out["Patient_ID"])
    out = out.dropna(subset=["Patient_ID"]).drop_duplicates(subset=["Patient_ID"]).copy()
    out = out.sort_values("Patient_ID").reset_index(drop=True)
    return out


def parse_mmYYYY(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
    out = pd.to_datetime(s, format="%m/%Y", errors="coerce")
    missing = out.isna() & s.notna()
    if missing.any():
        out.loc[missing] = pd.to_datetime(s.loc[missing], format="%m/%d/%Y", errors="coerce")
    missing = out.isna() & s.notna()
    if missing.any():
        out.loc[missing] = pd.to_datetime(s.loc[missing], errors="coerce")
    return out


def to_numeric_or_nan(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def choose_baseline_record(df: pd.DataFrame) -> pd.DataFrame:
    out = ensure_patient_id(df, preferred=("PATNO", "Patient_ID"))
    if "EVENT_ID" not in out.columns:
        return out.drop_duplicates("Patient_ID", keep="first").copy()

    event = out["EVENT_ID"].astype(str).str.upper().str.strip()
    out["__is_bl__"] = (event == "BL").astype(int)
    date_col = None
    for c in ["CONSNTDT", "INFODT", "EXAMDT"]:
        if c in out.columns:
            out[f"{c}_PARSED"] = parse_mmYYYY(out[c])
            if date_col is None:
                date_col = f"{c}_PARSED"

    sort_cols = ["Patient_ID", "__is_bl__"]
    ascending = [True, False]
    if date_col is not None:
        sort_cols.append(date_col)
        ascending.append(True)

    out = out.sort_values(sort_cols, ascending=ascending, na_position="last")
    out = out.drop_duplicates("Patient_ID", keep="first").drop(columns=["__is_bl__"])
    return out


def choose_first_present(cols: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    cols = list(cols)
    for c in candidates:
        if c in cols:
            return c
    return None


def cluster_counts(series: pd.Series) -> pd.DataFrame:
    counts = series.value_counts(dropna=False).sort_index().rename("Count").reset_index()
    counts.columns = ["Subtype", "Count"]
    counts["Fraction"] = counts["Count"] / counts["Count"].sum()
    return counts


# ---------------------------------------------------------------------
# Training / discovery loading
# ---------------------------------------------------------------------
def load_training_pathways(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = ensure_patient_id(df)
    feature_cols = [c for c in df.columns if c != "Patient_ID"]
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_training_subtypes(path: Path, confidence_path: Optional[Path], train_on_high_conf_only: bool) -> pd.DataFrame:
    sub = pd.read_csv(path, low_memory=False)
    sub = ensure_patient_id(sub)
    if "Subtype" not in sub.columns:
        raise ValueError(f"Subtype column not found in {path}")

    sub["Subtype"] = pd.to_numeric(sub["Subtype"], errors="coerce")
    sub = sub.dropna(subset=["Subtype"]).copy()
    sub["Subtype"] = sub["Subtype"].astype(int)

    if confidence_path is not None and confidence_path.exists():
        conf = pd.read_csv(confidence_path, low_memory=False)
        conf = ensure_patient_id(conf)
        keep = [c for c in ["Patient_ID", "High_Confidence", "GMM_Max_Prob"] if c in conf.columns]
        if keep:
            sub = sub.merge(conf[keep].drop_duplicates("Patient_ID"), on="Patient_ID", how="left")

    if train_on_high_conf_only and "High_Confidence" in sub.columns:
        before = len(sub)
        sub["High_Confidence"] = pd.to_numeric(sub["High_Confidence"], errors="coerce").fillna(0).astype(int)
        sub = sub[sub["High_Confidence"] == 1].copy()
        log(f"Restricted training labels to high-confidence patients: {len(sub)} / {before}")

    return sub.drop_duplicates("Patient_ID").copy()


def build_training_signature_table(training_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    sig = training_df.groupby("Subtype")[feature_cols].mean().sort_index().T
    sig.columns = [f"Subtype_{c}" for c in sig.columns]
    sig["Max_Mean"] = sig.max(axis=1)
    sig["Min_Mean"] = sig.min(axis=1)
    sig["Range"] = sig["Max_Mean"] - sig["Min_Mean"]
    return sig.sort_values("Range", ascending=False)


# ---------------------------------------------------------------------
# External pathway handling
# ---------------------------------------------------------------------
def load_pathway_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = ensure_patient_id(df)
    feature_cols = [c for c in df.columns if c != "Patient_ID"]
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_gene_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = ensure_patient_id(df)
    gene_cols = [c for c in df.columns if c != "Patient_ID"]
    rename_map = {g: str(g).strip().upper() for g in gene_cols}
    df = df.rename(columns=rename_map)
    gene_cols = [c for c in df.columns if c != "Patient_ID"]
    for c in gene_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df


def build_pathway_matrix_from_gene_matrix(
    gene_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    target_pathways: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mapping = mapping_df.copy()
    mapping["gene_symbol"] = mapping["gene_symbol"].astype(str).str.upper().str.strip()
    mapping["pathway_name"] = mapping["pathway_name"].astype(str).str.strip()

    gene_cols = [c for c in gene_df.columns if c != "Patient_ID"]
    gene_set = set(gene_cols)

    rows = []
    out = pd.DataFrame({"Patient_ID": gene_df["Patient_ID"].copy()})
    for pathway in target_pathways:
        genes = sorted(set(mapping.loc[mapping["pathway_name"] == pathway, "gene_symbol"].tolist()) & gene_set)
        rows.append({
            "pathway_name": pathway,
            "matched_gene_count": len(genes),
            "matched_genes": ";".join(genes),
        })
        if len(genes) == 0:
            out[pathway] = np.nan
        else:
            out[pathway] = gene_df[genes].mean(axis=1)

    qc = pd.DataFrame(rows).sort_values(["matched_gene_count", "pathway_name"], ascending=[False, True])
    return out, qc


def standardize_external_raw_pathways_with_training(
    training_gene_df: pd.DataFrame,
    external_gene_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    target_pathways: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_raw, train_qc = build_pathway_matrix_from_gene_matrix(training_gene_df, mapping_df, target_pathways)
    ext_raw, ext_qc = build_pathway_matrix_from_gene_matrix(external_gene_df, mapping_df, target_pathways)

    feature_cols = [c for c in train_raw.columns if c != "Patient_ID"]
    means = train_raw[feature_cols].mean(axis=0)
    stds = train_raw[feature_cols].std(axis=0).replace(0, 1)

    ext_std = ext_raw.copy()
    ext_std[feature_cols] = (ext_std[feature_cols] - means) / stds
    ext_std[feature_cols] = ext_std[feature_cols].fillna(0.0)
    return ext_std, train_qc, ext_qc


def align_external_features(external_df: pd.DataFrame, target_feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = external_df.copy()
    existing_features = [c for c in out.columns if c != "Patient_ID"]

    missing = [c for c in target_feature_cols if c not in out.columns]
    extra = [c for c in existing_features if c not in target_feature_cols]
    overlap = [c for c in target_feature_cols if c in out.columns]

    for c in missing:
        out[c] = 0.0

    out = out[["Patient_ID"] + target_feature_cols].copy()
    out[target_feature_cols] = out[target_feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    summary = pd.DataFrame({
        "Metric": [
            "n_external_patients",
            "n_target_features",
            "n_overlapping_features",
            "n_missing_features_filled_with_zero",
            "n_extra_external_features_ignored",
        ],
        "Value": [
            int(out.shape[0]),
            int(len(target_feature_cols)),
            int(len(overlap)),
            int(len(missing)),
            int(len(extra)),
        ]
    })

    if missing:
        summary = pd.concat([
            summary,
            pd.DataFrame({"Metric": [f"missing_feature::{c}" for c in missing], "Value": [1] * len(missing)})
        ], ignore_index=True)

    if extra:
        summary = pd.concat([
            summary,
            pd.DataFrame({"Metric": [f"extra_external_feature::{c}" for c in extra], "Value": [1] * len(extra)})
        ], ignore_index=True)

    return out, summary


# ---------------------------------------------------------------------
# Locked projection model
# ---------------------------------------------------------------------
def fit_locked_projection_model(training_merged: pd.DataFrame, feature_cols: list[str], random_state: int) -> Pipeline:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="lbfgs",
            max_iter=5000,
            random_state=random_state,
        )),
    ])
    model.fit(training_merged[feature_cols], training_merged["Subtype"])
    return model


def project_external_patients(
    model: Pipeline,
    external_df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    x = external_df[feature_cols].copy()
    pred = model.predict(x)
    prob = model.predict_proba(x)
    classes_ = list(model.named_steps["clf"].classes_)
    classes_arr = np.asarray(classes_)

    out = external_df[["Patient_ID"]].copy()
    out["Projected_Subtype"] = pred
    for i, cls in enumerate(classes_):
        out[f"Pred_Prob_Subtype_{cls}"] = prob[:, i]

    prob_cols = [f"Pred_Prob_Subtype_{c}" for c in classes_]
    prob_mat = out[prob_cols].to_numpy(dtype=float)
    order = np.argsort(prob_mat, axis=1)
    out["Pred_Max_Prob"] = prob_mat.max(axis=1)
    out["Pred_Second_Prob"] = np.sort(prob_mat, axis=1)[:, -2] if prob_mat.shape[1] > 1 else 0.0
    out["Pred_Prob_Margin"] = out["Pred_Max_Prob"] - out["Pred_Second_Prob"]
    out["Pred_Top1_Subtype"] = classes_arr[order[:, -1]]
    out["Pred_Top2_Subtype"] = classes_arr[order[:, -2]] if prob_mat.shape[1] > 1 else classes_arr[order[:, -1]]
    return out


def add_subtype_support_metrics(
    projected_df: pd.DataFrame,
    external_aligned: pd.DataFrame,
    training_df: pd.DataFrame,
    feature_cols: list[str],
    model: Pipeline,
    subtype_of_interest: int = 1,
    subtype_prob_threshold: float = 0.20,
    subtype_prob_floor: float = 0.15,
    distance_tolerance_frac: float = 0.10,
    corr_tolerance_abs: float = 0.05,
) -> pd.DataFrame:
    out = projected_df.merge(external_aligned, on="Patient_ID", how="left")

    scaler = model.named_steps["scaler"]
    train_scaled = scaler.transform(training_df[feature_cols])
    ext_scaled = scaler.transform(out[feature_cols])

    train_centroids = pd.DataFrame(train_scaled, columns=feature_cols).groupby(training_df["Subtype"].values).mean().sort_index()
    train_signatures = training_df.groupby("Subtype")[feature_cols].mean().sort_index()

    # Per-subtype distances in scaled space and pathway correlations in frozen pathway space
    for subtype in train_centroids.index.tolist():
        centroid = train_centroids.loc[subtype, feature_cols].to_numpy(dtype=float)
        dists = np.sqrt(((ext_scaled - centroid) ** 2).sum(axis=1))
        out[f"Dist_To_Subtype_{int(subtype)}"] = dists

        sig = train_signatures.loc[subtype, feature_cols].to_numpy(dtype=float)
        corrs = []
        for row in out[feature_cols].to_numpy(dtype=float):
            if np.std(row) == 0 or np.std(sig) == 0 or not (np.isfinite(row).all() and np.isfinite(sig).all()):
                corrs.append(np.nan)
            else:
                corrs.append(float(np.corrcoef(row, sig)[0, 1]))
        out[f"PathwayCorr_To_Subtype_{int(subtype)}"] = corrs

    dist_cols = [c for c in out.columns if c.startswith("Dist_To_Subtype_")]
    corr_cols = [c for c in out.columns if c.startswith("PathwayCorr_To_Subtype_")]

    out["Nearest_Centroid_Subtype"] = (
        out[dist_cols].idxmin(axis=1).str.replace("Dist_To_Subtype_", "", regex=False).astype(int)
    )
    out["Best_PathwayCorr_Subtype"] = (
        out[corr_cols].idxmax(axis=1).str.replace("PathwayCorr_To_Subtype_", "", regex=False).astype(int)
    )

    subtype_prob_col = f"Pred_Prob_Subtype_{subtype_of_interest}"
    subtype_dist_col = f"Dist_To_Subtype_{subtype_of_interest}"
    subtype_corr_col = f"PathwayCorr_To_Subtype_{subtype_of_interest}"

    if subtype_prob_col not in out.columns:
        out[subtype_prob_col] = 0.0

    out["Subtype1_Prob"] = pd.to_numeric(out[subtype_prob_col], errors="coerce").fillna(0.0)
    out["Subtype1_Distance"] = pd.to_numeric(out[subtype_dist_col], errors="coerce")
    out["Subtype1_PathwayCorr"] = pd.to_numeric(out[subtype_corr_col], errors="coerce")

    best_dist = out[dist_cols].min(axis=1)
    best_corr = out[corr_cols].max(axis=1)

    out["Subtype1_Prob_Evidence"] = (
        (out["Subtype1_Prob"] >= subtype_prob_threshold)
        | ((out["Pred_Top2_Subtype"] == subtype_of_interest) & (out["Subtype1_Prob"] >= subtype_prob_floor))
    ).astype(int)
    out["Subtype1_Centroid_Evidence"] = (
        (out["Nearest_Centroid_Subtype"] == subtype_of_interest)
        | (out["Subtype1_Distance"] <= best_dist * (1.0 + distance_tolerance_frac))
    ).astype(int)
    out["Subtype1_Pathway_Evidence"] = (
        (out["Best_PathwayCorr_Subtype"] == subtype_of_interest)
        | (out["Subtype1_PathwayCorr"] >= best_corr - corr_tolerance_abs)
    ).astype(int)

    # Composite support score for ranking possible subtype-1-like external patients
    n = max(len(out), 1)
    prob_rank = out["Subtype1_Prob"].rank(method="average", pct=True)
    dist_rank = 1.0 - out["Subtype1_Distance"].rank(method="average", pct=True)
    corr_rank = out["Subtype1_PathwayCorr"].fillna(-2.0).rank(method="average", pct=True)
    out["Subtype1_Support_Score"] = 0.50 * prob_rank + 0.25 * dist_rank + 0.25 * corr_rank

    out["Subtype1_Support_Count"] = out[[
        "Subtype1_Prob_Evidence",
        "Subtype1_Centroid_Evidence",
        "Subtype1_Pathway_Evidence",
    ]].sum(axis=1)

    out["Subtype1_Candidate_Flag"] = (
        (out["Subtype1_Support_Count"] >= 2) & (out["Subtype1_Prob"] >= subtype_prob_floor)
    ).astype(int)

    # Sensitivity-only rescue label: never overwrite the primary projected label.
    out["Projected_Subtype_Sensitivity"] = out["Projected_Subtype"]
    no_hard_subtype1 = int((out["Projected_Subtype"] == subtype_of_interest).sum()) == 0
    rescue_mask = (
        no_hard_subtype1
        & (out["Subtype1_Candidate_Flag"] == 1)
        & (out["Subtype1_Prob"] >= subtype_prob_threshold)
        & ((out["Nearest_Centroid_Subtype"] == subtype_of_interest) | (out["Best_PathwayCorr_Subtype"] == subtype_of_interest))
    )
    out["Subtype1_Rescued_Flag"] = rescue_mask.astype(int)
    out.loc[rescue_mask, "Projected_Subtype_Sensitivity"] = subtype_of_interest

    drop_cols = feature_cols
    out = out.drop(columns=drop_cols, errors="ignore")
    return out


def run_external_unsupervised_k3(
    external_aligned: pd.DataFrame,
    feature_cols: list[str],
    training_df: pd.DataFrame,
    random_state: int,
    n_clusters: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x = external_aligned[feature_cols].copy().apply(pd.to_numeric, errors="coerce").fillna(0.0)
    x_scaled = StandardScaler().fit_transform(x)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=50, max_iter=500)
    labels = km.fit_predict(x_scaled)

    assignments = external_aligned[["Patient_ID"]].copy()
    assignments["External_Unsupervised_Cluster"] = labels.astype(int)

    ext_sig_mat = assignments.merge(external_aligned, on="Patient_ID", how="left").groupby("External_Unsupervised_Cluster")[feature_cols].mean().sort_index()
    train_sig_mat = training_df.groupby("Subtype")[feature_cols].mean().sort_index()

    sim_rows = []
    mapping_rows = []
    for e_sub in ext_sig_mat.index:
        best_train = None
        best_corr = -np.inf
        for t_sub in train_sig_mat.index:
            a = np.asarray(ext_sig_mat.loc[e_sub, feature_cols], dtype=float)
            b = np.asarray(train_sig_mat.loc[t_sub, feature_cols], dtype=float)
            if np.isfinite(a).all() and np.isfinite(b).all() and np.std(a) > 0 and np.std(b) > 0:
                corr = float(np.corrcoef(a, b)[0, 1])
            else:
                corr = np.nan
            sim_rows.append({
                "External_Unsupervised_Cluster": int(e_sub),
                "Training_Subtype": int(t_sub),
                "Pathway_Profile_PearsonR": corr,
            })
            if np.isfinite(corr) and corr > best_corr:
                best_corr = corr
                best_train = int(t_sub)
        mapping_rows.append({
            "External_Unsupervised_Cluster": int(e_sub),
            "Mapped_Training_Subtype": best_train,
            "Best_Pathway_Profile_PearsonR": best_corr,
        })

    mapping_df = pd.DataFrame(mapping_rows)
    assignments = assignments.merge(mapping_df, on="External_Unsupervised_Cluster", how="left")
    return assignments, pd.DataFrame(sim_rows).sort_values(["External_Unsupervised_Cluster", "Pathway_Profile_PearsonR"], ascending=[True, False]), mapping_df


# ---------------------------------------------------------------------
# Phenotype loaders
# ---------------------------------------------------------------------
PRIMARY_DIAG_MAP = {
    "01": "Idiopathic PD",
    "07": "Essential tremor",
    "16": "Vascular parkinsonism",
    "17": "No PD nor other neurological disorder",
    "97": "Other neurological disorder(s)",
}

SCREEN_APPRDX_MAP = {
    "1": "Parkinson's disease",
    "2": "Healthy Control",
}

GENDER_MAP = {
    "0": "Female",
    "1": "Female",
    "2": "Male",
}


def load_primary_diagnosis(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    need = [c for c in ["PATNO", "EVENT_ID", "INFODT", "PRIMDIAG", "OTHNEURO"] if c in df.columns]
    df = choose_baseline_record(df[need].copy())
    df["PRIMDIAG"] = df["PRIMDIAG"].astype(str).str.zfill(2)
    df["Primary_Diagnosis_Label"] = df["PRIMDIAG"].map(PRIMARY_DIAG_MAP).fillna(df["PRIMDIAG"])
    df["Idiopathic_PD"] = (df["PRIMDIAG"] == "01").astype(int)
    return df[["Patient_ID", "PRIMDIAG", "Primary_Diagnosis_Label", "Idiopathic_PD"]].copy()


def load_screening_demographics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    keep = [c for c in ["PATNO", "EVENT_ID", "CONSNTDT", "INFODT", "BIRTHDT", "GENDER", "APPRDX"] if c in df.columns]
    df = choose_baseline_record(df[keep].copy())
    out = df[["Patient_ID"]].copy()
    if "GENDER" in df.columns:
        out["Sex"] = df["GENDER"].astype(str).map(GENDER_MAP).fillna(df["GENDER"])
    if "APPRDX" in df.columns:
        out["APPRDX_Label"] = df["APPRDX"].astype(str).map(SCREEN_APPRDX_MAP).fillna(df["APPRDX"])
    birth_year = pd.to_numeric(df.get("BIRTHDT"), errors="coerce")
    ref_year = None
    for c in ["CONSNTDT", "INFODT"]:
        if c in df.columns:
            parsed = parse_mmYYYY(df[c])
            if parsed.notna().any():
                ref_year = parsed.dt.year
                break
    if ref_year is not None:
        out["Age_Approx"] = pd.to_numeric(ref_year, errors="coerce") - birth_year
    return out


def load_guid(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    keep = [c for c in ["PATNO", "GUID", "OBTNUID"] if c in df.columns]
    df = ensure_patient_id(df[keep].copy(), preferred=("PATNO", "Patient_ID"))
    return df.drop_duplicates("Patient_ID").copy()


NUPDRS3_ITEM_COLS = [
    "NP3SPCH", "NP3FACXP", "NP3RIGN", "NP3RIGRU", "NP3RIGLU", "PN3RIGRL",
    "NP3RIGLL", "NP3FTAPR", "NP3FTAPL", "NP3HMOVR", "NP3HMOVL", "NP3PRSPR",
    "NP3PRSPL", "NP3TTAPR", "NP3TTAPL", "NP3LGAGR", "NP3LGAGL", "NP3RISNG",
    "NP3GAIT", "NP3FRZGT", "NP3PSTBL", "NP3POSTR", "NP3BRADY", "NP3PTRMR",
    "NP3PTRML", "NP3KTRMR", "NP3KTRML", "NP3RTARU", "NP3RTALU", "NP3RTARL",
    "NP3RTALL", "NP3RTALJ", "NP3RTCON",
]


def load_mds_updrs3(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    keep = [c for c in ["PATNO", "EVENT_ID", "INFODT", "NHY"] + [x for x in NUPDRS3_ITEM_COLS if x in df.columns] if c in df.columns]
    df = choose_baseline_record(df[keep].copy())
    numeric_cols = [c for c in ["NHY"] + [x for x in NUPDRS3_ITEM_COLS if x in df.columns] if c in df.columns]
    df = to_numeric_or_nan(df, numeric_cols)
    out = df[["Patient_ID"]].copy()
    item_cols = [c for c in NUPDRS3_ITEM_COLS if c in df.columns]
    if item_cols:
        out["External_UPDRS3_Total"] = df[item_cols].sum(axis=1, min_count=1)
    if "NHY" in df.columns:
        out["External_HY"] = df["NHY"]
    return out


def load_pd_medication(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    keep = [c for c in ["PATNO", "EVENT_ID", "INFODT", "PDMEDYN", "ONLDOPA", "ONDOPAG", "ONAMANTD", "ONMAOBIH", "ONOTHER"] if c in df.columns]
    df = choose_baseline_record(df[keep].copy())
    df = to_numeric_or_nan(df, [c for c in keep if c not in {"PATNO", "EVENT_ID", "INFODT"}])
    out = df[["Patient_ID"]].copy()
    rename = {
        "PDMEDYN": "PDMed_Any",
        "ONLDOPA": "PDMed_Levodopa",
        "ONDOPAG": "PDMed_DopamineAgonist",
        "ONAMANTD": "PDMed_Amantadine",
        "ONMAOBIH": "PDMed_MAOBI",
        "ONOTHER": "PDMed_Other",
    }
    for old, new in rename.items():
        if old in df.columns:
            out[new] = df[old]
    return out


def load_moca(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    score_candidates = [c for c in df.columns if "TOT" in c.upper() or "MOCA" in c.upper()]
    score_col = choose_first_present(score_candidates, score_candidates)  # first candidate
    keep = [c for c in ["PATNO", "EVENT_ID", "INFODT"] if c in df.columns]
    if score_col is not None:
        keep.append(score_col)
    df = choose_baseline_record(df[keep].copy())
    out = df[["Patient_ID"]].copy()
    if score_col is not None:
        out["External_MoCA_Total"] = pd.to_numeric(df[score_col], errors="coerce")
    return out


def load_modified_schwab_adl(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    candidates = [c for c in df.columns if ("ADL" in c.upper()) or ("SEADL" in c.upper()) or ("SCHWAB" in c.upper())]
    score_col = choose_first_present(candidates, candidates)
    keep = [c for c in ["PATNO", "EVENT_ID", "INFODT"] if c in df.columns]
    if score_col is not None:
        keep.append(score_col)
    df = choose_baseline_record(df[keep].copy())
    out = df[["Patient_ID"]].copy()
    if score_col is not None:
        out["External_Schwab_ADL"] = pd.to_numeric(df[score_col], errors="coerce")
    return out


def load_pd_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df = choose_baseline_record(df)
    out = df[["Patient_ID"]].copy()

    candidate_cols = []
    for c in df.columns:
        cu = c.upper()
        if c in {"Patient_ID", "PATNO", "EVENT_ID", "INFODT"}:
            continue
        if any(key in cu for key in ["TREMOR", "RIGID", "BRADY", "POST", "GAIT", "FREEZ", "FALL", "PIGD", "SIDE", "DOM"]):
            candidate_cols.append(c)

    for c in candidate_cols[:15]:
        numeric = pd.to_numeric(df[c], errors="coerce")
        if numeric.notna().any():
            out[f"PDFeatures__{c}"] = numeric
        else:
            out[f"PDFeatures__{c}"] = df[c].astype(str)
    return out


def merge_optional_clinical_tables(args: argparse.Namespace, projected_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    merged = projected_df.copy()
    notes: list[str] = []

    def try_merge(label: str, path_str: Optional[str], loader) -> None:
        nonlocal merged, notes
        if not path_str:
            return
        p = Path(path_str)
        if not p.exists():
            notes.append(f"{label}: file not found -> {p}")
            return
        try:
            part = loader(p)
            merged = merged.merge(part, on="Patient_ID", how="left")
            notes.append(f"{label}: merged {part.shape[0]} rows from {p.name}")
        except Exception as e:
            notes.append(f"{label}: failed to load {p.name}: {e}")

    try_merge("Primary Diagnosis", args.primary_diagnosis, load_primary_diagnosis)
    try_merge("Screening Demographics", args.screening_demographics, load_screening_demographics)
    try_merge("Global Unique ID", args.global_unique_id, load_guid)
    try_merge("MDS-UPDRS III", args.mds_updrs3, load_mds_updrs3)
    try_merge("Use of PD Medication", args.pd_medication, load_pd_medication)
    try_merge("MoCA", args.moca, load_moca)
    try_merge("Modified Schwab & England ADL", args.modified_schwab_adl, load_modified_schwab_adl)
    try_merge("PD Features", args.pd_features, load_pd_features)

    return merged, notes


# ---------------------------------------------------------------------
# Simple external association testing
# ---------------------------------------------------------------------
def continuous_test_table(df: pd.DataFrame, subtype_col: str, outcomes: list[str]) -> pd.DataFrame:
    rows = []
    for outcome in outcomes:
        if outcome not in df.columns:
            continue
        d = df[[subtype_col, outcome]].copy()
        d[outcome] = pd.to_numeric(d[outcome], errors="coerce")
        d = d.dropna()
        if d.empty:
            continue
        groups = [g[outcome].dropna().values for _, g in d.groupby(subtype_col)]
        groups = [g for g in groups if len(g) > 0]

        kw_p = np.nan
        if len(groups) >= 2:
            try:
                kw_p = stats.kruskal(*groups).pvalue
            except Exception:
                pass

        row = {
            "Outcome": outcome,
            "N": int(d.shape[0]),
            "KW_p": kw_p,
        }
        means = d.groupby(subtype_col)[outcome].mean().to_dict()
        counts = d.groupby(subtype_col)[outcome].size().to_dict()
        for subtype in sorted(d[subtype_col].dropna().unique().tolist()):
            row[f"Mean_Subtype_{subtype}"] = means.get(subtype, np.nan)
            row[f"N_Subtype_{subtype}"] = counts.get(subtype, 0)
        rows.append(row)
    return pd.DataFrame(rows)


def categorical_test_table(df: pd.DataFrame, subtype_col: str, outcomes: list[str]) -> pd.DataFrame:
    rows = []
    for outcome in outcomes:
        if outcome not in df.columns:
            continue
        d = df[[subtype_col, outcome]].copy().dropna()
        if d.empty:
            continue
        try:
            table = pd.crosstab(d[subtype_col], d[outcome])
            chi2, p, dof, expected = stats.chi2_contingency(table)
        except Exception:
            p = np.nan
            table = pd.crosstab(d[subtype_col], d[outcome])

        row = {
            "Outcome": outcome,
            "N": int(d.shape[0]),
            "Chi2_p": p,
            "Levels": "; ".join([str(x) for x in table.columns.tolist()]),
        }
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone external validation for the PD subtype project.")

    parser.add_argument("--train-pathways", default="patient_by_pathway_burden.csv")
    parser.add_argument("--train-subtypes", default="step3_patient_subtypes.csv")
    parser.add_argument("--train-confidence", default="step3_patient_subtypes_with_confidence.csv")
    parser.add_argument("--train-gene-matrix", default="patient_by_gene_matrix.csv")
    parser.add_argument("--reactome-mapping", default="reactome_gene_to_pathway_mapping.csv")

    parser.add_argument("--external-pathways", default="biofind_patient_by_pathway_burden.csv")
    parser.add_argument("--external-gene-matrix", default="biofind_patient_by_gene_matrix.csv")
    parser.add_argument("--external-pathways-already-standardized", action="store_true")

    parser.add_argument("--primary-diagnosis", default="Primary_Diagnosis_21Mar2026.csv")
    parser.add_argument("--screening-demographics", default="Screening_Demographics_21Mar2026.csv")
    parser.add_argument("--global-unique-id", default="Global_Unique_ID_21Mar2026.csv")
    parser.add_argument("--mds-updrs3", default="MDS_UPDRS_Part_III__Post_Dose__21Mar2026.csv")
    parser.add_argument("--pd-medication", default="Use_of_PD_Medication_21Mar2026.csv")
    parser.add_argument("--moca", default="Montreal_Cognitive_Assessment__MoCA__21Mar2026.csv")
    parser.add_argument("--pd-features", default="PD_Features_21Mar2026.csv")
    parser.add_argument("--modified-schwab-adl", default="Modified_Schwab___England_ADL_21Mar2026.csv")

    parser.add_argument("--restrict-to-idiopathic-pd", action="store_true", default=True)
    parser.add_argument("--use-high-confidence-training-only", action="store_true")
    parser.add_argument("--run-external-unsupervised-k3", action="store_true", default=True)
    parser.add_argument("--subtype1-prob-threshold", type=float, default=0.20)
    parser.add_argument("--subtype1-prob-floor", type=float, default=0.15)
    parser.add_argument("--subtype1-distance-tolerance-frac", type=float, default=0.10)
    parser.add_argument("--subtype1-corr-tolerance-abs", type=float, default=0.05)
    parser.add_argument("--output-dir", default="external_validation_outputs_k3")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE_DEFAULT)
    return parser.parse_args()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> int:
    args = parse_args()

    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)

    log("Loading frozen discovery artifacts...")
    train_pathways = load_training_pathways(Path(args.train_pathways))
    train_subtypes = load_training_subtypes(
        Path(args.train_subtypes),
        Path(args.train_confidence) if args.train_confidence else None,
        args.use_high_confidence_training_only,
    )

    training = train_subtypes.merge(train_pathways, on="Patient_ID", how="inner")
    training = training.drop_duplicates("Patient_ID").copy()

    feature_cols = [c for c in train_pathways.columns if c != "Patient_ID"]
    if not feature_cols:
        raise ValueError("No training pathway features were found.")

    log(f"Training patients with frozen subtype labels: {training.shape[0]}")
    log(f"Training subtype counts:\n{training['Subtype'].value_counts().sort_index()}")

    log("Preparing external feature matrix...")
    external_pathways_path = Path(args.external_pathways) if args.external_pathways else None
    external_gene_path = Path(args.external_gene_matrix) if args.external_gene_matrix else None
    mapping_path = Path(args.reactome_mapping)

    pathway_build_notes = []
    if external_pathways_path is not None and external_pathways_path.exists():
        external_features = load_pathway_matrix(external_pathways_path)
        pathway_build_notes.append(f"Loaded external pathway matrix: {external_pathways_path}")
    elif external_gene_path is not None and external_gene_path.exists():
        if not Path(args.train_gene_matrix).exists():
            raise FileNotFoundError(
                "External gene matrix was provided, but the training gene matrix is missing. "
                "This is needed to rebuild external pathways in the frozen feature space."
            )
        if not mapping_path.exists():
            raise FileNotFoundError("Reactome gene-to-pathway mapping file not found.")
        train_gene = load_gene_matrix(Path(args.train_gene_matrix))
        ext_gene = load_gene_matrix(external_gene_path)
        external_features, train_qc, ext_qc = standardize_external_raw_pathways_with_training(
            train_gene, ext_gene, pd.read_csv(mapping_path, low_memory=False), feature_cols
        )
        train_qc.to_csv(out_dir / "training_pathway_rebuild_gene_qc.csv", index=False)
        ext_qc.to_csv(out_dir / "external_pathway_rebuild_gene_qc.csv", index=False)
        pathway_build_notes.append(f"Rebuilt external pathway matrix from gene matrix: {external_gene_path}")
    else:
        raise FileNotFoundError(
            "No external feature file was found. Provide either --external-pathways "
            "or --external-gene-matrix."
        )

    external_aligned, alignment_summary = align_external_features(external_features, feature_cols)
    alignment_summary.to_csv(out_dir / "feature_alignment_summary.csv", index=False)

    log("Fitting locked projection model...")
    model = fit_locked_projection_model(training, feature_cols, args.random_state)

    log("Projecting external patients...")
    projected = project_external_patients(model, external_aligned, feature_cols)
    projected = add_subtype_support_metrics(
        projected,
        external_aligned,
        training,
        feature_cols,
        model,
        subtype_of_interest=1,
        subtype_prob_threshold=args.subtype1_prob_threshold,
        subtype_prob_floor=args.subtype1_prob_floor,
        distance_tolerance_frac=args.subtype1_distance_tolerance_frac,
        corr_tolerance_abs=args.subtype1_corr_tolerance_abs,
    )
    projected.to_csv(out_dir / "external_projected_subtypes.csv", index=False)
    projected.to_csv(out_dir / "external_projected_subtypes_with_support.csv", index=False)

    counts = cluster_counts(projected["Projected_Subtype"])
    counts.to_csv(out_dir / "external_projected_subtype_counts.csv", index=False)
    counts.to_csv(out_dir / "external_projected_subtype_prevalence.csv", index=False)

    sensitivity_counts = cluster_counts(projected["Projected_Subtype_Sensitivity"])
    sensitivity_counts.to_csv(out_dir / "external_projected_subtype_counts_sensitivity.csv", index=False)

    subtype1_candidates = projected[projected["Subtype1_Candidate_Flag"] == 1].copy()
    subtype1_candidates = subtype1_candidates.sort_values(
        ["Subtype1_Rescued_Flag", "Subtype1_Support_Score", "Subtype1_Prob"],
        ascending=[False, False, False],
    )
    subtype1_candidates.to_csv(out_dir / "external_subtype1_candidates.csv", index=False)

    if args.run_external_unsupervised_k3:
        unsup_assignments, unsup_similarity, unsup_mapping = run_external_unsupervised_k3(
            external_aligned, feature_cols, training, args.random_state, n_clusters=3
        )
        unsup_assignments.to_csv(out_dir / "external_unsupervised_k3_assignments.csv", index=False)
        cluster_counts(unsup_assignments["External_Unsupervised_Cluster"]).to_csv(
            out_dir / "external_unsupervised_k3_cluster_counts.csv", index=False
        )
        unsup_similarity.to_csv(out_dir / "external_unsupervised_k3_vs_training_signature_similarity.csv", index=False)
        unsup_mapping.to_csv(out_dir / "external_unsupervised_k3_cluster_mapping.csv", index=False)
    else:
        unsup_assignments = pd.DataFrame()
        unsup_similarity = pd.DataFrame()
        unsup_mapping = pd.DataFrame()

    # Biological signature comparison
    training_sig = build_training_signature_table(training, feature_cols)
    training_sig.to_csv(out_dir / "training_pathway_signatures.csv", index=True)

    external_sig = projected[["Patient_ID", "Projected_Subtype"]].merge(
        external_aligned, on="Patient_ID", how="inner"
    )
    ext_sig = external_sig.groupby("Projected_Subtype")[feature_cols].mean().sort_index().T
    ext_sig.columns = [f"Subtype_{c}" for c in ext_sig.columns]
    ext_sig["Max_Mean"] = ext_sig.max(axis=1)
    ext_sig["Min_Mean"] = ext_sig.min(axis=1)
    ext_sig["Range"] = ext_sig["Max_Mean"] - ext_sig["Min_Mean"]
    ext_sig.to_csv(out_dir / "external_projected_pathway_signatures.csv", index=True)

    train_sig_mat = training.groupby("Subtype")[feature_cols].mean().sort_index()
    ext_sig_mat = external_sig.groupby("Projected_Subtype")[feature_cols].mean().sort_index()

    sim_rows = []
    for t_sub in train_sig_mat.index:
        for e_sub in ext_sig_mat.index:
            a = np.asarray(train_sig_mat.loc[t_sub, feature_cols], dtype=float)
            b = np.asarray(ext_sig_mat.loc[e_sub, feature_cols], dtype=float)
            corr = np.corrcoef(a, b)[0, 1] if np.isfinite(a).all() and np.isfinite(b).all() else np.nan
            sim_rows.append({
                "Training_Subtype": int(t_sub),
                "External_Subtype": int(e_sub),
                "Pathway_Profile_PearsonR": corr,
            })
    sim_df = pd.DataFrame(sim_rows).sort_values(
        ["Training_Subtype", "Pathway_Profile_PearsonR"],
        ascending=[True, False],
    )
    sim_df.to_csv(out_dir / "external_vs_training_signature_similarity.csv", index=False)

    # Optional phenotype replication
    merged_clin, merge_notes = merge_optional_clinical_tables(args, projected)
    if args.restrict_to_idiopathic_pd and "Idiopathic_PD" in merged_clin.columns:
        before = merged_clin.shape[0]
        merged_clin = merged_clin[merged_clin["Idiopathic_PD"] == 1].copy()
        merge_notes.append(f"Restricted to idiopathic PD using Primary Diagnosis: {merged_clin.shape[0]} / {before}")

    merged_clin.to_csv(out_dir / "external_projected_with_clinical.csv", index=False)

    continuous_outcomes = [
        "Age_Approx",
        "External_UPDRS3_Total",
        "External_HY",
        "External_MoCA_Total",
        "External_Schwab_ADL",
    ]
    continuous_outcomes += [c for c in merged_clin.columns if c.startswith("PDFeatures__") and pd.api.types.is_numeric_dtype(merged_clin[c])]

    categorical_outcomes = [
        "Primary_Diagnosis_Label",
        "APPRDX_Label",
        "Sex",
        "PDMed_Any",
        "PDMed_Levodopa",
        "PDMed_DopamineAgonist",
        "PDMed_Amantadine",
        "PDMed_MAOBI",
        "PDMed_Other",
    ]
    categorical_outcomes += [c for c in merged_clin.columns if c.startswith("PDFeatures__") and not pd.api.types.is_numeric_dtype(merged_clin[c])]

    cont_tbl = continuous_test_table(merged_clin, "Projected_Subtype", continuous_outcomes)
    cat_tbl = categorical_test_table(merged_clin, "Projected_Subtype", categorical_outcomes)
    cont_tbl.to_csv(out_dir / "external_baseline_continuous_tests.csv", index=False)
    cat_tbl.to_csv(out_dir / "external_baseline_categorical_tests.csv", index=False)

    # Summary text
    summary_lines = []
    summary_lines.append("Standalone external validation summary")
    summary_lines.append("=" * 48)
    summary_lines.append("")
    summary_lines.append("Discovery inputs")
    summary_lines.append(f"- training pathways: {Path(args.train_pathways).resolve()}")
    summary_lines.append(f"- training subtypes: {Path(args.train_subtypes).resolve()}")
    summary_lines.append(f"- training confidence: {Path(args.train_confidence).resolve() if args.train_confidence else 'None'}")
    summary_lines.append("")
    summary_lines.append("External feature inputs")
    for note in pathway_build_notes:
        summary_lines.append(f"- {note}")
    summary_lines.append("")
    summary_lines.append(f"- external patients projected: {projected.shape[0]}")
    summary_lines.append(f"- frozen subtype counts (training): {training['Subtype'].value_counts().sort_index().to_dict()}")
    summary_lines.append(f"- projected subtype counts (external, primary): {projected['Projected_Subtype'].value_counts().sort_index().to_dict()}")
    summary_lines.append(f"- projected subtype counts (external, sensitivity): {projected['Projected_Subtype_Sensitivity'].value_counts().sort_index().to_dict()}")
    summary_lines.append(f"- subtype-1 candidates by support analysis: {int(projected['Subtype1_Candidate_Flag'].sum())}")
    summary_lines.append(f"- subtype-1 rescued in sensitivity analysis: {int(projected['Subtype1_Rescued_Flag'].sum())}")
    if args.run_external_unsupervised_k3 and not unsup_mapping.empty:
        mapped_counts = unsup_assignments['Mapped_Training_Subtype'].value_counts(dropna=False).sort_index().to_dict()
        summary_lines.append(f"- external unsupervised k=3 mapped counts: {mapped_counts}")
        if 1 in unsup_mapping['Mapped_Training_Subtype'].dropna().astype(int).tolist():
            summary_lines.append("- external unsupervised k=3 found a cluster best matching training subtype 1")
        else:
            summary_lines.append("- external unsupervised k=3 did not find a cluster best matching training subtype 1")
    summary_lines.append("")
    summary_lines.append("Clinical merge notes")
    for note in merge_notes:
        summary_lines.append(f"- {note}")
    summary_lines.append("")
    summary_lines.append(f"Output directory: {out_dir.resolve()}")

    (out_dir / "external_validation_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    log("\n".join(summary_lines))
    log("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
