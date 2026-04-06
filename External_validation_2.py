#!/usr/bin/env python3
"""
External BioFIND validation script rebuilt to mirror the user's actual
Step 1 + Step 3 discovery pipeline much more closely.

What this script does
---------------------
A. TRAINING / LOCKED PROJECT 115 SIDE
   1. Load the original Project 115 training pathway matrix.
   2. Load the final Project 115 subtype labels from Step 3.
   3. Recreate the exact Step 3 feature-cleaning rule on the training matrix:
      - remove duplicate pathway columns
      - remove constant pathway columns
   4. Recompute the locked Project 115 pathway signatures.
   5. Fit a subtype-projection model in the locked training subtype space.

B. EXTERNAL BIOFIND SIDE
   Either:
   - use an already-prebuilt external pathway matrix, OR
   - rebuild the external pathway matrix from an external patient-by-gene matrix
     using Step 1 style logic.

   Step 1-style external pathway rebuild includes:
      - load gene x patient matrix
      - load Reactome gene->pathway mapping
      - keep pathways with >= 2 matched genes
      - optionally remove broad pathways (>15 matched genes)
      - score each pathway as mean burden across matched genes
      - remove low-variation pathways (std < 0.01)
      - remove highly redundant pathways (|corr| > 0.95)
      - z-score pathway columns

C. LOCKED EXTERNAL PROJECTION
   1. Align the external pathway matrix to the locked Project 115 feature set.
   2. Project BioFIND patients into the locked subtype space.
   3. Optionally merge BioFIND phenotype / outcome tables and test subtype-outcome
      relationships.

D. DIRECT EXTERNAL UNSUPERVISED REDISCOVERY
   1. Run Step 3 style feature cleaning on the external pathway matrix.
   2. Standardize features again like Step 3.
   3. Run t-SNE tuning over the same grid used in Step 3.
   4. Fit the chosen t-SNE embedding.
   5. Compare k=3 and k=4 with:
      - KMeans as the main subtype labels
      - GMM for aligned soft probabilities / confidence
   6. Save Step 3-like patient subtype files and pathway signatures.
   7. Compare external rediscovered pathway signatures back to Project 115.

Important note
--------------
This script is designed to get much closer to a true replication of the user's
actual discovery pipeline than the older external projection script. It still
supports a locked-label projection branch, but it also adds a Step 1 + Step 3
style direct unsupervised rediscovery branch inside BioFIND.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.stats as stats
try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    HAS_STATSMODELS = True
except ImportError:
    sm = None
    smf = None
    HAS_STATSMODELS = False
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
    brier_score_loss,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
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


def parse_biofind_date(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
    out = pd.to_datetime(s, format="%m/%Y", errors="coerce")
    missing = out.isna() & s.notna()
    if missing.any():
        out.loc[missing] = pd.to_datetime(s.loc[missing], format="%m/%d/%Y", errors="coerce")
    missing = out.isna() & s.notna()
    if missing.any():
        out.loc[missing] = pd.to_datetime(s.loc[missing], errors="coerce")
    return out


def to_numeric_or_nan(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def impute_numeric_matrix(df: pd.DataFrame, fill_value: float = 0.0) -> pd.DataFrame:
    """
    Match the user's Step 3 behavior more closely:
    force numeric, preserve empty columns, and fill missing values with 0.
    """
    x = df.apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(
        strategy="constant",
        fill_value=fill_value,
        keep_empty_features=True,
    )
    x_imputed = pd.DataFrame(
        imputer.fit_transform(x),
        index=x.index,
        columns=x.columns,
    )
    return x_imputed


def choose_baseline_record(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = ensure_patient_id(out, preferred=("PATNO", "Patient_ID"))
    if "EVENT_ID" not in out.columns:
        out = out.drop_duplicates("Patient_ID", keep="first")
        return out

    event = out["EVENT_ID"].astype(str).str.upper().str.strip()
    out["__is_bl__"] = (event == "BL").astype(int)
    if "INFODT" in out.columns:
        out["INFODT_PARSED"] = parse_biofind_date(out["INFODT"])
    else:
        out["INFODT_PARSED"] = pd.NaT

    out = out.sort_values(
        by=["Patient_ID", "__is_bl__", "INFODT_PARSED"],
        ascending=[True, False, True],
        na_position="last",
    )
    out = out.drop_duplicates("Patient_ID", keep="first").drop(columns=["__is_bl__"])
    return out


def month_diff(later: pd.Series, earlier: pd.Series) -> pd.Series:
    later = pd.to_datetime(later, errors="coerce")
    earlier = pd.to_datetime(earlier, errors="coerce")
    out = (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)
    return pd.to_numeric(out, errors="coerce")


# ---------------------------------------------------------------------
# Step 3 helpers
# ---------------------------------------------------------------------
def feature_cleaning_like_step3(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    x = df.copy()
    dup_mask = x.T.duplicated()
    duplicate_cols = x.columns[dup_mask].tolist()
    x_nodup = x.loc[:, ~dup_mask.values].copy()

    const_mask = x_nodup.nunique(dropna=False) <= 1
    constant_cols = x_nodup.columns[const_mask].tolist()
    x_clean = x_nodup.loc[:, ~const_mask.values].copy()

    return x_clean, x_clean.columns.tolist(), duplicate_cols, constant_cols


def cluster_size_info(labels: np.ndarray, k: int) -> tuple[np.ndarray, int, int, str]:
    counts = np.bincount(pd.Series(labels).astype(int), minlength=k)
    return counts, int(counts.min()), int(counts.max()), str(sorted(counts.tolist(), reverse=True))


def align_gmm_components_to_kmeans(kmeans_centers: np.ndarray, gmm_means: np.ndarray) -> tuple[list[int], float]:
    k = len(kmeans_centers)
    best_perm = None
    best_score = np.inf
    for perm in itertools.permutations(range(k)):
        score = 0.0
        for km_idx in range(k):
            gm_idx = perm[km_idx]
            score += np.linalg.norm(kmeans_centers[km_idx] - gmm_means[gm_idx])
        if score < best_score:
            best_score = score
            best_perm = perm
    return list(best_perm), float(best_score)


def make_signature_matrix(X_df: pd.DataFrame, labels: Iterable[int]) -> pd.DataFrame:
    tmp = X_df.copy()
    tmp["Subtype"] = pd.Series(list(labels), index=X_df.index).astype(int).values
    sig = tmp.groupby("Subtype").mean().sort_index()
    sig.index.name = "Subtype"
    return sig


def make_signature_table(signature_matrix: pd.DataFrame) -> pd.DataFrame:
    sig = signature_matrix.T.copy()
    sig.columns = [f"Subtype_{c}" for c in sig.columns]
    sig["Max_Mean"] = sig.max(axis=1)
    sig["Min_Mean"] = sig.min(axis=1)
    sig["Range"] = sig["Max_Mean"] - sig["Min_Mean"]
    return sig.sort_values("Range", ascending=False)


def parse_int_list(raw: str | None, default: list[int]) -> list[int]:
    if raw is None:
        return default
    vals = []
    for piece in str(raw).split(","):
        piece = piece.strip()
        if not piece:
            continue
        vals.append(int(piece))
    vals = sorted(set(vals))
    return vals if vals else default


def run_tsne_tuning_like_step3(
    X_scaled: np.ndarray,
    n_components_grid: list[int],
    perplexity_values: list[float],
    random_state: int,
) -> pd.DataFrame:
    rows = []
    n_samples = X_scaled.shape[0]
    for ncomp in n_components_grid:
        for p in perplexity_values:
            if n_samples <= 1:
                continue
            max_valid_perplexity = max(2.0, min(n_samples - 1, (n_samples - 1) / 3.0))
            p_used = min(float(p), float(max_valid_perplexity))
            tsne_temp = TSNE(
                n_components=int(ncomp),
                perplexity=float(p_used),
                random_state=random_state,
                init="pca",
                learning_rate="auto",
            )
            _ = tsne_temp.fit_transform(X_scaled)
            rows.append({
                "n_components": int(ncomp),
                "perplexity_requested": float(p),
                "perplexity_used": float(p_used),
                "kl_divergence": float(tsne_temp.kl_divergence_),
                "effective_learning_rate": float(tsne_temp.learning_rate_),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Step 1-style external pathway rebuild
# ---------------------------------------------------------------------
def load_gene_matrix(gene_matrix_path: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(gene_matrix_path)
    df = ensure_patient_id(df)
    gene_cols = [c for c in df.columns if c != "Patient_ID"]
    rename_map = {g: str(g).strip().upper() for g in gene_cols}
    df = df.rename(columns=rename_map)
    gene_cols = [c for c in df.columns if c != "Patient_ID"]
    for c in gene_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df, gene_cols


def load_step1_mapping(mapping_path: Path) -> pd.DataFrame:
    mapping = pd.read_csv(mapping_path)
    needed = {"pathway_name", "gene_symbol"}
    if not needed.issubset(mapping.columns):
        raise ValueError(
            f"Reactome mapping file must contain columns {sorted(needed)}: {mapping_path}"
        )
    mapping = mapping[["pathway_name", "gene_symbol"]].dropna().drop_duplicates().copy()
    mapping["pathway_name"] = mapping["pathway_name"].astype(str).str.strip()
    mapping["gene_symbol"] = mapping["gene_symbol"].astype(str).str.upper().str.strip()
    return mapping


def build_pathway_matrix_like_step1(
    gene_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    min_genes_per_pathway: int = 2,
    remove_broad_pathways: bool = True,
    max_genes_per_pathway: int = 15,
    min_pathway_std: float = 0.01,
    max_pathway_corr: float = 0.95,
    standardize_pathways: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    gene_cols = [c for c in gene_df.columns if c != "Patient_ID"]
    gene_set = set(gene_cols)

    matched_mapping = mapping_df[mapping_df["gene_symbol"].isin(gene_set)].copy()
    if matched_mapping.empty:
        raise ValueError(
            "No genes from the external gene matrix matched the Reactome mapping."
        )

    pathway_to_genes = (
        matched_mapping.groupby("pathway_name")["gene_symbol"]
        .apply(lambda x: sorted(set(x)))
        .to_dict()
    )

    qc_rows = []
    for pathway, genes in pathway_to_genes.items():
        qc_rows.append({
            "pathway_name": pathway,
            "matched_gene_count": len(genes),
            "matched_genes": ";".join(genes),
        })
    qc_df = pd.DataFrame(qc_rows)
    qc_df = qc_df[qc_df["matched_gene_count"] >= int(min_genes_per_pathway)].copy()

    if remove_broad_pathways:
        qc_df = qc_df[qc_df["matched_gene_count"] <= int(max_genes_per_pathway)].copy()

    valid_pathways = set(qc_df["pathway_name"])
    pathway_to_genes = {p: g for p, g in pathway_to_genes.items() if p in valid_pathways}
    if not pathway_to_genes:
        raise ValueError("No pathways remained after Step 1 style matched-gene filtering.")

    pathway_score_dict = {}
    for pathway, genes in sorted(pathway_to_genes.items()):
        raw_sum = gene_df[genes].sum(axis=1)
        normalized_score = raw_sum / len(genes)
        pathway_score_dict[pathway] = normalized_score.values

    pathway_scores_df = pd.DataFrame(pathway_score_dict, index=gene_df.index)
    initial_n_pathways = int(pathway_scores_df.shape[1])

    pathway_std = pathway_scores_df.std(axis=0)
    keep_var_cols = pathway_std[pathway_std >= float(min_pathway_std)].index.tolist()
    pathway_scores_df = pathway_scores_df[keep_var_cols].copy()
    after_variance_n_pathways = int(pathway_scores_df.shape[1])
    if pathway_scores_df.shape[1] == 0:
        raise ValueError("No pathways remained after Step 1 style low-variation filtering.")

    redundant_dropped = []
    if pathway_scores_df.shape[1] > 1:
        corr_matrix = pathway_scores_df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = set()
        for col in upper.columns:
            if col in to_drop:
                continue
            high_corr_partners = upper.index[upper[col] > float(max_pathway_corr)].tolist()
            for partner in high_corr_partners:
                if partner != col:
                    to_drop.add(partner)
        redundant_dropped = sorted(to_drop)
        pathway_scores_df = pathway_scores_df.drop(columns=redundant_dropped, errors="ignore")

    after_redundancy_n_pathways = int(pathway_scores_df.shape[1])
    if pathway_scores_df.shape[1] == 0:
        raise ValueError("No pathways remained after Step 1 style redundancy filtering.")

    if standardize_pathways:
        col_means = pathway_scores_df.mean(axis=0)
        col_stds = pathway_scores_df.std(axis=0).replace(0, 1)
        pathway_scores_df = (pathway_scores_df - col_means) / col_stds

    pathway_burden = pd.concat(
        [gene_df[["Patient_ID"]].reset_index(drop=True), pathway_scores_df.reset_index(drop=True)],
        axis=1,
    )

    summary = {
        "patients": int(gene_df.shape[0]),
        "genes": int(len(gene_cols)),
        "matched_genes": int(matched_mapping["gene_symbol"].nunique()),
        "pathways_initial": initial_n_pathways,
        "pathways_after_variance": after_variance_n_pathways,
        "pathways_after_redundancy": after_redundancy_n_pathways,
        "redundant_pathways_removed": int(len(redundant_dropped)),
    }
    return pathway_burden, qc_df.sort_values(["matched_gene_count", "pathway_name"], ascending=[False, True]), summary


# ---------------------------------------------------------------------
# Subtype label loading / generation
# ---------------------------------------------------------------------
def resolve_subtype_file(args: argparse.Namespace) -> Path:
    if args.train_subtypes:
        p = Path(args.train_subtypes)
        if not p.exists():
            raise FileNotFoundError(f"Training subtype file not found: {p}")
        return p

    project_dir = Path(args.project_dir)
    candidates = [
        project_dir / "step3_patient_subtypes_with_confidence.csv",
        project_dir / "step3_patient_subtypes.csv",
        project_dir / "step3_high_confidence_patient_subtypes.csv",
    ]
    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "Could not find a Step 3 subtype output. Provide --train-subtypes or place the Step 3 file in project-dir."
    )



def resolve_optional_input_path(project_dir: Path, provided_value: str | None, candidate_names: list[str], label: str) -> str | None:
    """Resolve an optional CLI path, with project-dir-relative lookup and simple autodetection."""
    if provided_value:
        p = Path(provided_value)
        if not p.is_absolute():
            p = project_dir / p
        if not p.exists():
            raise FileNotFoundError(f"{label} file not found: {p}")
        return str(p)

    for name in candidate_names:
        p = project_dir / name
        if p.exists():
            log(f"Autodetected {label}: {p}")
            return str(p)
    return None


def load_training_subtypes(subtype_file: Path, train_on_high_conf_only: bool) -> pd.DataFrame:
    df = pd.read_csv(subtype_file)
    df = ensure_patient_id(df)
    if "Subtype" not in df.columns:
        raise ValueError(f"Subtype column not found in: {subtype_file}")
    df["Subtype"] = pd.to_numeric(df["Subtype"], errors="coerce")
    df = df.dropna(subset=["Subtype"]).copy()
    df["Subtype"] = df["Subtype"].astype(int)
    if train_on_high_conf_only and "High_Confidence" in df.columns:
        df["High_Confidence"] = pd.to_numeric(df["High_Confidence"], errors="coerce").fillna(0).astype(int)
        before = len(df)
        df = df[df["High_Confidence"] == 1].copy()
        log(f"Restricted training labels to high-confidence patients: {len(df)} / {before}")
    keep_cols = [c for c in ["Patient_ID", "Subtype", "High_Confidence"] if c in df.columns]
    return df[keep_cols].copy()


# ---------------------------------------------------------------------
# Pathway loading / alignment
# ---------------------------------------------------------------------
def load_pathway_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = ensure_patient_id(df)
    feature_cols = [c for c in df.columns if c != "Patient_ID"]
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def align_external_features(external_df: pd.DataFrame, clean_feature_cols: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    out = external_df.copy()
    missing = [c for c in clean_feature_cols if c not in out.columns]
    extra = [c for c in out.columns if c not in clean_feature_cols]
    for c in missing:
        out[c] = 0.0
    out = out[clean_feature_cols].copy()
    return out, missing, extra


# ---------------------------------------------------------------------
# BioFIND phenotype merge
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
    df = pd.read_csv(path, dtype=str)
    needed = [c for c in ["PATNO", "EVENT_ID", "PRIMDIAG", "OTHNEURO", "INFODT"] if c in df.columns]
    df = df[needed].copy()
    df = choose_baseline_record(df)
    df["PRIMDIAG"] = df["PRIMDIAG"].astype(str).str.zfill(2)
    df["Primary_Diagnosis_Label"] = df["PRIMDIAG"].map(PRIMARY_DIAG_MAP).fillna(df["PRIMDIAG"])
    df["BioFIND_Idiopathic_PD"] = (df["PRIMDIAG"] == "01").astype(int)
    return df


def load_screening_demographics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    needed = [c for c in ["PATNO", "CONSNTDT", "INFODT", "BIRTHDT", "GENDER", "APPRDX"] if c in df.columns]
    df = df[needed].copy()
    df = ensure_patient_id(df, preferred=("PATNO", "Patient_ID"))

    if "CONSNTDT" in df.columns:
        df["CONSNTDT_PARSED"] = parse_biofind_date(df["CONSNTDT"])
    if "INFODT" in df.columns:
        df["INFODT_PARSED"] = parse_biofind_date(df["INFODT"])

    sort_col = "CONSNTDT_PARSED" if "CONSNTDT_PARSED" in df.columns else ("INFODT_PARSED" if "INFODT_PARSED" in df.columns else None)
    if sort_col is not None:
        df = df.sort_values(["Patient_ID", sort_col]).drop_duplicates("Patient_ID", keep="first")
    else:
        df = df.drop_duplicates("Patient_ID", keep="first")

    if "GENDER" in df.columns:
        df["Sex"] = df["GENDER"].astype(str).map(GENDER_MAP).fillna(df["GENDER"])
    if "APPRDX" in df.columns:
        df["APPRDX_Label"] = df["APPRDX"].astype(str).map(SCREEN_APPRDX_MAP).fillna(df["APPRDX"])

    birth_year = pd.to_numeric(df.get("BIRTHDT"), errors="coerce")
    ref_year = None
    if "CONSNTDT_PARSED" in df.columns:
        ref_year = df["CONSNTDT_PARSED"].dt.year
    elif "INFODT_PARSED" in df.columns:
        ref_year = df["INFODT_PARSED"].dt.year
    if ref_year is not None:
        df["Age_Approx"] = pd.to_numeric(ref_year, errors="coerce") - birth_year

    return df


def load_guid(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    keep = [c for c in ["PATNO", "GUID", "OBTNUID"] if c in df.columns]
    df = df[keep].copy()
    df = ensure_patient_id(df, preferred=("PATNO", "Patient_ID"))
    return df


def build_biofind_pheno_table(args: argparse.Namespace) -> pd.DataFrame | None:
    pieces = []
    if args.biofind_primary_diagnosis:
        pieces.append(load_primary_diagnosis(Path(args.biofind_primary_diagnosis)))
    if args.biofind_screening_demographics:
        pieces.append(load_screening_demographics(Path(args.biofind_screening_demographics)))
    if args.biofind_guid:
        pieces.append(load_guid(Path(args.biofind_guid)))
    if not pieces:
        return None
    merged = pieces[0].copy()
    for p in pieces[1:]:
        merged = merged.merge(p, on="Patient_ID", how="outer")
    return merged


# ---------------------------------------------------------------------
# BioFIND external outcomes
# ---------------------------------------------------------------------
NUPDRS3_ITEM_COLS = [
    "NP3SPCH", "NP3FACXP", "NP3RIGN", "NP3RIGRU", "NP3RIGLU", "PN3RIGRL",
    "NP3RIGLL", "NP3FTAPR", "NP3FTAPL", "NP3HMOVR", "NP3HMOVL", "NP3PRSPR",
    "NP3PRSPL", "NP3TTAPR", "NP3TTAPL", "NP3LGAGR", "NP3LGAGL", "NP3RISNG",
    "NP3GAIT", "NP3FRZGT", "NP3PSTBL", "NP3POSTR", "NP3BRADY", "NP3PTRMR",
    "NP3PTRML", "NP3KTRMR", "NP3KTRML", "NP3RTARU", "NP3RTALU", "NP3RTARL",
    "NP3RTALL", "NP3RTALJ", "NP3RTCON",
]

NUPDRS3_TREMOR_COLS = [
    "NP3PTRMR", "NP3PTRML", "NP3KTRMR", "NP3KTRML", "NP3RTARU",
    "NP3RTALU", "NP3RTARL", "NP3RTALL", "NP3RTALJ", "NP3RTCON",
]

NUPDRS3_PIGD_COLS = ["NP3RISNG", "NP3GAIT", "NP3FRZGT", "NP3PSTBL", "NP3POSTR"]


def load_biofind_mdsupdrs3(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    keep = [c for c in ["PATNO", "EVENT_ID", "INFODT", "NHY"] + NUPDRS3_ITEM_COLS if c in df.columns]
    df = df[keep].copy()
    df = choose_baseline_record(df)
    numeric_cols = [c for c in ["NHY"] + NUPDRS3_ITEM_COLS if c in df.columns]
    df = to_numeric_or_nan(df, numeric_cols)

    present_item_cols = [c for c in NUPDRS3_ITEM_COLS if c in df.columns]
    present_tremor_cols = [c for c in NUPDRS3_TREMOR_COLS if c in df.columns]
    present_pigd_cols = [c for c in NUPDRS3_PIGD_COLS if c in df.columns]

    out = df[["Patient_ID"]].copy()
    if present_item_cols:
        out["NUPDRS3_Motor_Total"] = df[present_item_cols].sum(axis=1, min_count=1)
    if present_tremor_cols:
        out["NUPDRS3_Tremor_Total"] = df[present_tremor_cols].sum(axis=1, min_count=1)
    if present_pigd_cols:
        out["NUPDRS3_PIGD_Total"] = df[present_pigd_cols].sum(axis=1, min_count=1)
    if "NHY" in df.columns:
        out["NUPDRS3_NHY"] = df["NHY"]
    return out


def load_biofind_pdmeduse(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    keep = [c for c in [
        "PATNO", "EVENT_ID", "INFODT", "PDMEDYN", "ONLDOPA", "ONDOPAG",
        "ONAMANTD", "ONMAOBIH", "ONOTHER"
    ] if c in df.columns]
    df = df[keep].copy()
    df = choose_baseline_record(df)
    numeric_cols = [c for c in ["PDMEDYN", "ONLDOPA", "ONDOPAG", "ONAMANTD", "ONMAOBIH", "ONOTHER"] if c in df.columns]
    df = to_numeric_or_nan(df, numeric_cols)
    rename_map = {
        "PDMEDYN": "PDMEDUSE_Any",
        "ONLDOPA": "PDMEDUSE_Levodopa",
        "ONDOPAG": "PDMEDUSE_DopamineAgonist",
        "ONAMANTD": "PDMEDUSE_Amantadine",
        "ONMAOBIH": "PDMEDUSE_MAO_B_Inhibitor",
        "ONOTHER": "PDMEDUSE_Other",
    }
    keep_cols = ["Patient_ID"] + [c for c in rename_map if c in df.columns]
    return df[keep_cols].copy().rename(columns=rename_map)


def load_biofind_moca(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    keep = [c for c in ["PATNO", "EVENT_ID", "INFODT", "MCATOT"] if c in df.columns]
    df = df[keep].copy()
    df = choose_baseline_record(df)
    df = to_numeric_or_nan(df, ["MCATOT"])
    out = df[["Patient_ID"]].copy()
    if "MCATOT" in df.columns:
        out["MOCA_Total"] = df["MCATOT"]
    return out


def load_biofind_pdfeatures(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    keep = [c for c in [
        "PATNO", "EVENT_ID", "INFODT", "SXMO", "SXYEAR", "PDDXDT", "PDDXEST",
        "DXTREMOR", "DXRIGID", "DXBRADY", "DXPOSINS", "DXOTHSX", "DOMSIDE"
    ] if c in df.columns]
    df = df[keep].copy()
    df = choose_baseline_record(df)

    if "INFODT" in df.columns:
        df["INFODT_PARSED"] = parse_biofind_date(df["INFODT"])
    if "PDDXDT" in df.columns:
        df["PDDXDT_PARSED"] = parse_biofind_date(df["PDDXDT"])

    for c in ["SXMO", "SXYEAR", "DXTREMOR", "DXRIGID", "DXBRADY", "DXPOSINS", "DXOTHSX", "DOMSIDE"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    out = df[["Patient_ID"]].copy()
    if {"SXYEAR", "INFODT_PARSED"}.issubset(df.columns):
        symptom_start = pd.to_datetime(
            dict(
                year=pd.to_numeric(df["SXYEAR"], errors="coerce"),
                month=pd.to_numeric(df.get("SXMO"), errors="coerce").fillna(6),
                day=1,
            ),
            errors="coerce",
        )
        out["PDFEAT_Symptom_Duration_Years"] = month_diff(df["INFODT_PARSED"], symptom_start) / 12.0
    if {"PDDXDT_PARSED", "INFODT_PARSED"}.issubset(df.columns):
        out["PDFEAT_Diagnosis_Duration_Years"] = month_diff(df["INFODT_PARSED"], df["PDDXDT_PARSED"]) / 12.0

    rename_map = {
        "DXTREMOR": "PDFEAT_Tremor_Onset",
        "DXRIGID": "PDFEAT_Rigidity_Onset",
        "DXBRADY": "PDFEAT_Bradykinesia_Onset",
        "DXPOSINS": "PDFEAT_PosturalInstability_Onset",
        "DXOTHSX": "PDFEAT_OtherSymptoms_Onset",
        "DOMSIDE": "PDFEAT_Dominant_Side",
    }
    for src, dst in rename_map.items():
        if src in df.columns:
            out[dst] = df[src]
    return out


def load_biofind_modseadl(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    keep = [c for c in ["PATNO", "EVENT_ID", "INFODT", "MSEADLG"] if c in df.columns]
    df = df[keep].copy()
    df = choose_baseline_record(df)
    df = to_numeric_or_nan(df, ["MSEADLG"])
    out = df[["Patient_ID"]].copy()
    if "MSEADLG" in df.columns:
        out["Schwab_England_ADL"] = df["MSEADLG"]
    return out


def build_biofind_outcomes_table(args: argparse.Namespace) -> pd.DataFrame | None:
    pieces = []
    if args.biofind_mdsupdrs3:
        pieces.append(load_biofind_mdsupdrs3(Path(args.biofind_mdsupdrs3)))
    if args.biofind_pdmeduse:
        pieces.append(load_biofind_pdmeduse(Path(args.biofind_pdmeduse)))
    if args.biofind_moca:
        pieces.append(load_biofind_moca(Path(args.biofind_moca)))
    if args.biofind_pdfeatures:
        pieces.append(load_biofind_pdfeatures(Path(args.biofind_pdfeatures)))
    if args.biofind_modseadl:
        pieces.append(load_biofind_modseadl(Path(args.biofind_modseadl)))
    if not pieces:
        return None
    merged = pieces[0].copy()
    for p in pieces[1:]:
        merged = merged.merge(p, on="Patient_ID", how="outer")
    return merged


# ---------------------------------------------------------------------
# Assignment model
# ---------------------------------------------------------------------
def make_assignment_pipeline(random_state: int) -> Pipeline:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
        ]
    )
    pre = ColumnTransformer(
        transformers=[("num", num_pipe, slice(0, None))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=random_state,
    )
    return Pipeline(steps=[("pre", pre), ("clf", clf)])


def compute_training_cv_metrics(X_train: pd.DataFrame, y: np.ndarray, model: Pipeline) -> pd.DataFrame:
    class_counts = pd.Series(y).value_counts().sort_index()
    min_per_class = int(class_counts.min())
    n_splits = max(2, min(5, min_per_class))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=123)
    pred = cross_val_predict(clone(model), X_train, y, cv=cv, method="predict")
    pred_proba = cross_val_predict(clone(model), X_train, y, cv=cv, method="predict_proba")
    rows = {
        "n_patients": int(X_train.shape[0]),
        "n_features": int(X_train.shape[1]),
        "n_classes": int(len(np.unique(y))),
        "cv_splits": int(n_splits),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "log_loss": float(log_loss(y, pred_proba, labels=np.unique(y))),
        "mean_max_pred_prob": float(np.max(pred_proba, axis=1).mean()),
        "median_max_pred_prob": float(np.median(np.max(pred_proba, axis=1))),
    }
    try:
        rows["macro_ovr_auroc"] = float(roc_auc_score(y, pred_proba, average="macro"))
    except Exception:
        rows["macro_ovr_auroc"] = np.nan
    return pd.DataFrame([rows])


# ---------------------------------------------------------------------
# External outcome analysis
# ---------------------------------------------------------------------
DEFAULT_CONTINUOUS_OUTCOMES = [
    "NUPDRS3_Motor_Total",
    "NUPDRS3_Tremor_Total",
    "NUPDRS3_PIGD_Total",
    "NUPDRS3_NHY",
    "MOCA_Total",
    "Schwab_England_ADL",
    "PDFEAT_Symptom_Duration_Years",
    "PDFEAT_Diagnosis_Duration_Years",
]

DEFAULT_BINARY_OUTCOMES = [
    "PDMEDUSE_Any",
    "PDMEDUSE_Levodopa",
    "PDMEDUSE_DopamineAgonist",
    "PDMEDUSE_Amantadine",
    "PDMEDUSE_MAO_B_Inhibitor",
    "PDMEDUSE_Other",
    "PDFEAT_Tremor_Onset",
    "PDFEAT_Rigidity_Onset",
    "PDFEAT_Bradykinesia_Onset",
    "PDFEAT_PosturalInstability_Onset",
    "PDFEAT_OtherSymptoms_Onset",
]

DEFAULT_CATEGORICAL_OUTCOMES = ["PDFEAT_Dominant_Side"]

BASELINE_MODEL_NUMERIC_COVARIATES = [
    "Age_Approx",
    "PDFEAT_Diagnosis_Duration_Years",
    "PDFEAT_Symptom_Duration_Years",
]
BASELINE_MODEL_BINARY_COVARIATES = ["PDMEDUSE_Any"]
BASELINE_MODEL_CATEGORICAL_COVARIATES = ["Sex"]


def sanitize_external_analysis_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for subtype_col in ["Projected_Subtype", "Rediscovered_Subtype", "Aligned_Project115_Subtype"]:
        if subtype_col in out.columns:
            out[subtype_col] = pd.to_numeric(out[subtype_col], errors="coerce")
    for hc_col in ["Projected_High_Confidence", "Rediscovered_High_Confidence"]:
        if hc_col in out.columns:
            out[hc_col] = pd.to_numeric(out[hc_col], errors="coerce")
    if "Age_Approx" in out.columns:
        out["Age_Approx"] = pd.to_numeric(out["Age_Approx"], errors="coerce")
    if "Sex" in out.columns:
        out["Sex"] = out["Sex"].astype(str).replace({"nan": np.nan, "None": np.nan, "": np.nan})
    for col in DEFAULT_CONTINUOUS_OUTCOMES + DEFAULT_BINARY_OUTCOMES + DEFAULT_CATEGORICAL_OUTCOMES:
        if col in out.columns and col != "PDFEAT_Dominant_Side":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def fdr_bh_from_pvalues(pvalues: pd.Series | list[float] | np.ndarray) -> pd.Series:
    p = pd.to_numeric(pd.Series(pvalues), errors="coerce")
    q = pd.Series(np.nan, index=p.index, dtype=float)
    mask = p.notna()
    if not mask.any():
        return q
    p_valid = p.loc[mask].astype(float)
    order = np.argsort(p_valid.values)
    ranked = p_valid.values[order]
    n = len(ranked)
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        adj[i] = prev
    adj = np.clip(adj, 0.0, 1.0)
    q_valid = pd.Series(index=p_valid.index[order], data=adj)
    q.loc[q_valid.index] = q_valid.values
    return q


def add_fdr_column(df: pd.DataFrame, p_col: str = "P_Value", q_col: str = "FDR_Q_Value") -> pd.DataFrame:
    if df.empty or p_col not in df.columns:
        return df
    out = df.copy()
    out[q_col] = np.nan
    if "Subset" in out.columns:
        for subset_name, idx in out.groupby("Subset").groups.items():
            out.loc[idx, q_col] = fdr_bh_from_pvalues(out.loc[idx, p_col]).values
    else:
        out[q_col] = fdr_bh_from_pvalues(out[p_col]).values
    return out


def kruskal_epsilon_squared(h_stat: float, n: int, k: int) -> float:
    if pd.isna(h_stat) or n <= k:
        return np.nan
    return float(max(0.0, (h_stat - k + 1.0) / (n - k)))


def cramers_v(chi2: float, n: int, rows: int, cols: int) -> float:
    if pd.isna(chi2) or n <= 0 or rows < 2 or cols < 2:
        return np.nan
    denom = n * max(1, min(rows - 1, cols - 1))
    if denom <= 0:
        return np.nan
    return float(np.sqrt(chi2 / denom))


def choose_baseline_model_terms(df: pd.DataFrame, outcome: str, exclude: Iterable[str] | None = None) -> tuple[list[str], list[str]]:
    exclude_set = {outcome}
    if exclude is not None:
        exclude_set.update(exclude)

    formula_terms: list[str] = []
    used_covariates: list[str] = []

    for c in BASELINE_MODEL_NUMERIC_COVARIATES:
        if c in exclude_set or c not in df.columns:
            continue
        series = pd.to_numeric(df[c], errors="coerce")
        if series.notna().sum() >= 10 and series.nunique(dropna=True) >= 2:
            formula_terms.append(c)
            used_covariates.append(c)

    for c in BASELINE_MODEL_BINARY_COVARIATES:
        if c in exclude_set or c not in df.columns:
            continue
        series = pd.to_numeric(df[c], errors="coerce")
        valid = series.dropna()
        if len(valid) >= 10 and valid.nunique() >= 2:
            formula_terms.append(c)
            used_covariates.append(c)

    for c in BASELINE_MODEL_CATEGORICAL_COVARIATES:
        if c in exclude_set or c not in df.columns:
            continue
        valid = df[c].dropna().astype(str)
        if len(valid) >= 10 and valid.nunique() >= 2:
            formula_terms.append(f"C({c})")
            used_covariates.append(c)

    return formula_terms, used_covariates


def _clip_probs(p: np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    return np.clip(arr, 1e-6, 1 - 1e-6)


def _safe_auc(y_true: np.ndarray, pred_prob: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(roc_auc_score(y_true, pred_prob))
    except Exception:
        return np.nan


def _safe_brier(y_true: np.ndarray, pred_prob: np.ndarray) -> float:
    try:
        return float(brier_score_loss(y_true, pred_prob))
    except Exception:
        return np.nan


def compute_binary_calibration_stats(y_true: np.ndarray, pred_prob: np.ndarray) -> dict[str, float]:
    out = {
        "Observed_Event_Rate": np.nan,
        "Expected_Event_Rate": np.nan,
        "Calibration_Gap": np.nan,
        "Calibration_Intercept": np.nan,
        "Calibration_Slope": np.nan,
    }
    try:
        y_arr = np.asarray(y_true, dtype=float)
        p_arr = _clip_probs(pred_prob)
        out["Observed_Event_Rate"] = float(np.mean(y_arr))
        out["Expected_Event_Rate"] = float(np.mean(p_arr))
        out["Calibration_Gap"] = float(out["Observed_Event_Rate"] - out["Expected_Event_Rate"])
        if HAS_STATSMODELS and sm is not None and len(np.unique(y_arr)) >= 2:
            lp = np.log(p_arr / (1.0 - p_arr))
            try:
                calib_int_model = sm.GLM(y_arr, np.ones((len(y_arr), 1)), family=sm.families.Binomial(), offset=lp).fit()
                out["Calibration_Intercept"] = float(calib_int_model.params[0])
            except Exception:
                pass
            try:
                calib_slope_model = sm.GLM(y_arr, sm.add_constant(lp), family=sm.families.Binomial()).fit()
                if len(calib_slope_model.params) >= 2:
                    out["Calibration_Slope"] = float(calib_slope_model.params[1])
            except Exception:
                pass
    except Exception:
        return out
    return out


def summarize_continuous_by_subtype(df: pd.DataFrame, outcome_cols: list[str], subset_name: str, subtype_col: str) -> pd.DataFrame:
    rows = []
    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        tmp = df[[subtype_col, outcome]].dropna().copy()
        if tmp.empty:
            continue
        grouped = tmp.groupby(subtype_col)[outcome]
        stats_df = grouped.agg(["count", "mean", "std", "median", "min", "max"]).reset_index()
        stats_df["Outcome"] = outcome
        stats_df["Subset"] = subset_name
        stats_df = stats_df.rename(columns={subtype_col: "Subtype"})
        rows.append(stats_df[["Subset", "Outcome", "Subtype", "count", "mean", "std", "median", "min", "max"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_binary_by_subtype(df: pd.DataFrame, outcome_cols: list[str], subset_name: str, subtype_col: str) -> pd.DataFrame:
    rows = []
    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        tmp = df[[subtype_col, outcome]].dropna().copy()
        if tmp.empty:
            continue
        tmp[outcome] = pd.to_numeric(tmp[outcome], errors="coerce")
        grouped = tmp.groupby(subtype_col)[outcome]
        summary = grouped.agg(["count", "mean", "sum"]).reset_index()
        summary["Event_Rate"] = summary["mean"]
        summary["Events"] = summary["sum"]
        summary["Outcome"] = outcome
        summary["Subset"] = subset_name
        summary = summary.rename(columns={subtype_col: "Subtype"})
        rows.append(summary[["Subset", "Outcome", "Subtype", "count", "Events", "Event_Rate"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_continuous_tests(df: pd.DataFrame, outcome_cols: list[str], subset_name: str, subtype_col: str) -> pd.DataFrame:
    rows = []
    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        tmp = df[[subtype_col, outcome]].dropna().copy()
        if tmp.empty or tmp[subtype_col].nunique() < 2:
            continue
        groups = [g[outcome].values for _, g in tmp.groupby(subtype_col) if len(g) > 0]
        if len(groups) < 2:
            continue
        try:
            stat, pval = stats.kruskal(*groups)
        except Exception:
            stat, pval = np.nan, np.nan
        k = int(tmp[subtype_col].nunique())
        n = int(len(tmp))
        rows.append({
            "Subset": subset_name,
            "Outcome": outcome,
            "Test": "Kruskal_Wallis",
            "N": n,
            "Num_Subtypes": k,
            "Statistic": float(stat) if pd.notna(stat) else np.nan,
            "P_Value": float(pval) if pd.notna(pval) else np.nan,
            "Effect_Size_Name": "Epsilon_Squared",
            "Effect_Size": kruskal_epsilon_squared(stat, n, k),
        })
    return pd.DataFrame(rows)


def run_binary_tests(df: pd.DataFrame, outcome_cols: list[str], subset_name: str, subtype_col: str) -> pd.DataFrame:
    rows = []
    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        tmp = df[[subtype_col, outcome]].dropna().copy()
        if tmp.empty or tmp[subtype_col].nunique() < 2:
            continue
        tmp[outcome] = pd.to_numeric(tmp[outcome], errors="coerce")
        tmp = tmp.dropna().copy()
        if tmp.empty:
            continue
        table = pd.crosstab(tmp[subtype_col], tmp[outcome])
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        try:
            chi2, pval, dof, _ = stats.chi2_contingency(table)
        except Exception:
            chi2, pval, dof = np.nan, np.nan, np.nan
        rows.append({
            "Subset": subset_name,
            "Outcome": outcome,
            "Test": "Chi_Square",
            "N": int(len(tmp)),
            "Num_Subtypes": int(table.shape[0]),
            "Num_Levels": int(table.shape[1]),
            "Statistic": float(chi2) if pd.notna(chi2) else np.nan,
            "DF": float(dof) if pd.notna(dof) else np.nan,
            "P_Value": float(pval) if pd.notna(pval) else np.nan,
            "Effect_Size_Name": "Cramers_V",
            "Effect_Size": cramers_v(chi2, int(len(tmp)), int(table.shape[0]), int(table.shape[1])),
        })
    return pd.DataFrame(rows)


def run_adjusted_continuous_models(df: pd.DataFrame, outcome_cols: list[str], subset_name: str, subtype_col: str) -> pd.DataFrame:
    rows = []
    if not HAS_STATSMODELS:
        return pd.DataFrame()
    if "Age_Approx" not in df.columns or "Sex" not in df.columns:
        return pd.DataFrame()
    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        tmp = df[[subtype_col, outcome, "Age_Approx", "Sex"]].dropna().copy()
        if tmp.empty or tmp[subtype_col].nunique() < 2 or tmp["Sex"].nunique() < 2:
            continue
        try:
            full = smf.ols(f"{outcome} ~ C({subtype_col}) + Age_Approx + C(Sex)", data=tmp).fit()
            reduced = smf.ols(f"{outcome} ~ Age_Approx + C(Sex)", data=tmp).fit()
            cmp = full.compare_f_test(reduced)
            f_stat, pval, df_diff = cmp
            rows.append({
                "Subset": subset_name,
                "Outcome": outcome,
                "Model": "OLS_age_sex_adjusted",
                "N": int(len(tmp)),
                "Subtype_P_Value": float(pval),
                "Subtype_F_Statistic": float(f_stat),
                "Subtype_DF_Diff": float(df_diff),
                "Reduced_Model_R2": float(reduced.rsquared),
                "Full_Model_R2": float(full.rsquared),
                "Delta_R2": float(full.rsquared - reduced.rsquared),
                "Reduced_Model_AIC": float(reduced.aic),
                "Full_Model_AIC": float(full.aic),
                "Reduced_Model_BIC": float(reduced.bic),
                "Full_Model_BIC": float(full.bic),
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def run_adjusted_binary_models(df: pd.DataFrame, outcome_cols: list[str], subset_name: str, subtype_col: str) -> pd.DataFrame:
    rows = []
    if not HAS_STATSMODELS:
        return pd.DataFrame()
    if "Age_Approx" not in df.columns or "Sex" not in df.columns:
        return pd.DataFrame()
    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        tmp = df[[subtype_col, outcome, "Age_Approx", "Sex"]].dropna().copy()
        if tmp.empty or tmp[subtype_col].nunique() < 2 or tmp["Sex"].nunique() < 2:
            continue
        tmp[outcome] = pd.to_numeric(tmp[outcome], errors="coerce")
        tmp = tmp[tmp[outcome].isin([0, 1])].copy()
        if tmp.empty or tmp[outcome].nunique() < 2:
            continue
        try:
            full = smf.logit(f"{outcome} ~ C({subtype_col}) + Age_Approx + C(Sex)", data=tmp).fit(disp=0, maxiter=200, method="lbfgs")
            reduced = smf.logit(f"{outcome} ~ Age_Approx + C(Sex)", data=tmp).fit(disp=0, maxiter=200, method="lbfgs")
            lr_stat = 2.0 * (full.llf - reduced.llf)
            df_diff = full.df_model - reduced.df_model
            pval = stats.chi2.sf(lr_stat, df_diff)
            full_prob = _clip_probs(full.predict(tmp))
            reduced_prob = _clip_probs(reduced.predict(tmp))
            full_cal = compute_binary_calibration_stats(tmp[outcome].values, full_prob)
            reduced_cal = compute_binary_calibration_stats(tmp[outcome].values, reduced_prob)
            rows.append({
                "Subset": subset_name,
                "Outcome": outcome,
                "Model": "Logit_age_sex_adjusted",
                "N": int(len(tmp)),
                "Subtype_P_Value": float(pval),
                "Subtype_LR_Statistic": float(lr_stat),
                "Subtype_DF_Diff": float(df_diff),
                "Reduced_Model_AIC": float(reduced.aic),
                "Full_Model_AIC": float(full.aic),
                "Reduced_Model_BIC": float(reduced.bic),
                "Full_Model_BIC": float(full.bic),
                "Reduced_Pseudo_R2": float(reduced.prsquared),
                "Full_Pseudo_R2": float(full.prsquared),
                "Delta_Pseudo_R2": float(full.prsquared - reduced.prsquared),
                "Reduced_AUROC": _safe_auc(tmp[outcome].values, reduced_prob),
                "Full_AUROC": _safe_auc(tmp[outcome].values, full_prob),
                "Delta_AUROC": _safe_auc(tmp[outcome].values, full_prob) - _safe_auc(tmp[outcome].values, reduced_prob),
                "Reduced_Brier": _safe_brier(tmp[outcome].values, reduced_prob),
                "Full_Brier": _safe_brier(tmp[outcome].values, full_prob),
                "Delta_Brier": _safe_brier(tmp[outcome].values, reduced_prob) - _safe_brier(tmp[outcome].values, full_prob),
                "Reduced_Calibration_Gap": reduced_cal["Calibration_Gap"],
                "Full_Calibration_Gap": full_cal["Calibration_Gap"],
                "Full_Calibration_Intercept": full_cal["Calibration_Intercept"],
                "Full_Calibration_Slope": full_cal["Calibration_Slope"],
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def run_baseline_plus_subtype_continuous_models(df: pd.DataFrame, outcome_cols: list[str], subset_name: str, subtype_col: str) -> pd.DataFrame:
    rows = []
    if not HAS_STATSMODELS:
        return pd.DataFrame()
    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        cov_terms, used_covariates = choose_baseline_model_terms(df, outcome)
        cols_needed = [subtype_col, outcome] + used_covariates
        tmp = df[[c for c in cols_needed if c in df.columns]].dropna().copy()
        if tmp.empty or tmp[subtype_col].nunique() < 2:
            continue
        reduced_rhs = " + ".join(cov_terms) if cov_terms else "1"
        full_rhs = f"{reduced_rhs} + C({subtype_col})" if reduced_rhs != "1" else f"C({subtype_col})"
        reduced_formula = f"{outcome} ~ {reduced_rhs}"
        full_formula = f"{outcome} ~ {full_rhs}"
        try:
            reduced = smf.ols(reduced_formula, data=tmp).fit()
            full = smf.ols(full_formula, data=tmp).fit()
            f_stat, pval, df_diff = full.compare_f_test(reduced)
            rows.append({
                "Subset": subset_name,
                "Outcome": outcome,
                "Model": "BaselineClinical_vs_BaselineClinicalPlusSubtype_OLS",
                "N": int(len(tmp)),
                "Covariates_Used": ";".join(used_covariates),
                "Reduced_Formula": reduced_formula,
                "Full_Formula": full_formula,
                "Subtype_P_Value": float(pval),
                "Subtype_F_Statistic": float(f_stat),
                "Subtype_DF_Diff": float(df_diff),
                "Reduced_Model_R2": float(reduced.rsquared),
                "Full_Model_R2": float(full.rsquared),
                "Delta_R2": float(full.rsquared - reduced.rsquared),
                "Reduced_Model_AIC": float(reduced.aic),
                "Full_Model_AIC": float(full.aic),
                "Reduced_Model_BIC": float(reduced.bic),
                "Full_Model_BIC": float(full.bic),
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def run_baseline_plus_subtype_binary_models(df: pd.DataFrame, outcome_cols: list[str], subset_name: str, subtype_col: str) -> pd.DataFrame:
    rows = []
    if not HAS_STATSMODELS:
        return pd.DataFrame()
    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        cov_terms, used_covariates = choose_baseline_model_terms(df, outcome)
        cols_needed = [subtype_col, outcome] + used_covariates
        tmp = df[[c for c in cols_needed if c in df.columns]].dropna().copy()
        if tmp.empty or tmp[subtype_col].nunique() < 2:
            continue
        tmp[outcome] = pd.to_numeric(tmp[outcome], errors="coerce")
        tmp = tmp[tmp[outcome].isin([0, 1])].copy()
        if tmp.empty or tmp[outcome].nunique() < 2:
            continue
        reduced_rhs = " + ".join(cov_terms) if cov_terms else "1"
        full_rhs = f"{reduced_rhs} + C({subtype_col})" if reduced_rhs != "1" else f"C({subtype_col})"
        reduced_formula = f"{outcome} ~ {reduced_rhs}"
        full_formula = f"{outcome} ~ {full_rhs}"
        try:
            reduced = smf.logit(reduced_formula, data=tmp).fit(disp=0, maxiter=200, method="lbfgs")
            full = smf.logit(full_formula, data=tmp).fit(disp=0, maxiter=200, method="lbfgs")
            lr_stat = 2.0 * (full.llf - reduced.llf)
            df_diff = full.df_model - reduced.df_model
            pval = stats.chi2.sf(lr_stat, df_diff)
            reduced_prob = _clip_probs(reduced.predict(tmp))
            full_prob = _clip_probs(full.predict(tmp))
            reduced_auc = _safe_auc(tmp[outcome].values, reduced_prob)
            full_auc = _safe_auc(tmp[outcome].values, full_prob)
            reduced_brier = _safe_brier(tmp[outcome].values, reduced_prob)
            full_brier = _safe_brier(tmp[outcome].values, full_prob)
            full_cal = compute_binary_calibration_stats(tmp[outcome].values, full_prob)
            reduced_cal = compute_binary_calibration_stats(tmp[outcome].values, reduced_prob)
            rows.append({
                "Subset": subset_name,
                "Outcome": outcome,
                "Model": "BaselineClinical_vs_BaselineClinicalPlusSubtype_Logit",
                "N": int(len(tmp)),
                "Covariates_Used": ";".join(used_covariates),
                "Reduced_Formula": reduced_formula,
                "Full_Formula": full_formula,
                "Subtype_P_Value": float(pval),
                "Subtype_LR_Statistic": float(lr_stat),
                "Subtype_DF_Diff": float(df_diff),
                "Reduced_Model_AIC": float(reduced.aic),
                "Full_Model_AIC": float(full.aic),
                "Reduced_Model_BIC": float(reduced.bic),
                "Full_Model_BIC": float(full.bic),
                "Reduced_Pseudo_R2": float(reduced.prsquared),
                "Full_Pseudo_R2": float(full.prsquared),
                "Delta_Pseudo_R2": float(full.prsquared - reduced.prsquared),
                "Reduced_AUROC": reduced_auc,
                "Full_AUROC": full_auc,
                "Delta_AUROC": full_auc - reduced_auc if pd.notna(reduced_auc) and pd.notna(full_auc) else np.nan,
                "Reduced_Brier": reduced_brier,
                "Full_Brier": full_brier,
                "Delta_Brier": reduced_brier - full_brier if pd.notna(reduced_brier) and pd.notna(full_brier) else np.nan,
                "Reduced_Calibration_Gap": reduced_cal["Calibration_Gap"],
                "Full_Calibration_Gap": full_cal["Calibration_Gap"],
                "Full_Calibration_Intercept": full_cal["Calibration_Intercept"],
                "Full_Calibration_Slope": full_cal["Calibration_Slope"],
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def build_assignment_subgroup_summary(pred_out: pd.DataFrame, subtype_col: str) -> pd.DataFrame:
    rows = []
    prob_col = None
    hc_col = None
    borderline_col = None
    if subtype_col == "Projected_Subtype":
        prob_col = "Projected_Max_Prob" if "Projected_Max_Prob" in pred_out.columns else None
        hc_col = "Projected_High_Confidence" if "Projected_High_Confidence" in pred_out.columns else None
        borderline_col = "Projected_Borderline" if "Projected_Borderline" in pred_out.columns else None
    else:
        prob_col = "Rediscovered_GMM_Max_Prob" if "Rediscovered_GMM_Max_Prob" in pred_out.columns else None
        hc_col = "Rediscovered_High_Confidence" if "Rediscovered_High_Confidence" in pred_out.columns else None
        borderline_col = "Rediscovered_Borderline" if "Rediscovered_Borderline" in pred_out.columns else None

    subgroup_defs: list[tuple[str, str, pd.Series]] = []
    if "Sex" in pred_out.columns:
        for level in sorted(pred_out["Sex"].dropna().astype(str).unique()):
            subgroup_defs.append(("Sex", level, pred_out["Sex"].astype(str) == str(level)))
    if "PDMEDUSE_Any" in pred_out.columns:
        med = pd.to_numeric(pred_out["PDMEDUSE_Any"], errors="coerce")
        subgroup_defs.append(("PDMEDUSE_Any", "0", med == 0))
        subgroup_defs.append(("PDMEDUSE_Any", "1", med == 1))
    if "PDFEAT_Diagnosis_Duration_Years" in pred_out.columns:
        dur = pd.to_numeric(pred_out["PDFEAT_Diagnosis_Duration_Years"], errors="coerce")
        if dur.notna().sum() >= 10:
            med = float(dur.median())
            subgroup_defs.append(("Diagnosis_Duration_MedianSplit", f"<= {med:.2f}", dur <= med))
            subgroup_defs.append(("Diagnosis_Duration_MedianSplit", f"> {med:.2f}", dur > med))

    for variable, level, mask in subgroup_defs:
        sub = pred_out[mask].copy()
        if sub.empty or subtype_col not in sub.columns:
            continue
        counts = sub[subtype_col].value_counts().sort_index().to_dict()
        rows.append({
            "Subgroup_Variable": variable,
            "Subgroup_Level": level,
            "N": int(len(sub)),
            "Num_Subtypes_Observed": int(sub[subtype_col].dropna().nunique()),
            "Subtype_Counts": json.dumps({str(k): int(v) for k, v in counts.items()}),
            "Mean_Max_Prob": float(pd.to_numeric(sub[prob_col], errors="coerce").mean()) if prob_col else np.nan,
            "Median_Max_Prob": float(pd.to_numeric(sub[prob_col], errors="coerce").median()) if prob_col else np.nan,
            "High_Confidence_Fraction": float(pd.to_numeric(sub[hc_col], errors="coerce").mean()) if hc_col else np.nan,
            "Borderline_Fraction": float(pd.to_numeric(sub[borderline_col], errors="coerce").mean()) if borderline_col else np.nan,
        })
    return pd.DataFrame(rows)


def build_outcome_replication_scorecard(cont_tests: pd.DataFrame, bin_tests: pd.DataFrame, base_cont: pd.DataFrame, base_bin: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not cont_tests.empty:
        sig = cont_tests[(pd.to_numeric(cont_tests.get("FDR_Q_Value"), errors="coerce") <= 0.10)]
        rows.append({
            "Component": "External clinical replication",
            "Metric": "Continuous outcome subtype differences (FDR<=0.10)",
            "Value": int(len(sig)),
            "Status": "PASS" if len(sig) > 0 else "CAUTION",
        })
    if not bin_tests.empty:
        sig = bin_tests[(pd.to_numeric(bin_tests.get("FDR_Q_Value"), errors="coerce") <= 0.10)]
        rows.append({
            "Component": "External clinical replication",
            "Metric": "Binary outcome subtype differences (FDR<=0.10)",
            "Value": int(len(sig)),
            "Status": "PASS" if len(sig) > 0 else "CAUTION",
        })
    if not base_cont.empty:
        sig = base_cont[(pd.to_numeric(base_cont.get("FDR_Q_Value"), errors="coerce") <= 0.10)]
        rows.append({
            "Component": "Added value beyond baseline clinical covariates",
            "Metric": "Continuous outcomes improved by subtype (FDR<=0.10)",
            "Value": int(len(sig)),
            "Status": "PASS" if len(sig) > 0 else "CAUTION",
        })
    if not base_bin.empty:
        sig = base_bin[(pd.to_numeric(base_bin.get("FDR_Q_Value"), errors="coerce") <= 0.10)]
        rows.append({
            "Component": "Added value beyond baseline clinical covariates",
            "Metric": "Binary outcomes improved by subtype (FDR<=0.10)",
            "Value": int(len(sig)),
            "Status": "PASS" if len(sig) > 0 else "CAUTION",
        })
    return pd.DataFrame(rows)


def run_external_outcome_analysis(pred_out: pd.DataFrame, output_dir: Path, file_prefix: str, subtype_col: str) -> dict:
    pred_out = sanitize_external_analysis_df(pred_out)
    continuous_outcomes = [c for c in DEFAULT_CONTINUOUS_OUTCOMES if c in pred_out.columns]
    binary_outcomes = [c for c in DEFAULT_BINARY_OUTCOMES if c in pred_out.columns]

    analysis_subsets: dict[str, pd.DataFrame] = {"all_patients": pred_out.copy()}
    hc_col = "Projected_High_Confidence" if subtype_col == "Projected_Subtype" else "Rediscovered_High_Confidence"
    if hc_col in pred_out.columns:
        high_conf = pred_out[pred_out[hc_col] == 1].copy()
        if len(high_conf) >= 10 and high_conf[subtype_col].nunique() >= 2:
            analysis_subsets["high_confidence_only"] = high_conf

    cont_summary_all, bin_summary_all = [], []
    cont_tests_all, bin_tests_all = [], []
    adj_cont_all, adj_bin_all = [], []
    base_cont_all, base_bin_all = [], []

    for subset_name, subset_df in analysis_subsets.items():
        cont_summary_all.append(summarize_continuous_by_subtype(subset_df, continuous_outcomes, subset_name, subtype_col))
        bin_summary_all.append(summarize_binary_by_subtype(subset_df, binary_outcomes, subset_name, subtype_col))
        cont_tests_all.append(run_continuous_tests(subset_df, continuous_outcomes, subset_name, subtype_col))
        bin_tests_all.append(run_binary_tests(subset_df, binary_outcomes, subset_name, subtype_col))
        adj_cont_all.append(run_adjusted_continuous_models(subset_df, continuous_outcomes, subset_name, subtype_col))
        adj_bin_all.append(run_adjusted_binary_models(subset_df, binary_outcomes, subset_name, subtype_col))
        base_cont_all.append(run_baseline_plus_subtype_continuous_models(subset_df, continuous_outcomes, subset_name, subtype_col))
        base_bin_all.append(run_baseline_plus_subtype_binary_models(subset_df, binary_outcomes, subset_name, subtype_col))

    cont_summary = pd.concat([x for x in cont_summary_all if not x.empty], ignore_index=True) if any(not x.empty for x in cont_summary_all) else pd.DataFrame()
    bin_summary = pd.concat([x for x in bin_summary_all if not x.empty], ignore_index=True) if any(not x.empty for x in bin_summary_all) else pd.DataFrame()
    cont_tests = pd.concat([x for x in cont_tests_all if not x.empty], ignore_index=True) if any(not x.empty for x in cont_tests_all) else pd.DataFrame()
    bin_tests = pd.concat([x for x in bin_tests_all if not x.empty], ignore_index=True) if any(not x.empty for x in bin_tests_all) else pd.DataFrame()
    adj_cont = pd.concat([x for x in adj_cont_all if not x.empty], ignore_index=True) if any(not x.empty for x in adj_cont_all) else pd.DataFrame()
    adj_bin = pd.concat([x for x in adj_bin_all if not x.empty], ignore_index=True) if any(not x.empty for x in adj_bin_all) else pd.DataFrame()
    base_cont = pd.concat([x for x in base_cont_all if not x.empty], ignore_index=True) if any(not x.empty for x in base_cont_all) else pd.DataFrame()
    base_bin = pd.concat([x for x in base_bin_all if not x.empty], ignore_index=True) if any(not x.empty for x in base_bin_all) else pd.DataFrame()

    cont_tests = add_fdr_column(cont_tests, p_col="P_Value", q_col="FDR_Q_Value")
    bin_tests = add_fdr_column(bin_tests, p_col="P_Value", q_col="FDR_Q_Value")
    adj_cont = add_fdr_column(adj_cont, p_col="Subtype_P_Value", q_col="FDR_Q_Value")
    adj_bin = add_fdr_column(adj_bin, p_col="Subtype_P_Value", q_col="FDR_Q_Value")
    base_cont = add_fdr_column(base_cont, p_col="Subtype_P_Value", q_col="FDR_Q_Value")
    base_bin = add_fdr_column(base_bin, p_col="Subtype_P_Value", q_col="FDR_Q_Value")

    subgroup_summary = build_assignment_subgroup_summary(pred_out, subtype_col)
    outcome_scorecard = build_outcome_replication_scorecard(cont_tests, bin_tests, base_cont, base_bin)

    pred_out.to_csv(output_dir / f"{file_prefix}_subtypes_with_outcomes.csv", index=False)
    if not cont_summary.empty:
        cont_summary.to_csv(output_dir / f"{file_prefix}_continuous_summary_by_subtype.csv", index=False)
    if not bin_summary.empty:
        bin_summary.to_csv(output_dir / f"{file_prefix}_binary_summary_by_subtype.csv", index=False)
    if not cont_tests.empty:
        cont_tests.to_csv(output_dir / f"{file_prefix}_continuous_tests.csv", index=False)
    if not bin_tests.empty:
        bin_tests.to_csv(output_dir / f"{file_prefix}_binary_tests.csv", index=False)
    if not adj_cont.empty:
        adj_cont.to_csv(output_dir / f"{file_prefix}_adjusted_continuous_models.csv", index=False)
    if not adj_bin.empty:
        adj_bin.to_csv(output_dir / f"{file_prefix}_adjusted_binary_models.csv", index=False)
    if not base_cont.empty:
        base_cont.to_csv(output_dir / f"{file_prefix}_baseline_clinical_vs_plus_subtype_continuous_models.csv", index=False)
    if not base_bin.empty:
        base_bin.to_csv(output_dir / f"{file_prefix}_baseline_clinical_vs_plus_subtype_binary_models.csv", index=False)
    if not subgroup_summary.empty:
        subgroup_summary.to_csv(output_dir / f"{file_prefix}_assignment_subgroup_summary.csv", index=False)
    if not outcome_scorecard.empty:
        outcome_scorecard.to_csv(output_dir / f"{file_prefix}_outcome_replication_scorecard.csv", index=False)

    return {
        "continuous_outcomes_analyzed": continuous_outcomes,
        "binary_outcomes_analyzed": binary_outcomes,
        "analysis_subsets": {k: int(len(v)) for k, v in analysis_subsets.items()},
        "num_continuous_tests": int(len(cont_tests)),
        "num_binary_tests": int(len(bin_tests)),
        "num_adjusted_continuous_models": int(len(adj_cont)),
        "num_adjusted_binary_models": int(len(adj_bin)),
        "num_baseline_plus_subtype_continuous_models": int(len(base_cont)),
        "num_baseline_plus_subtype_binary_models": int(len(base_bin)),
        "num_fdr_significant_continuous_tests": int((pd.to_numeric(cont_tests.get("FDR_Q_Value"), errors="coerce") <= 0.10).sum()) if not cont_tests.empty else 0,
        "num_fdr_significant_binary_tests": int((pd.to_numeric(bin_tests.get("FDR_Q_Value"), errors="coerce") <= 0.10).sum()) if not bin_tests.empty else 0,
        "num_fdr_significant_baseline_plus_subtype_continuous_models": int((pd.to_numeric(base_cont.get("FDR_Q_Value"), errors="coerce") <= 0.10).sum()) if not base_cont.empty else 0,
        "num_fdr_significant_baseline_plus_subtype_binary_models": int((pd.to_numeric(base_bin.get("FDR_Q_Value"), errors="coerce") <= 0.10).sum()) if not base_bin.empty else 0,
    }


# ---------------------------------------------------------------------
# Signature similarity / mapping helpers
# ---------------------------------------------------------------------
def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    a2 = a[mask]
    b2 = b[mask]
    if len(a2) < 2 or np.std(a2) == 0 or np.std(b2) == 0:
        return np.nan
    return float(np.corrcoef(a2, b2)[0, 1])


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    a2 = a[mask]
    b2 = b[mask]
    if len(a2) < 2:
        return np.nan
    corr, _ = stats.spearmanr(a2, b2)
    return float(corr) if pd.notna(corr) else np.nan


def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    a2 = a[mask]
    b2 = b[mask]
    if len(a2) == 0:
        return np.nan
    denom = np.linalg.norm(a2) * np.linalg.norm(b2)
    if denom == 0:
        return np.nan
    return float(np.dot(a2, b2) / denom)


def compute_signature_similarity(reference_sig: pd.DataFrame, external_sig: pd.DataFrame) -> pd.DataFrame:
    shared = [c for c in external_sig.columns if c in reference_sig.columns]
    rows = []
    for ext_subtype in external_sig.index.tolist():
        ext_vec = external_sig.loc[ext_subtype, shared].astype(float).values
        for ref_subtype in reference_sig.index.tolist():
            ref_vec = reference_sig.loc[ref_subtype, shared].astype(float).values
            pearson = _safe_pearson(ext_vec, ref_vec)
            spearman = _safe_spearman(ext_vec, ref_vec)
            cosine = _safe_cosine(ext_vec, ref_vec)
            euclidean = float(np.linalg.norm(ext_vec - ref_vec))
            composite = np.nanmean([pearson, cosine]) if not (pd.isna(pearson) and pd.isna(cosine)) else np.nan
            rows.append({
                "External_Subtype": int(ext_subtype),
                "Reference_Subtype": int(ref_subtype),
                "Num_Shared_Pathways": int(len(shared)),
                "Pearson": pearson,
                "Spearman": spearman,
                "Cosine": cosine,
                "Euclidean": euclidean,
                "Composite_Score": composite,
            })
    return pd.DataFrame(rows)


def best_signature_mapping(similarity_df: pd.DataFrame, external_labels: list[int], reference_labels: list[int]) -> tuple[dict[int, int] | None, float | None]:
    if len(external_labels) != len(reference_labels):
        return None, None
    lookup = {}
    for _, row in similarity_df.iterrows():
        lookup[(int(row["External_Subtype"]), int(row["Reference_Subtype"]))] = row["Composite_Score"]
    best_mapping = None
    best_total = -np.inf
    for perm in itertools.permutations(reference_labels):
        total = 0.0
        for ext, ref in zip(external_labels, perm):
            score = lookup.get((int(ext), int(ref)), np.nan)
            if pd.isna(score):
                score = -1e9
            total += float(score)
        if total > best_total:
            best_total = total
            best_mapping = {int(ext): int(ref) for ext, ref in zip(external_labels, perm)}
    return best_mapping, float(best_total)


def compare_labelings(df: pd.DataFrame, col_a: str, col_b: str, output_dir: Path, prefix: str) -> dict | None:
    if col_a not in df.columns or col_b not in df.columns:
        return None
    tmp = df[[col_a, col_b]].dropna().copy()
    if tmp.empty:
        return None
    tmp[col_a] = pd.to_numeric(tmp[col_a], errors="coerce")
    tmp[col_b] = pd.to_numeric(tmp[col_b], errors="coerce")
    tmp = tmp.dropna().copy()
    if tmp.empty:
        return None
    tmp[col_a] = tmp[col_a].astype(int)
    tmp[col_b] = tmp[col_b].astype(int)
    ctab = pd.crosstab(tmp[col_a], tmp[col_b])
    ctab.to_csv(output_dir / f"{prefix}_crosstab.csv")
    summary = {
        "n": int(len(tmp)),
        "agreement": float((tmp[col_a] == tmp[col_b]).mean()),
        "num_labels_a": int(tmp[col_a].nunique()),
        "num_labels_b": int(tmp[col_b].nunique()),
    }
    if tmp[col_a].nunique() > 1 and tmp[col_b].nunique() > 1:
        summary["adjusted_rand_index"] = float(adjusted_rand_score(tmp[col_a], tmp[col_b]))
        summary["normalized_mutual_information"] = float(normalized_mutual_info_score(tmp[col_a], tmp[col_b]))
    else:
        summary["adjusted_rand_index"] = np.nan
        summary["normalized_mutual_information"] = np.nan
    pd.DataFrame([summary]).to_csv(output_dir / f"{prefix}_summary.csv", index=False)
    return summary




def build_matched_pathway_replication_table(reference_sig: pd.DataFrame, external_sig: pd.DataFrame, mapping: dict[int, int]) -> pd.DataFrame:
    shared_cols = [c for c in external_sig.columns if c in reference_sig.columns]
    rows = []
    for ext_label, ref_label in mapping.items():
        ref_vec = reference_sig.loc[ref_label, shared_cols].astype(float)
        ext_vec = external_sig.loc[ext_label, shared_cols].astype(float)
        for pathway in shared_cols:
            ref_val = float(ref_vec[pathway])
            ext_val = float(ext_vec[pathway])
            rows.append({
                "Mapped_External_Subtype": int(ext_label),
                "Mapped_Reference_Subtype": int(ref_label),
                "Pathway": pathway,
                "Reference_Mean": ref_val,
                "External_Mean": ext_val,
                "Sign_Agree": int(np.sign(ref_val) == np.sign(ext_val)),
                "Absolute_Difference": float(abs(ref_val - ext_val)),
                "Mean_Absolute_Magnitude": float((abs(ref_val) + abs(ext_val)) / 2.0),
                "Concordance_Score": float(np.sign(ref_val * ext_val) * ((abs(ref_val) + abs(ext_val)) / 2.0)),
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["Mapped_External_Subtype", "Sign_Agree", "Concordance_Score"], ascending=[True, False, False]).reset_index(drop=True)
    return out

# ---------------------------------------------------------------------
# External Step 3-like rediscovery
# ---------------------------------------------------------------------
def run_external_unsupervised_rediscovery(
    external_full_df: pd.DataFrame,
    train_signature_matrix: pd.DataFrame,
    output_dir: Path,
    args: argparse.Namespace,
    pathway_feature_cols: list[str],
) -> dict:
    feature_cols = [c for c in pathway_feature_cols if c in external_full_df.columns]

    X_base = external_full_df[feature_cols].copy()
    X_base = impute_numeric_matrix(X_base, fill_value=0.0)

    X_ext_clean, ext_feature_cols, ext_dup_cols, ext_const_cols = feature_cleaning_like_step3(X_base)
    X_ext_clean = impute_numeric_matrix(X_ext_clean, fill_value=0.0)
    pd.DataFrame({"duplicate_feature_removed": ext_dup_cols}).to_csv(
        output_dir / "biofind_step3like_duplicate_features_removed.csv", index=False
    )
    pd.DataFrame({"constant_feature_removed": ext_const_cols}).to_csv(
        output_dir / "biofind_step3like_constant_features_removed.csv", index=False
    )

    if X_ext_clean.shape[0] < 10 or X_ext_clean.shape[1] < 2:
        return {"ran": False, "reason": "Too few external patients or features remained for Step 3 style rediscovery."}

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_ext_clean)

    tsne_ncomp_grid = parse_int_list(args.step3like_tsne_components_grid, default=[2, 3])
    perplexity_grid = [float(x) for x in parse_int_list(args.step3like_perplexity_grid, default=[5, 10, 20, 30, 40, 45, 50])]
    tuning_df = run_tsne_tuning_like_step3(X_scaled, tsne_ncomp_grid, perplexity_grid, args.random_state)
    tuning_df.to_csv(output_dir / "biofind_step3like_tsne_tuning_summary.csv", index=False)

    chosen_ncomp = int(args.step3like_final_tsne_components)
    chosen_perplexity = float(args.step3like_final_perplexity)
    max_valid_perplexity = max(2.0, min(X_scaled.shape[0] - 1, (X_scaled.shape[0] - 1) / 3.0))
    perplexity_used = min(chosen_perplexity, max_valid_perplexity)

    tsne = TSNE(
        n_components=chosen_ncomp,
        perplexity=float(perplexity_used),
        random_state=args.random_state,
        init="pca",
        learning_rate="auto",
    )
    X_tsne = tsne.fit_transform(X_scaled)

    compare_k_values = parse_int_list(args.step3like_compare_k, default=[3, 4])
    compare_k_values = [k for k in compare_k_values if 2 <= k < X_tsne.shape[0]]
    final_k = int(args.step3like_final_k)
    if final_k not in compare_k_values:
        compare_k_values.append(final_k)
    compare_k_values = sorted(set(compare_k_values))

    comparison_rows = []
    all_k_outputs = {}

    for k in compare_k_values:
        km = KMeans(
            n_clusters=k,
            init="random",
            random_state=args.random_state,
            n_init=50,
            max_iter=500,
            algorithm="elkan",
        )
        km_labels = km.fit_predict(X_tsne)
        km_counts, km_min_size, km_max_size, km_sizes_str = cluster_size_info(km_labels, k)
        km_sil = float(silhouette_score(X_tsne, km_labels)) if len(np.unique(km_labels)) > 1 else np.nan

        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=args.random_state,
            n_init=10,
            max_iter=500,
        )
        gmm.fit(X_tsne)
        gmm_probs_raw = gmm.predict_proba(X_tsne)
        best_perm, mapping_score = align_gmm_components_to_kmeans(km.cluster_centers_, gmm.means_)
        gmm_probs_aligned = gmm_probs_raw[:, best_perm]
        gmm_hard_aligned = np.argmax(gmm_probs_aligned, axis=1)
        gmm_counts, _gmm_min, _gmm_max, gmm_sizes_str = cluster_size_info(gmm_hard_aligned, k)
        gmm_sil = float(silhouette_score(X_tsne, gmm_hard_aligned)) if len(np.unique(gmm_hard_aligned)) > 1 else np.nan

        max_prob = gmm_probs_aligned.max(axis=1)
        second_prob = np.sort(gmm_probs_aligned, axis=1)[:, -2]
        prob_margin = max_prob - second_prob
        high_conf = (max_prob >= float(args.gmm_high_confidence_threshold)).astype(int)
        borderline = ((max_prob < float(args.gmm_borderline_maxprob_threshold)) | (prob_margin < float(args.gmm_borderline_margin_threshold))).astype(int)

        patient_detail = external_full_df.copy()
        patient_detail["Rediscovered_Subtype"] = km_labels
        patient_detail["Rediscovered_GMM_Most_Likely_Subtype"] = gmm_hard_aligned
        patient_detail["Rediscovered_GMM_Max_Prob"] = max_prob
        patient_detail["Rediscovered_GMM_Second_Prob"] = second_prob
        patient_detail["Rediscovered_GMM_Prob_Margin"] = prob_margin
        patient_detail["Rediscovered_High_Confidence"] = high_conf
        patient_detail["Rediscovered_Borderline"] = borderline
        for subtype_idx in range(k):
            patient_detail[f"Rediscovered_GMM_Prob_Subtype_{subtype_idx}"] = gmm_probs_aligned[:, subtype_idx]

        pathway_sig_matrix = make_signature_matrix(X_ext_clean, km_labels)
        pathway_sig_table = make_signature_table(pathway_sig_matrix)

        patient_detail.to_csv(output_dir / f"biofind_step3like_k{k}_patient_subtypes_with_confidence.csv", index=False)
        pathway_sig_table.to_csv(output_dir / f"biofind_step3like_k{k}_cluster_pathway_signatures.csv")
        pathway_sig_matrix.reset_index().to_csv(output_dir / f"biofind_step3like_k{k}_cluster_pathway_signature_matrix.csv", index=False)

        matched_mean_pearson = np.nan
        matched_mean_cosine = np.nan
        alignment_total_score = np.nan
        alignment_summary = None
        if k == len(train_signature_matrix.index.tolist()):
            ref_sig_subset = train_signature_matrix[[c for c in pathway_sig_matrix.columns if c in train_signature_matrix.columns]].copy()
            ext_sig_subset = pathway_sig_matrix[[c for c in pathway_sig_matrix.columns if c in train_signature_matrix.columns]].copy()
            sim_df = compute_signature_similarity(ref_sig_subset, ext_sig_subset)
            sim_df.to_csv(output_dir / f"biofind_step3like_k{k}_vs_project115_signature_similarity.csv", index=False)
            mapping, alignment_total_score = best_signature_mapping(sim_df, sorted(pathway_sig_matrix.index.tolist()), sorted(train_signature_matrix.index.tolist()))
            if mapping is not None:
                patient_detail["Aligned_Project115_Subtype"] = patient_detail["Rediscovered_Subtype"].map(mapping)
                match_rows = []
                pearsons = []
                cosines = []
                for ext_label, ref_label in mapping.items():
                    one = sim_df[(sim_df["External_Subtype"] == ext_label) & (sim_df["Reference_Subtype"] == ref_label)].copy()
                    if not one.empty:
                        row = one.iloc[0].to_dict()
                        row["Mapped_External_Subtype"] = ext_label
                        row["Mapped_Reference_Subtype"] = ref_label
                        match_rows.append(row)
                        pearsons.append(row.get("Pearson", np.nan))
                        cosines.append(row.get("Cosine", np.nan))
                alignment_summary = pd.DataFrame(match_rows)
                if not alignment_summary.empty:
                    alignment_summary.to_csv(output_dir / f"biofind_step3like_k{k}_alignment_summary.csv", index=False)
                matched_pathway_table = build_matched_pathway_replication_table(ref_sig_subset, ext_sig_subset, mapping)
                if not matched_pathway_table.empty:
                    matched_pathway_table.to_csv(output_dir / f"biofind_step3like_k{k}_matched_pathway_replication_table.csv", index=False)
                    concordant = matched_pathway_table[matched_pathway_table["Sign_Agree"] == 1].copy()
                    if not concordant.empty:
                        concordant = concordant.sort_values(["Mapped_External_Subtype", "Concordance_Score"], ascending=[True, False]).groupby("Mapped_External_Subtype").head(15)
                        concordant.to_csv(output_dir / f"biofind_step3like_k{k}_top_concordant_pathways.csv", index=False)
                    discordant = matched_pathway_table[matched_pathway_table["Sign_Agree"] == 0].copy()
                    if not discordant.empty:
                        discordant = discordant.sort_values(["Mapped_External_Subtype", "Absolute_Difference"], ascending=[True, False]).groupby("Mapped_External_Subtype").head(15)
                        discordant.to_csv(output_dir / f"biofind_step3like_k{k}_top_discordant_pathways.csv", index=False)
                matched_mean_pearson = float(np.nanmean(pearsons)) if len(pearsons) else np.nan
                matched_mean_cosine = float(np.nanmean(cosines)) if len(cosines) else np.nan

        comparison_rows.append({
            "k": int(k),
            "TSNE_n_components": int(chosen_ncomp),
            "TSNE_perplexity_requested": float(chosen_perplexity),
            "TSNE_perplexity_used": float(perplexity_used),
            "TSNE_KL_Divergence": float(tsne.kl_divergence_),
            "KMeans_Silhouette": km_sil,
            "KMeans_Min_Cluster_Size": km_min_size,
            "KMeans_Max_Cluster_Size": km_max_size,
            "KMeans_Cluster_Sizes_Sorted": km_sizes_str,
            "GMM_Hard_Silhouette": gmm_sil,
            "GMM_Hard_Cluster_Sizes_Sorted": gmm_sizes_str,
            "GMM_Mean_Max_Prob": float(np.mean(max_prob)),
            "GMM_Median_Max_Prob": float(np.median(max_prob)),
            "High_Confidence_Count": int(np.sum(high_conf)),
            "High_Confidence_Fraction": float(np.mean(high_conf)),
            "Borderline_Count": int(np.sum(borderline)),
            "Borderline_Fraction": float(np.mean(borderline)),
            "GMM_to_KMeans_Mapping_Score": float(mapping_score),
            "Signature_Mapping_Total_Score": alignment_total_score,
            "Matched_Mean_Pearson": matched_mean_pearson,
            "Matched_Mean_Cosine": matched_mean_cosine,
        })

        all_k_outputs[k] = {
            "patient_detail": patient_detail,
            "pathway_sig_table": pathway_sig_table,
            "pathway_sig_matrix": pathway_sig_matrix,
            "alignment_summary": alignment_summary,
        }

    comparison_df = pd.DataFrame(comparison_rows).sort_values("k").reset_index(drop=True)
    comparison_df.to_csv(output_dir / "biofind_step3like_k3_k4_model_comparison.csv", index=False)

    if final_k not in all_k_outputs:
        raise ValueError(f"Final Step 3-like k={final_k} was not evaluated.")

    final_detail = all_k_outputs[final_k]["patient_detail"].copy()
    final_sig_table = all_k_outputs[final_k]["pathway_sig_table"].copy()
    final_sig_matrix = all_k_outputs[final_k]["pathway_sig_matrix"].copy()

    final_detail[["Patient_ID", "Rediscovered_Subtype"]].rename(columns={"Rediscovered_Subtype": "Subtype"}).to_csv(
        output_dir / "biofind_step3like_patient_subtypes.csv", index=False
    )
    final_detail.to_csv(output_dir / "biofind_step3like_patient_subtypes_with_confidence.csv", index=False)
    final_detail[final_detail["Rediscovered_High_Confidence"] == 1].copy().to_csv(
        output_dir / "biofind_step3like_high_confidence_patient_subtypes.csv", index=False
    )
    final_sig_table.to_csv(output_dir / "biofind_step3like_cluster_pathway_signatures.csv")
    final_sig_matrix.reset_index().to_csv(output_dir / "biofind_step3like_cluster_pathway_signature_matrix.csv", index=False)

    projection_vs_unsup = None
    projection_vs_unsup_high = None
    if "Projected_Subtype" in final_detail.columns and "Aligned_Project115_Subtype" in final_detail.columns:
        projection_vs_unsup = compare_labelings(
            final_detail,
            "Aligned_Project115_Subtype",
            "Projected_Subtype",
            output_dir,
            "biofind_step3like_vs_projected",
        )
        tmp_high = final_detail.copy()
        if "Projected_High_Confidence" in tmp_high.columns:
            tmp_high = tmp_high[(tmp_high["Projected_High_Confidence"] == 1) & (tmp_high["Rediscovered_High_Confidence"] == 1)].copy()
            if not tmp_high.empty:
                projection_vs_unsup_high = compare_labelings(
                    tmp_high,
                    "Aligned_Project115_Subtype",
                    "Projected_Subtype",
                    output_dir,
                    "biofind_step3like_vs_projected_high_confidence",
                )

    outcome_summary = None
    if any(c in final_detail.columns for c in DEFAULT_CONTINUOUS_OUTCOMES + DEFAULT_BINARY_OUTCOMES):
        analysis_df = final_detail.copy()
        if "Aligned_Project115_Subtype" in analysis_df.columns:
            analysis_df["Rediscovered_Subtype"] = analysis_df["Aligned_Project115_Subtype"]
        outcome_summary = run_external_outcome_analysis(
            analysis_df,
            output_dir,
            file_prefix="biofind_step3like",
            subtype_col="Rediscovered_Subtype",
        )

    best_tsne_row = tuning_df.loc[tuning_df["kl_divergence"].idxmin()].to_dict() if not tuning_df.empty else None
    return {
        "ran": True,
        "n_external_patients_used": int(final_detail.shape[0]),
        "n_external_features_after_cleaning": int(len(ext_feature_cols)),
        "tsne_tuning_file": str(output_dir / "biofind_step3like_tsne_tuning_summary.csv"),
        "k_comparison_file": str(output_dir / "biofind_step3like_k3_k4_model_comparison.csv"),
        "chosen_tsne_components": int(chosen_ncomp),
        "chosen_perplexity_requested": float(chosen_perplexity),
        "chosen_perplexity_used": float(perplexity_used),
        "chosen_k": int(final_k),
        "best_tsne_row_by_kl": best_tsne_row,
        "comparison_row_for_chosen_k": comparison_df[comparison_df["k"] == int(final_k)].iloc[0].to_dict() if not comparison_df.empty and (comparison_df["k"] == int(final_k)).any() else None,
        "projection_vs_unsupervised": projection_vs_unsup,
        "projection_vs_unsupervised_high_confidence": projection_vs_unsup_high,
        "outcome_analysis": outcome_summary,
    }




def build_external_validation_scorecard(
    cv_summary: pd.DataFrame,
    feature_alignment: pd.DataFrame,
    pred_out: pd.DataFrame,
    outcome_summary: dict | None,
    unsupervised_summary: dict | None,
) -> pd.DataFrame:
    rows = []
    cv_row = cv_summary.iloc[0].to_dict() if not cv_summary.empty else {}
    fa_row = feature_alignment.iloc[0].to_dict() if not feature_alignment.empty else {}

    acc = pd.to_numeric(cv_row.get("accuracy"), errors="coerce")
    macro_f1 = pd.to_numeric(cv_row.get("macro_f1"), errors="coerce")
    rows.append({
        "Component": "Training projection model",
        "Metric": "Cross-validated accuracy / macro F1",
        "Value": f"accuracy={acc:.3f}; macro_f1={macro_f1:.3f}" if pd.notna(acc) and pd.notna(macro_f1) else np.nan,
        "Status": "PASS" if pd.notna(acc) and pd.notna(macro_f1) and acc >= 0.75 and macro_f1 >= 0.75 else "CAUTION",
        "Interpretation": "Checks whether the locked subtype projection model is strong enough to transport externally.",
    })

    missing = pd.to_numeric(fa_row.get("external_missing_features_filled_with_zero"), errors="coerce")
    extra = pd.to_numeric(fa_row.get("external_extra_features_ignored"), errors="coerce")
    rows.append({
        "Component": "Feature alignment",
        "Metric": "Missing / extra external pathway features",
        "Value": f"missing={int(missing) if pd.notna(missing) else 'NA'}; extra={int(extra) if pd.notna(extra) else 'NA'}",
        "Status": "PASS" if pd.notna(missing) and missing == 0 else "CAUTION",
        "Interpretation": "Near-zero missing features supports a clean transport of the discovery feature space.",
    })

    n_subtypes = int(pd.Series(pred_out["Projected_Subtype"]).dropna().nunique()) if "Projected_Subtype" in pred_out.columns else 0
    hc_frac = float(pd.to_numeric(pred_out.get("Projected_High_Confidence"), errors="coerce").mean()) if "Projected_High_Confidence" in pred_out.columns else np.nan
    mean_prob = float(pd.to_numeric(pred_out.get("Projected_Max_Prob"), errors="coerce").mean()) if "Projected_Max_Prob" in pred_out.columns else np.nan
    rows.append({
        "Component": "External assignment confidence",
        "Metric": "High-confidence fraction / mean max probability",
        "Value": f"high_conf={hc_frac:.3f}; mean_max_prob={mean_prob:.3f}" if pd.notna(hc_frac) and pd.notna(mean_prob) else np.nan,
        "Status": "PASS" if pd.notna(hc_frac) and pd.notna(mean_prob) and hc_frac >= 0.70 and mean_prob >= 0.80 else "CAUTION",
        "Interpretation": "Shows whether external patients map confidently into the discovery subtype space.",
    })
    rows.append({
        "Component": "External subtype coverage",
        "Metric": "Projected subtype diversity",
        "Value": int(n_subtypes),
        "Status": "PASS" if n_subtypes >= 2 else "CAUTION",
        "Interpretation": "At least two externally observed projected subtypes is the minimum for a non-trivial replication signal.",
    })

    if outcome_summary is not None:
        cont_sig = int(outcome_summary.get("num_fdr_significant_continuous_tests", 0))
        bin_sig = int(outcome_summary.get("num_fdr_significant_binary_tests", 0))
        add_cont = int(outcome_summary.get("num_fdr_significant_baseline_plus_subtype_continuous_models", 0))
        add_bin = int(outcome_summary.get("num_fdr_significant_baseline_plus_subtype_binary_models", 0))
        rows.append({
            "Component": "External clinical replication",
            "Metric": "FDR-significant subtype-outcome differences",
            "Value": int(cont_sig + bin_sig),
            "Status": "PASS" if (cont_sig + bin_sig) > 0 else "CAUTION",
            "Interpretation": "External subtype differences in available BioFIND phenotypes strengthen clinical relevance.",
        })
        rows.append({
            "Component": "Added value beyond baseline clinical covariates",
            "Metric": "FDR-significant baseline+subtype improvements",
            "Value": int(add_cont + add_bin),
            "Status": "PASS" if (add_cont + add_bin) > 0 else "CAUTION",
            "Interpretation": "Subtype should improve at least some external models beyond baseline clinical covariates.",
        })

    if unsupervised_summary is not None and unsupervised_summary.get("ran"):
        comp = unsupervised_summary.get("comparison_row_for_chosen_k", {}) or {}
        matched_cos = pd.to_numeric(comp.get("Matched_Mean_Cosine"), errors="coerce")
        matched_pear = pd.to_numeric(comp.get("Matched_Mean_Pearson"), errors="coerce")
        rows.append({
            "Component": "External unsupervised rediscovery",
            "Metric": "BioFIND Step 3-like rediscovery completed",
            "Value": True,
            "Status": "PASS",
            "Interpretation": "Direct external rediscovery is stronger than projection alone because it re-runs the clustering logic in the new cohort.",
        })
        rows.append({
            "Component": "Biological signature replication",
            "Metric": "Matched mean cosine / Pearson",
            "Value": f"cosine={matched_cos:.3f}; pearson={matched_pear:.3f}" if pd.notna(matched_cos) and pd.notna(matched_pear) else np.nan,
            "Status": "PASS" if ((pd.notna(matched_cos) and matched_cos >= 0.30) or (pd.notna(matched_pear) and matched_pear >= 0.30)) else "PARTIAL",
            "Interpretation": "Positive moderate similarity would support one-to-one biological subtype replication; weak similarity supports only partial replication.",
        })

    return pd.DataFrame(rows)

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="BioFIND external validation script rebuilt to mirror Step 1 + Step 3 more closely"
    )
    parser.add_argument("--project-dir", required=True, help="Project directory containing Project 115 training files")
    parser.add_argument("--train-pathways", default="patient_by_pathway_burden.csv")
    parser.add_argument("--train-subtypes", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-on-high-confidence-only", action="store_true")

    # External feature input choice
    parser.add_argument("--external-pathways", default=None, help="Optional already-built BioFIND pathway matrix")
    parser.add_argument("--external-gene-matrix", default=None, help="Optional BioFIND patient-by-gene matrix for Step 1 style rebuild")
    parser.add_argument("--reactome-gene-to-pathway-mapping", default=None, help="Reactome mapping file, usually reactome_gene_to_pathway_mapping.csv")

    # Step 1 style controls
    parser.add_argument("--min-matched-genes-per-pathway", type=int, default=2)
    parser.add_argument("--remove-broad-pathways", action="store_true", default=True)
    parser.add_argument("--max-matched-genes-per-pathway", type=int, default=15)
    parser.add_argument("--min-pathway-std", type=float, default=0.01)
    parser.add_argument("--max-pathway-corr", type=float, default=0.95)

    # BioFIND phenotype / filters
    parser.add_argument("--biofind-primary-diagnosis", default=None)
    parser.add_argument("--biofind-screening-demographics", default=None)
    parser.add_argument("--biofind-guid", default=None)
    parser.add_argument("--restrict-biofind-to-idiopathic-pd", action="store_true")

    # BioFIND outcomes
    parser.add_argument("--biofind-mdsupdrs3", default=None)
    parser.add_argument("--biofind-pdmeduse", default=None)
    parser.add_argument("--biofind-moca", default=None)
    parser.add_argument("--biofind-pdfeatures", default=None)
    parser.add_argument("--biofind-modseadl", default=None)

    # Step 3 style external rediscovery settings
    parser.add_argument("--skip-external-unsupervised", action="store_true")
    parser.add_argument("--step3like-tsne-components-grid", default="2,3")
    parser.add_argument("--step3like-perplexity-grid", default="5,10,20,30,40,45,50")
    parser.add_argument("--step3like-final-tsne-components", type=int, default=3)
    parser.add_argument("--step3like-final-perplexity", type=float, default=50.0)
    parser.add_argument("--step3like-compare-k", default="3,4")
    parser.add_argument("--step3like-final-k", type=int, default=3)

    # GMM confidence thresholds copied from Step 3
    parser.add_argument("--gmm-high-confidence-threshold", type=float, default=0.80)
    parser.add_argument("--gmm-borderline-maxprob-threshold", type=float, default=0.60)
    parser.add_argument("--gmm-borderline-margin-threshold", type=float, default=0.20)

    parser.add_argument("--random-state", type=int, default=123)
    args = parser.parse_args()

    project_dir = Path(args.project_dir)

    # Autodetect common BioFIND phenotype files seen in this project directory if the user did not pass them explicitly.
    args.biofind_primary_diagnosis = resolve_optional_input_path(
        project_dir,
        args.biofind_primary_diagnosis,
        [
            "Primary_Diagnosis_21Mar2026.csv",
            "Primary_Diagnosis_21Mar2026",
        ],
        "BioFIND Primary Diagnosis",
    )
    args.biofind_screening_demographics = resolve_optional_input_path(
        project_dir,
        args.biofind_screening_demographics,
        [
            "Screening_Demographics_21Mar2026.csv",
            "Screening_Demographics_21Mar2026",
        ],
        "BioFIND Screening Demographics",
    )
    args.biofind_guid = resolve_optional_input_path(
        project_dir,
        args.biofind_guid,
        [
            "Global_Unique_ID_21Mar2026.csv",
            "Global_Unique_ID_21Mar2026",
        ],
        "BioFIND Global Unique ID",
    )
    args.biofind_mdsupdrs3 = resolve_optional_input_path(
        project_dir,
        args.biofind_mdsupdrs3,
        [
            "MDS_UPDRS_Part_III__Post_Dose_21Mar2026.csv",
            "MDS_UPDRS_Part_III__Post_Dose_21Mar2026",
            "MDS_UPDRS_Part_III__Post_Dose__21Mar2026.csv",
            "MDS_UPDRS_Part_III__Post_Dose__21Mar2026",
        ],
        "BioFIND MDS-UPDRS Part III",
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_pathways_path = Path(args.train_pathways)
    if not train_pathways_path.is_absolute():
        train_pathways_path = project_dir / train_pathways_path
    if not train_pathways_path.exists():
        raise FileNotFoundError(f"Training pathway matrix not found: {train_pathways_path}")

    subtype_file = resolve_subtype_file(args)
    log(f"Using training subtype file: {subtype_file}")

    train_subtypes = load_training_subtypes(subtype_file, train_on_high_conf_only=args.train_on_high_confidence_only)
    train_pathways = load_pathway_matrix(train_pathways_path)
    train = train_subtypes.merge(train_pathways, on="Patient_ID", how="inner")
    if train.empty:
        raise ValueError("Training subtype labels and pathway matrix have no overlapping patients.")

    train_feature_cols = [c for c in train.columns if c not in {"Patient_ID", "Subtype", "High_Confidence"}]
    X_train_raw = train[train_feature_cols].copy()
    X_train_raw = impute_numeric_matrix(X_train_raw, fill_value=0.0)
    X_train_clean, clean_feature_cols, duplicate_cols, constant_cols = feature_cleaning_like_step3(X_train_raw)
    X_train_clean = impute_numeric_matrix(X_train_clean, fill_value=0.0)
    train_clean = pd.concat([train[["Patient_ID", "Subtype"]].reset_index(drop=True), X_train_clean.reset_index(drop=True)], axis=1)
    X_train = train_clean[clean_feature_cols].copy()
    y_raw = train_clean["Subtype"].astype(int).values
    train_signature_matrix = make_signature_matrix(X_train, y_raw)
    make_signature_table(train_signature_matrix).to_csv(output_dir / "project115_training_cluster_pathway_signatures_recomputed.csv")

    # ---------------------------------------------------------
    # External feature matrix: either load or rebuild like Step 1
    # ---------------------------------------------------------
    external_pathway_df = None
    step1like_summary = None
    if args.external_pathways:
        external_pathways_path = Path(args.external_pathways)
        if not external_pathways_path.is_absolute():
            external_pathways_path = project_dir / external_pathways_path
        if not external_pathways_path.exists():
            raise FileNotFoundError(f"External pathway matrix not found: {external_pathways_path}")
        external_pathway_df = load_pathway_matrix(external_pathways_path)
        log(f"Loaded external pathway matrix: {external_pathways_path}")
    elif args.external_gene_matrix:
        external_gene_path = Path(args.external_gene_matrix)
        if not external_gene_path.is_absolute():
            external_gene_path = project_dir / external_gene_path
        if not external_gene_path.exists():
            raise FileNotFoundError(f"External gene matrix not found: {external_gene_path}")

        mapping_path = Path(args.reactome_gene_to_pathway_mapping) if args.reactome_gene_to_pathway_mapping else (project_dir / "reactome_gene_to_pathway_mapping.csv")
        if not mapping_path.exists():
            raise FileNotFoundError(
                f"Reactome gene-to-pathway mapping file not found: {mapping_path}. "
                "Pass --reactome-gene-to-pathway-mapping or place reactome_gene_to_pathway_mapping.csv in project-dir."
            )

        gene_df, gene_cols = load_gene_matrix(external_gene_path)
        mapping_df = load_step1_mapping(mapping_path)
        external_pathway_df, qc_df, step1like_summary = build_pathway_matrix_like_step1(
            gene_df=gene_df,
            mapping_df=mapping_df,
            min_genes_per_pathway=args.min_matched_genes_per_pathway,
            remove_broad_pathways=args.remove_broad_pathways,
            max_genes_per_pathway=args.max_matched_genes_per_pathway,
            min_pathway_std=args.min_pathway_std,
            max_pathway_corr=args.max_pathway_corr,
            standardize_pathways=True,
        )
        external_pathway_df.to_csv(output_dir / "biofind_step1like_patient_by_pathway_burden.csv", index=False)
        qc_df.to_csv(output_dir / "biofind_step1like_pathway_mapping_qc.csv", index=False)
        pd.DataFrame([step1like_summary]).to_csv(output_dir / "biofind_step1like_summary.csv", index=False)
        log("Built external pathway matrix using Step 1 style logic.")
    else:
        raise ValueError("Provide either --external-pathways or --external-gene-matrix.")

    external_feature_cols = [c for c in external_pathway_df.columns if c != "Patient_ID"]
    external_raw = external_pathway_df[external_feature_cols].copy()

    # Keep a full external feature frame for unsupervised rediscovery.
    external_full = pd.concat([external_pathway_df[["Patient_ID"]].copy(), external_raw.copy()], axis=1)

    pheno = build_biofind_pheno_table(args)
    if pheno is not None:
        external_full = external_full.merge(pheno, on="Patient_ID", how="left")
        if args.restrict_biofind_to_idiopathic_pd and "BioFIND_Idiopathic_PD" in external_full.columns:
            before = len(external_full)
            external_full = external_full[external_full["BioFIND_Idiopathic_PD"] == 1].copy()
            log(f"Restricted BioFIND external cohort to idiopathic PD: {len(external_full)} / {before}")

    outcomes = build_biofind_outcomes_table(args)
    if outcomes is not None:
        external_full = external_full.merge(outcomes, on="Patient_ID", how="left")
        log("Merged external BioFIND outcome files.")

    if external_full.empty:
        raise ValueError("No external BioFIND patients remain after filtering.")

    # ---------------------------------------------------------
    # Locked external projection into Project 115 subtype space
    # ---------------------------------------------------------
    # Use the original pathway feature columns from the saved external pathway matrix.
    ext_path_only = external_full[["Patient_ID"] + [c for c in external_full.columns if c in external_raw.columns]].copy()
    X_external_aligned, missing_external_cols, extra_external_cols = align_external_features(ext_path_only.drop(columns=["Patient_ID"]), clean_feature_cols)
    X_external_aligned = impute_numeric_matrix(X_external_aligned, fill_value=0.0)
    external_projection_df = pd.concat([external_full[["Patient_ID"]].reset_index(drop=True), X_external_aligned.reset_index(drop=True)], axis=1)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    model = make_assignment_pipeline(random_state=args.random_state)
    model.fit(X_train, y)
    cv_summary = compute_training_cv_metrics(X_train, y, model)
    cv_summary.to_csv(output_dir / "training_projection_cv_summary.csv", index=False)

    ext_pred_enc = model.predict(X_external_aligned)
    ext_pred_prob = model.predict_proba(X_external_aligned)
    ext_pred = label_encoder.inverse_transform(ext_pred_enc)

    pred_out = external_full.copy()
    pred_out["Projected_Subtype"] = ext_pred
    pred_out["Projected_Max_Prob"] = np.max(ext_pred_prob, axis=1)
    pred_out["Projected_Second_Prob"] = np.partition(ext_pred_prob, -2, axis=1)[:, -2]
    pred_out["Projected_Prob_Margin"] = pred_out["Projected_Max_Prob"] - pred_out["Projected_Second_Prob"]
    pred_out["Projected_High_Confidence"] = (pred_out["Projected_Max_Prob"] >= float(args.gmm_high_confidence_threshold)).astype(int)
    pred_out["Projected_Borderline"] = (
        (pred_out["Projected_Max_Prob"] < float(args.gmm_borderline_maxprob_threshold)) |
        (pred_out["Projected_Prob_Margin"] < float(args.gmm_borderline_margin_threshold))
    ).astype(int)

    subtype_order = list(label_encoder.classes_)
    for i, subtype_val in enumerate(subtype_order):
        pred_out[f"Prob_Subtype_{subtype_val}"] = ext_pred_prob[:, i]

    pre = model.named_steps["pre"]
    X_train_trans = pre.transform(X_train)
    X_ext_trans = pre.transform(X_external_aligned)
    centroid_model = NearestCentroid()
    centroid_model.fit(X_train_trans, y)
    centroid_pred_enc = centroid_model.predict(X_ext_trans)
    centroid_pred = label_encoder.inverse_transform(centroid_pred_enc)
    pred_out["Centroid_Subtype"] = centroid_pred
    pred_out["Classifier_Centroid_Agree"] = (pred_out["Projected_Subtype"] == pred_out["Centroid_Subtype"]).astype(int)
    centroids = centroid_model.centroids_
    for i, subtype_val in enumerate(subtype_order):
        d = np.linalg.norm(X_ext_trans - centroids[i], axis=1)
        pred_out[f"Centroid_Distance_Subtype_{subtype_val}"] = d
    pred_out["Centroid_Min_Distance"] = pred_out[[f"Centroid_Distance_Subtype_{s}" for s in subtype_order]].min(axis=1)

    pred_out.to_csv(output_dir / "biofind_external_projected_subtypes.csv", index=False)
    pred_out[ ["Projected_Subtype"] ].value_counts().sort_index()
    counts = pred_out["Projected_Subtype"].value_counts().sort_index().rename_axis("Subtype").reset_index(name="N")
    counts.to_csv(output_dir / "biofind_projected_subtype_counts.csv", index=False)

    feature_alignment = pd.DataFrame([{
        "training_n_patients": int(train_clean.shape[0]),
        "training_n_features_before_step3_cleaning": int(len(train_feature_cols)),
        "training_n_features_after_step3_cleaning": int(len(clean_feature_cols)),
        "duplicate_training_features_removed": int(len(duplicate_cols)),
        "constant_training_features_removed": int(len(constant_cols)),
        "external_n_patients_after_optional_filtering": int(pred_out.shape[0]),
        "external_missing_features_filled_with_zero": int(len(missing_external_cols)),
        "external_extra_features_ignored": int(len(extra_external_cols)),
    }])
    feature_alignment.to_csv(output_dir / "feature_alignment_summary.csv", index=False)
    pd.DataFrame({"duplicate_training_feature": duplicate_cols}).to_csv(output_dir / "duplicate_training_features_removed.csv", index=False)
    pd.DataFrame({"constant_training_feature": constant_cols}).to_csv(output_dir / "constant_training_features_removed.csv", index=False)
    pd.DataFrame({"external_missing_feature_filled_with_zero": missing_external_cols}).to_csv(output_dir / "external_missing_features_filled_with_zero.csv", index=False)
    pd.DataFrame({"external_extra_feature_ignored": extra_external_cols}).to_csv(output_dir / "external_extra_features_ignored.csv", index=False)

    outcome_summary = None
    if outcomes is not None:
        if not HAS_STATSMODELS:
            log("statsmodels not found: adjusted age/sex models will be skipped, but unadjusted outcome summaries/tests will still be saved.")
        outcome_summary = run_external_outcome_analysis(pred_out, output_dir, file_prefix="biofind_external_projected", subtype_col="Projected_Subtype")

    unsupervised_summary = None
    if not args.skip_external_unsupervised:
        log("Running Step 3-like unsupervised subtype rediscovery inside BioFIND...")
        unsupervised_summary = run_external_unsupervised_rediscovery(
            pred_out,
            train_signature_matrix,
            output_dir,
            args,
            pathway_feature_cols=external_raw.columns.tolist(),
        )

    summary = {
        "training_subtype_file_used": str(subtype_file),
        "train_on_high_confidence_only": bool(args.train_on_high_confidence_only),
        "statsmodels_available": bool(HAS_STATSMODELS),
        "n_training_patients": int(train_clean.shape[0]),
        "n_external_patients_final": int(pred_out.shape[0]),
        "subtype_counts_external": {str(k): int(v) for k, v in pred_out["Projected_Subtype"].value_counts().sort_index().to_dict().items()},
        "mean_external_max_prob": float(pred_out["Projected_Max_Prob"].mean()),
        "median_external_max_prob": float(pred_out["Projected_Max_Prob"].median()),
        "high_confidence_fraction_external": float(pred_out["Projected_High_Confidence"].mean()),
        "classifier_centroid_agreement_external": float(pred_out["Classifier_Centroid_Agree"].mean()),
    }
    if step1like_summary is not None:
        summary["external_step1like_rebuild"] = step1like_summary
    if outcome_summary is not None:
        summary["external_outcome_analysis"] = outcome_summary
    if unsupervised_summary is not None:
        summary["external_step3like_rediscovery"] = unsupervised_summary

    validation_scorecard = build_external_validation_scorecard(
        cv_summary=cv_summary,
        feature_alignment=feature_alignment,
        pred_out=pred_out,
        outcome_summary=outcome_summary,
        unsupervised_summary=unsupervised_summary,
    )
    if not validation_scorecard.empty:
        validation_scorecard.to_csv(output_dir / "external_validation_scorecard.csv", index=False)

    with open(output_dir / "external_projection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log("\nDone.")
    log(f"Outputs written to: {output_dir}")
    log("Main files:")
    if args.external_gene_matrix:
        log(f"  - {output_dir / 'biofind_step1like_patient_by_pathway_burden.csv'}")
        log(f"  - {output_dir / 'biofind_step1like_pathway_mapping_qc.csv'}")
    log(f"  - {output_dir / 'biofind_external_projected_subtypes.csv'}")
    log(f"  - {output_dir / 'biofind_projected_subtype_counts.csv'}")
    log(f"  - {output_dir / 'training_projection_cv_summary.csv'}")
    log(f"  - {output_dir / 'feature_alignment_summary.csv'}")
    if outcome_summary is not None:
        log(f"  - {output_dir / 'biofind_external_projected_subtypes_with_outcomes.csv'}")
        log(f"  - {output_dir / 'biofind_external_projected_baseline_clinical_vs_plus_subtype_continuous_models.csv'}")
        log(f"  - {output_dir / 'biofind_external_projected_baseline_clinical_vs_plus_subtype_binary_models.csv'}")
    log(f"  - {output_dir / 'external_validation_scorecard.csv'}")
    if unsupervised_summary is not None and unsupervised_summary.get('ran'):
        log(f"  - {output_dir / 'biofind_step3like_tsne_tuning_summary.csv'}")
        log(f"  - {output_dir / 'biofind_step3like_k3_k4_model_comparison.csv'}")
        log(f"  - {output_dir / 'biofind_step3like_patient_subtypes_with_confidence.csv'}")
        log(f"  - {output_dir / 'biofind_step3like_cluster_pathway_signatures.csv'}")


if __name__ == "__main__":
    main()
