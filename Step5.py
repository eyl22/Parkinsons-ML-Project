# ============================================================
# STEP 5: INTERNAL STABILITY & ROBUSTNESS
# Tests whether the discovered subtypes are stable or random.
# ============================================================
#
# This version evaluates TWO stability tracks:
#
# TRACK A: Exact reported pipeline stability
# - standardize pathway features
# - run t-SNE
# - cluster t-SNE embedding with KMeans
# - repeated 80% subsampling
# - compute pairwise ARI across runs on overlapping patients
# - compare pathway signatures across runs
#
# TRACK B: PCA-based clustering stability
# - standardize pathway features
# - run PCA
# - cluster PCA space with KMeans
# - repeated 80% subsampling
# - compute pairwise ARI across runs on overlapping patients
# - compare pathway signatures across runs
#
# Why do both?
# - t-SNE + KMeans tests stability of the exact Step 3 style pipeline
# - PCA + KMeans tests whether subtype structure is more robust in a
#   more stable and paper-defensible reduced feature space
#
# Main outputs:
# - per-run subtype assignments
# - per-run pathway signatures
# - ARI summaries
# - centroid/pathway-signature similarity summaries
# - patient co-clustering matrices
# - plots for paper / supplement
#
# IMPORTANT:
# - Final reported Step 3 solution used t-SNE + KMeans with k=4
# - This script preserves that pipeline for one track
# - The second track replaces direct KMeans with PCA + KMeans
#
# ============================================================

import os
import itertools
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")


# ============================================================
# 0. USER SETTINGS
# ============================================================
input_file = "patient_by_pathway_burden.csv"
id_col = "Patient_ID"

# Match Step 3 final chosen settings
random_state = 123
final_k_chosen = 3

# t-SNE settings from Step 3
tsne_n_components_chosen = 3
perplexity_chosen = 50.0

# PCA settings for the new second track
pca_n_components_chosen = 10

# KMeans settings from Step 3
kmeans_init = "random"
kmeans_n_init = 50
kmeans_max_iter = 500
kmeans_algorithm = "elkan"

# Stability settings
subsample_fraction = 0.80
n_stability_runs = 100
min_overlap_for_pairwise_comparison = 30

# Output directory
out_dir = "step5_outputs_k=3"
os.makedirs(out_dir, exist_ok=True)

# Output files
clean_matrix_file = os.path.join(out_dir, "step5_cleaned_pathway_matrix.csv")

tsne_assignments_file = os.path.join(out_dir, "step5_tsne_run_assignments.csv")
pca_assignments_file = os.path.join(out_dir, "step5_pca_run_assignments.csv")

tsne_run_summary_file = os.path.join(out_dir, "step5_tsne_run_summary.csv")
pca_run_summary_file = os.path.join(out_dir, "step5_pca_run_summary.csv")

tsne_pairwise_ari_file = os.path.join(out_dir, "step5_tsne_pairwise_ari.csv")
pca_pairwise_ari_file = os.path.join(out_dir, "step5_pca_pairwise_ari.csv")

tsne_pairwise_signature_file = os.path.join(out_dir, "step5_tsne_pairwise_signature_similarity.csv")
pca_pairwise_signature_file = os.path.join(out_dir, "step5_pca_pairwise_signature_similarity.csv")

tsne_consensus_file = os.path.join(out_dir, "step5_tsne_patient_coclustering_matrix.csv")
pca_consensus_file = os.path.join(out_dir, "step5_pca_patient_coclustering_matrix.csv")

overall_summary_file = os.path.join(out_dir, "step5_overall_stability_summary.csv")

# Plots
tsne_ari_hist_plot = os.path.join(out_dir, "step5_tsne_ari_hist.png")
pca_ari_hist_plot = os.path.join(out_dir, "step5_pca_ari_hist.png")

tsne_signature_hist_plot = os.path.join(out_dir, "step5_tsne_signature_similarity_hist.png")
pca_signature_hist_plot = os.path.join(out_dir, "step5_pca_signature_similarity_hist.png")

tsne_cluster_size_plot = os.path.join(out_dir, "step5_tsne_cluster_size_stability.png")
pca_cluster_size_plot = os.path.join(out_dir, "step5_pca_cluster_size_stability.png")

tsne_consensus_heatmap_plot = os.path.join(out_dir, "step5_tsne_consensus_heatmap.png")
pca_consensus_heatmap_plot = os.path.join(out_dir, "step5_pca_consensus_heatmap.png")

tsne_summary_bar_plot = os.path.join(out_dir, "step5_tsne_summary_bar.png")
pca_summary_bar_plot = os.path.join(out_dir, "step5_pca_summary_bar.png")

pca_explained_variance_file = os.path.join(out_dir, "step5_pca_explained_variance_full_data.csv")


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================
def cluster_size_info(labels, k):
    counts = np.bincount(labels, minlength=k)
    return counts, int(counts.min()), int(counts.max()), str(sorted(counts.tolist(), reverse=True))


def make_pathway_signature_table(patient_ids, subtype_labels, X_clean_df, id_col_name):
    temp = pd.concat(
        [
            patient_ids.reset_index(drop=True).rename(id_col_name),
            X_clean_df.reset_index(drop=True),
            pd.Series(subtype_labels, name="Subtype")
        ],
        axis=1
    )

    sig = (
        temp.groupby("Subtype")[X_clean_df.columns]
        .mean()
        .T
    )

    sig.columns = [f"Subtype_{c}" for c in sig.columns]
    sig["Max_Mean"] = sig.max(axis=1)
    sig["Min_Mean"] = sig.min(axis=1)
    sig["Range"] = sig["Max_Mean"] - sig["Min_Mean"]

    sig_sorted = sig.sort_values("Range", ascending=False)
    return sig_sorted


def align_centers(reference_centers, target_centers):
    """
    Align target cluster numbering to reference cluster numbering
    by minimizing total Euclidean distance between cluster centers.
    """
    k = reference_centers.shape[0]
    best_perm = None
    best_score = np.inf

    for perm in itertools.permutations(range(k)):
        score = 0.0
        for ref_idx in range(k):
            tgt_idx = perm[ref_idx]
            score += np.linalg.norm(reference_centers[ref_idx] - target_centers[tgt_idx])
        if score < best_score:
            best_score = score
            best_perm = perm

    return list(best_perm), float(best_score)


def relabel_by_permutation(labels, perm):
    """
    perm[new_label] = old_label
    Output labels are renumbered to match reference numbering.
    """
    out = np.empty_like(labels)
    for new_label, old_label in enumerate(perm):
        out[labels == old_label] = new_label
    return out


def signature_matrix_from_table(sig_df):
    subtype_cols = [c for c in sig_df.columns if c.startswith("Subtype_") and c.count("_") == 1]
    return sig_df[subtype_cols].copy()


def flatten_signature_matrix(sig_df):
    mat = signature_matrix_from_table(sig_df)
    return mat.values.flatten()


def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 2:
        return np.nan

    a_valid = a[valid]
    b_valid = b[valid]

    if np.std(a_valid) == 0 or np.std(b_valid) == 0:
        return np.nan

    return float(np.corrcoef(a_valid, b_valid)[0, 1])


def fit_kmeans_model(X_input, k, seed):
    km = KMeans(
        n_clusters=k,
        init=kmeans_init,
        random_state=seed,
        n_init=kmeans_n_init,
        max_iter=kmeans_max_iter,
        algorithm=kmeans_algorithm
    )
    labels = km.fit_predict(X_input)
    return km, labels


def build_consensus_matrices(patient_ids):
    ids = patient_ids.astype(str).tolist()
    n = len(ids)
    together = np.zeros((n, n), dtype=float)
    same_cluster = np.zeros((n, n), dtype=float)
    id_to_idx = {pid: i for i, pid in enumerate(ids)}
    return ids, id_to_idx, together, same_cluster


def update_consensus_matrices(run_patient_ids, run_labels, id_to_idx, together_mat, same_cluster_mat):
    run_patient_ids = [str(x) for x in run_patient_ids]
    for i in range(len(run_patient_ids)):
        idx_i = id_to_idx[run_patient_ids[i]]
        together_mat[idx_i, idx_i] += 1
        same_cluster_mat[idx_i, idx_i] += 1

        for j in range(i + 1, len(run_patient_ids)):
            idx_j = id_to_idx[run_patient_ids[j]]
            together_mat[idx_i, idx_j] += 1
            together_mat[idx_j, idx_i] += 1

            if run_labels[i] == run_labels[j]:
                same_cluster_mat[idx_i, idx_j] += 1
                same_cluster_mat[idx_j, idx_i] += 1


def finalize_consensus_matrix(patient_ids, together_mat, same_cluster_mat):
    with np.errstate(divide="ignore", invalid="ignore"):
        consensus = np.divide(
            same_cluster_mat,
            together_mat,
            out=np.zeros_like(same_cluster_mat, dtype=float),
            where=together_mat > 0
        )
    consensus_df = pd.DataFrame(consensus, index=patient_ids, columns=patient_ids)
    return consensus_df


def plot_histogram(values, title, xlabel, outfile, bins=20):
    values = pd.Series(values).dropna()
    plt.figure(figsize=(7, 5))
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()


def plot_cluster_size_stability(run_summary_df, k, title, outfile):
    plt.figure(figsize=(8, 5))
    for subtype in range(k):
        plt.plot(
            run_summary_df["Run"],
            run_summary_df[f"Cluster_{subtype}_Size"],
            marker="o",
            linewidth=1,
            label=f"Subtype {subtype}"
        )
    plt.title(title)
    plt.xlabel("Run")
    plt.ylabel("Cluster size")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()


def plot_consensus_heatmap(consensus_df, title, outfile):
    plt.figure(figsize=(8, 7))
    plt.imshow(consensus_df.values, aspect="auto", vmin=0, vmax=1)
    plt.colorbar(label="Co-clustering frequency")
    plt.title(title)
    plt.xlabel("Patients")
    plt.ylabel("Patients")
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()


def plot_summary_bar(metric_names, metric_values, title, outfile):
    plt.figure(figsize=(8, 5))
    plt.bar(metric_names, metric_values)
    plt.title(title)
    plt.ylabel("Value")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()


def pairwise_run_comparisons(run_records, min_overlap):
    """
    Compare every pair of runs on:
    - ARI across overlapping patients
    - signature similarity across pathway signatures
    """
    ari_rows = []
    sig_rows = []

    for i in range(len(run_records)):
        for j in range(i + 1, len(run_records)):
            run_i = run_records[i]
            run_j = run_records[j]

            df_i = run_i["assignment_df"][[id_col, "Aligned_Subtype"]].copy()
            df_j = run_j["assignment_df"][[id_col, "Aligned_Subtype"]].copy()

            merged = pd.merge(df_i, df_j, on=id_col, how="inner", suffixes=("_i", "_j"))
            overlap_n = merged.shape[0]

            if overlap_n >= min_overlap:
                ari = adjusted_rand_score(
                    merged["Aligned_Subtype_i"],
                    merged["Aligned_Subtype_j"]
                )
            else:
                ari = np.nan

            ari_rows.append({
                "Run_A": run_i["run_idx"],
                "Run_B": run_j["run_idx"],
                "Overlap_N": overlap_n,
                "ARI": float(ari) if not pd.isna(ari) else np.nan
            })

            sig_i = flatten_signature_matrix(run_i["signature_df"])
            sig_j = flatten_signature_matrix(run_j["signature_df"])

            sig_corr = safe_corr(sig_i, sig_j)

            valid = np.isfinite(sig_i) & np.isfinite(sig_j)
            if valid.sum() == 0:
                sig_euclid = np.nan
            else:
                sig_euclid = float(np.linalg.norm(sig_i[valid] - sig_j[valid]))

            sig_rows.append({
                "Run_A": run_i["run_idx"],
                "Run_B": run_j["run_idx"],
                "Signature_Correlation": sig_corr,
                "Signature_Euclidean_Distance": sig_euclid,
                "Center_Mapping_Score_A_to_Ref": run_i["mapping_score_to_reference"],
                "Center_Mapping_Score_B_to_Ref": run_j["mapping_score_to_reference"]
            })

    ari_df = pd.DataFrame(ari_rows)
    sig_df = pd.DataFrame(sig_rows)
    return ari_df, sig_df


def enforce_subtype_columns(sig_df, k):
    desired_subtype_cols = [f"Subtype_{i}" for i in range(k)]
    sig_df = sig_df.copy()

    for col in desired_subtype_cols:
        if col not in sig_df.columns:
            sig_df[col] = np.nan

    ordered_cols = desired_subtype_cols + ["Max_Mean", "Min_Mean", "Range"]
    other_cols = [c for c in sig_df.columns if c not in ordered_cols]
    sig_df = sig_df[ordered_cols + other_cols]
    return sig_df


def summarize_stability(track_name, run_summary_df, pairwise_ari_df, pairwise_sig_df):
    ari_vals = pairwise_ari_df["ARI"].dropna()
    sig_corr_vals = pairwise_sig_df["Signature_Correlation"].dropna()
    sig_dist_vals = pairwise_sig_df["Signature_Euclidean_Distance"].dropna()

    row = {
        "Track": track_name,
        "N_Runs": int(run_summary_df.shape[0]),
        "Mean_Min_Cluster_Size": float(run_summary_df["Min_Cluster_Size"].mean()),
        "Median_Min_Cluster_Size": float(run_summary_df["Min_Cluster_Size"].median()),
        "Mean_Max_Cluster_Size": float(run_summary_df["Max_Cluster_Size"].mean()),
        "Mean_Signature_Corr_To_Full_Reference": float(run_summary_df["Signature_Correlation_To_Full_Reference"].mean()),
        "Median_Signature_Corr_To_Full_Reference": float(run_summary_df["Signature_Correlation_To_Full_Reference"].median()),
        "Mean_Signature_Dist_To_Full_Reference": float(run_summary_df["Signature_Euclidean_Distance_To_Full_Reference"].mean()),
        "Median_Signature_Dist_To_Full_Reference": float(run_summary_df["Signature_Euclidean_Distance_To_Full_Reference"].median()),
        "Mean_Pairwise_ARI": float(ari_vals.mean()) if len(ari_vals) > 0 else np.nan,
        "Median_Pairwise_ARI": float(ari_vals.median()) if len(ari_vals) > 0 else np.nan,
        "Std_Pairwise_ARI": float(ari_vals.std(ddof=1)) if len(ari_vals) > 1 else np.nan,
        "Min_Pairwise_ARI": float(ari_vals.min()) if len(ari_vals) > 0 else np.nan,
        "Max_Pairwise_ARI": float(ari_vals.max()) if len(ari_vals) > 0 else np.nan,
        "Mean_Pairwise_Signature_Correlation": float(sig_corr_vals.mean()) if len(sig_corr_vals) > 0 else np.nan,
        "Median_Pairwise_Signature_Correlation": float(sig_corr_vals.median()) if len(sig_corr_vals) > 0 else np.nan,
        "Mean_Pairwise_Signature_Distance": float(sig_dist_vals.mean()) if len(sig_dist_vals) > 0 else np.nan,
        "Median_Pairwise_Signature_Distance": float(sig_dist_vals.median()) if len(sig_dist_vals) > 0 else np.nan
    }
    return row


# ============================================================
# 2. LOAD AND CLEAN PATHWAY BURDEN MATRIX
# ============================================================
df = pd.read_csv(input_file)

print("Loaded file:", input_file)
print("Original shape:", df.shape)

if id_col not in df.columns:
    raise ValueError(f"ID column '{id_col}' not found in file.")

df[id_col] = df[id_col].astype(str)
df = df.sort_values(by=id_col).reset_index(drop=True)

feature_cols = [c for c in df.columns if c != id_col]
X = df[feature_cols].copy()

print("Patients:", X.shape[0])
print("Original pathway features:", X.shape[1])

if X.isnull().sum().sum() > 0:
    print("Missing values found. Filling with 0.")
    X = X.fillna(0)

dup_mask = X.T.duplicated()
duplicate_cols = X.columns[dup_mask].tolist()
X_nodup = X.loc[:, ~dup_mask.values].copy()

const_mask = X_nodup.nunique(dropna=False) <= 1
constant_cols = X_nodup.columns[const_mask].tolist()
X_clean = X_nodup.loc[:, ~const_mask.values].copy()

clean_feature_cols = X_clean.columns.tolist()

clean_df = pd.concat([df[[id_col]], X_clean], axis=1)
clean_df.to_csv(clean_matrix_file, index=False)

print("\nFeature cleaning summary:")
print("Duplicate columns removed:", len(duplicate_cols))
print("Constant columns removed:", len(constant_cols))
print("Remaining pathway features:", len(clean_feature_cols))
print("Saved cleaned matrix:", clean_matrix_file)


# ============================================================
# 3. BUILD REFERENCE SOLUTIONS ON FULL DATASET
# ============================================================
print("\n================ BUILDING FULL-DATA REFERENCES ================")

# Standardize full cleaned matrix
scaler_full = StandardScaler()
X_scaled_full = scaler_full.fit_transform(X_clean)

# 3A. Reference for exact Step 3 style pipeline: t-SNE + KMeans
tsne_full = TSNE(
    n_components=tsne_n_components_chosen,
    perplexity=perplexity_chosen,
    random_state=random_state
)
X_tsne_full = tsne_full.fit_transform(X_scaled_full)

km_tsne_full, labels_tsne_full = fit_kmeans_model(
    X_tsne_full,
    final_k_chosen,
    random_state
)

reference_tsne_signature = make_pathway_signature_table(
    df[id_col],
    labels_tsne_full,
    X_clean,
    id_col
)
reference_tsne_signature = enforce_subtype_columns(reference_tsne_signature, final_k_chosen)

print("Built full-data reference for t-SNE + KMeans.")

# 3B. Reference for PCA + KMeans
pca_full = PCA(
    n_components=pca_n_components_chosen,
    random_state=random_state
)
X_pca_full = pca_full.fit_transform(X_scaled_full)

pca_explained_variance_df = pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(pca_n_components_chosen)],
    "Explained_Variance_Ratio": pca_full.explained_variance_ratio_,
    "Cumulative_Explained_Variance": np.cumsum(pca_full.explained_variance_ratio_)
})
pca_explained_variance_df.to_csv(pca_explained_variance_file, index=False)

km_pca_full, labels_pca_full = fit_kmeans_model(
    X_pca_full,
    final_k_chosen,
    random_state
)

reference_pca_signature = make_pathway_signature_table(
    df[id_col],
    labels_pca_full,
    X_clean,
    id_col
)
reference_pca_signature = enforce_subtype_columns(reference_pca_signature, final_k_chosen)

print("Built full-data reference for PCA + KMeans.")
print("Saved PCA explained variance file:", pca_explained_variance_file)
print("Cumulative explained variance by chosen PCs:",
      round(float(np.sum(pca_full.explained_variance_ratio_)), 4))


# ============================================================
# 4. PREPARE CONSENSUS MATRICES
# ============================================================
all_patient_ids, id_to_idx, tsne_together_mat, tsne_same_mat = build_consensus_matrices(df[id_col])
_, _, pca_together_mat, pca_same_mat = build_consensus_matrices(df[id_col])


# ============================================================
# 5. STABILITY LOOP
# ============================================================
print("\n================ RUNNING STABILITY ANALYSIS ================")
print("Number of runs:", n_stability_runs)
print("Subsample fraction:", subsample_fraction)

tsne_run_records = []
pca_run_records = []

tsne_assignment_rows = []
pca_assignment_rows = []

tsne_run_summary_rows = []
pca_run_summary_rows = []

n_patients = df.shape[0]
subsample_size = int(round(subsample_fraction * n_patients))

for run_idx in range(1, n_stability_runs + 1):
    seed = random_state + run_idx

    # --------------------------------------------------------
    # Subsample patients
    # --------------------------------------------------------
    rng = np.random.RandomState(seed)
    chosen_idx = np.sort(rng.choice(n_patients, size=subsample_size, replace=False))

    df_sub = df.iloc[chosen_idx].reset_index(drop=True)
    X_clean_sub = X_clean.iloc[chosen_idx].reset_index(drop=True)
    patient_ids_sub = df_sub[id_col].astype(str).reset_index(drop=True)

    # --------------------------------------------------------
    # Standardize within subsample
    # --------------------------------------------------------
    scaler_sub = StandardScaler()
    X_scaled_sub = scaler_sub.fit_transform(X_clean_sub)

    # ========================================================
    # TRACK A: t-SNE + KMeans stability
    # ========================================================
    tsne_sub = TSNE(
        n_components=tsne_n_components_chosen,
        perplexity=perplexity_chosen,
        random_state=seed
    )
    X_tsne_sub = tsne_sub.fit_transform(X_scaled_sub)

    km_tsne_sub, labels_tsne_sub_raw = fit_kmeans_model(
        X_tsne_sub,
        final_k_chosen,
        seed
    )

    perm_tsne, map_score_tsne = align_centers(
        km_tsne_full.cluster_centers_,
        km_tsne_sub.cluster_centers_
    )

    labels_tsne_sub_aligned = relabel_by_permutation(labels_tsne_sub_raw, perm_tsne)
    aligned_centers_tsne = km_tsne_sub.cluster_centers_[perm_tsne, :]

    tsne_signature_sub = make_pathway_signature_table(
        patient_ids_sub,
        labels_tsne_sub_aligned,
        X_clean_sub,
        id_col
    )
    tsne_signature_sub = enforce_subtype_columns(tsne_signature_sub, final_k_chosen)

    tsne_signature_flat = flatten_signature_matrix(tsne_signature_sub)
    ref_tsne_signature_flat = flatten_signature_matrix(reference_tsne_signature)

    tsne_signature_corr_to_ref = safe_corr(tsne_signature_flat, ref_tsne_signature_flat)

    valid_tsne = np.isfinite(tsne_signature_flat) & np.isfinite(ref_tsne_signature_flat)
    if valid_tsne.sum() == 0:
        tsne_signature_dist_to_ref = np.nan
    else:
        tsne_signature_dist_to_ref = float(
            np.linalg.norm(tsne_signature_flat[valid_tsne] - ref_tsne_signature_flat[valid_tsne])
        )

    tsne_counts, tsne_min_size, tsne_max_size, tsne_sizes_str = cluster_size_info(
        labels_tsne_sub_aligned,
        final_k_chosen
    )

    tsne_assignment_df = pd.DataFrame({
        id_col: patient_ids_sub,
        "Run": run_idx,
        "Aligned_Subtype": labels_tsne_sub_aligned
    })

    update_consensus_matrices(
        patient_ids_sub.tolist(),
        labels_tsne_sub_aligned,
        id_to_idx,
        tsne_together_mat,
        tsne_same_mat
    )

    tsne_assignment_rows.append(tsne_assignment_df)

    tsne_summary_row = {
        "Run": run_idx,
        "Seed": seed,
        "Subsample_N": len(patient_ids_sub),
        "Min_Cluster_Size": tsne_min_size,
        "Max_Cluster_Size": tsne_max_size,
        "Cluster_Sizes_Sorted": tsne_sizes_str,
        "tSNE_KL_Divergence": float(tsne_sub.kl_divergence_),
        "Center_Mapping_Score_To_Full_Reference": map_score_tsne,
        "Signature_Correlation_To_Full_Reference": tsne_signature_corr_to_ref,
        "Signature_Euclidean_Distance_To_Full_Reference": tsne_signature_dist_to_ref
    }
    for subtype_idx in range(final_k_chosen):
        tsne_summary_row[f"Cluster_{subtype_idx}_Size"] = int(tsne_counts[subtype_idx])

    tsne_run_summary_rows.append(tsne_summary_row)

    tsne_run_records.append({
        "run_idx": run_idx,
        "assignment_df": tsne_assignment_df,
        "signature_df": tsne_signature_sub,
        "mapping_score_to_reference": map_score_tsne,
        "aligned_centers": aligned_centers_tsne
    })

    # ========================================================
    # TRACK B: PCA + KMeans stability
    # ========================================================
    max_allowed_pcs = min(X_scaled_sub.shape[0], X_scaled_sub.shape[1])
    pca_n_components_sub = min(pca_n_components_chosen, max_allowed_pcs)

    pca_sub = PCA(
        n_components=pca_n_components_sub,
        random_state=seed
    )
    X_pca_sub = pca_sub.fit_transform(X_scaled_sub)

    km_pca_sub, labels_pca_sub_raw = fit_kmeans_model(
        X_pca_sub,
        final_k_chosen,
        seed
    )

    perm_pca, map_score_pca = align_centers(
        km_pca_full.cluster_centers_,
        km_pca_sub.cluster_centers_
    )

    labels_pca_sub_aligned = relabel_by_permutation(labels_pca_sub_raw, perm_pca)
    aligned_centers_pca = km_pca_sub.cluster_centers_[perm_pca, :]

    pca_signature_sub = make_pathway_signature_table(
        patient_ids_sub,
        labels_pca_sub_aligned,
        X_clean_sub,
        id_col
    )
    pca_signature_sub = enforce_subtype_columns(pca_signature_sub, final_k_chosen)

    pca_signature_flat = flatten_signature_matrix(pca_signature_sub)
    ref_pca_signature_flat = flatten_signature_matrix(reference_pca_signature)

    pca_signature_corr_to_ref = safe_corr(pca_signature_flat, ref_pca_signature_flat)

    valid_pca = np.isfinite(pca_signature_flat) & np.isfinite(ref_pca_signature_flat)
    if valid_pca.sum() == 0:
        pca_signature_dist_to_ref = np.nan
    else:
        pca_signature_dist_to_ref = float(
            np.linalg.norm(pca_signature_flat[valid_pca] - ref_pca_signature_flat[valid_pca])
        )

    pca_counts, pca_min_size, pca_max_size, pca_sizes_str = cluster_size_info(
        labels_pca_sub_aligned,
        final_k_chosen
    )

    pca_assignment_df = pd.DataFrame({
        id_col: patient_ids_sub,
        "Run": run_idx,
        "Aligned_Subtype": labels_pca_sub_aligned
    })

    update_consensus_matrices(
        patient_ids_sub.tolist(),
        labels_pca_sub_aligned,
        id_to_idx,
        pca_together_mat,
        pca_same_mat
    )

    pca_assignment_rows.append(pca_assignment_df)

    pca_summary_row = {
        "Run": run_idx,
        "Seed": seed,
        "Subsample_N": len(patient_ids_sub),
        "PCA_N_Components_Used": pca_n_components_sub,
        "PCA_Cumulative_Explained_Variance": float(np.sum(pca_sub.explained_variance_ratio_)),
        "Min_Cluster_Size": pca_min_size,
        "Max_Cluster_Size": pca_max_size,
        "Cluster_Sizes_Sorted": pca_sizes_str,
        "Center_Mapping_Score_To_Full_Reference": map_score_pca,
        "Signature_Correlation_To_Full_Reference": pca_signature_corr_to_ref,
        "Signature_Euclidean_Distance_To_Full_Reference": pca_signature_dist_to_ref
    }
    for subtype_idx in range(final_k_chosen):
        pca_summary_row[f"Cluster_{subtype_idx}_Size"] = int(pca_counts[subtype_idx])

    pca_run_summary_rows.append(pca_summary_row)

    pca_run_records.append({
        "run_idx": run_idx,
        "assignment_df": pca_assignment_df,
        "signature_df": pca_signature_sub,
        "mapping_score_to_reference": map_score_pca,
        "aligned_centers": aligned_centers_pca
    })

    if run_idx % 10 == 0 or run_idx == 1 or run_idx == n_stability_runs:
        print(f"Completed run {run_idx}/{n_stability_runs}")


# ============================================================
# 6. SAVE RUN-LEVEL OUTPUTS
# ============================================================
tsne_assignments_df = pd.concat(tsne_assignment_rows, axis=0, ignore_index=True)
pca_assignments_df = pd.concat(pca_assignment_rows, axis=0, ignore_index=True)

tsne_run_summary_df = pd.DataFrame(tsne_run_summary_rows)
pca_run_summary_df = pd.DataFrame(pca_run_summary_rows)

tsne_assignments_df.to_csv(tsne_assignments_file, index=False)
pca_assignments_df.to_csv(pca_assignments_file, index=False)

tsne_run_summary_df.to_csv(tsne_run_summary_file, index=False)
pca_run_summary_df.to_csv(pca_run_summary_file, index=False)

print("\nSaved run-level assignment files:")
print(tsne_assignments_file)
print(pca_assignments_file)

print("\nSaved run summary files:")
print(tsne_run_summary_file)
print(pca_run_summary_file)


# ============================================================
# 7. PAIRWISE RUN COMPARISONS
# ============================================================
print("\n================ PAIRWISE RUN COMPARISONS ================")

tsne_pairwise_ari_df, tsne_pairwise_sig_df = pairwise_run_comparisons(
    tsne_run_records,
    min_overlap_for_pairwise_comparison
)

pca_pairwise_ari_df, pca_pairwise_sig_df = pairwise_run_comparisons(
    pca_run_records,
    min_overlap_for_pairwise_comparison
)

tsne_pairwise_ari_df.to_csv(tsne_pairwise_ari_file, index=False)
pca_pairwise_ari_df.to_csv(pca_pairwise_ari_file, index=False)

tsne_pairwise_sig_df.to_csv(tsne_pairwise_signature_file, index=False)
pca_pairwise_sig_df.to_csv(pca_pairwise_signature_file, index=False)

print("Saved pairwise ARI files:")
print(tsne_pairwise_ari_file)
print(pca_pairwise_ari_file)

print("Saved pairwise signature similarity files:")
print(tsne_pairwise_signature_file)
print(pca_pairwise_signature_file)


# ============================================================
# 8. CONSENSUS CO-CLUSTERING MATRICES
# ============================================================
print("\n================ BUILDING CONSENSUS MATRICES ================")

tsne_consensus_df = finalize_consensus_matrix(
    all_patient_ids,
    tsne_together_mat,
    tsne_same_mat
)
pca_consensus_df = finalize_consensus_matrix(
    all_patient_ids,
    pca_together_mat,
    pca_same_mat
)

tsne_consensus_df.to_csv(tsne_consensus_file)
pca_consensus_df.to_csv(pca_consensus_file)

print("Saved consensus matrices:")
print(tsne_consensus_file)
print(pca_consensus_file)


# ============================================================
# 9. SUMMARY STATISTICS
# ============================================================
overall_summary_rows = [
    summarize_stability("tSNE_plus_KMeans", tsne_run_summary_df, tsne_pairwise_ari_df, tsne_pairwise_sig_df),
    summarize_stability("PCA_plus_KMeans", pca_run_summary_df, pca_pairwise_ari_df, pca_pairwise_sig_df)
]

overall_summary_df = pd.DataFrame(overall_summary_rows)
overall_summary_df.to_csv(overall_summary_file, index=False)

print("\nSaved overall summary:")
print(overall_summary_file)
print(overall_summary_df)


# ============================================================
# 10. PLOTS
# ============================================================
print("\n================ SAVING PLOTS ================")

# Histograms
plot_histogram(
    tsne_pairwise_ari_df["ARI"].dropna(),
    "Pairwise ARI Across Subsample Runs: t-SNE + KMeans",
    "Adjusted Rand Index",
    tsne_ari_hist_plot
)

plot_histogram(
    pca_pairwise_ari_df["ARI"].dropna(),
    "Pairwise ARI Across Subsample Runs: PCA + KMeans",
    "Adjusted Rand Index",
    pca_ari_hist_plot
)

plot_histogram(
    tsne_pairwise_sig_df["Signature_Correlation"].dropna(),
    "Pairwise Pathway-Signature Correlation: t-SNE + KMeans",
    "Signature correlation",
    tsne_signature_hist_plot
)

plot_histogram(
    pca_pairwise_sig_df["Signature_Correlation"].dropna(),
    "Pairwise Pathway-Signature Correlation: PCA + KMeans",
    "Signature correlation",
    pca_signature_hist_plot
)

# Cluster size stability
plot_cluster_size_stability(
    tsne_run_summary_df,
    final_k_chosen,
    "Cluster Size Stability Across Runs: t-SNE + KMeans",
    tsne_cluster_size_plot
)

plot_cluster_size_stability(
    pca_run_summary_df,
    final_k_chosen,
    "Cluster Size Stability Across Runs: PCA + KMeans",
    pca_cluster_size_plot
)

# Consensus heatmaps
plot_consensus_heatmap(
    tsne_consensus_df,
    "Patient Co-clustering Consensus: t-SNE + KMeans",
    tsne_consensus_heatmap_plot
)

plot_consensus_heatmap(
    pca_consensus_df,
    "Patient Co-clustering Consensus: PCA + KMeans",
    pca_consensus_heatmap_plot
)

# Summary bars
tsne_summary_row = overall_summary_df[overall_summary_df["Track"] == "tSNE_plus_KMeans"].iloc[0]
pca_summary_row = overall_summary_df[overall_summary_df["Track"] == "PCA_plus_KMeans"].iloc[0]

plot_summary_bar(
    ["Mean Pairwise ARI", "Mean Signature Corr", "Mean Min Cluster Size"],
    [
        tsne_summary_row["Mean_Pairwise_ARI"],
        tsne_summary_row["Mean_Pairwise_Signature_Correlation"],
        tsne_summary_row["Mean_Min_Cluster_Size"]
    ],
    "Step 5 Stability Summary: t-SNE + KMeans",
    tsne_summary_bar_plot
)

plot_summary_bar(
    ["Mean Pairwise ARI", "Mean Signature Corr", "Mean Min Cluster Size"],
    [
        pca_summary_row["Mean_Pairwise_ARI"],
        pca_summary_row["Mean_Pairwise_Signature_Correlation"],
        pca_summary_row["Mean_Min_Cluster_Size"]
    ],
    "Step 5 Stability Summary: PCA + KMeans",
    pca_summary_bar_plot
)

print("Saved plots:")
print(tsne_ari_hist_plot)
print(pca_ari_hist_plot)
print(tsne_signature_hist_plot)
print(pca_signature_hist_plot)
print(tsne_cluster_size_plot)
print(pca_cluster_size_plot)
print(tsne_consensus_heatmap_plot)
print(pca_consensus_heatmap_plot)
print(tsne_summary_bar_plot)
print(pca_summary_bar_plot)


# ============================================================
# 11. FINAL TEXT SUMMARY
# ============================================================
print("\n================ STEP 5 FINAL SUMMARY ================")

for _, row in overall_summary_df.iterrows():
    print("\nTrack:", row["Track"])
    print("Runs:", int(row["N_Runs"]))
    print("Mean pairwise ARI:", round(float(row["Mean_Pairwise_ARI"]), 4) if pd.notna(row["Mean_Pairwise_ARI"]) else np.nan)
    print("Median pairwise ARI:", round(float(row["Median_Pairwise_ARI"]), 4) if pd.notna(row["Median_Pairwise_ARI"]) else np.nan)
    print("Mean pairwise signature correlation:", round(float(row["Mean_Pairwise_Signature_Correlation"]), 4) if pd.notna(row["Mean_Pairwise_Signature_Correlation"]) else np.nan)
    print("Median pairwise signature correlation:", round(float(row["Median_Pairwise_Signature_Correlation"]), 4) if pd.notna(row["Median_Pairwise_Signature_Correlation"]) else np.nan)
    print("Mean signature correlation to full reference:", round(float(row["Mean_Signature_Corr_To_Full_Reference"]), 4) if pd.notna(row["Mean_Signature_Corr_To_Full_Reference"]) else np.nan)
    print("Mean minimum cluster size:", round(float(row["Mean_Min_Cluster_Size"]), 2))

print("\nMain output directory:", out_dir)
print("Overall summary file:", overall_summary_file)
print("t-SNE assignments file:", tsne_assignments_file)
print("PCA assignments file:", pca_assignments_file)
print("t-SNE consensus matrix:", tsne_consensus_file)
print("PCA consensus matrix:", pca_consensus_file)
print("PCA explained variance file:", pca_explained_variance_file)