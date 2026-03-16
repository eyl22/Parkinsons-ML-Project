import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


# ============================================================
# BASELINE A: GENE-LEVEL SUBTYPE DISCOVERY
# KMEANS MAIN SOLUTION + GMM SOFT MEMBERSHIP
# ============================================================
#
# This baseline mirrors your Step 3 pipeline as closely as possible,
# but uses the ORIGINAL gene-level burden matrix instead of the
# pathway-level burden matrix.
#
# Purpose:
# - provide a direct baseline comparison
# - test whether pathway-level aggregation actually improves:
#   - clustering quality
#   - subtype confidence
#   - interpretability
#   - later clinical utility
#
# IMPORTANT:
# - Main subtype labels come from KMeans
# - GMM probabilities are aligned to the KMeans subtype numbering
# - This lets you compare:
#   - gene-level baseline
#   - pathway-level final model
#
# ============================================================


# ============================================================
# 0. USER SETTINGS
# ============================================================
input_file = "patient_by_gene_matrix.csv"
id_col = "Patient_ID"
random_state = 123

# t-SNE tuning grid
tsne_components_grid = [2, 3]
perplexity_values = [5.0, 10.0, 20.0, 30.0, 40.0, 45.0, 50.0]

# Compare these subtype counts directly
compare_k_values = [3, 4]

# Final chosen settings
tsne_n_components_chosen = 3
perplexity_chosen = 50.0
final_k_chosen = 3

# Confidence thresholds
gmm_high_confidence_threshold = 0.80
gmm_borderline_maxprob_threshold = 0.60
gmm_borderline_margin_threshold = 0.20

# Output files
assignments_file = "baseline_gene_patient_subtypes.csv"
assignments_with_conf_file = "baseline_gene_patient_subtypes_with_confidence.csv"
high_conf_assignments_file = "baseline_gene_high_confidence_patient_subtypes.csv"

signatures_file = "baseline_gene_cluster_gene_signatures.csv"

tsne_tuning_file = "baseline_gene_tsne_tuning_summary.csv"
model_comparison_file = "baseline_gene_k3_k4_model_comparison.csv"

tsne_kl_plot = "baseline_gene_tsne_perplexity_kl_plot.png"
silhouette_compare_plot = "baseline_gene_k3_k4_silhouette_comparison.png"
confidence_compare_plot = "baseline_gene_k3_k4_confidence_comparison.png"

subtype_size_plot = "baseline_gene_subtype_sizes.png"
tsne_cluster_plot = "baseline_gene_tsne_clusters.png"
heatmap_plot = "baseline_gene_signature_heatmap.png"


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================
def cluster_size_info(labels, k):
    counts = np.bincount(labels, minlength=k)
    return counts, int(counts.min()), int(counts.max()), str(sorted(counts.tolist(), reverse=True))


def align_gmm_components_to_kmeans(kmeans_centers, gmm_means):
    """
    Find the best permutation of GMM components so that they match
    KMeans subtype numbering as closely as possible.
    """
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


def make_gene_signature_table(patient_ids, subtype_labels, X_clean_df, id_col_name):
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


# ============================================================
# 2. LOAD GENE BURDEN MATRIX
# ============================================================
df = pd.read_csv(input_file)

print("Loaded file:", input_file)
print("Original shape:", df.shape)

# Handle saved index column case
if id_col not in df.columns:
    first_col = df.columns[0]
    print(f"ID column '{id_col}' not found. Renaming first column '{first_col}' to '{id_col}'.")
    df = df.rename(columns={first_col: id_col})

if id_col not in df.columns:
    raise ValueError(f"ID column '{id_col}' not found in file even after fallback rename.")

df[id_col] = df[id_col].astype(str)
df = df.sort_values(by=id_col).reset_index(drop=True)

feature_cols = [c for c in df.columns if c != id_col]
X = df[feature_cols].copy()

print("Patients:", X.shape[0])
print("Original gene features:", X.shape[1])

if X.isnull().sum().sum() > 0:
    print("Missing values found. Filling with 0.")
    X = X.fillna(0)


# ============================================================
# 3. REMOVE DUPLICATE / ZERO-INFORMATION FEATURES
# ============================================================
dup_mask = X.T.duplicated()
duplicate_cols = X.columns[dup_mask].tolist()
X_nodup = X.loc[:, ~dup_mask.values].copy()

const_mask = X_nodup.nunique(dropna=False) <= 1
constant_cols = X_nodup.columns[const_mask].tolist()
X_clean = X_nodup.loc[:, ~const_mask.values].copy()

clean_feature_cols = X_clean.columns.tolist()

print("\nFeature cleaning summary:")
print("Duplicate columns removed:", len(duplicate_cols))
print("Constant columns removed:", len(constant_cols))
print("Remaining gene features:", X_clean.shape[1])


# ============================================================
# 4. STANDARDIZE FEATURES
# ============================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clean)

print("\nStandardization complete.")
print("Scaled matrix shape:", X_scaled.shape)


# ============================================================
# 5. t-SNE HYPERPARAMETER TUNING
# ============================================================
tsne_rows = []

for ncomp in tsne_components_grid:
    for p in perplexity_values:
        tsne_temp = TSNE(
            n_components=ncomp,
            perplexity=p,
            random_state=random_state
        )
        _ = tsne_temp.fit_transform(X_scaled)

        tsne_rows.append({
            "n_components": ncomp,
            "perplexity": p,
            "kl_divergence": float(tsne_temp.kl_divergence_),
            "effective_learning_rate": float(tsne_temp.learning_rate_)
        })

tsne_tuning_df = pd.DataFrame(tsne_rows)
tsne_tuning_df.to_csv(tsne_tuning_file, index=False)

print("\nt-SNE tuning summary:")
print(tsne_tuning_df)

plt.figure(figsize=(8, 5))
for ncomp in tsne_components_grid:
    temp = tsne_tuning_df[tsne_tuning_df["n_components"] == ncomp]
    plt.plot(
        temp["perplexity"],
        temp["kl_divergence"],
        marker="o",
        label=f"n_components={ncomp}"
    )
plt.xlabel("Perplexity")
plt.ylabel("KL divergence")
plt.title("Gene-Level t-SNE Perplexity Tuning")
plt.legend()
plt.tight_layout()
plt.savefig(tsne_kl_plot, dpi=300)
plt.close()

print("Saved t-SNE KL plot:", tsne_kl_plot)

best_tsne_row = tsne_tuning_df.loc[tsne_tuning_df["kl_divergence"].idxmin()]
print("\nBest t-SNE setting by lowest KL divergence:")
print(best_tsne_row)


# ============================================================
# 6. FIT CHOSEN t-SNE EMBEDDING
# ============================================================
tsne = TSNE(
    n_components=tsne_n_components_chosen,
    perplexity=perplexity_chosen,
    random_state=random_state
)
X_tsne = tsne.fit_transform(X_scaled)

print("\nChosen t-SNE settings:")
print("n_components:", tsne_n_components_chosen)
print("perplexity:", perplexity_chosen)
print("KL divergence:", float(tsne.kl_divergence_))
print("effective learning rate:", float(tsne.learning_rate_))
print("t-SNE embedding shape:", X_tsne.shape)


# ============================================================
# 7. COMPARE k = 3 AND k = 4 USING
#    KMEANS MAIN + GMM SOFT MEMBERSHIP
# ============================================================
comparison_rows = []
all_k_outputs = {}

for k in compare_k_values:
    print(f"\n================ EVALUATING k = {k} ================")

    # -----------------------------
    # KMeans main subtype solution
    # -----------------------------
    km = KMeans(
        n_clusters=k,
        init="random",
        random_state=random_state,
        n_init=50,
        max_iter=500,
        algorithm="elkan"
    )
    km_labels = km.fit_predict(X_tsne)

    km_counts, km_min_size, km_max_size, km_sizes_str = cluster_size_info(km_labels, k)
    km_sil = silhouette_score(X_tsne, km_labels)

    print("KMeans subtype counts:", km_counts)
    print("KMeans silhouette:", round(float(km_sil), 4))

    # -----------------------------
    # GMM soft membership
    # -----------------------------
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        random_state=random_state,
        n_init=10,
        max_iter=500
    )
    gmm.fit(X_tsne)

    gmm_probs_raw = gmm.predict_proba(X_tsne)
    gmm_means = gmm.means_

    # Align GMM component numbering to KMeans subtype numbering
    best_perm, mapping_score = align_gmm_components_to_kmeans(
        km.cluster_centers_,
        gmm_means
    )

    gmm_probs_aligned = gmm_probs_raw[:, best_perm]
    gmm_hard_aligned = np.argmax(gmm_probs_aligned, axis=1)

    gmm_counts, gmm_min_size, gmm_max_size, gmm_sizes_str = cluster_size_info(gmm_hard_aligned, k)

    if len(np.unique(gmm_hard_aligned)) > 1:
        gmm_sil = silhouette_score(X_tsne, gmm_hard_aligned)
    else:
        gmm_sil = np.nan

    max_prob = gmm_probs_aligned.max(axis=1)
    second_prob = np.sort(gmm_probs_aligned, axis=1)[:, -2]
    prob_margin = max_prob - second_prob

    high_conf = (max_prob >= gmm_high_confidence_threshold).astype(int)
    borderline = (
        (max_prob < gmm_borderline_maxprob_threshold) |
        (prob_margin < gmm_borderline_margin_threshold)
    ).astype(int)

    mean_max_prob = float(np.mean(max_prob))
    median_max_prob = float(np.median(max_prob))
    high_conf_count = int(np.sum(high_conf))
    borderline_count = int(np.sum(borderline))

    # -----------------------------
    # Save patient-level detail for this k
    # -----------------------------
    patient_detail = pd.DataFrame({
        id_col: df[id_col],
        "Subtype": km_labels,
        "GMM_Most_Likely_Subtype": gmm_hard_aligned,
        "GMM_Max_Prob": max_prob,
        "GMM_Second_Prob": second_prob,
        "GMM_Prob_Margin": prob_margin,
        "High_Confidence": high_conf,
        "Borderline": borderline
    })

    for subtype_idx in range(k):
        patient_detail[f"GMM_Prob_Subtype_{subtype_idx}"] = gmm_probs_aligned[:, subtype_idx]

    k_patient_file = f"baseline_gene_k{k}_patient_subtypes_with_confidence.csv"
    patient_detail.to_csv(k_patient_file, index=False)

    # -----------------------------
    # Gene signatures for this k
    # -----------------------------
    gene_sig = make_gene_signature_table(
        df[id_col],
        km_labels,
        X_clean,
        id_col
    )

    k_gene_sig_file = f"baseline_gene_k{k}_cluster_gene_signatures.csv"
    gene_sig.to_csv(k_gene_sig_file)

    # -----------------------------
    # Comparison summary row
    # -----------------------------
    comparison_rows.append({
        "k": k,
        "KMeans_Silhouette": float(km_sil),
        "KMeans_Min_Cluster_Size": km_min_size,
        "KMeans_Max_Cluster_Size": km_max_size,
        "KMeans_Cluster_Sizes_Sorted": km_sizes_str,
        "GMM_Hard_Silhouette": float(gmm_sil) if not np.isnan(gmm_sil) else np.nan,
        "GMM_Hard_Cluster_Sizes_Sorted": gmm_sizes_str,
        "GMM_Mean_Max_Prob": mean_max_prob,
        "GMM_Median_Max_Prob": median_max_prob,
        "High_Confidence_Count": high_conf_count,
        "High_Confidence_Fraction": high_conf_count / len(patient_detail),
        "Borderline_Count": borderline_count,
        "Borderline_Fraction": borderline_count / len(patient_detail),
        "GMM_to_KMeans_Mapping_Score": mapping_score
    })

    all_k_outputs[k] = {
        "patient_detail": patient_detail,
        "gene_sig": gene_sig,
        "patient_file": k_patient_file,
        "gene_sig_file": k_gene_sig_file
    }

    print("Saved:", k_patient_file)
    print("Saved:", k_gene_sig_file)
    print("GMM mean max prob:", round(mean_max_prob, 4))
    print("High-confidence patients:", high_conf_count)
    print("Borderline patients:", borderline_count)

comparison_df = pd.DataFrame(comparison_rows).sort_values("k").reset_index(drop=True)
comparison_df.to_csv(model_comparison_file, index=False)

print("\n================ k = 3 vs k = 4 COMPARISON ================")
print(comparison_df)

# Comparison plots
plt.figure(figsize=(7, 5))
plt.bar(comparison_df["k"].astype(str), comparison_df["KMeans_Silhouette"])
plt.xlabel("k")
plt.ylabel("KMeans silhouette")
plt.title("Gene-Level KMeans Silhouette Comparison")
plt.tight_layout()
plt.savefig(silhouette_compare_plot, dpi=300)
plt.close()

plt.figure(figsize=(7, 5))
plt.bar(comparison_df["k"].astype(str), comparison_df["GMM_Mean_Max_Prob"])
plt.xlabel("k")
plt.ylabel("Mean max GMM subtype probability")
plt.title("Gene-Level Subtype Confidence Comparison")
plt.tight_layout()
plt.savefig(confidence_compare_plot, dpi=300)
plt.close()

print("Saved:", model_comparison_file)
print("Saved:", silhouette_compare_plot)
print("Saved:", confidence_compare_plot)


# ============================================================
# 8. CHOOSE FINAL k AND SAVE GENERIC FINAL OUTPUTS
# ============================================================
if final_k_chosen not in all_k_outputs:
    raise ValueError(f"final_k_chosen={final_k_chosen} is not in compare_k_values={compare_k_values}")

final_detail = all_k_outputs[final_k_chosen]["patient_detail"].copy()
final_gene_sig = all_k_outputs[final_k_chosen]["gene_sig"].copy()

# Save simple subtype file
final_detail[[id_col, "Subtype"]].to_csv(assignments_file, index=False)

# Save detailed subtype + confidence file
final_detail.to_csv(assignments_with_conf_file, index=False)

# Save high-confidence subset
high_conf_detail = final_detail[final_detail["High_Confidence"] == 1].copy()
high_conf_detail.to_csv(high_conf_assignments_file, index=False)

# Save final gene signatures
final_gene_sig.to_csv(signatures_file)

print("\n================ FINAL CHOSEN BASELINE SOLUTION ================")
print("Chosen k:", final_k_chosen)
print("Subtype counts:")
print(final_detail["Subtype"].value_counts().sort_index())
print("High-confidence patients:", int(high_conf_detail.shape[0]))
print("Borderline patients:", int(final_detail["Borderline"].sum()))

print("\nSaved final output files:")
print(assignments_file)
print(assignments_with_conf_file)
print(high_conf_assignments_file)
print(signatures_file)


# ============================================================
# 9. PLOTS FOR FINAL CHOSEN k
# ============================================================
plt.figure(figsize=(7, 5))
final_detail["Subtype"].value_counts().sort_index().plot(kind="bar")
plt.xlabel("Subtype")
plt.ylabel("Number of Patients")
plt.title(f"Number of Patients per Gene-Level Baseline Subtype (k={final_k_chosen})")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(subtype_size_plot, dpi=300)
plt.close()

plt.figure(figsize=(7, 6))
plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=final_detail["Subtype"].values
)
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.title(f"Gene-Level Baseline Subtypes in t-SNE Space (k={final_k_chosen})")
plt.tight_layout()
plt.savefig(tsne_cluster_plot, dpi=300)
plt.close()

top_n = 25
heatmap_data = final_gene_sig.head(top_n).drop(
    columns=["Max_Mean", "Min_Mean", "Range"]
)

plt.figure(figsize=(8, 10))
plt.imshow(heatmap_data.values, aspect="auto")
plt.colorbar(label="Mean Gene Burden")
plt.yticks(range(len(heatmap_data.index)), heatmap_data.index)
plt.xticks(range(len(heatmap_data.columns)), heatmap_data.columns)
plt.title(f"Top {top_n} Genes Differentiating Gene-Level Baseline Subtypes (k={final_k_chosen})")
plt.tight_layout()
plt.savefig(heatmap_plot, dpi=300)
plt.close()

print("\nSaved final plots:")
print(subtype_size_plot)
print(tsne_cluster_plot)
print(heatmap_plot)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================
print("\n================ BASELINE GENE-LEVEL SUMMARY ================")
print("Patients:", df.shape[0])
print("Original gene features:", len(feature_cols))
print("Cleaned gene features:", len(clean_feature_cols))
print("Chosen t-SNE components:", tsne_n_components_chosen)
print("Chosen t-SNE perplexity:", perplexity_chosen)
print("Compared k values:", compare_k_values)
print("Final chosen k:", final_k_chosen)

print("\nFinal chosen subtype counts:")
print(final_detail["Subtype"].value_counts().sort_index())

if final_k_chosen in comparison_df["k"].values:
    final_compare_row = comparison_df[comparison_df["k"] == final_k_chosen].iloc[0]
    print("Final KMeans silhouette:", round(float(final_compare_row["KMeans_Silhouette"]), 4))
    print("Final GMM mean max prob:", round(float(final_compare_row["GMM_Mean_Max_Prob"]), 4))
    print("Final high-confidence fraction:", round(float(final_compare_row["High_Confidence_Fraction"]), 4))
    print("Final borderline fraction:", round(float(final_compare_row["Borderline_Fraction"]), 4))

print("\nBest overall t-SNE setting by KL divergence:")
print(best_tsne_row.to_dict())

print("\nModel comparison file:", model_comparison_file)
print("Subtype file for later comparison:", assignments_file)
print("Subtype + confidence file:", assignments_with_conf_file)
print("High-confidence subtype file:", high_conf_assignments_file)
print("Gene signature file:", signatures_file)