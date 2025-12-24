# choose_k_elbow_silhouette.py
# Runs Elbow (inertia) + Silhouette methods on YOUR SNP data
# Uses the same preprocessing pipeline as your current script:
#   MinMaxScaler -> KNNImputer -> StandardScaler -> PCA
# and fits those steps on TRAIN ONLY (80% train / 20% test) to avoid leakage.

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ==============================================================
# 0. Build patient × SNP matrix from all VCF files in SNPs/
# ==============================================================

snps_folder = "SNPs"
print("Files in SNPs folder:", os.listdir(snps_folder))

def alt_present(gt_str):
    """
    Takes something like '0/0', '0/1', '1/1', or '0/1:100:110:...'
    and returns:
      0 = no alt allele (0/0)
      1 = at least one alt allele (0/1 or 1/1)
    """
    if pd.isna(gt_str):
        return 0
    gt_str = str(gt_str)
    gt = gt_str.split(":")[0]
    if gt in [".", "./."]:
        return 0
    return 1 if "1" in gt else 0


all_rows = []

for fname in os.listdir(snps_folder):
    if not fname.endswith(".vcf"):
        continue

    sample_id = fname.split(".")[0]
    vcf_path = os.path.join(snps_folder, fname)
    print("Reading:", vcf_path)

    vcf_df = pd.read_csv(
        vcf_path,
        comment="#",
        sep="\t",
        header=None,
        names=["CHROM", "POS", "ID", "REF", "ALT",
               "QUAL", "FILTER", "INFO", "FORMAT", "GENOTYPE"]
    )

    vcf_df["VAR_ID"] = (
        vcf_df["CHROM"].astype(str) + "_" +
        vcf_df["POS"].astype(str) + "_" +
        vcf_df["REF"].astype(str) + "_" +
        vcf_df["ALT"].astype(str)
    )

    vcf_df["ALT_PRESENT"] = vcf_df["GENOTYPE"].apply(alt_present)

    row = vcf_df[["VAR_ID", "ALT_PRESENT"]].set_index("VAR_ID").T
    row.index = [sample_id]
    all_rows.append(row)

genotype_matrix = pd.concat(all_rows, axis=0).fillna(0)

print("\nGenotype matrix shape (patients x variants):", genotype_matrix.shape)
print(genotype_matrix.head())


# ==============================================================
# 1. Create gene_expr + metadata (same structure as your script)
# ==============================================================

gene_expr = genotype_matrix.copy()
gene_expr.reset_index(inplace=True)
gene_expr.rename(columns={"index": "Patient_ID"}, inplace=True)

id_col = "Patient_ID"
diagnosis_col = "Diagnosis"

metadata = pd.DataFrame({
    id_col: gene_expr[id_col],
    diagnosis_col: ["PD"] * gene_expr.shape[0]
})

data = pd.merge(gene_expr, metadata, on=id_col, how="inner")
pd_data = data[data[diagnosis_col] == "PD"].reset_index(drop=True)


# ==============================================================
# 2. Separate SNP features from metadata
# ==============================================================

meta_cols = [id_col, diagnosis_col]
gene_cols = [col for col in pd_data.columns if col not in meta_cols]

X_genes_raw = pd_data[gene_cols].copy()

print("\nNumber of PD patients:", X_genes_raw.shape[0])
print("Number of SNP features:", X_genes_raw.shape[1])


# ==============================================================
# 3. Train/test split (80% train / 20% test) — fit preprocessing on TRAIN only
# ==============================================================

train_idx, test_idx = train_test_split(
    X_genes_raw.index, test_size=0.20, random_state=123
)

# MinMaxScaler fit on train
minmax_scaler = MinMaxScaler()
X_train_scaled = minmax_scaler.fit_transform(X_genes_raw.loc[train_idx])

# KNNImputer fit on train
knn_imputer = KNNImputer(n_neighbors=5, weights="distance")
X_train_imputed_scaled = knn_imputer.fit_transform(X_train_scaled)

# Standardize fit on train
standard_scaler = StandardScaler()
X_train_for_pca = standard_scaler.fit_transform(X_train_imputed_scaled)

# PCA fit on train
nComp = min(20, X_train_for_pca.shape[0], X_train_for_pca.shape[1])
pca = PCA(n_components=nComp)
X_pca_train = pca.fit_transform(X_train_for_pca)

print("\nPCA components shape:", pca.components_.shape)
print("Variance explained by first few PCs:", np.round(pca.explained_variance_ratio_[:5], 4))


# ==============================================================
# 4. Elbow + Silhouette over a range of k (2..15)
# ==============================================================

k_values = list(range(2, 16))  # 2..15
results = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca_train)

    inertia = float(kmeans.inertia_)

    sil = np.nan
    try:
        n_unique = len(np.unique(labels))
        if 2 <= n_unique <= (X_pca_train.shape[0] - 1):
            sil = float(silhouette_score(X_pca_train, labels))
    except Exception:
        sil = np.nan

    results.append((k, inertia, sil, len(np.unique(labels))))

results_df = pd.DataFrame(results, columns=["k", "inertia", "silhouette", "distinct_clusters"])
print("\nElbow + Silhouette results (computed on TRAIN PCA only):")
print(results_df.to_string(index=False))

best_sil = results_df.dropna(subset=["silhouette"])
if len(best_sil) > 0:
    best_k = int(best_sil.loc[best_sil["silhouette"].idxmax(), "k"])
    print("\nBest k by silhouette:", best_k)
else:
    print("\nSilhouette could not be computed for any k in the chosen range.")


# ==============================================================
# 5. Cluster size counts for ALL k values (2..15)
# ==============================================================

print("\nCluster size counts for ALL k values (computed on TRAIN PCA only):")

for k in k_values:  # 2..15
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca_train)

    counts = pd.Series(labels).value_counts().sort_index()

    print(f"\n--- k = {k} ---")
    print(counts.to_string())


# In the Unit 10–12 notes, Section 11.1 (k-means clustering), the course explains that the number of clusters k should be chosen 
# using tools like the elbow method (plot total inertia vs. k and pick the point where the curve starts to level off, because increasing k 
# also increases model complexity, so you want the best tradeoff) and the silhouette method (use the mean silhouette score, where higher is 
# better because it means points are closer to their own centroid and farther from other centroids), and it also warns you to sanity-check 
# the result using silhouette plots and avoid solutions with many negative silhouette coefficients or otherwise poor silhouette behavior; 
# additionally, the notes emphasize that k-means can be “stable” only when assignments don’t depend on the starting centroids, but stability 
# is not guaranteed when there’s no clear separation, and they note a key limitation that k-means favors clusters of roughly similar size and 
# can mishandle small natural groups. Putting those rules directly against your scan results: as k grows past 2, your cluster-size printouts 
# quickly start producing tiny clusters (including size 10 at k=3 and repeated size 1–2 clusters for k≥4), which is exactly the kind of 
# over-fragmentation/outlier-splitting that the notes caution can happen when separation isn’t clear and when k-means is forced into uneven cluster sizes; 
# by contrast, k=2 gives you two large, reasonably balanced clusters (273 and 313 in your training set), which aligns best with the k-means assumptions and 
# produces a subtype definition that is far more defensible as a “real” grouping rather than noise carved into singletons—so, following the PDF 
# guidance (tradeoff thinking from elbow + interpretability/stability checks from silhouette), k=2 is the optimal value to use for your subtypes.