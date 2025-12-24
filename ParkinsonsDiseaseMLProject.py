import os
import numpy as np
import pandas as pd

# Preprocessing and modeling tools
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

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
# 1. Create "gene_expr" and simple metadata (all PD for now)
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
meta_pd = pd_data[meta_cols].copy()

print("\nNumber of PD patients:", X_genes_raw.shape[0])
print("Number of SNP features:", X_genes_raw.shape[1])

# ==============================================================
# 3. Train-test split FIRST (80% train, 20% test) to avoid leakage
# ==============================================================

train_idx, test_idx = train_test_split(
    X_genes_raw.index, test_size=0.20, random_state=123
)

# ==============================================================
# 3.5 DROP constant / near-constant SNP columns (TRAIN ONLY)
# ==============================================================

# Work with float to be safe
X_train_raw_full = X_genes_raw.loc[train_idx].astype(float)
X_test_raw_full  = X_genes_raw.loc[test_idx].astype(float)

# Variance filter: remove columns with (near) zero variance in TRAIN
# For binary 0/1 SNPs, variance=0 means "all 0" or "all 1" in train.
VAR_EPS = 1e-12
train_var = X_train_raw_full.var(axis=0)  # pandas variance
keep_cols = train_var[train_var > VAR_EPS].index.tolist()

dropped = len(gene_cols) - len(keep_cols)
print(f"\nDropped {dropped} SNP features with ~zero variance in TRAIN.")
print(f"Kept {len(keep_cols)} SNP features for scaling/PCA/clustering.")

# Filter to kept columns for the rest of the pipeline
gene_cols = keep_cols
X_train_raw = X_train_raw_full[gene_cols]
X_test_raw  = X_test_raw_full[gene_cols]

# ==============================================================
# 4. Handle missing values using MinMaxScaler + KNNImputer (fit on train only)
# ==============================================================

minmax_scaler = MinMaxScaler()
X_train_scaled = minmax_scaler.fit_transform(X_train_raw)
X_test_scaled  = minmax_scaler.transform(X_test_raw)

# Only run KNNImputer if there are actual NaNs
if np.isnan(X_train_scaled).any() or np.isnan(X_test_scaled).any():
    knn_imputer = KNNImputer(n_neighbors=5, weights="distance")
    X_train_imputed_scaled = knn_imputer.fit_transform(X_train_scaled)
    X_test_imputed_scaled  = knn_imputer.transform(X_test_scaled)
else:
    X_train_imputed_scaled = X_train_scaled
    X_test_imputed_scaled  = X_test_scaled

# Back to DataFrame (ALL patients, original row order)
X_genes_imputed_scaled = pd.DataFrame(index=X_genes_raw.index, columns=gene_cols, dtype=float)
X_genes_imputed_scaled.loc[train_idx, gene_cols] = X_train_imputed_scaled
X_genes_imputed_scaled.loc[test_idx, gene_cols]  = X_test_imputed_scaled

print("\nAfter (optional) KNN imputation, sample of SNP data:")
print(X_genes_imputed_scaled.sample(n=min(5, len(X_genes_imputed_scaled)), random_state=123))

# ==============================================================
# 5. Standardize for PCA / clustering (fit on train only)
# ==============================================================

standard_scaler = StandardScaler()
X_for_pca_train = standard_scaler.fit_transform(X_genes_imputed_scaled.loc[train_idx, gene_cols])
X_for_pca_test  = standard_scaler.transform(X_genes_imputed_scaled.loc[test_idx, gene_cols])

# Safety net: ensure finite values (prevents Mac/PC numerical warnings from propagating)
X_for_pca_train = np.nan_to_num(X_for_pca_train, nan=0.0, posinf=0.0, neginf=0.0)
X_for_pca_test  = np.nan_to_num(X_for_pca_test,  nan=0.0, posinf=0.0, neginf=0.0)

# ==============================================================
# 6. Dimensionality reduction with PCA (fit on train only)
# ==============================================================

max_components = min(20, X_for_pca_train.shape[0], X_for_pca_train.shape[1])
nComp = max_components

pca = PCA(n_components=nComp, svd_solver="full")
X_pca_train = pca.fit_transform(X_for_pca_train)
X_pca_test  = pca.transform(X_for_pca_test)

# For clustering + saving (ALL patients, using train-fitted PCA)
X_pca = np.zeros((X_genes_raw.shape[0], nComp))
X_pca[train_idx, :] = X_pca_train
X_pca[test_idx, :]  = X_pca_test

print("\nPCA components shape:", pca.components_.shape)
print("Variance explained by first few PCs:",
      np.round(pca.explained_variance_ratio_[:5], 4))

# ==============================================================
# 7. Unsupervised clustering to define Parkinson’s subtypes (fit on train only)
# ==============================================================

nClusters = 2
kmeans = KMeans(n_clusters=nClusters, random_state=42, n_init=10)
kmeans.fit(X_pca_train)

cluster_labels = kmeans.predict(X_pca)

meta_pd["Subtype"] = cluster_labels

print("\nCounts per subtype:")
print(meta_pd["Subtype"].value_counts())

if nClusters > 1 and X_pca.shape[0] > nClusters and len(np.unique(cluster_labels)) > 1:
    sil_score = silhouette_score(X_pca, cluster_labels)
    print("Average silhouette score:", round(sil_score, 3))
else:
    print("Silhouette score not computed (need > 1 cluster and enough samples).")

# ==============================================================
# 8. Supervised model: predict subtype using PCA features + logistic regression
#    (train/test strictly separated; no leakage)
# ==============================================================

X_train = X_pca_train
X_test  = X_pca_test

y_train = cluster_labels[train_idx]
y_test  = cluster_labels[test_idx]

logisticRegr = LogisticRegression(max_iter=1000)
logisticRegr.fit(X_train, y_train)

y_pred = logisticRegr.predict(X_test)

confMatrix = metrics.confusion_matrix(y_test, y_pred)
print("\nConfusion matrix (subtype prediction):\n", confMatrix)

accuracy  = metrics.accuracy_score(y_test, y_pred)
precision = metrics.precision_score(y_test, y_pred, average="macro")
recall    = metrics.recall_score(y_test, y_pred, average="macro")
kappa     = metrics.cohen_kappa_score(y_test, y_pred)

print("Accuracy:", round(accuracy, 3))
print("Macro Precision:", round(precision, 3))
print("Macro Recall:", round(recall, 3))
print("Kappa:", round(kappa, 3))

# ==============================================================
# 9. Save subtype labels + SNP data
# ==============================================================

# Save only the kept SNP columns (more stable + avoids constant junk columns)
output = pd.concat([meta_pd[[id_col, "Subtype"]], X_genes_imputed_scaled[gene_cols]], axis=1)
output.to_csv("parkinsons_subtypes_with_snps.csv", index=False)
print("\nSaved subtypes + SNP data to parkinsons_subtypes_with_snps.csv")
