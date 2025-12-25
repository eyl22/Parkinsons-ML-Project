import os
import numpy as np
import pandas as pd

# Preprocessing and modeling tools
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ==============================================================
# 0. Build patient × SNP matrix from all VCF files in SNPs/ (DETERMINISTIC)
# ==============================================================

snps_folder = "SNPs"

# SORT file order so patient rows are built in the same order on Mac + PC
vcf_files = sorted([f for f in os.listdir(snps_folder) if f.endswith(".vcf")])
print("Files in SNPs folder (sorted):", vcf_files)

# Helper: convert GENOTYPE string to 0/1 (alt allele present)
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

for fname in vcf_files:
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
    row.index = [str(sample_id)]
    all_rows.append(row)

# Combine all patients
genotype_matrix = pd.concat(all_rows, axis=0).fillna(0)

# LOCK row ordering by sorting patient IDs
genotype_matrix.index = genotype_matrix.index.astype(str)
genotype_matrix = genotype_matrix.sort_index()

# LOCK column ordering by sorting variant IDs
genotype_matrix = genotype_matrix.reindex(sorted(genotype_matrix.columns), axis=1)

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
    id_col: gene_expr[id_col].astype(str),
    diagnosis_col: ["PD"] * gene_expr.shape[0]
})

data = pd.merge(gene_expr, metadata, on=id_col, how="inner")
pd_data = data[data[diagnosis_col] == "PD"].reset_index(drop=True)


# ==============================================================
# 2. Separate SNP features from metadata (DETERMINISTIC)
# ==============================================================

meta_cols = [id_col, diagnosis_col]
gene_cols = sorted([col for col in pd_data.columns if col not in meta_cols])

X_genes_raw = pd_data[gene_cols].copy()
meta_pd = pd_data[meta_cols].copy()

# LOCK row ordering again (patient order)
meta_pd[id_col] = meta_pd[id_col].astype(str)
order = np.argsort(meta_pd[id_col].values)
meta_pd = meta_pd.iloc[order].reset_index(drop=True)
X_genes_raw = X_genes_raw.iloc[order].reset_index(drop=True)

print("\nNumber of PD patients:", X_genes_raw.shape[0])
print("Number of SNP features:", X_genes_raw.shape[1])


# ==============================================================
# 3. Train-test split FIRST (80% train, 20% test) to avoid leakage
# ==============================================================

train_idx, test_idx = train_test_split(
    X_genes_raw.index, test_size=0.20, random_state=123, shuffle=True
)


# ==============================================================
# 4. Handle missing values using MinMaxScaler + KNNImputer (fit on train only)
# ==============================================================

minmax_scaler = MinMaxScaler()
X_train_scaled = minmax_scaler.fit_transform(X_genes_raw.loc[train_idx])
X_test_scaled = minmax_scaler.transform(X_genes_raw.loc[test_idx])

knn_imputer = KNNImputer(n_neighbors=7, weights="distance")
X_train_imputed_scaled = knn_imputer.fit_transform(X_train_scaled)
X_test_imputed_scaled = knn_imputer.transform(X_test_scaled)

X_genes_imputed_scaled = pd.DataFrame(index=X_genes_raw.index, columns=gene_cols, dtype=float)
X_genes_imputed_scaled.loc[train_idx] = X_train_imputed_scaled
X_genes_imputed_scaled.loc[test_idx] = X_test_imputed_scaled

print("\nAfter KNN imputation, sample of SNP data:")
print(X_genes_imputed_scaled.sample(n=min(5, len(X_genes_imputed_scaled)), random_state=123))


# ==============================================================
# 5. Standardize for PCA / clustering (fit on train only)
# ==============================================================

standard_scaler = StandardScaler()
X_for_pca_train = standard_scaler.fit_transform(X_genes_imputed_scaled.loc[train_idx])
X_for_pca_test = standard_scaler.transform(X_genes_imputed_scaled.loc[test_idx])


# ==============================================================
# 6. PCA: scree/explained-variance *numbers* (no graphs), then pick nComp
# ==============================================================

max_components = min(30, X_for_pca_train.shape[0], X_for_pca_train.shape[1])

pca_full = PCA(n_components=max_components, svd_solver="full")
pca_full.fit(X_for_pca_train)

explained = pca_full.explained_variance_ratio_
cum_explained = np.cumsum(explained)

print("\nExplained variance ratio (first 10 PCs):", np.round(explained[:10], 4))
print("Cumulative explained variance (first 10 PCs):", np.round(cum_explained[:10], 4))
print("Total explained variance (all tried PCs):", round(float(cum_explained[-1]), 4))

# Show cumulative explained variance at a few common candidate PC counts (scree/elbow style, no plotting)
candidate_nComps = [5, 10, 15, 20, 25, 30]
candidate_nComps = [c for c in candidate_nComps if c <= max_components]
print("\nCumulative explained variance by candidate #PCs:")
for c in candidate_nComps:
    print(f"{c:>2} PCs -> {cum_explained[c-1]:.4f}")

# Keep your chosen nComp from your scree/elbow decision
nComp = 4
pca = PCA(n_components=nComp, svd_solver="full")
X_pca_train = pca.fit_transform(X_for_pca_train)
X_pca_test = pca.transform(X_for_pca_test)

print("\nChosen #PCs:", nComp)
print("Variance explained by chosen PCs (sum):", round(float(np.sum(pca.explained_variance_ratio_)), 4))

# Build ALL-patients PCA matrix using TRAIN-fitted PCA (no leakage)
X_pca = np.zeros((X_genes_imputed_scaled.shape[0], nComp))
X_pca[train_idx, :] = X_pca_train
X_pca[test_idx, :] = X_pca_test


# ==============================================================
# 7. Confirm k using elbow (inertia) + silhouette (no graphs), then FIX k=3
# ==============================================================

k_values = range(2, 7)  # 2–6
inertias = []
avg_silhouette = []

for k in k_values:
    km = KMeans(n_clusters=k, random_state=123, n_init=10)
    km.fit(X_pca_train)
    inertias.append(float(km.inertia_))
    avg_silhouette.append(float(silhouette_score(X_pca_train, km.labels_)))

print("\nElbow + silhouette (TRAIN PCA) summary:")
for k, iner, sil in zip(list(k_values), inertias, avg_silhouette):
    print(f"k={k}  inertia={iner:.3f}  avg_silhouette={sil:.3f}")

# You decided to use k=3 for subtypes
nClusters = 3
print("\nUsing fixed k for subtypes:", nClusters)

# Refine KMeans settings (more attempts / iterations to improve solution quality)
kmeans = KMeans(n_clusters=nClusters, random_state=123, n_init=30, max_iter=300)
kmeans.fit(X_pca_train)

cluster_labels = kmeans.predict(X_pca)
meta_pd["Subtype"] = cluster_labels

print("\nCounts per subtype:")
print(meta_pd["Subtype"].value_counts())

# Silhouette on TRAIN (report)
if nClusters > 1 and X_pca_train.shape[0] > nClusters and len(np.unique(kmeans.labels_)) > 1:
    sil_train = silhouette_score(X_pca_train, kmeans.labels_)
    print("Silhouette score (TRAIN only):", round(float(sil_train), 3))


# ==============================================================
# 8. Supervised model: predict subtype using PCA features + logistic regression
# ==============================================================

X_train = X_pca_train
X_test = X_pca_test

y_train = cluster_labels[train_idx]
y_test = cluster_labels[test_idx]

logisticRegr = LogisticRegression(max_iter=1000)
logisticRegr.fit(X_train, y_train)

y_pred = logisticRegr.predict(X_test)

confMatrix = metrics.confusion_matrix(y_test, y_pred)
print("\nConfusion matrix (logistic regression copying KMeans labels):\n", confMatrix)

accuracy = metrics.accuracy_score(y_test, y_pred)
precision = metrics.precision_score(y_test, y_pred, average="macro", zero_division=0)
recall = metrics.recall_score(y_test, y_pred, average="macro", zero_division=0)
kappa = metrics.cohen_kappa_score(y_test, y_pred)

print("Accuracy:", round(float(accuracy), 3))
print("Macro Precision:", round(float(precision), 3))
print("Macro Recall:", round(float(recall), 3))
print("Kappa:", round(float(kappa), 3))


# ==============================================================
# 8B. Cross-validation check on TRAIN (PDF-style evaluation pattern)
# ==============================================================

kf = KFold(n_splits=10, shuffle=True, random_state=123)
cv_out = cross_validate(
    LogisticRegression(max_iter=1000),
    X_train,
    y_train,
    cv=kf,
    scoring=["accuracy"]
)

print("\n10-fold CV accuracy on TRAIN (mean ± std):",
      round(float(np.mean(cv_out["test_accuracy"])), 3),
      "±",
      round(float(np.std(cv_out["test_accuracy"])), 3))


# ==============================================================
# 9. Save subtype labels + SNP data
# ==============================================================

output = pd.concat([meta_pd[[id_col, "Subtype"]], X_genes_imputed_scaled], axis=1)

out_name = "parkinsons_subtypes_with_snps.csv"
out_path = os.path.join(os.getcwd(), out_name)

print("\nSaving to:", out_path)
output.to_csv(out_path, index=False)
print("Saved subtypes + SNP data to", out_path)
