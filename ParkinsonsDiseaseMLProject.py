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
    # Keep only the genotype part before ':'
    gt = gt_str.split(":")[0]
    # Missing genotype
    if gt in [".", "./."]:
        return 0
    # Any '1' allele -> alt present
    if "1" in gt:
        return 1
    else:
        return 0
 
all_rows = []
 
for fname in os.listdir(snps_folder):
    # Only process real VCF files
    if not fname.endswith(".vcf"):
        continue
 
    # Example: "3000.SNP.gff3.vcf" -> sample_id = "3000"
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
 
    # Create unique variant ID
    vcf_df["VAR_ID"] = (
        vcf_df["CHROM"].astype(str) + "_" +
        vcf_df["POS"].astype(str) + "_" +
        vcf_df["REF"].astype(str) + "_" +
        vcf_df["ALT"].astype(str)
    )
 
    # 0/1 flag: alt allele present
    vcf_df["ALT_PRESENT"] = vcf_df["GENOTYPE"].apply(alt_present)
 
    # Turn this patient's SNPs into one row
    row = vcf_df[["VAR_ID", "ALT_PRESENT"]].set_index("VAR_ID").T
    row.index = [sample_id]
 
    all_rows.append(row)
 
# Combine all patients
genotype_matrix = pd.concat(all_rows, axis=0).fillna(0)
 
print("\nGenotype matrix shape (patients x variants):", genotype_matrix.shape)
print(genotype_matrix.head())
 
# ==============================================================
# 1. Create "gene_expr" and simple metadata (all PD for now)
# ==============================================================
 
# Bring patient IDs out of the index into a column
gene_expr = genotype_matrix.copy()
gene_expr.reset_index(inplace=True)
gene_expr.rename(columns={"index": "Patient_ID"}, inplace=True)
 
# Simple metadata: all samples are PD (Farrer cohort)
id_col = "Patient_ID"
diagnosis_col = "Diagnosis"
 
metadata = pd.DataFrame({
    id_col: gene_expr[id_col],
    diagnosis_col: ["PD"] * gene_expr.shape[0]
})
 
# Merge on patient ID (keeps structure of your original script)
data = pd.merge(gene_expr, metadata, on=id_col, how="inner")
 
# Keep only Parkinson's patients (here: everyone)
pd_data = data[data[diagnosis_col] == "PD"].reset_index(drop=True)
 
# ==============================================================
# 2. Separate SNP features from metadata
# ==============================================================
 
# Metadata columns to EXCLUDE from features
meta_cols = [id_col, diagnosis_col]  # we don't have Age/Sex yet
 
# Everything else is a SNP feature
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
# 4. Handle missing values using MinMaxScaler + KNNImputer (fit on train only)
# ==============================================================
 
# Scale to [0,1]
minmax_scaler = MinMaxScaler()
X_train_scaled = minmax_scaler.fit_transform(X_genes_raw.loc[train_idx])
X_test_scaled = minmax_scaler.transform(X_genes_raw.loc[test_idx])
 
# KNN imputer
knn_imputer = KNNImputer(n_neighbors=5, weights="distance")
X_train_imputed_scaled = knn_imputer.fit_transform(X_train_scaled)
X_test_imputed_scaled = knn_imputer.transform(X_test_scaled)
 
# Back to DataFrame (ALL patients, original row order)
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
# 6. Dimensionality reduction with PCA (fit on train only)
# ==============================================================
 
# Choose number of components safely (based on TRAIN only)
max_components = min(20, X_for_pca_train.shape[0], X_for_pca_train.shape[1])
nComp = max_components
 
# FORCE deterministic PCA by using the "full" solver (per course notes: svd_solver controls PCA algorithm)
pca = PCA(n_components=nComp, svd_solver="full")
X_pca_train = pca.fit_transform(X_for_pca_train)
X_pca_test = pca.transform(X_for_pca_test)
 
# For clustering + saving (ALL patients, using train-fitted PCA)
X_pca = np.zeros((X_genes_raw.shape[0], nComp))
X_pca[train_idx, :] = X_pca_train
X_pca[test_idx, :] = X_pca_test
 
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
 
# Attach subtype labels back to metadata
meta_pd["Subtype"] = cluster_labels
 
print("\nCounts per subtype:")
print(meta_pd["Subtype"].value_counts())
 
# Silhouette score for clustering quality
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
X_test = X_pca_test
 
y_train = cluster_labels[train_idx]
y_test = cluster_labels[test_idx]
 
logisticRegr = LogisticRegression(max_iter=1000)
logisticRegr.fit(X_train, y_train)
 
# Predict on test set
y_pred = logisticRegr.predict(X_test)
 
# Evaluation metrics
confMatrix = metrics.confusion_matrix(y_test, y_pred)
print("\nConfusion matrix (subtype prediction):\n", confMatrix)
 
accuracy = metrics.accuracy_score(y_test, y_pred)
precision = metrics.precision_score(y_test, y_pred, average="macro")
recall = metrics.recall_score(y_test, y_pred, average="macro")
kappa = metrics.cohen_kappa_score(y_test, y_pred)
 
print("Accuracy:", round(accuracy, 3))
print("Macro Precision:", round(precision, 3))
print("Macro Recall:", round(recall, 3))
print("Kappa:", round(kappa, 3))
 
# ==============================================================
# 9. Save subtype labels + SNP data
# ==============================================================
 
output = pd.concat([meta_pd[[id_col, "Subtype"]], X_genes_imputed_scaled], axis=1)
output.to_csv("parkinsons_subtypes_with_snps.csv", index=False)
print("\nSaved subtypes + SNP data to parkinsons_subtypes_with_snps.csv")

