# GRAPHS-ONLY SCRIPT (PDF-style PCA scree/cumulative + KMeans elbow/silhouette)
# NOTE: This keeps your VCF parsing so the data exists, but it does NOT:
# - assign/save subtypes
# - run logistic regression
# - run cross-validation
# - run stability checks
# It only makes the PCA + KMeans selection graphs.

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import matplotlib.pyplot as plt
import seaborn as sns


# ==============================================================
# 0. Build patient × SNP matrix from all VCF files in SNPs/
# ==============================================================

snps_folder = "SNPs"
vcf_files = sorted([f for f in os.listdir(snps_folder) if f.endswith(".vcf")])
print("Files in SNPs folder (sorted):", vcf_files)

def alt_present(gt_str):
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

genotype_matrix = pd.concat(all_rows, axis=0).fillna(0)
genotype_matrix.index = genotype_matrix.index.astype(str)
genotype_matrix = genotype_matrix.sort_index()
genotype_matrix = genotype_matrix.reindex(sorted(genotype_matrix.columns), axis=1)

print("\nGenotype matrix shape (patients x variants):", genotype_matrix.shape)


# ==============================================================
# 1–2. Make feature matrix X (SNPs only)
# ==============================================================

X_genes_raw = genotype_matrix.copy()
X_genes_raw.reset_index(inplace=True)
X_genes_raw.rename(columns={"index": "Patient_ID"}, inplace=True)

id_col = "Patient_ID"
meta_cols = [id_col]
gene_cols = sorted([c for c in X_genes_raw.columns if c not in meta_cols])

# lock patient order
X_genes_raw[id_col] = X_genes_raw[id_col].astype(str)
X_genes_raw = X_genes_raw.sort_values(by=id_col).reset_index(drop=True)

X = X_genes_raw[gene_cols].copy()
print("\nPatients:", X.shape[0], " SNP features:", X.shape[1])


# ==============================================================
# 3. Train-test split (so plots are based on TRAIN only)
# ==============================================================

train_idx, test_idx = train_test_split(
    X.index, test_size=0.20, random_state=123, shuffle=True
)


# ==============================================================
# 4. MinMaxScaler + KNNImputer (fit on TRAIN only)
# ==============================================================

mm = MinMaxScaler()
X_train_scaled = mm.fit_transform(X.loc[train_idx])
X_test_scaled = mm.transform(X.loc[test_idx])

imp = KNNImputer(n_neighbors=7, weights="distance")
X_train_imputed = imp.fit_transform(X_train_scaled)
X_test_imputed = imp.transform(X_test_scaled)


# ==============================================================
# 5. Standardize for PCA / KMeans (fit on TRAIN only)
# ==============================================================

ss = StandardScaler()
X_for_pca_train = ss.fit_transform(X_train_imputed)
X_for_pca_test = ss.transform(X_test_imputed)


# ==============================================================
# 6. PCA scree + cumulative explained variance (TRAIN)
# ==============================================================

max_components = min(30, X_for_pca_train.shape[0], X_for_pca_train.shape[1])

pca_full = PCA(n_components=max_components, svd_solver="full")
pca_full.fit(X_for_pca_train)

explained = pca_full.explained_variance_ratio_
cum_explained = np.cumsum(explained)

print("\nExplained variance ratio (first 10 PCs):", np.round(explained[:10], 4))
print("Cumulative explained variance (first 10 PCs):", np.round(cum_explained[:10], 4))
print("Total explained variance (all tried PCs):", round(float(cum_explained[-1]), 4))

plt.figure()
sns.lineplot(x=range(1, max_components + 1), y=explained, marker="o")
plt.xlabel("Principal component")
plt.ylabel("Explained variance ratio")
plt.title("PCA Scree Plot (TRAIN)")
plt.show()

plt.figure()
sns.lineplot(x=range(1, max_components + 1), y=cum_explained, marker="o")
plt.xlabel("Principal component")
plt.ylabel("Cumulative explained variance ratio")
plt.title("PCA Cumulative Explained Variance (TRAIN)")
plt.show()


# ==============================================================
# 6B. Fit PCA with chosen nComp (set manually from scree plot)
# ==============================================================

nComp = 4
pca = PCA(n_components=nComp, svd_solver="full")
X_pca_train = pca.fit_transform(X_for_pca_train)
X_pca_test = pca.transform(X_for_pca_test)

print("\nChosen #PCs:", nComp)
print("Variance explained by chosen PCs (sum):", round(float(np.sum(pca.explained_variance_ratio_)), 4))


# ==============================================================
# 7. KMeans elbow + silhouette graphs (TRAIN PCA)
# ==============================================================

inertias = []
avg_silhouette = []

k_values = range(2, 11)  # graphs for k=2-10 (you can widen if needed)

for k in k_values:
    km = KMeans(n_clusters=k, random_state=123, n_init=10)
    km.fit(X_pca_train)
    inertias.append(km.inertia_)
    avg_silhouette.append(silhouette_score(X_pca_train, km.labels_))

plt.figure()
sns.lineplot(x=list(k_values), y=inertias, marker="o")
sns.scatterplot(x=list(k_values), y=inertias)
plt.xlabel("k")
plt.ylabel("Total inertia")
plt.title("Elbow Plot (TRAIN PCA)")
plt.show()

plt.figure()
sns.lineplot(x=list(k_values), y=avg_silhouette, marker="o")
sns.scatterplot(x=list(k_values), y=avg_silhouette)
plt.xlabel("k")
plt.ylabel("Average silhouette")
plt.title("Silhouette vs k (TRAIN PCA)")
plt.show()

print("\nInertias by k:", dict(zip(list(k_values), [round(float(v), 3) for v in inertias])))
print("Avg silhouette by k:", dict(zip(list(k_values), [round(float(v), 3) for v in avg_silhouette])))
