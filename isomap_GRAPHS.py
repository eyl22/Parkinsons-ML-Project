# GRAPHS-ONLY SCRIPT: Isomap embedding + KMeans elbow/silhouette (TRAIN only)
# Uses only techniques shown in your course Isomap section:
# - MinMaxScaler scaling
# - Isomap(n_components=..., n_neighbors=...)
# - fit_transform(X_train)
# - matplotlib plots
# - KMeans + silhouette_score

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import KNNImputer
from sklearn.manifold import Isomap
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import matplotlib.pyplot as plt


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
# 3. Train-test split (plots are based on TRAIN only)
# ==============================================================

train_idx, test_idx = train_test_split(
    X.index, test_size=0.20, random_state=123, shuffle=True
)


# ==============================================================
# 4. MinMaxScaler + KNNImputer (fit on TRAIN only)
# ==============================================================

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X.loc[train_idx])
X_test_scaled = scaler.transform(X.loc[test_idx])

imp = KNNImputer(n_neighbors=7, weights="distance")
X_train_imputed = imp.fit_transform(X_train_scaled)
X_test_imputed = imp.transform(X_test_scaled)


# ==============================================================
# 5. Isomap: choose n_neighbors by graphing elbow/silhouette downstream (TRAIN only)
# Course shows: Isomap(n_components=2, n_neighbors=25)
# ==============================================================

nComp = 5

neighbor_values = [5, 10, 15, 20, 25, 30]
inertias_by_neighbors = []
sil_by_neighbors = []

# We'll evaluate KMeans quality on the Isomap embedding for each n_neighbors choice.
# To keep it course-simple, we use a fixed k here (k=3) while tuning neighbors.
k_fixed = 3

for nn in neighbor_values:
    isomap = Isomap(n_components=nComp, n_neighbors=nn)
    X_iso_train = isomap.fit_transform(X_train_imputed)

    km = KMeans(n_clusters=k_fixed, random_state=123, n_init=10)
    km.fit(X_iso_train)

    inertias_by_neighbors.append(float(km.inertia_))
    sil_by_neighbors.append(float(silhouette_score(X_iso_train, km.labels_)))

plt.figure()
plt.plot(neighbor_values, inertias_by_neighbors, marker="o")
plt.xlabel("n_neighbors (Isomap)")
plt.ylabel("KMeans inertia (k=3)")
plt.title("Isomap n_neighbors Tuning (TRAIN) — KMeans inertia")
plt.show()

plt.figure()
plt.plot(neighbor_values, sil_by_neighbors, marker="o")
plt.xlabel("n_neighbors (Isomap)")
plt.ylabel("Average silhouette (k=3)")
plt.title("Isomap n_neighbors Tuning (TRAIN) — silhouette")
plt.show()

print("\nKMeans inertia by n_neighbors:", dict(zip(neighbor_values, [round(v, 3) for v in inertias_by_neighbors])))
print("Silhouette by n_neighbors:", dict(zip(neighbor_values, [round(v, 3) for v in sil_by_neighbors])))


# ==============================================================
# 6. Fit Isomap with chosen n_neighbors (set manually after graphs)
# ==============================================================

neighbors_chosen = 25  # same as course example; adjust if your graphs suggest otherwise

isomap = Isomap(n_components=nComp, n_neighbors=neighbors_chosen)
X_isomap_train = isomap.fit_transform(X_train_imputed)

print("\nChosen Isomap settings:")
print("n_components:", nComp)
print("n_neighbors:", neighbors_chosen)


# ==============================================================
# 7. KMeans elbow + silhouette graphs (TRAIN Isomap embedding)
# ==============================================================

k_values = list(range(2, 11))  # k=2..10
inertias = []
avg_silhouette = []

for k in k_values:
    km = KMeans(n_clusters=k, random_state=123, n_init=10)
    km.fit(X_isomap_train)
    inertias.append(float(km.inertia_))
    avg_silhouette.append(float(silhouette_score(X_isomap_train, km.labels_)))

plt.figure()
plt.plot(k_values, inertias, marker="o")
plt.xlabel("k")
plt.ylabel("Total inertia")
plt.title("Elbow Plot (TRAIN Isomap)")
plt.show()

plt.figure()
plt.plot(k_values, avg_silhouette, marker="o")
plt.xlabel("k")
plt.ylabel("Average silhouette")
plt.title("Silhouette vs k (TRAIN Isomap)")
plt.show()

print("\nInertias by k:", dict(zip(k_values, [round(v, 3) for v in inertias])))
print("Avg silhouette by k:", dict(zip(k_values, [round(v, 3) for v in avg_silhouette])))
