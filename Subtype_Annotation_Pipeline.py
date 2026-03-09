import os
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from scipy.stats import fisher_exact
import myvariant
import gseapy as gp


# ============================================================
# PARKINSON'S DISEASE VARIANT ANNOTATION + ENRICHMENT PIPELINE
# ============================================================
#
# 1. Reads all VCF files from the SNPs/ folder
# 2. Builds a patient x SNP matrix
# 3. Recreates the 3 genetic subtypes using t-SNE + KMeans
# 4. Converts SNP IDs into a format MyVariant can annotate
# 5. Maps SNPs to genes
# 6. Summarizes which genes are more common in each subtype
# 7. Runs Fisher exact tests for subtype-specific gene enrichment
# 8. Creates a gene list for each subtype
# 9. Runs pathway enrichment with GSEApy / Enrichr
#
#
# - This version only annotates simple single-base variants (SNVs)
# - It skips indels and multi-allelic ALT values for simplicity
# - GSEApy enrichment uses Enrichr online libraries, so internet is needed
# ============================================================


# ============================================================
# 0. SETTINGS
# ============================================================

# Folder containing your .vcf files
snps_folder = "SNPs"

# Fixed random seed so results are reproducible
RANDOM_STATE = 123

# Number of clusters you want for PD subtypes
N_CLUSTERS = 3

# t-SNE settings
TSNE_COMPONENTS = 2
TSNE_PERPLEXITY = 45.0


# ============================================================
# 1. HELPER FUNCTION: CONVERT GENOTYPE TO 0 OR 1
# ============================================================
#
# This function reads genotype strings like:
# 0/0, 0/1, 1/1, 0/1:35:99:...
#
# It returns:
# 0 = no alternate allele
# 1 = at least one alternate allele present
# ============================================================

def alt_present(gt_str):
    if pd.isna(gt_str):
        return 0
    gt_str = str(gt_str)
    gt = gt_str.split(":")[0]

    if gt in [".", "./.", ".|."]:
        return 0

    return 1 if "1" in gt else 0


# ============================================================
# 2. HELPER FUNCTION: PARSE VARIANT ID
# ============================================================
#
# VAR_ID format is:
# CHROM_POS_REF_ALT
#
# Example:
# 4_90626111_A_G
#
# MyVariant wants a genomic HGVS-like ID:
# chr4:g.90626111A>G
#
# This function converts VAR_ID into that format
# and returns useful pieces of the variant.
# ============================================================

def parse_var_id(var_id):
    parts = str(var_id).split("_")

    if len(parts) != 4:
        return None

    chrom, pos, ref, alt = parts

    # Make chromosome format consistent for MyVariant
    chrom = str(chrom)
    if not chrom.startswith("chr"):
        chrom = "chr" + chrom

    # Skip multi-allelic ALT values like A,G
    if "," in alt:
        return None

    # Keep only simple single-base SNVs for this version
    if len(ref) != 1 or len(alt) != 1:
        return None

    hgvs_id = f"{chrom}:g.{pos}{ref}>{alt}"

    return {
        "VAR_ID": var_id,
        "CHROM": chrom,
        "POS": int(pos),
        "REF": ref,
        "ALT": alt,
        "HGVS_ID": hgvs_id
    }


# ============================================================
# 3. READ ALL VCF FILES AND BUILD PATIENT x SNP MATRIX
# ============================================================
#
# Each row = one patient
# Each column = one SNP
# Cell value = 0 or 1 for absence/presence of alt allele
#
# Sorts files so row order is deterministic across devices.
# ============================================================

vcf_files = sorted([f for f in os.listdir(snps_folder) if f.endswith(".vcf")])
print("Files in SNPs folder (sorted):", vcf_files)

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
        names=[
            "CHROM", "POS", "ID", "REF", "ALT",
            "QUAL", "FILTER", "INFO", "FORMAT", "GENOTYPE"
        ]
    )

    # Build a unique variant ID from genomic information
    vcf_df["VAR_ID"] = (
        vcf_df["CHROM"].astype(str) + "_" +
        vcf_df["POS"].astype(str) + "_" +
        vcf_df["REF"].astype(str) + "_" +
        vcf_df["ALT"].astype(str)
    )

    # Convert genotype to 0/1
    vcf_df["ALT_PRESENT"] = vcf_df["GENOTYPE"].apply(alt_present)

    # Turn this patient's variants into one row
    row = vcf_df[["VAR_ID", "ALT_PRESENT"]].set_index("VAR_ID").T
    row.index = [str(sample_id)]
    all_rows.append(row)

# Combine all patients into one matrix
genotype_matrix = pd.concat(all_rows, axis=0)

# Fill missing SNP values with 0
simple_imputer = SimpleImputer(strategy="constant", fill_value=0)
genotype_matrix = pd.DataFrame(
    simple_imputer.fit_transform(genotype_matrix),
    index=genotype_matrix.index,
    columns=genotype_matrix.columns
)

# Lock patient order
genotype_matrix.index = genotype_matrix.index.astype(str)
genotype_matrix = genotype_matrix.sort_index()

# Lock SNP column order
genotype_matrix = genotype_matrix.reindex(sorted(genotype_matrix.columns), axis=1)

print("\nGenotype matrix shape (patients x variants):", genotype_matrix.shape)
print(genotype_matrix.head())


# ============================================================
# 4. BUILD BASIC METADATA TABLE
# ============================================================
#
# Right now, all samples are PD patients in your analysis.
# This step keeps the same structure as the original code.
# ============================================================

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

meta_cols = [id_col, diagnosis_col]
gene_cols = sorted([col for col in pd_data.columns if col not in meta_cols])

X_genes_raw = pd_data[gene_cols].copy()
meta_pd = pd_data[meta_cols].copy()

# Lock row order by patient ID
meta_pd[id_col] = meta_pd[id_col].astype(str)
order = np.argsort(meta_pd[id_col].values)
meta_pd = meta_pd.iloc[order].reset_index(drop=True)
X_genes_raw = X_genes_raw.iloc[order].reset_index(drop=True)

print("\nNumber of PD patients:", X_genes_raw.shape[0])
print("Number of SNP features:", X_genes_raw.shape[1])


# ============================================================
# 5. IMPUTE / SCALE DATA FOR CLUSTERING
# ============================================================
#
# This keeps the same general subtype-generation idea from the old code.
# Splits into train/test first to avoid leakage.
# Then:
# - MinMax scale
# - KNN impute
# - Standardize
# - t-SNE
# - KMeans
# ============================================================

train_idx, test_idx = train_test_split(
    X_genes_raw.index,
    test_size=0.20,
    random_state=RANDOM_STATE,
    shuffle=True
)

# MinMax scaling before KNN imputation
minmax_scaler = MinMaxScaler()
X_train_scaled = minmax_scaler.fit_transform(X_genes_raw.loc[train_idx])
X_test_scaled = minmax_scaler.transform(X_genes_raw.loc[test_idx])

# KNN imputation
knn_imputer = KNNImputer(n_neighbors=7, weights="distance")
X_train_imputed_scaled = knn_imputer.fit_transform(X_train_scaled)
X_test_imputed_scaled = knn_imputer.transform(X_test_scaled)

# Rebuild full matrix in original row order
X_genes_imputed_scaled = pd.DataFrame(
    index=X_genes_raw.index,
    columns=gene_cols,
    dtype=float
)
X_genes_imputed_scaled.loc[train_idx] = X_train_imputed_scaled
X_genes_imputed_scaled.loc[test_idx] = X_test_imputed_scaled

print("\nAfter KNN imputation, sample of SNP data:")
print(X_genes_imputed_scaled.sample(n=min(5, len(X_genes_imputed_scaled)), random_state=RANDOM_STATE))

# Standardize for t-SNE
standard_scaler = StandardScaler()
X_for_tsne_train = standard_scaler.fit_transform(X_genes_imputed_scaled.loc[train_idx])
X_for_tsne_test = standard_scaler.transform(X_genes_imputed_scaled.loc[test_idx])

# t-SNE on train and test separately, matching your earlier code style
tsne_train = TSNE(
    n_components=TSNE_COMPONENTS,
    perplexity=TSNE_PERPLEXITY,
    random_state=RANDOM_STATE
)
X_tsne_train = tsne_train.fit_transform(X_for_tsne_train)

tsne_test = TSNE(
    n_components=TSNE_COMPONENTS,
    perplexity=TSNE_PERPLEXITY,
    random_state=RANDOM_STATE
)
X_tsne_test = tsne_test.fit_transform(X_for_tsne_test)

print("\nChosen #t-SNE components:", TSNE_COMPONENTS)
print("Perplexity:", TSNE_PERPLEXITY)
print("Train KL divergence:", tsne_train.kl_divergence_)
print("Train effective learning rate:", tsne_train.learning_rate_)
print("Test KL divergence:", tsne_test.kl_divergence_)
print("Test effective learning rate:", tsne_test.learning_rate_)

# Optional elbow + silhouette summary
print("\nElbow + silhouette summary on TRAIN t-SNE:")
for k in range(2, 7):
    km_temp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km_temp.fit(X_tsne_train)
    inertia_val = float(km_temp.inertia_)
    sil_val = float(silhouette_score(X_tsne_train, km_temp.labels_))
    print(f"k={k}  inertia={inertia_val:.3f}  avg_silhouette={sil_val:.3f}")

# Final KMeans subtype assignment
kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    n_init=30,
    max_iter=300
)
kmeans.fit(X_tsne_train)

labels_train = kmeans.predict(X_tsne_train)
labels_test = kmeans.predict(X_tsne_test)

cluster_labels = np.empty(X_genes_imputed_scaled.shape[0], dtype=int)
cluster_labels[train_idx] = labels_train
cluster_labels[test_idx] = labels_test

meta_pd["Subtype"] = cluster_labels

print("\nCounts per subtype:")
print(meta_pd["Subtype"].value_counts().sort_index())

if N_CLUSTERS > 1 and X_tsne_train.shape[0] > N_CLUSTERS and len(np.unique(kmeans.labels_)) > 1:
    sil_train = silhouette_score(X_tsne_train, kmeans.labels_)
    print("Silhouette score (TRAIN only):", round(float(sil_train), 3))

# Save patient subtype assignments
patient_subtypes = meta_pd[[id_col, "Subtype"]].copy()
patient_subtypes.to_csv("patient_subtypes.csv", index=False)
print("\nSaved patient_subtypes.csv")

# ADDED: create a PATNO-based patient-level subtype assignment file for Step 2
patient_level_subtypes = meta_pd[[id_col, "Subtype"]].copy()
patient_level_subtypes["PATNO"] = pd.to_numeric(patient_level_subtypes[id_col], errors="coerce")
patient_level_subtypes = patient_level_subtypes.dropna(subset=["PATNO"]).copy()
patient_level_subtypes["PATNO"] = patient_level_subtypes["PATNO"].astype(int)
patient_level_subtypes = patient_level_subtypes[["PATNO", "Subtype"]].drop_duplicates().sort_values("PATNO")
patient_level_subtypes.to_csv("patient_level_subtype_assignments.csv", index=False)
print("Saved patient_level_subtype_assignments.csv")


# ============================================================
# 6. BUILD A TABLE OF UNIQUE VARIANTS FOR ANNOTATION
# ============================================================
#
# Takes the SNP columns from the matrix, parse them,
# and build a clean variant table that can be sent to MyVariant.
# ============================================================

variant_rows = []
for var_id in gene_cols:
    parsed = parse_var_id(var_id)
    if parsed is not None:
        variant_rows.append(parsed)

variant_table = pd.DataFrame(variant_rows).drop_duplicates(subset=["VAR_ID"]).reset_index(drop=True)

print("\nVariant table shape before annotation:", variant_table.shape)
print(variant_table.head())

variant_table.to_csv("variant_table_for_annotation.csv", index=False)
print("Saved variant_table_for_annotation.csv")


# ============================================================
# 7. ANNOTATE VARIANTS WITH MYVARIANT
# ============================================================
#
# This step sends the variants to MyVariant and tries to get:
# - gene name
# - effect
# - predicted impact
# - rsID
# - CADD score
#
# Not every variant will have all fields filled.
# ============================================================

mv = myvariant.MyVariantInfo()

myvariant_fields = "snpeff.ann,gene,dbsnp.rsid,cadd"

annotation_results = mv.getvariants(
    variant_table["HGVS_ID"].tolist(),
    fields=myvariant_fields,
    as_dataframe=False
)

annotation_df = pd.json_normalize(annotation_results)

if "_id" in annotation_df.columns:
    annotation_df = annotation_df.rename(columns={"_id": "HGVS_ID"})

def extract_gene_name(x):
    if isinstance(x, list) and len(x) > 0:
        first = x[0]
        if isinstance(first, dict):
            return first.get("gene_name") or first.get("gene_id")
    return np.nan

def extract_effect(x):
    if isinstance(x, list) and len(x) > 0:
        first = x[0]
        if isinstance(first, dict):
            return first.get("effect")
    return np.nan

def extract_impact(x):
    if isinstance(x, list) and len(x) > 0:
        first = x[0]
        if isinstance(first, dict):
            return first.get("putative_impact")
    return np.nan

if "snpeff.ann" in annotation_df.columns:
    annotation_df["GENE_NAME"] = annotation_df["snpeff.ann"].apply(extract_gene_name)
    annotation_df["EFFECT"] = annotation_df["snpeff.ann"].apply(extract_effect)
    annotation_df["IMPACT"] = annotation_df["snpeff.ann"].apply(extract_impact)
else:
    annotation_df["GENE_NAME"] = np.nan
    annotation_df["EFFECT"] = np.nan
    annotation_df["IMPACT"] = np.nan

# Find rsID column if present
rsid_col = None
for col in annotation_df.columns:
    if "dbsnp.rsid" in col:
        rsid_col = col
        break

if rsid_col is None:
    annotation_df["RSID"] = np.nan
else:
    annotation_df["RSID"] = annotation_df[rsid_col]

# Find CADD score column if present
cadd_col = None
for col in annotation_df.columns:
    if "cadd.phred" in col:
        cadd_col = col
        break

if cadd_col is None:
    annotation_df["CADD_PHRED"] = np.nan
else:
    annotation_df["CADD_PHRED"] = annotation_df[cadd_col]

annotation_keep = annotation_df[[
    "HGVS_ID",
    "GENE_NAME",
    "EFFECT",
    "IMPACT",
    "RSID",
    "CADD_PHRED"
]].copy()

annotated_variants = variant_table.merge(annotation_keep, on="HGVS_ID", how="left")

# Fallback gene name if available
if "gene.genename" in annotation_df.columns:
    fallback_gene = annotation_df[["HGVS_ID", "gene.genename"]].rename(
        columns={"gene.genename": "GENE_NAME_FALLBACK"}
    )
    annotated_variants = annotated_variants.merge(fallback_gene, on="HGVS_ID", how="left")
    annotated_variants["GENE_NAME"] = annotated_variants["GENE_NAME"].fillna(
        annotated_variants["GENE_NAME_FALLBACK"]
    )
    annotated_variants.drop(columns=["GENE_NAME_FALLBACK"], inplace=True)

annotated_variants.to_csv("annotated_variants.csv", index=False)
print("\nSaved annotated_variants.csv")
print(annotated_variants.head())


# ============================================================
# 8. BUILD PATIENT x GENE MATRIX
# ============================================================
#
# Instead of staying in SNP space, now move into gene space.
#
# For each gene:
# - if a patient has at least one variant in that gene, mark as 1
# - otherwise 0
#
# This gives a patient x gene matrix.
# ============================================================

# Use the original raw binary SNP matrix
X_binary = X_genes_raw.copy()
X_binary.index = meta_pd[id_col].values

# Subtype labels for each patient
subtype_series = meta_pd.set_index(id_col)["Subtype"]

# Keep only variants that got a gene annotation
annotated_variants_clean = annotated_variants.dropna(subset=["GENE_NAME"]).copy()
annotated_variants_clean["GENE_NAME"] = annotated_variants_clean["GENE_NAME"].astype(str).str.upper()

# Map each variant column to a gene
var_to_gene = dict(zip(annotated_variants_clean["VAR_ID"], annotated_variants_clean["GENE_NAME"]))

annotated_var_cols = [v for v in X_binary.columns if v in var_to_gene]
print("\nNumber of annotated variant columns with gene names:", len(annotated_var_cols))

# Group all variants by gene
gene_groups = {}
for var_id in annotated_var_cols:
    gene = var_to_gene[var_id]
    gene_groups.setdefault(gene, []).append(var_id)

# Build patient x gene matrix in one step to avoid fragmentation warnings
gene_matrix_dict = {}

for gene, vars_in_gene in gene_groups.items():
    gene_matrix_dict[gene] = (X_binary[vars_in_gene].sum(axis=1) > 0).astype(int).values

gene_patient_matrix = pd.DataFrame(gene_matrix_dict, index=X_binary.index)

gene_patient_matrix.to_csv("patient_by_gene_matrix.csv")
print("Saved patient_by_gene_matrix.csv")
print("Patient x gene matrix shape:", gene_patient_matrix.shape)


# ============================================================
# 9. SUMMARIZE GENE FREQUENCY BY SUBTYPE
# ============================================================
#
# For each gene, calculate:
# - number of patients in each subtype
# - number of carriers in each subtype
# - carrier frequency in each subtype
# - which subtype shows the highest frequency
# ============================================================

gene_patient_matrix_with_subtype = gene_patient_matrix.copy()
gene_patient_matrix_with_subtype["Subtype"] = subtype_series.loc[gene_patient_matrix.index].values

subtypes_sorted = sorted(gene_patient_matrix_with_subtype["Subtype"].unique())

gene_summary_rows = []

for gene in gene_patient_matrix.columns:
    row = {"GENE": gene}

    for st in subtypes_sorted:
        sub_df = gene_patient_matrix_with_subtype[gene_patient_matrix_with_subtype["Subtype"] == st]
        n_patients = len(sub_df)
        n_with_gene = int(sub_df[gene].sum())
        freq = n_with_gene / n_patients if n_patients > 0 else np.nan

        row[f"Subtype_{st}_N"] = n_patients
        row[f"Subtype_{st}_GeneCarrierCount"] = n_with_gene
        row[f"Subtype_{st}_GeneCarrierFreq"] = freq

    freqs = [row[f"Subtype_{st}_GeneCarrierFreq"] for st in subtypes_sorted]
    row["MaxMinFreqDiff"] = np.nanmax(freqs) - np.nanmin(freqs)
    best_st = subtypes_sorted[int(np.nanargmax(freqs))]
    row["Dominant_Subtype"] = best_st

    gene_summary_rows.append(row)

gene_summary = pd.DataFrame(gene_summary_rows).sort_values(
    by=["MaxMinFreqDiff", "GENE"],
    ascending=[False, True]
).reset_index(drop=True)

gene_summary.to_csv("gene_summary_by_subtype.csv", index=False)
print("\nSaved gene_summary_by_subtype.csv")
print(gene_summary.head(20))


# ============================================================
# 10. FISHER EXACT TEST FOR SUBTYPE-SPECIFIC GENE ENRICHMENT
# ============================================================
#
# For each gene and each subtype:
# Compare "inside this subtype" vs "all other subtypes"
#
# This helps identify genes that are overrepresented in one subtype.
# ============================================================

fisher_rows = []

for gene in gene_patient_matrix.columns:
    gene_vals = gene_patient_matrix[gene]

    for st in subtypes_sorted:
        in_cluster = (subtype_series.loc[gene_patient_matrix.index] == st)
        out_cluster = ~in_cluster

        a = int(((gene_vals == 1) & in_cluster).sum())
        b = int(((gene_vals == 0) & in_cluster).sum())
        c = int(((gene_vals == 1) & out_cluster).sum())
        d = int(((gene_vals == 0) & out_cluster).sum())

        table = [[a, b], [c, d]]

        try:
            odds_ratio, pval = fisher_exact(table, alternative="greater")
        except Exception:
            odds_ratio, pval = np.nan, np.nan

        fisher_rows.append({
            "GENE": gene,
            "Subtype": st,
            "InSubtype_Carrier": a,
            "InSubtype_NonCarrier": b,
            "OutSubtype_Carrier": c,
            "OutSubtype_NonCarrier": d,
            "OddsRatio": odds_ratio,
            "PValue": pval
        })

fisher_df = pd.DataFrame(fisher_rows)

# Benjamini-Hochberg FDR correction
def benjamini_hochberg(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    sorted_pvals = pvals[order]
    ranks = np.arange(1, n + 1)

    adjusted_sorted = sorted_pvals * n / ranks
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted

valid_mask = fisher_df["PValue"].notna()
fisher_df.loc[valid_mask, "FDR"] = benjamini_hochberg(fisher_df.loc[valid_mask, "PValue"].values)

fisher_df = fisher_df.sort_values(
    by=["Subtype", "FDR", "PValue", "OddsRatio"],
    ascending=[True, True, True, False]
)

fisher_df.to_csv("gene_fisher_enrichment_by_subtype.csv", index=False)
print("\nSaved gene_fisher_enrichment_by_subtype.csv")
print(fisher_df.head(20))


# ============================================================
# 11. CREATE GENE LISTS FOR EACH SUBTYPE
# ============================================================
#
# These gene lists will be used for pathway enrichment.
#
# First choice:
# - genes with odds ratio > 1 and p < 0.10
#
# Fallback:
# - if too few genes pass, use top genes by frequency difference
# ============================================================

cluster_gene_lists = {}

for st in subtypes_sorted:
    tmp = fisher_df[fisher_df["Subtype"] == st].copy()

    tmp = tmp[
        (tmp["OddsRatio"].fillna(0) > 1) &
        (tmp["PValue"].fillna(1) < 0.10)
    ].copy()

    tmp = tmp.sort_values(by=["PValue", "OddsRatio"], ascending=[True, False])
    genes_for_cluster = tmp["GENE"].dropna().astype(str).str.upper().drop_duplicates().tolist()

    # If too few genes pass the threshold, use top 20 by frequency difference
    if len(genes_for_cluster) < 5:
        fallback = gene_summary[gene_summary["Dominant_Subtype"] == st]["GENE"].head(20)
        genes_for_cluster = fallback.astype(str).str.upper().tolist()

    # Remove duplicates while preserving order
    genes_for_cluster = list(dict.fromkeys(genes_for_cluster))

    cluster_gene_lists[st] = genes_for_cluster

    with open(f"cluster_{st}_gene_list.txt", "w") as f:
        for g in genes_for_cluster:
            f.write(g + "\n")

    print(f"\nSubtype {st} gene list length:", len(genes_for_cluster))
    print("First genes:", genes_for_cluster[:15])


# ============================================================
# 12. RUN PATHWAY ENRICHMENT WITH GSEAPY / ENRICHR
# ============================================================
#
# For each subtype's gene list, run enrichment against:
# - GO Biological Process
# - KEGG Human
# - Reactome
#
# These results can reveal pathway-level subtype biology.
# ============================================================

gene_set_libraries = [
    "GO_Biological_Process_2023",
    "KEGG_2021_Human",
    "Reactome_2022"
]

all_enrichment_results = []

for st, gene_list in cluster_gene_lists.items():
    if len(gene_list) < 3:
        print(f"Skipping subtype {st} enrichment because gene list is too small.")
        continue

    print(f"\nRunning enrichment for subtype {st} ...")

    try:
        enr = gp.enrichr(
            gene_list=gene_list,
            gene_sets=gene_set_libraries,
            organism="Human",
            outdir=f"gseapy_cluster_{st}",
            cutoff=0.5
        )

        if hasattr(enr, "results") and enr.results is not None:
            res_df = enr.results.copy()
        elif hasattr(enr, "res2d") and enr.res2d is not None:
            res_df = enr.res2d.copy()
        else:
            res_df = pd.DataFrame()

        if not res_df.empty:
            res_df["Subtype"] = st
            all_enrichment_results.append(res_df)
            res_df.to_csv(f"cluster_{st}_enrichment_results.csv", index=False)
            print(f"Saved cluster_{st}_enrichment_results.csv")
            print(res_df.head(10))
        else:
            print(f"No enrichment results returned for subtype {st}.")

    except Exception as e:
        print(f"Enrichment failed for subtype {st}: {e}")

if len(all_enrichment_results) > 0:
    enrichment_summary = pd.concat(all_enrichment_results, axis=0, ignore_index=True)
    enrichment_summary.to_csv("all_clusters_enrichment_results.csv", index=False)
    print("\nSaved all_clusters_enrichment_results.csv")
else:
    print("\nNo enrichment results were generated.")


# ============================================================
# 13. SAVE FINAL PATIENT x GENE FILE WITH SUBTYPES
# ============================================================
#
# This is a final output table where each row is a patient and columns are:
# - Patient_ID
# - Subtype
# - gene-level burden indicators
# ============================================================

patient_gene_output = gene_patient_matrix.copy()
patient_gene_output.insert(0, "Subtype", subtype_series.loc[patient_gene_output.index].values)
patient_gene_output.insert(0, id_col, patient_gene_output.index.astype(str))

patient_gene_output.to_csv("parkinsons_subtypes_with_genes.csv", index=False)
print("Saved parkinsons_subtypes_with_genes.csv")


# ============================================================
# 14. OPTIONAL QUICK SUMMARY OF TOP RESULTS
# ============================================================
#
# This prints a quick summary of:
# - top genes by subtype difference
# - top Fisher results
# - top pathways if enrichment worked
# ============================================================

print("\n================ QUICK SUMMARY ================")

print("\nTop genes by subtype frequency difference:")
print(gene_summary[["GENE", "Dominant_Subtype", "MaxMinFreqDiff"]].head(15))

print("\nTop Fisher enrichment results:")
print(fisher_df[["GENE", "Subtype", "OddsRatio", "PValue", "FDR"]].head(15))

if len(all_enrichment_results) > 0:
    print("\nTop pathway enrichment results:")
    print(enrichment_summary.head(15))
else:
    print("\nNo pathway enrichment summary available.")

print("\nPipeline complete.")