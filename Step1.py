import os
import time
import requests
import pandas as pd
import numpy as np
from mygene import MyGeneInfo

# ============================================================
# STEP 1: BUILD CLEANED PATIENT-BY-PATHWAY BURDEN MATRIX
# FROM REACTOME
# ============================================================
#
# INPUT:
#   patient_by_gene_matrix.csv
#
# OUTPUTS:
#   reactome_gene_to_pathway_mapping.csv
#   pathway_mapping_qc.csv
#   patient_by_pathway_burden.csv
#
# MAIN IDEA:
#   1. Load patient x gene matrix
#   2. Download / read Reactome pathway mapping files
#   3. Convert NCBI gene IDs to gene symbols
#   4. Match your genes to Reactome pathways
#   5. Build patient x pathway burden matrix
#   6. Clean pathway features:
#        - remove very broad pathways
#        - remove low-variation pathways
#        - remove highly redundant pathways
#        - standardize pathway columns
# ============================================================


# ============================================================
# 0. SETTINGS
# ============================================================

PATIENT_GENE_FILE = "patient_by_gene_matrix.csv"

OUT_MAPPING_FILE = "reactome_gene_to_pathway_mapping.csv"
OUT_QC_FILE = "pathway_mapping_qc.csv"
OUT_BURDEN_FILE = "patient_by_pathway_burden.csv"

LOCAL_NCBI_FILE = "NCBI2Reactome_All_Levels.txt"
LOCAL_PATHWAYS_FILE = "ReactomePathways.txt"

REACTOME_NCBI_ALL_LEVELS_URL = "https://reactome.org/download/current/NCBI2Reactome_All_Levels.txt"
REACTOME_PATHWAYS_URL = "https://reactome.org/download/current/ReactomePathways.txt"

# Keep pathways only if they match at least this many genes from your matrix
MIN_MATCHED_GENES_PER_PATHWAY = 2

# Optional: remove very broad pathways
REMOVE_BROAD_PATHWAYS = True
MAX_MATCHED_GENES_PER_PATHWAY = 15

# Remove pathways with almost no variation across patients
MIN_PATHWAY_STD = 0.01

# Remove highly redundant pathways
MAX_PATHWAY_CORR = 0.95

# Standardize final pathway columns
STANDARDIZE_PATHWAYS = True

# MyGene / download settings
MYGENE_BATCH_SIZE = 1000
DOWNLOAD_RETRIES = 3
DOWNLOAD_TIMEOUT = 120


# ============================================================
# 1. HELPER: SAFE DOWNLOAD
# ============================================================

def download_file(url, out_file, retries=3, timeout=120):
    headers = {"User-Agent": "Mozilla/5.0"}

    for attempt in range(1, retries + 1):
        try:
            print(f"Downloading: {url}")
            response = requests.get(url, headers=headers, stream=True, timeout=timeout)
            response.raise_for_status()

            with open(out_file, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

            print(f"Saved: {out_file}")
            return

        except Exception as e:
            print(f"Download attempt {attempt} failed for {url}: {e}")
            if attempt < retries:
                print("Retrying...")
                time.sleep(2)
            else:
                raise


# ============================================================
# 2. LOAD PATIENT x GENE MATRIX
# ============================================================

gene_df = pd.read_csv(PATIENT_GENE_FILE)

patient_id_col = gene_df.columns[0]
gene_df = gene_df.rename(columns={patient_id_col: "Patient_ID"})
patient_id_col = "Patient_ID"

gene_df[patient_id_col] = gene_df[patient_id_col].astype(str)

gene_cols = [c for c in gene_df.columns if c != patient_id_col]

# Force gene columns to uppercase
rename_map = {g: str(g).strip().upper() for g in gene_cols}
gene_df = gene_df.rename(columns=rename_map)

gene_cols = [c for c in gene_df.columns if c != patient_id_col]
gene_set = set(gene_cols)

print("Patient-by-gene matrix shape:", gene_df.shape)
print("Patient ID column:", patient_id_col)
print("Number of gene columns:", len(gene_cols))


# ============================================================
# 3. DOWNLOAD REACTOME FILES
# ============================================================

print("\nDownloading Reactome mapping files...")

if not os.path.exists(LOCAL_NCBI_FILE):
    download_file(
        REACTOME_NCBI_ALL_LEVELS_URL,
        LOCAL_NCBI_FILE,
        retries=DOWNLOAD_RETRIES,
        timeout=DOWNLOAD_TIMEOUT
    )
else:
    print(f"Using existing local file: {LOCAL_NCBI_FILE}")

if not os.path.exists(LOCAL_PATHWAYS_FILE):
    download_file(
        REACTOME_PATHWAYS_URL,
        LOCAL_PATHWAYS_FILE,
        retries=DOWNLOAD_RETRIES,
        timeout=DOWNLOAD_TIMEOUT
    )
else:
    print(f"Using existing local file: {LOCAL_PATHWAYS_FILE}")


# ============================================================
# 4. READ REACTOME FILES
# ============================================================

ncbi2reactome = pd.read_csv(
    LOCAL_NCBI_FILE,
    sep="\t",
    header=None,
    dtype={0: str},
    low_memory=False,
    names=[
        "NCBI_GENE_ID",
        "REACTOME_ID",
        "REACTOME_URL",
        "PATHWAY_NAME",
        "EVIDENCE_CODE",
        "SPECIES"
    ]
)

reactome_pathways = pd.read_csv(
    LOCAL_PATHWAYS_FILE,
    sep="\t",
    header=None,
    dtype={0: str},
    low_memory=False,
    names=[
        "REACTOME_ID",
        "PATHWAY_NAME_OFFICIAL",
        "SPECIES"
    ]
)

print("NCBI2Reactome rows:", ncbi2reactome.shape[0])
print("ReactomePathways rows:", reactome_pathways.shape[0])


# ============================================================
# 5. KEEP HUMAN ONLY
# ============================================================

ncbi2reactome = ncbi2reactome[ncbi2reactome["SPECIES"] == "Homo sapiens"].copy()
reactome_pathways = reactome_pathways[reactome_pathways["SPECIES"] == "Homo sapiens"].copy()

print("\nHuman-only NCBI2Reactome rows:", ncbi2reactome.shape[0])
print("Human-only pathway rows:", reactome_pathways.shape[0])


# ============================================================
# 6. CONVERT NCBI GENE IDs TO SYMBOLS
# ============================================================

unique_ncbi_ids = (
    ncbi2reactome["NCBI_GENE_ID"]
    .dropna()
    .astype(str)
    .drop_duplicates()
    .tolist()
)

print("\nUnique NCBI gene IDs to convert:", len(unique_ncbi_ids))

mg = MyGeneInfo()
all_symbol_rows = []

for start in range(0, len(unique_ncbi_ids), MYGENE_BATCH_SIZE):
    end = min(start + MYGENE_BATCH_SIZE, len(unique_ncbi_ids))
    batch = unique_ncbi_ids[start:end]
    print(f"Converting NCBI IDs to symbols: {start} to {end}")

    try:
        results = mg.querymany(
            batch,
            scopes="entrezgene",
            fields="symbol",
            species="human",
            as_dataframe=False,
            verbose=False
        )

        for row in results:
            if not isinstance(row, dict):
                continue
            if row.get("notfound", False):
                continue

            query_id = row.get("query")
            symbol = row.get("symbol")

            if query_id is not None and symbol is not None:
                all_symbol_rows.append({
                    "NCBI_GENE_ID": str(query_id),
                    "GENE_SYMBOL": str(symbol).upper()
                })

    except Exception as e:
        print(f"MyGene batch failed ({start} to {end}): {e}")

symbol_df = pd.DataFrame(all_symbol_rows).drop_duplicates()

if symbol_df.empty:
    raise ValueError("No NCBI Gene IDs were converted to gene symbols.")

print("Successfully converted IDs to symbols:", symbol_df.shape[0])


# ============================================================
# 7. BUILD GENE -> PATHWAY TABLE
# ============================================================

ncbi2reactome["NCBI_GENE_ID"] = ncbi2reactome["NCBI_GENE_ID"].astype(str)
symbol_df["NCBI_GENE_ID"] = symbol_df["NCBI_GENE_ID"].astype(str)
reactome_pathways["REACTOME_ID"] = reactome_pathways["REACTOME_ID"].astype(str)

mapping_df = ncbi2reactome.merge(symbol_df, on="NCBI_GENE_ID", how="inner")

mapping_df = mapping_df.merge(
    reactome_pathways[["REACTOME_ID", "PATHWAY_NAME_OFFICIAL"]].drop_duplicates(),
    on="REACTOME_ID",
    how="left"
)

mapping_df["FINAL_PATHWAY_NAME"] = mapping_df["PATHWAY_NAME_OFFICIAL"].fillna(mapping_df["PATHWAY_NAME"])
mapping_df["GENE_SYMBOL"] = mapping_df["GENE_SYMBOL"].astype(str).str.upper()

final_mapping = (
    mapping_df[["REACTOME_ID", "FINAL_PATHWAY_NAME", "GENE_SYMBOL"]]
    .dropna()
    .drop_duplicates()
    .sort_values(["FINAL_PATHWAY_NAME", "GENE_SYMBOL"])
    .reset_index(drop=True)
)

final_mapping = final_mapping.rename(columns={
    "FINAL_PATHWAY_NAME": "pathway_name",
    "GENE_SYMBOL": "gene_symbol"
})

final_mapping.to_csv(OUT_MAPPING_FILE, index=False)

print("\nSaved:", OUT_MAPPING_FILE)
print("Gene-to-pathway mapping rows:", final_mapping.shape[0])
print(final_mapping.head())


# ============================================================
# 8. MATCH TO YOUR GENE MATRIX
# ============================================================

matched_mapping = final_mapping[final_mapping["gene_symbol"].isin(gene_set)].copy()

print("\nMatched mapping rows:", matched_mapping.shape[0])
print("Matched genes from your matrix:", matched_mapping["gene_symbol"].nunique())

if matched_mapping.empty:
    raise ValueError(
        "No Reactome genes matched your patient_by_gene_matrix.csv columns."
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
        "matched_genes": ";".join(genes)
    })

qc_df = pd.DataFrame(qc_rows)

if qc_df.empty:
    raise ValueError("No pathways were formed after grouping matched genes.")

qc_df = qc_df.sort_values(
    by=["matched_gene_count", "pathway_name"],
    ascending=[False, True]
).reset_index(drop=True)

# Keep pathways with at least the minimum number of matched genes
qc_df = qc_df[qc_df["matched_gene_count"] >= MIN_MATCHED_GENES_PER_PATHWAY].copy()

valid_pathways = set(qc_df["pathway_name"])
pathway_to_genes = {p: g for p, g in pathway_to_genes.items() if p in valid_pathways}

if len(pathway_to_genes) == 0:
    raise ValueError(
        "No pathways remained after minimum matched-gene filtering."
    )

print("\nAfter minimum matched-gene filter:")
print("Retained pathways:", len(pathway_to_genes))


# ============================================================
# 9. OPTIONAL: REMOVE VERY BROAD PATHWAYS
# ============================================================

if REMOVE_BROAD_PATHWAYS:
    qc_df = qc_df[qc_df["matched_gene_count"] <= MAX_MATCHED_GENES_PER_PATHWAY].copy()

    valid_pathways = set(qc_df["pathway_name"])
    pathway_to_genes = {p: g for p, g in pathway_to_genes.items() if p in valid_pathways}

    if len(pathway_to_genes) == 0:
        raise ValueError("No pathways remain after broad-pathway filtering.")

    print("\nAfter broad-pathway filter:")
    print("Retained pathways:", len(pathway_to_genes))

qc_df = qc_df.sort_values(
    by=["matched_gene_count", "pathway_name"],
    ascending=[False, True]
).reset_index(drop=True)

qc_df.to_csv(OUT_QC_FILE, index=False)

print("\nSaved:", OUT_QC_FILE)
print(qc_df.head(10))


# ============================================================
# 10. BUILD RAW PATIENT x PATHWAY BURDEN MATRIX
# ============================================================

X_gene = gene_df[[patient_id_col] + gene_cols].copy()

for g in gene_cols:
    X_gene[g] = pd.to_numeric(X_gene[g], errors="coerce").fillna(0)

pathway_score_dict = {}

for pathway, genes in sorted(pathway_to_genes.items()):
    # Mean burden across matched genes in the pathway
    raw_sum = X_gene[genes].sum(axis=1)
    normalized_score = raw_sum / len(genes)
    pathway_score_dict[pathway] = normalized_score.values

pathway_scores_df = pd.DataFrame(pathway_score_dict, index=X_gene.index)

print("\nInitial pathway matrix shape:", pathway_scores_df.shape)


# ============================================================
# 11. REMOVE LOW-VARIATION PATHWAYS
# ============================================================

pathway_std = pathway_scores_df.std(axis=0)
keep_var_cols = pathway_std[pathway_std >= MIN_PATHWAY_STD].index.tolist()
pathway_scores_df = pathway_scores_df[keep_var_cols].copy()

print("After low-variation filter:", pathway_scores_df.shape)

if pathway_scores_df.shape[1] == 0:
    raise ValueError("No pathways remain after low-variation filtering.")


# ============================================================
# 12. REMOVE HIGHLY REDUNDANT PATHWAYS
# ============================================================

if pathway_scores_df.shape[1] > 1:
    corr_matrix = pathway_scores_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = set()
    cols = list(upper.columns)

    for col in cols:
        if col in to_drop:
            continue

        high_corr_partners = upper.index[upper[col] > MAX_PATHWAY_CORR].tolist()

        for partner in high_corr_partners:
            if partner != col:
                to_drop.add(partner)

    pathway_scores_df = pathway_scores_df.drop(columns=list(to_drop), errors="ignore")

print("After redundancy filter:", pathway_scores_df.shape)

if pathway_scores_df.shape[1] == 0:
    raise ValueError("No pathways remain after redundancy filtering.")


# ============================================================
# 13. STANDARDIZE PATHWAY COLUMNS
# ============================================================

if STANDARDIZE_PATHWAYS:
    col_means = pathway_scores_df.mean(axis=0)
    col_stds = pathway_scores_df.std(axis=0).replace(0, 1)
    pathway_scores_df = (pathway_scores_df - col_means) / col_stds
    print("Pathways standardized with z-scores.")


# ============================================================
# 14. FINAL OUTPUT
# ============================================================

pathway_burden = pd.concat(
    [
        X_gene[[patient_id_col]].reset_index(drop=True),
        pathway_scores_df.reset_index(drop=True)
    ],
    axis=1
)

pathway_burden.to_csv(OUT_BURDEN_FILE, index=False)

print("\nSaved:", OUT_BURDEN_FILE)
print("Patient-by-pathway burden matrix shape:", pathway_burden.shape)
print(pathway_burden.head())


# ============================================================
# 15. SUMMARY
# ============================================================

print("\n================ SUMMARY ================")
print("Patients:", gene_df.shape[0])
print("Genes in patient matrix:", len(gene_cols))
print("Matched Reactome genes:", matched_mapping["gene_symbol"].nunique())
print("Retained pathways after all filters:", pathway_scores_df.shape[1])
print("Final pathway-burden shape:", pathway_burden.shape)
print("Done.")