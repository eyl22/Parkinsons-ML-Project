import os
import re
import gzip
import heapq
import subprocess
import numpy as np
import pandas as pd
import myvariant


# ============================================================
# IMPROVED NEUROX SNP-TO-GENE + PATIENT-BY-GENE PIPELINE
# ============================================================
#
# This version improves mapping by using:
# 1. direct NeuroX marker-name parsing
# 2. rsID extraction + MyVariant lookup
# 3. chromosome-position mapping from a local GTF or GFF3 gene file
#
# Outputs:
# - neurox_variant_table_for_annotation.csv
# - neurox_annotated_variants.csv
# - neurox_mapped_snp_to_gene.csv
# - neurox_patient_by_gene_matrix.csv
#
# Notes:
# - Put your NeuroX PLINK files in NeuroX/
# - Put a human gene annotation file in NeuroX/
#   Supported: .gtf, .gtf.gz, .gff3, .gff3.gz
# - PLINK must be installed
# ============================================================


# ============================================================
# 0. SETTINGS
# ============================================================

neurox_folder = "NeuroX"
plink_prefix = os.path.join(neurox_folder, "NEUROX")

bim_file = plink_prefix + ".bim"
fam_file = plink_prefix + ".fam"
bed_file = plink_prefix + ".bed"

plink_exe = r"Plink\plink.exe"   # change if needed

# rsID MyVariant settings
USE_RSID_MYVARIANT = True
RSID_BATCH_SIZE = 1000
MAX_RSID_QUERIES = None   # set to an integer like 20000 if you want to cap

# position mapping settings
USE_POSITION_MAPPING = True

# IMPORTANT:
# Keep nearest fallback OFF by default to avoid mapping too many SNPs.
USE_NEAREST_GENE_FALLBACK = False

# Only used if USE_NEAREST_GENE_FALLBACK = True
MAX_NEAREST_DISTANCE = 2000

# output files
variant_table_file = "neurox_variant_table_for_annotation.csv"
annotated_variants_file = "neurox_annotated_variants.csv"
mapped_snp_gene_file = "neurox_mapped_snp_to_gene.csv"
mapped_snp_list_file = "neurox_mapped_snps.txt"
plink_mapped_out_prefix = os.path.join(neurox_folder, "NEUROX_mapped_only")
patient_by_gene_file = "neurox_patient_by_gene_matrix.csv"


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def normalize_chr(chrom):
    chrom = str(chrom).replace("chr", "").replace("CHR", "")
    chrom_map = {
        "23": "X",
        "24": "Y",
        "25": "MT",
        "26": "MT",
        "M": "MT",
        "MT": "MT"
    }
    chrom = chrom_map.get(chrom, chrom)
    return "chr" + chrom


def extract_gene_from_neurox_id(snp_id):
    """
    Parse likely real gene names from marker IDs like:
      NeuroX_PINK1_23bp_del_ex7
      NeuroX_PARK7_Pro158del

    Reject technical labels like:
      NeuroX_chrX:153342757_0
      NeuroX_dbSNP_rs10872837replicate_1_0
      NeuroX_rs4898447_T
      NeuroX_SEQ1-RS7412
      NeuroX_WUSTL_...
    """
    snp_id = str(snp_id)

    if not snp_id.startswith("NeuroX_"):
        return np.nan

    parts = snp_id.split("_")
    if len(parts) < 2:
        return np.nan

    token = parts[1].strip().upper()

    bad_prefixes = ("CHR", "RS", "DBSNP", "SEQ", "WUSTL")
    if token.startswith(bad_prefixes):
        return np.nan

    if ":" in token:
        return np.nan

    if token.isdigit():
        return np.nan

    if re.fullmatch(r"[A-Z0-9\-]+", token):
        return token

    return np.nan


def extract_rsid(snp_id):
    """
    Extract an rsID if it appears anywhere in the marker name.
    Examples:
      rs12345
      NeuroX_dbSNP_rs10872837replicate_1_0 -> rs10872837
      NeuroX_rs4898447_T -> rs4898447
    """
    snp_id = str(snp_id)
    m = re.search(r"(rs\d+)", snp_id, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return np.nan


def extract_gene_name_from_annotation_row(row):
    """
    Best-effort gene extraction from a MyVariant querymany row.
    """
    if isinstance(row, dict):
        if "snpeff" in row and isinstance(row["snpeff"], dict):
            ann = row["snpeff"].get("ann")
            if isinstance(ann, list) and len(ann) > 0 and isinstance(ann[0], dict):
                g = ann[0].get("gene_name") or ann[0].get("gene_id")
                if g:
                    return str(g).upper()

        gene_obj = row.get("gene")
        if isinstance(gene_obj, dict):
            for key in ["symbol", "gene", "name", "genename"]:
                if key in gene_obj and pd.notna(gene_obj[key]):
                    return str(gene_obj[key]).upper()

        for key in ["gene.symbol", "gene.genename", "symbol", "gene"]:
            if key in row and pd.notna(row[key]):
                return str(row[key]).upper()

    return np.nan


def normalize_raw_col_to_snp_id(raw_col, snp_id_set):
    """
    Match PLINK --recode A column names back to BIM SNP IDs.

    Handles:
      exact match
      SNP_ID_A / SNP_ID_C / SNP_ID_G / SNP_ID_T
      SNP_ID_0 / SNP_ID_1 / SNP_ID_2
    """
    raw_col = str(raw_col)

    if raw_col in snp_id_set:
        return raw_col

    m = re.match(r"^(.*)_([ACGT012])$", raw_col)
    if m:
        candidate = m.group(1)
        if candidate in snp_id_set:
            return candidate

    return None


def run_plink_extract_and_recode(plink_prefix, extract_file, out_prefix, plink_exe):
    cmd = [
        plink_exe,
        "--bfile", plink_prefix,
        "--extract", extract_file,
        "--recode", "A",
        "--out", out_prefix,
        "--allow-no-sex"
    ]

    print("\nRunning PLINK command:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def find_annotation_file(folder):
    """
    Look for a supported gene annotation file inside NeuroX folder.

    Supported:
      .gtf
      .gtf.gz
      .gff3
      .gff3.gz

    Preference order:
      .gtf.gz, .gtf, .gff3.gz, .gff3
    """
    supported = []
    for fname in os.listdir(folder):
        lower = fname.lower()
        if (
            lower.endswith(".gtf")
            or lower.endswith(".gtf.gz")
            or lower.endswith(".gff3")
            or lower.endswith(".gff3.gz")
        ):
            supported.append(os.path.join(folder, fname))

    if len(supported) == 0:
        return None

    def rank(path):
        lower = path.lower()
        if lower.endswith(".gtf.gz"):
            return 0
        if lower.endswith(".gtf"):
            return 1
        if lower.endswith(".gff3.gz"):
            return 2
        if lower.endswith(".gff3"):
            return 3
        return 999

    supported = sorted(supported, key=rank)
    return supported[0]


def parse_gff3_attributes(attr_str):
    out = {}
    for item in str(attr_str).strip().split(";"):
        if not item.strip():
            continue
        if "=" in item:
            key, value = item.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def parse_gtf_attributes(attr_str):
    out = {}

    for m in re.finditer(r'([\w\.\-]+)\s+"([^"]+)"', str(attr_str)):
        out[m.group(1).strip()] = m.group(2).strip()

    if len(out) == 0:
        for item in str(attr_str).strip().split(";"):
            item = item.strip()
            if not item:
                continue
            m = re.match(r'([\w\.\-]+)\s+(.+)$', item)
            if m:
                key = m.group(1).strip()
                value = m.group(2).strip().strip('"')
                out[key] = value

    return out


def detect_annotation_format(annotation_path):
    lower = annotation_path.lower()
    if lower.endswith(".gff3") or lower.endswith(".gff3.gz"):
        return "GFF3"
    return "GTF"


def extract_gene_name_from_attrs(attrs, file_format):
    candidate_keys = []

    if file_format == "GFF3":
        candidate_keys = [
            "gene_name",
            "gene",
            "Name",
            "gene_symbol",
            "ID",
            "gene_id"
        ]
    else:
        candidate_keys = [
            "gene_name",
            "gene",
            "gene_id",
            "Name"
        ]

    for key in candidate_keys:
        value = attrs.get(key)
        if value:
            value = str(value).strip()

            if key == "ID" and ":" in value:
                value = value.split(":")[-1]

            return value.upper()

    return None


def parse_gene_coordinates(annotation_path):
    """
    Read a GTF or GFF3 and keep gene coordinates:
    chr, start, end, gene_name
    """
    file_format = detect_annotation_format(annotation_path)
    print(f"\nReading gene coordinates from {file_format}: {annotation_path}")

    open_func = gzip.open if annotation_path.lower().endswith(".gz") else open

    rows = []
    with open_func(annotation_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            if line.startswith("#"):
                continue

            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue

            chrom, source, feature, start, end, score, strand, frame, attributes = parts

            if feature != "gene":
                continue

            if file_format == "GFF3":
                attrs = parse_gff3_attributes(attributes)
            else:
                attrs = parse_gtf_attributes(attributes)

            gene_name = extract_gene_name_from_attrs(attrs, file_format)
            if not gene_name:
                continue

            chrom = normalize_chr(chrom)

            try:
                start = int(start)
                end = int(end)
            except Exception:
                continue

            rows.append((chrom, start, end, gene_name))

    gene_df = pd.DataFrame(rows, columns=["CHR_HGVS", "GENE_START", "GENE_END", "GENE_NAME"])
    gene_df = gene_df.drop_duplicates().reset_index(drop=True)

    print("Gene coordinate table shape:", gene_df.shape)
    print(gene_df.head())

    return gene_df


def map_snps_to_genes_by_position(
    snp_df,
    gene_df,
    use_nearest_gene_fallback=False,
    max_nearest_distance=2000
):
    """
    Map SNPs to genes using:
    1. overlap with gene interval
    2. optional nearest gene within max_nearest_distance

    Returns a long table:
      SNP_ID, GENE_NAME, MAPPING_SOURCE
    """
    out_rows = []

    snp_df = snp_df.copy()
    snp_df = snp_df[snp_df["BP"] > 0].copy()

    for chrom in sorted(set(snp_df["CHR_HGVS"]).intersection(set(gene_df["CHR_HGVS"]))):
        snps_chr = snp_df[snp_df["CHR_HGVS"] == chrom].copy()
        genes_chr = gene_df[gene_df["CHR_HGVS"] == chrom].copy()

        if len(snps_chr) == 0 or len(genes_chr) == 0:
            continue

        snps_chr = snps_chr.sort_values("BP").reset_index(drop=True)
        genes_chr = genes_chr.sort_values("GENE_START").reset_index(drop=True)

        gene_records = genes_chr[["GENE_START", "GENE_END", "GENE_NAME"]].to_dict("records")

        active_heap = []
        gptr = 0

        gene_starts = genes_chr["GENE_START"].values
        gene_ends = genes_chr["GENE_END"].values
        gene_names = genes_chr["GENE_NAME"].values

        for _, snp_row in snps_chr.iterrows():
            pos = int(snp_row["BP"])
            snp_id = snp_row["SNP_ID"]

            while gptr < len(gene_records) and gene_records[gptr]["GENE_START"] <= pos:
                heapq.heappush(
                    active_heap,
                    (gene_records[gptr]["GENE_END"], gene_records[gptr]["GENE_NAME"])
                )
                gptr += 1

            while len(active_heap) > 0 and active_heap[0][0] < pos:
                heapq.heappop(active_heap)

            overlapping_genes = sorted(set(
                gene_name for gene_end, gene_name in active_heap if gene_end >= pos
            ))

            if len(overlapping_genes) > 0:
                for gene in overlapping_genes:
                    out_rows.append({
                        "SNP_ID": snp_id,
                        "GENE_NAME": gene,
                        "MAPPING_SOURCE": "POSITION_OVERLAP"
                    })
            elif use_nearest_gene_fallback:
                insert_idx = np.searchsorted(gene_starts, pos)

                candidate_indices = []
                for k in range(insert_idx - 2, insert_idx + 3):
                    if 0 <= k < len(gene_starts):
                        candidate_indices.append(k)

                best_gene = None
                best_dist = None

                for k in candidate_indices:
                    start = int(gene_starts[k])
                    end = int(gene_ends[k])

                    if pos < start:
                        dist = start - pos
                    elif pos > end:
                        dist = pos - end
                    else:
                        dist = 0

                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_gene = gene_names[k]

                if (
                    best_gene is not None
                    and best_dist is not None
                    and best_dist <= max_nearest_distance
                ):
                    out_rows.append({
                        "SNP_ID": snp_id,
                        "GENE_NAME": str(best_gene).upper(),
                        "MAPPING_SOURCE": "POSITION_NEAREST"
                    })

    out_df = pd.DataFrame(out_rows).drop_duplicates().reset_index(drop=True)
    return out_df


# ============================================================
# 2. READ NEUROX BIM / FAM
# ============================================================

print("Reading NeuroX BIM and FAM files...")

bim_df = pd.read_csv(
    bim_file,
    sep=r"\s+",
    header=None,
    names=["CHR", "SNP_ID", "CM", "BP", "A1", "A2"]
)

fam_df = pd.read_csv(
    fam_file,
    sep=r"\s+",
    header=None,
    names=["FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE"]
)

print("BIM shape:", bim_df.shape)
print("FAM shape:", fam_df.shape)
print(bim_df.head())


# ============================================================
# 3. BUILD VARIANT TABLE
# ============================================================

variant_table = bim_df.copy()

variant_table["CHR_HGVS"] = variant_table["CHR"].apply(normalize_chr)
variant_table["GENE_NAME_DIRECT"] = variant_table["SNP_ID"].apply(extract_gene_from_neurox_id)
variant_table["RSID_EXTRACTED"] = variant_table["SNP_ID"].apply(extract_rsid)

variant_table.to_csv(variant_table_file, index=False)
print("\nSaved", variant_table_file)
print(variant_table.head())

print("\nDirectly parsed gene names:", variant_table["GENE_NAME_DIRECT"].notna().sum())
print("Extracted rsIDs:", variant_table["RSID_EXTRACTED"].notna().sum())


# ============================================================
# 4. DIRECT MARKER-NAME MAPPING
# ============================================================

direct_map = variant_table.dropna(subset=["GENE_NAME_DIRECT"]).copy()
direct_map["GENE_NAME"] = direct_map["GENE_NAME_DIRECT"].astype(str).str.upper()
direct_map["MAPPING_SOURCE"] = "DIRECT_MARKER_NAME"
direct_map = direct_map[["SNP_ID", "GENE_NAME", "MAPPING_SOURCE"]].drop_duplicates()

print("\nDirect marker-name mapped SNPs:", direct_map.shape[0])
print("Direct marker-name mapped genes:", direct_map["GENE_NAME"].nunique())


# ============================================================
# 5. rsID + MYVARIANT MAPPING
# ============================================================

rsid_map = pd.DataFrame(columns=["SNP_ID", "GENE_NAME", "MAPPING_SOURCE"])

if USE_RSID_MYVARIANT:
    rsid_input = variant_table[variant_table["GENE_NAME_DIRECT"].isna()].copy()
    rsid_input = rsid_input.dropna(subset=["RSID_EXTRACTED"]).copy()

    if MAX_RSID_QUERIES is not None:
        rsid_input = rsid_input.head(MAX_RSID_QUERIES).copy()

    rsid_pairs = rsid_input[["SNP_ID", "RSID_EXTRACTED"]].drop_duplicates().reset_index(drop=True)

    print("\nrsID pairs to query through MyVariant:", rsid_pairs.shape[0])

    all_rs_results = []

    if len(rsid_pairs) > 0:
        mv = myvariant.MyVariantInfo()
        rsid_list = rsid_pairs["RSID_EXTRACTED"].astype(str).tolist()

        for start in range(0, len(rsid_list), RSID_BATCH_SIZE):
            end = min(start + RSID_BATCH_SIZE, len(rsid_list))
            batch = rsid_list[start:end]
            print(f"MyVariant rsID batch {start} to {end} ...")

            try:
                batch_results = mv.querymany(
                    batch,
                    scopes="dbsnp.rsid",
                    fields="snpeff.ann,gene,dbsnp.rsid",
                    species="human",
                    as_dataframe=False,
                    verbose=False
                )
                all_rs_results.extend(batch_results)
            except Exception as e:
                print("MyVariant rsID batch failed:", e)

    rs_annot_rows = []
    for row in all_rs_results:
        if not isinstance(row, dict):
            continue

        rsid_query = row.get("query")
        if row.get("notfound", False):
            continue

        gene_name = extract_gene_name_from_annotation_row(row)
        if pd.notna(gene_name):
            rs_annot_rows.append({
                "RSID_EXTRACTED": str(rsid_query).lower(),
                "GENE_NAME": str(gene_name).upper()
            })

    rs_annot_df = pd.DataFrame(rs_annot_rows).drop_duplicates().reset_index(drop=True)

    if len(rs_annot_df) > 0:
        rsid_map = rsid_pairs.merge(rs_annot_df, on="RSID_EXTRACTED", how="inner")
        rsid_map["MAPPING_SOURCE"] = "RSID_MYVARIANT"
        rsid_map = rsid_map[["SNP_ID", "GENE_NAME", "MAPPING_SOURCE"]].drop_duplicates()

    print("rsID MyVariant mapped SNPs:", rsid_map.shape[0])
    if len(rsid_map) > 0:
        print("rsID MyVariant mapped genes:", rsid_map["GENE_NAME"].nunique())
else:
    print("\nSkipping rsID MyVariant mapping.")


# ============================================================
# 6. POSITION-BASED GENE MAPPING FROM LOCAL ANNOTATION FILE
# ============================================================

position_map = pd.DataFrame(columns=["SNP_ID", "GENE_NAME", "MAPPING_SOURCE"])

if USE_POSITION_MAPPING:
    annotation_path = find_annotation_file(neurox_folder)

    if annotation_path is None:
        print("\nNo supported annotation file found in NeuroX folder, so position mapping is skipped.")
        print("Supported file types: .gtf, .gtf.gz, .gff3, .gff3.gz")
    else:
        gene_coords = parse_gene_coordinates(annotation_path)

        already_mapped_snps = set(
            pd.concat([direct_map["SNP_ID"], rsid_map["SNP_ID"]], axis=0).astype(str).tolist()
        )

        pos_input = variant_table[~variant_table["SNP_ID"].astype(str).isin(already_mapped_snps)].copy()
        pos_input = pos_input[pos_input["BP"] > 0].copy()

        print("\nSNPs sent to position-based mapping:", pos_input.shape[0])
        print("Nearest-gene fallback enabled:", USE_NEAREST_GENE_FALLBACK)
        print("Nearest-gene max distance:", MAX_NEAREST_DISTANCE)

        position_map = map_snps_to_genes_by_position(
            snp_df=pos_input[["SNP_ID", "CHR_HGVS", "BP"]].copy(),
            gene_df=gene_coords,
            use_nearest_gene_fallback=USE_NEAREST_GENE_FALLBACK,
            max_nearest_distance=MAX_NEAREST_DISTANCE
        )

        print("Position-mapped SNP rows:", position_map.shape[0])
        if len(position_map) > 0:
            print("Position-mapped unique SNPs:", position_map["SNP_ID"].nunique())
            print("Position-mapped genes:", position_map["GENE_NAME"].nunique())
else:
    print("\nSkipping position mapping.")


# ============================================================
# 7. COMBINE ALL MAPPINGS
# ============================================================

mapped_snp_to_gene = pd.concat(
    [direct_map, rsid_map, position_map],
    axis=0,
    ignore_index=True
)

if len(mapped_snp_to_gene) == 0:
    raise ValueError("No SNPs were mapped to genes.")

mapped_snp_to_gene["SNP_ID"] = mapped_snp_to_gene["SNP_ID"].astype(str)
mapped_snp_to_gene["GENE_NAME"] = mapped_snp_to_gene["GENE_NAME"].astype(str).str.upper()

mapped_snp_to_gene = mapped_snp_to_gene.drop_duplicates().reset_index(drop=True)

mapped_snp_to_gene.to_csv(mapped_snp_gene_file, index=False)
print("\nSaved", mapped_snp_gene_file)
print("Total mapped SNP-gene rows:", mapped_snp_to_gene.shape[0])
print("Mapped unique SNPs:", mapped_snp_to_gene["SNP_ID"].nunique())
print("Mapped unique genes:", mapped_snp_to_gene["GENE_NAME"].nunique())


# ============================================================
# 8. BUILD PRIMARY ANNOTATED VARIANT TABLE
# ============================================================

source_priority = {
    "DIRECT_MARKER_NAME": 1,
    "RSID_MYVARIANT": 2,
    "POSITION_OVERLAP": 3,
    "POSITION_NEAREST": 4
}

primary_map = mapped_snp_to_gene.copy()
primary_map["PRIORITY"] = primary_map["MAPPING_SOURCE"].map(source_priority).fillna(999)
primary_map = primary_map.sort_values(by=["SNP_ID", "PRIORITY", "GENE_NAME"])
primary_map = primary_map.drop_duplicates(subset=["SNP_ID"]).copy()

gene_list_per_snp = (
    mapped_snp_to_gene.groupby("SNP_ID")["GENE_NAME"]
    .apply(lambda x: ";".join(sorted(set(x))))
    .reset_index()
    .rename(columns={"GENE_NAME": "GENE_NAME_ALL"})
)

annotated_variants = variant_table.merge(
    primary_map[["SNP_ID", "GENE_NAME", "MAPPING_SOURCE"]],
    on="SNP_ID",
    how="left"
)

annotated_variants = annotated_variants.merge(
    gene_list_per_snp,
    on="SNP_ID",
    how="left"
)

annotated_variants["MAPPING_SOURCE"] = annotated_variants["MAPPING_SOURCE"].fillna("UNMAPPED")

annotated_variants = annotated_variants[[
    "SNP_ID",
    "CHR",
    "BP",
    "A1",
    "A2",
    "CHR_HGVS",
    "GENE_NAME_DIRECT",
    "RSID_EXTRACTED",
    "GENE_NAME",
    "GENE_NAME_ALL",
    "MAPPING_SOURCE"
]]

annotated_variants.to_csv(annotated_variants_file, index=False)
print("\nSaved", annotated_variants_file)
print(annotated_variants.head())

print("\nMapping source counts:")
print(annotated_variants["MAPPING_SOURCE"].value_counts(dropna=False))


# ============================================================
# 9. EXPORT ONLY MAPPED SNPs FROM PLINK
# ============================================================

mapped_snp_ids = mapped_snp_to_gene["SNP_ID"].drop_duplicates().astype(str).tolist()

with open(mapped_snp_list_file, "w") as f:
    for snp in mapped_snp_ids:
        f.write(snp + "\n")

print("\nSaved", mapped_snp_list_file)
print("Mapped SNP count sent to PLINK:", len(mapped_snp_ids))

run_plink_extract_and_recode(
    plink_prefix=plink_prefix,
    extract_file=mapped_snp_list_file,
    out_prefix=plink_mapped_out_prefix,
    plink_exe=plink_exe
)

mapped_raw_file = plink_mapped_out_prefix + ".raw"


# ============================================================
# 10. BUILD PATIENT x GENE MATRIX DIRECTLY FROM PLINK .RAW
# ============================================================

print("\nBuilding patient x gene matrix directly from mapped additive genotype file...")
print("Mapped raw file:", mapped_raw_file)

if os.path.exists(mapped_raw_file):
    print("Mapped raw file size (MB):", round(os.path.getsize(mapped_raw_file) / (1024 * 1024), 2))
else:
    raise FileNotFoundError(f"Mapped raw file not found: {mapped_raw_file}")

# Build SNP -> genes lookup
snp_to_genes = (
    mapped_snp_to_gene.groupby("SNP_ID")["GENE_NAME"]
    .apply(lambda x: sorted(set(str(g).upper() for g in x)))
    .to_dict()
)

all_genes = sorted(set(mapped_snp_to_gene["GENE_NAME"].astype(str).str.upper()))
gene_to_idx = {g: i for i, g in enumerate(all_genes)}

print("Unique mapped genes:", len(all_genes))

patient_ids = []
patient_gene_rows = []

with open(mapped_raw_file, "r", encoding="utf-8", errors="ignore") as f:
    header = f.readline().strip().split()

    if len(header) == 0:
        raise ValueError("Mapped .raw file appears empty.")

    id_cols = ["FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE"]

    # Find genotype columns and map each raw column index -> list of genes
    genotype_col_info = []
    matched_cols = 0

    for col_idx, col_name in enumerate(header):
        if col_name in id_cols:
            continue

        snp_id = normalize_raw_col_to_snp_id(col_name, set(mapped_snp_ids))
        if snp_id is None:
            continue

        genes_for_snp = snp_to_genes.get(snp_id, [])
        if len(genes_for_snp) == 0:
            continue

        genotype_col_info.append((col_idx, genes_for_snp))
        matched_cols += 1

    print("Matched genotype columns back to SNP IDs:", matched_cols)

    iid_index = header.index("IID")

    for line_num, line in enumerate(f, start=1):
        parts = line.strip().split()
        if len(parts) != len(header):
            print(f"Warning: line {line_num} has {len(parts)} fields, expected {len(header)}. Skipping.")
            continue

        patient_id = str(parts[iid_index])
        patient_ids.append(patient_id)

        gene_vec = np.zeros(len(all_genes), dtype=np.uint8)

        for col_idx, genes_for_snp in genotype_col_info:
            val = parts[col_idx]

            # PLINK .raw may contain NA
            if val == "NA":
                continue

            try:
                gt = float(val)
            except Exception:
                continue

            if gt > 0:
                for gene in genes_for_snp:
                    gene_vec[gene_to_idx[gene]] = 1

        patient_gene_rows.append(gene_vec)

        if line_num % 100 == 0:
            print(f"Processed {line_num} patients...")

if len(patient_gene_rows) == 0:
    raise ValueError("No patient rows were processed from the mapped .raw file.")

gene_patient_matrix = pd.DataFrame(
    np.vstack(patient_gene_rows),
    index=patient_ids,
    columns=all_genes
)
gene_patient_matrix.index.name = "Patient_ID"

gene_patient_matrix.to_csv(patient_by_gene_file)
print("\nSaved", patient_by_gene_file)
print("Patient x gene matrix shape:", gene_patient_matrix.shape)
print(gene_patient_matrix.iloc[:5, :10])


# ============================================================
# 12. QUICK SUMMARY
# ============================================================

print("\n================ QUICK SUMMARY ================")
print("NeuroX patients:", fam_df.shape[0])
print("Total NeuroX markers in BIM:", bim_df.shape[0])
print("Mapped SNP-gene rows:", mapped_snp_to_gene.shape[0])
print("Mapped unique SNPs:", mapped_snp_to_gene["SNP_ID"].nunique())
print("Mapped genes:", gene_patient_matrix.shape[1])

print("\nTop mapping sources:")
print(annotated_variants["MAPPING_SOURCE"].value_counts().head(10))

print("\nFirst genes in patient x gene matrix:")
print(list(gene_patient_matrix.columns[:20]))

print("\nPipeline complete.")