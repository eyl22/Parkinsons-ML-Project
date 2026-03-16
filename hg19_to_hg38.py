# ============================================================
# LIFTOVER variant_table_for_annotation.csv FROM hg19 -> hg38
# USING PICARD
#
# FIXED VERSION:
# - keeps original chr prefixes
# - writes all hg38 outputs to a separate folder
# - keeps final hg38 CSV with same column labels:
#   VAR_ID, CHROM, POS, REF, ALT, HGVS_ID
# ============================================================

import shutil
import subprocess
from pathlib import Path

import pandas as pd

# -----------------------------
# 1. USER SETTINGS
# -----------------------------
INPUT_CSV = "variant_table_for_annotation.csv"

TOOL = "picard"
CHAIN_FILE = r"hg19ToHg38.over.chain.gz"
HG38_FASTA = r"Homo_sapiens_assembly38.fasta"
PICARD_JAR = r"picard.jar"

# Separate output folder so nothing conflicts
OUT_DIR = Path("hg38_liftover_outputs")
OUT_DIR.mkdir(exist_ok=True)

# -----------------------------
# 2. FILE PATHS
# -----------------------------
input_csv = Path(INPUT_CSV)
chain_file = Path(CHAIN_FILE)
hg38_fasta = Path(HG38_FASTA)
picard_jar = Path(PICARD_JAR)

if not input_csv.exists():
    raise FileNotFoundError(f"Input CSV not found: {input_csv}")
if not chain_file.exists():
    raise FileNotFoundError(f"Chain file not found: {chain_file}")
if not hg38_fasta.exists():
    raise FileNotFoundError(f"HG38 FASTA not found: {hg38_fasta}")
if not picard_jar.exists():
    raise FileNotFoundError(f"Picard jar not found: {picard_jar}")

base_name = input_csv.stem

vcf_hg19 = OUT_DIR / f"{base_name}_hg19.vcf"
vcf_hg38 = OUT_DIR / f"{base_name}_hg38.vcf"
reject_vcf = OUT_DIR / f"{base_name}_hg38_rejected.vcf"

final_hg38_csv = OUT_DIR / f"{base_name}_hg38.csv"
mapping_csv = OUT_DIR / f"{base_name}_hg19_to_hg38_mapping.csv"
failed_csv = OUT_DIR / f"{base_name}_hg38_failed_variants.csv"
input_copy_csv = OUT_DIR / f"{base_name}_hg19_input_copy.csv"

# Remove old outputs so reruns are clean
for p in [vcf_hg19, vcf_hg38, reject_vcf, final_hg38_csv, mapping_csv, failed_csv, input_copy_csv]:
    if p.exists():
        p.unlink()

# Save a copy of the original input inside the new folder
shutil.copy2(input_csv, input_copy_csv)

# -----------------------------
# 3. LOAD + VALIDATE INPUT CSV
# -----------------------------
df = pd.read_csv(input_csv)

required_cols = ["VAR_ID", "CHROM", "POS", "REF", "ALT", "HGVS_ID"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df[required_cols].copy()

# IMPORTANT: keep chr prefixes exactly as they are
df["CHROM"] = df["CHROM"].astype(str).str.strip()
df["POS"] = pd.to_numeric(df["POS"], errors="raise").astype(int)
df["REF"] = df["REF"].astype(str).str.upper().str.strip()
df["ALT"] = df["ALT"].astype(str).str.upper().str.strip()

# Optional safety check: this script expects SNVs
non_snv = (df["REF"].str.len() != 1) | (df["ALT"].str.len() != 1)
if non_snv.any():
    raise ValueError(
        "This script currently expects SNVs only. "
        "Found variants where REF or ALT is not length 1."
    )

if df["VAR_ID"].duplicated().any():
    dupes = df.loc[df["VAR_ID"].duplicated(), "VAR_ID"].tolist()[:10]
    raise ValueError(f"Duplicate VAR_ID values found, for example: {dupes}")

# Preserve original hg19 fields for later mapping
hg19_df = df.copy().rename(columns={
    "VAR_ID": "HG19_VAR_ID",
    "CHROM": "HG19_CHROM",
    "POS": "HG19_POS",
    "REF": "HG19_REF",
    "ALT": "HG19_ALT",
    "HGVS_ID": "HG19_HGVS_ID"
})

# -----------------------------
# 4. WRITE MINIMAL HG19 VCF
# -----------------------------
with open(vcf_hg19, "w", newline="") as f:
    f.write("##fileformat=VCFv4.2\n")
    f.write("##source=variant_table_for_annotation_csv\n")
    f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")

    for _, row in df.iterrows():
        f.write(
            f"{row['CHROM']}\t{row['POS']}\t{row['VAR_ID']}\t"
            f"{row['REF']}\t{row['ALT']}\t.\tPASS\t.\n"
        )

print(f"HG19 VCF written to: {vcf_hg19}")

# -----------------------------
# 5. RUN PICARD LIFTOVERVCF
# -----------------------------
cmd = [
    "java", "-jar", str(picard_jar), "LiftoverVcf",
    f"I={vcf_hg19}",
    f"O={vcf_hg38}",
    f"CHAIN={chain_file}",
    f"REJECT={reject_vcf}",
    f"R={hg38_fasta}",
    "RECOVER_SWAPPED_REF_ALT=true"
]

print("\nRunning command:")
print(" ".join(cmd))

result = subprocess.run(cmd, capture_output=True, text=True)

print("\nSTDOUT:\n")
print(result.stdout if result.stdout else "[none]")

print("\nSTDERR:\n")
print(result.stderr if result.stderr else "[none]")

if result.returncode != 0:
    raise RuntimeError(f"Picard LiftoverVcf failed with exit code {result.returncode}")

if not vcf_hg38.exists():
    raise FileNotFoundError(f"Liftover output VCF was not created: {vcf_hg38}")

# -----------------------------
# 6. PARSE LIFTED HG38 VCF
# -----------------------------
lifted_rows = []

with open(vcf_hg38, "r") as f:
    for line in f:
        if line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        chrom = parts[0]
        pos = int(parts[1])
        var_id = parts[2]   # original hg19 VAR_ID carried through
        ref = parts[3]
        alt = parts[4]

        lifted_rows.append({
            "HG19_VAR_ID": var_id,
            "CHROM": chrom,
            "POS": pos,
            "REF": ref,
            "ALT": alt
        })

lifted_df = pd.DataFrame(lifted_rows)

if lifted_df.empty:
    raise RuntimeError(
        "No lifted variants were found in the hg38 VCF output. "
        "If this still happens, the next most likely issue is a chain/reference naming mismatch."
    )

# Rebuild final fields with SAME column labels as original
lifted_df["VAR_ID"] = (
    lifted_df["CHROM"].astype(str) + "_" +
    lifted_df["POS"].astype(str) + "_" +
    lifted_df["REF"].astype(str) + "_" +
    lifted_df["ALT"].astype(str)
)

lifted_df["HGVS_ID"] = (
    lifted_df["CHROM"].astype(str) + ":g." +
    lifted_df["POS"].astype(str) +
    lifted_df["REF"].astype(str) + ">" +
    lifted_df["ALT"].astype(str)
)

final_df = lifted_df[["VAR_ID", "CHROM", "POS", "REF", "ALT", "HGVS_ID"]].copy()
final_df.to_csv(final_hg38_csv, index=False)

# -----------------------------
# 7. BUILD HG19 -> HG38 MAPPING FILE
# -----------------------------
mapping_df = hg19_df.merge(
    lifted_df[["HG19_VAR_ID", "VAR_ID", "CHROM", "POS", "REF", "ALT", "HGVS_ID"]],
    on="HG19_VAR_ID",
    how="left"
).rename(columns={
    "VAR_ID": "HG38_VAR_ID",
    "CHROM": "HG38_CHROM",
    "POS": "HG38_POS",
    "REF": "HG38_REF",
    "ALT": "HG38_ALT",
    "HGVS_ID": "HG38_HGVS_ID"
})

mapping_df.to_csv(mapping_csv, index=False)

# -----------------------------
# 8. SAVE FAILED / REJECTED VARIANTS
# -----------------------------
failed_ids = set(hg19_df["HG19_VAR_ID"]) - set(lifted_df["HG19_VAR_ID"])
failed_df = hg19_df[hg19_df["HG19_VAR_ID"].isin(failed_ids)].copy()
failed_df.to_csv(failed_csv, index=False)

# -----------------------------
# 9. SUMMARY
# -----------------------------
print("\n================ LIFTOVER COMPLETE ================")
print(f"Original input copy:      {input_copy_csv}")
print(f"HG19 VCF:                 {vcf_hg19}")
print(f"HG38 VCF:                 {vcf_hg38}")
print(f"Rejected VCF:             {reject_vcf}")
print(f"Final HG38 CSV:           {final_hg38_csv}")
print(f"HG19 -> HG38 mapping CSV: {mapping_csv}")
print(f"Failed variants CSV:      {failed_csv}")
print()
print(f"Total input variants:     {len(hg19_df):,}")
print(f"Lifted to hg38:           {len(final_df):,}")
print(f"Failed / rejected:        {len(failed_df):,}")