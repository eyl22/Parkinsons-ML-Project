import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from tqdm import tqdm

from alphagenome.data import genome
from alphagenome.models import dna_client
from alphagenome.models import variant_scorers

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# MACHINE-SPECIFIC SETTINGS FOR THIS PROJECT
# ============================================================

PROJECT_DIR = Path(r"D:\My code in VS\Parkinsons-ML-Project")
GENOTYPE_FILE = PROJECT_DIR / "parkinsons_subtypes_with_snps.csv"
SUBTYPE_FILE = PROJECT_DIR / "step3_patient_subtypes.csv"

# NEW: use the lifted hg38 files
VARIANT_TABLE_FILE = PROJECT_DIR / "hg38_liftover_outputs" / "variant_table_for_annotation_hg38.csv"
VARIANT_MAPPING_FILE = PROJECT_DIR / "hg38_liftover_outputs" / "variant_table_for_annotation_hg19_to_hg38_mapping.csv"

# Keep original project annotation file for gene/effect/impact/RSID/CADD info
ANNOTATED_VARIANTS_FILE = PROJECT_DIR / "annotated_variants.csv"

OUT_DIR = PROJECT_DIR / "step6_alphagenome_outputs_hg38"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GENOME_BUILD = "hg38 / GRCh38 for AlphaGenome scoring (mapped from original hg19 SNP IDs)"

TOP_VARIANTS_PER_SUBTYPE = 10
ALPHAGENOME_INTERVAL_WIDTH = 131_072
FDR_THRESHOLD = 0.10

# Keep the same env var names you already have.
API_KEY_ENV_PRIORITY = ["ALPHA_GENOME_API_KEY", "ALPHAGENOME_API_KEY"]

# Modalities you wanted:
# gene expression, splicing, chromatin accessibility, histone marks, TF binding
SCORER_KEYS = [
    "RNA_SEQ",
    "SPLICE_SITES",
    "SPLICE_SITE_USAGE",
    "SPLICE_JUNCTIONS",
    "ATAC",
    "DNASE",
    "CHIP_HISTONE",
    "CHIP_TF",
]

# ============================================================
# HELPERS
# ============================================================

def get_api_key() -> str:
    for env_name in API_KEY_ENV_PRIORITY:
        value = os.environ.get(env_name)
        if value:
            return value
    raise RuntimeError(
        "No AlphaGenome API key found. Expected one of these environment "
        f"variables: {API_KEY_ENV_PRIORITY}"
    )


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranks = np.arange(1, n + 1, dtype=float)
    ranked = pvals[order] * n / ranks
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def carrier_rate(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.nan
    return float((x > 0).mean())


def safe_mwu(x_in: np.ndarray, x_out: np.ndarray) -> float:
    x_in = np.asarray(x_in, dtype=float)
    x_out = np.asarray(x_out, dtype=float)

    if x_in.size == 0 or x_out.size == 0:
        return 1.0

    if np.all(x_in == x_in[0]) and np.all(x_out == x_out[0]) and x_in[0] == x_out[0]:
        return 1.0

    try:
        return float(mannwhitneyu(x_in, x_out, alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def centered_interval_around_variant(chrom: str, pos_1based: int, width: int) -> genome.Interval:
    """
    AlphaGenome Interval uses 0-based start/end.
    AlphaGenome Variant uses 1-based position.
    """
    variant_start_0based = pos_1based - 1
    start = max(0, variant_start_0based - (width // 2))
    end = start + width
    return genome.Interval(chromosome=chrom, start=int(start), end=int(end))


def valid_dna_bases(s: str) -> bool:
    if pd.isna(s):
        return False
    return set(str(s)).issubset(set("ACGTN"))


def load_inputs():
    print("Loading input files...")
    genotypes = pd.read_csv(GENOTYPE_FILE)
    subtypes = pd.read_csv(SUBTYPE_FILE)
    variant_table_hg38 = pd.read_csv(VARIANT_TABLE_FILE)
    variant_mapping = pd.read_csv(VARIANT_MAPPING_FILE)
    annotated = pd.read_csv(ANNOTATED_VARIANTS_FILE)

    if "Patient_ID" not in genotypes.columns:
        raise ValueError("GENOTYPE_FILE must contain Patient_ID.")
    if "Patient_ID" not in subtypes.columns or "Subtype" not in subtypes.columns:
        raise ValueError("SUBTYPE_FILE must contain Patient_ID and Subtype.")

    required_variant_cols = {"VAR_ID", "CHROM", "POS", "REF", "ALT", "HGVS_ID"}
    missing_variant = required_variant_cols - set(variant_table_hg38.columns)
    if missing_variant:
        raise ValueError(f"VARIANT_TABLE_FILE is missing required columns: {missing_variant}")

    required_mapping_cols = {
        "HG19_VAR_ID", "HG19_CHROM", "HG19_POS", "HG19_REF", "HG19_ALT", "HG19_HGVS_ID",
        "HG38_VAR_ID", "HG38_CHROM", "HG38_POS", "HG38_REF", "HG38_ALT", "HG38_HGVS_ID"
    }
    missing_mapping = required_mapping_cols - set(variant_mapping.columns)
    if missing_mapping:
        raise ValueError(f"VARIANT_MAPPING_FILE is missing required columns: {missing_mapping}")

    # Drop any Subtype column in the SNP matrix and re-merge from the clean subtype file.
    geno = genotypes.drop(columns=[c for c in ["Subtype"] if c in genotypes.columns]).copy()
    df = subtypes.merge(geno, on="Patient_ID", how="inner")

    raw_snp_cols = [c for c in df.columns if c not in {"Patient_ID", "Subtype"}]

        # -------------------------
    # Build hg38-ready variant metadata
    # -------------------------
    variant_table_hg38 = variant_table_hg38[["VAR_ID", "CHROM", "POS", "REF", "ALT", "HGVS_ID"]].copy()
    variant_table_hg38["POS"] = pd.to_numeric(variant_table_hg38["POS"], errors="coerce")
    variant_table_hg38 = variant_table_hg38.dropna(subset=["POS"]).copy()
    variant_table_hg38["POS"] = variant_table_hg38["POS"].astype(int)
    variant_table_hg38["REF"] = variant_table_hg38["REF"].astype(str).str.upper()
    variant_table_hg38["ALT"] = variant_table_hg38["ALT"].astype(str).str.upper()
    variant_table_hg38["CHROM"] = variant_table_hg38["CHROM"].astype(str)
    variant_table_hg38 = variant_table_hg38.drop_duplicates(subset=["VAR_ID"]).copy()
    variant_table_hg38 = variant_table_hg38.rename(columns={"VAR_ID": "VAR_ID_HG38"})

    variant_mapping = variant_mapping.copy()
    variant_mapping["HG38_POS"] = pd.to_numeric(variant_mapping["HG38_POS"], errors="coerce")
    variant_mapping = variant_mapping.dropna(
        subset=["HG19_VAR_ID", "HG38_VAR_ID", "HG38_POS", "HG38_CHROM", "HG38_REF", "HG38_ALT", "HG38_HGVS_ID"]
    ).copy()
    variant_mapping["HG38_POS"] = variant_mapping["HG38_POS"].astype(int)
    variant_mapping["HG19_VAR_ID"] = variant_mapping["HG19_VAR_ID"].astype(str)
    variant_mapping["HG38_VAR_ID"] = variant_mapping["HG38_VAR_ID"].astype(str)
    variant_mapping["HG38_CHROM"] = variant_mapping["HG38_CHROM"].astype(str)
    variant_mapping["HG38_REF"] = variant_mapping["HG38_REF"].astype(str).str.upper()
    variant_mapping["HG38_ALT"] = variant_mapping["HG38_ALT"].astype(str).str.upper()

    # Merge mapping with lifted hg38 table
    # IMPORTANT: mapping file uses HG38_VAR_ID, lifted table uses VAR_ID_HG38
    variant_meta = variant_mapping.merge(
        variant_table_hg38,
        left_on="HG38_VAR_ID",
        right_on="VAR_ID_HG38",
        how="left"
    )

    # Prefer exact values from lifted hg38 table if present; otherwise use mapping-file values
    variant_meta["CHROM"] = variant_meta["CHROM"].fillna(variant_meta["HG38_CHROM"])
    variant_meta["POS"] = variant_meta["POS"].fillna(variant_meta["HG38_POS"])
    variant_meta["REF"] = variant_meta["REF"].fillna(variant_meta["HG38_REF"])
    variant_meta["ALT"] = variant_meta["ALT"].fillna(variant_meta["HG38_ALT"])
    variant_meta["HGVS_ID"] = variant_meta["HGVS_ID"].fillna(variant_meta["HG38_HGVS_ID"])

    variant_meta["POS"] = pd.to_numeric(variant_meta["POS"], errors="coerce")
    variant_meta = variant_meta.dropna(subset=["POS"]).copy()
    variant_meta["POS"] = variant_meta["POS"].astype(int)

    variant_meta = variant_meta.rename(columns={"HG19_VAR_ID": "VAR_ID_HG19"})

    # Keep only the fields needed downstream
    variant_meta = variant_meta[
        ["VAR_ID_HG19", "VAR_ID_HG38", "CHROM", "POS", "REF", "ALT", "HGVS_ID"]
    ].drop_duplicates(subset=["VAR_ID_HG19"]).copy()

    # Keep only clean single-ALT A/C/G/T/N variants that AlphaGenome can score directly
    variant_meta = variant_meta[
        variant_meta["REF"].map(valid_dna_bases) &
        variant_meta["ALT"].map(valid_dna_bases)
    ].copy()

    # Add original project annotations using hg19 VAR_ID
    annot_keep_cols = [c for c in ["VAR_ID", "GENE_NAME", "EFFECT", "IMPACT", "RSID", "CADD_PHRED"] if c in annotated.columns]
    annotated_dedup = annotated[annot_keep_cols].drop_duplicates(subset=["VAR_ID"]).copy()
    annotated_dedup = annotated_dedup.rename(columns={"VAR_ID": "VAR_ID_HG19"})

    variant_meta = variant_meta.merge(
        annotated_dedup,
        on="VAR_ID_HG19",
        how="left",
    )

    supported_var_ids_hg19 = set(variant_meta["VAR_ID_HG19"])
    supported_snp_cols = [c for c in raw_snp_cols if c in supported_var_ids_hg19]
    excluded_snp_cols = [c for c in raw_snp_cols if c not in supported_var_ids_hg19]

    excluded_path = OUT_DIR / "step6_excluded_snp_columns_not_supported_by_alphagenome.csv"
    pd.DataFrame({"excluded_snp_column": excluded_snp_cols}).to_csv(excluded_path, index=False)

    if not supported_snp_cols:
        raise ValueError("No supported SNP columns remain after hg38 mapping + annotation filtering.")

    print(f"Patients: {df.shape[0]}")
    print(f"Raw SNP columns: {len(raw_snp_cols)}")
    print(f"Supported SNP columns kept: {len(supported_snp_cols)}")
    print(f"Excluded SNP columns: {len(excluded_snp_cols)}")
    print(f"Subtypes found: {sorted(df['Subtype'].dropna().unique().tolist())}")
    print(f"Genome build: {GENOME_BUILD}")
    print(f"Excluded SNP list saved to: {excluded_path}")

    return df[["Patient_ID", "Subtype"] + supported_snp_cols], supported_snp_cols, variant_meta


def compute_subtype_associations(df: pd.DataFrame, snp_cols: list[str]) -> pd.DataFrame:
    print("\nComputing one-vs-rest subtype association stats for all supported SNPs...")
    subtype_values = sorted(df["Subtype"].dropna().unique().tolist())
    results = []

    X = df[snp_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = df["Subtype"].to_numpy()

    for subtype in subtype_values:
        in_mask = y == subtype
        out_mask = y != subtype

        X_in = X.loc[in_mask]
        X_out = X.loc[out_mask]

        pvals = []
        rows = []

        for snp in tqdm(snp_cols, desc=f"Subtype {subtype}", leave=False):
            x_in = X_in[snp].to_numpy(dtype=float)
            x_out = X_out[snp].to_numpy(dtype=float)

            mean_in = float(np.mean(x_in))
            mean_out = float(np.mean(x_out))
            delta_mean = mean_in - mean_out

            carrier_in = carrier_rate(x_in)
            carrier_out = carrier_rate(x_out)
            carrier_diff = carrier_in - carrier_out

            pval = safe_mwu(x_in, x_out)

            rows.append(
                {
                    "Subtype": subtype,
                    "VAR_ID": snp,  # original hg19-style SNP column from genotype matrix
                    "n_in": int(in_mask.sum()),
                    "n_out": int(out_mask.sum()),
                    "mean_dosage_in": mean_in,
                    "mean_dosage_out": mean_out,
                    "delta_mean_dosage": delta_mean,
                    "carrier_rate_in": carrier_in,
                    "carrier_rate_out": carrier_out,
                    "carrier_rate_diff": carrier_diff,
                    "p_value": pval,
                }
            )
            pvals.append(pval)

        subtype_df = pd.DataFrame(rows)
        subtype_df["fdr_bh"] = bh_fdr(np.asarray(pvals, dtype=float))
        subtype_df["direction"] = np.where(
            subtype_df["delta_mean_dosage"] > 0,
            "enriched_in_subtype",
            np.where(subtype_df["delta_mean_dosage"] < 0, "depleted_in_subtype", "neutral"),
        )
        subtype_df["ranking_score"] = (
            subtype_df["delta_mean_dosage"].clip(lower=0.0) *
            (-np.log10(subtype_df["fdr_bh"].clip(lower=1e-300)))
        )

        results.append(subtype_df)

    assoc = pd.concat(results, axis=0, ignore_index=True)
    assoc.to_csv(OUT_DIR / "step6_subtype_snp_association_full.csv", index=False)
    print(f"Saved full subtype-SNP association table to: {OUT_DIR / 'step6_subtype_snp_association_full.csv'}")
    return assoc


def select_top_variants(assoc: pd.DataFrame, variant_meta: pd.DataFrame) -> pd.DataFrame:
    print("\nSelecting top subtype-enriched variants...")
    selected = []

    for subtype, sub in assoc.groupby("Subtype", sort=True):
        sub = sub.copy()

        preferred = sub[
            (sub["direction"] == "enriched_in_subtype") &
            (sub["fdr_bh"] <= FDR_THRESHOLD)
        ].sort_values(
            by=["fdr_bh", "delta_mean_dosage", "carrier_rate_diff"],
            ascending=[True, False, False]
        )

        if preferred.shape[0] < TOP_VARIANTS_PER_SUBTYPE:
            fallback = sub[sub["direction"] == "enriched_in_subtype"].sort_values(
                by=["ranking_score", "delta_mean_dosage", "carrier_rate_diff"],
                ascending=[False, False, False]
            )
            chosen = (
                pd.concat([preferred, fallback], axis=0, ignore_index=True)
                .drop_duplicates(subset=["VAR_ID"])
                .head(TOP_VARIANTS_PER_SUBTYPE)
            )
        else:
            chosen = preferred.head(TOP_VARIANTS_PER_SUBTYPE)

        chosen["selection_reason"] = np.where(
            chosen["fdr_bh"] <= FDR_THRESHOLD,
            f"top_enriched_fdr<={FDR_THRESHOLD}",
            "fallback_top_positive_effect"
        )
        selected.append(chosen)

    top_df = pd.concat(selected, axis=0, ignore_index=True)

    # Merge genotype hg19 SNP IDs to lifted hg38 coordinates/alleles for AlphaGenome
    top_df = top_df.merge(
        variant_meta,
        left_on="VAR_ID",
        right_on="VAR_ID_HG19",
        how="left"
    )

    top_df = top_df.sort_values(
        by=["Subtype", "selection_reason", "fdr_bh", "delta_mean_dosage", "carrier_rate_diff"],
        ascending=[True, True, True, False, False]
    ).reset_index(drop=True)

    top_path = OUT_DIR / "step6_top_variants_for_alphagenome.csv"
    top_df.to_csv(top_path, index=False)
    print(f"Saved top variants for AlphaGenome to: {top_path}")
    return top_df


def build_model():
    api_key = get_api_key()
    print("\nCreating AlphaGenome client...")
    return dna_client.create(api_key)


def get_requested_scorers():
    scorer_dict = variant_scorers.RECOMMENDED_VARIANT_SCORERS
    missing = [k for k in SCORER_KEYS if k not in scorer_dict]
    if missing:
        raise ValueError(
            "These scorer keys were not found in alphagenome.models.variant_scorers. "
            f"Missing keys: {missing}"
        )
    return [scorer_dict[k] for k in SCORER_KEYS]


def top_abs_row(df: pd.DataFrame, score_col: str = "raw_score"):
    if df is None or df.empty or score_col not in df.columns:
        return None
    tmp = df.copy()
    tmp[score_col] = pd.to_numeric(tmp[score_col], errors="coerce")
    tmp = tmp.dropna(subset=[score_col])
    if tmp.empty:
        return None
    return tmp.loc[tmp[score_col].abs().idxmax()]


def summarize_single_variant_scores(tidy: pd.DataFrame) -> dict:
    tidy = tidy.copy()
    if tidy.empty:
        return {}

    if "raw_score" in tidy.columns:
        tidy["raw_score"] = pd.to_numeric(tidy["raw_score"], errors="coerce")
    if "quantile_score" in tidy.columns:
        tidy["quantile_score"] = pd.to_numeric(tidy["quantile_score"], errors="coerce")

    expression_df = tidy[tidy["output_type"].isin(["RNA_SEQ", "CAGE", "PROCAP"])].copy()
    splicing_df = tidy[tidy["output_type"].isin(["SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS"])].copy()
    accessibility_df = tidy[tidy["output_type"].isin(["ATAC", "DNASE"])].copy()
    histone_df = tidy[tidy["output_type"].isin(["CHIP_HISTONE"])].copy()
    tf_df = tidy[tidy["output_type"].isin(["CHIP_TF"])].copy()

    expr_top = top_abs_row(expression_df)
    splice_top = top_abs_row(splicing_df)
    access_top = top_abs_row(accessibility_df)
    histone_top = top_abs_row(histone_df)
    tf_top = top_abs_row(tf_df)

    def pick(row, col):
        if row is None:
            return np.nan
        return row[col] if col in row.index else np.nan

    return {
        "best_expression_score": pick(expr_top, "raw_score"),
        "best_splicing_score": pick(splice_top, "raw_score"),
        "best_accessibility_score": pick(access_top, "raw_score"),
        "best_histone_score": pick(histone_top, "raw_score"),
        "best_tf_binding_score": pick(tf_top, "raw_score"),
        "top_expression_gene": pick(expr_top, "gene_name"),
        "top_splicing_gene": pick(splice_top, "gene_name"),
        "top_accessibility_track": pick(access_top, "track_name"),
        "top_histone_track": pick(histone_top, "track_name"),
        "top_tf_track": pick(tf_top, "track_name"),
        "top_expression_track": pick(expr_top, "track_name"),
        "top_splicing_track": pick(splice_top, "track_name"),
    }


def score_variants_with_alphagenome(top_df: pd.DataFrame):
    print("\nRunning AlphaGenome on selected variants...")
    model = build_model()
    scorers = get_requested_scorers()

    all_tidy_scores = []
    variant_level_summary_rows = []

    for row in tqdm(top_df.itertuples(index=False), total=len(top_df), desc="AlphaGenome variants"):
        # Original genotype-matrix SNP ID
        var_id_hg19 = str(row.VAR_ID)

        # Lifted hg38 variant info for AlphaGenome scoring
        var_id_hg38 = str(getattr(row, "VAR_ID_HG38", np.nan))
        chrom = str(row.CHROM)
        pos = int(row.POS)
        ref = str(row.REF)
        alt = str(row.ALT)

        variant = genome.Variant(
            chromosome=chrom,
            position=pos,
            reference_bases=ref,
            alternate_bases=alt,
        )
        interval = centered_interval_around_variant(
            chrom=chrom,
            pos_1based=pos,
            width=ALPHAGENOME_INTERVAL_WIDTH,
        )

        try:
            score_objects = model.score_variant(
                interval=interval,
                variant=variant,
                variant_scorers=scorers,
            )
            tidy = variant_scorers.tidy_scores(score_objects)

            if tidy is None or len(tidy) == 0:
                tidy = pd.DataFrame()

            if not tidy.empty:
                tidy["Subtype"] = row.Subtype
                tidy["VAR_ID_HG19"] = var_id_hg19
                tidy["VAR_ID_HG38"] = var_id_hg38
                tidy["gene_name_project"] = getattr(row, "GENE_NAME", np.nan)
                tidy["effect_project"] = getattr(row, "EFFECT", np.nan)
                tidy["impact_project"] = getattr(row, "IMPACT", np.nan)
                tidy["rsid_project"] = getattr(row, "RSID", np.nan)
                tidy["cadd_phred_project"] = getattr(row, "CADD_PHRED", np.nan)
                tidy["delta_mean_dosage"] = row.delta_mean_dosage
                tidy["carrier_rate_diff"] = row.carrier_rate_diff
                tidy["fdr_bh_project"] = row.fdr_bh
                tidy["selection_reason"] = row.selection_reason
                all_tidy_scores.append(tidy)
                summary_row = summarize_single_variant_scores(tidy)
            else:
                summary_row = {
                    "best_expression_score": np.nan,
                    "best_splicing_score": np.nan,
                    "best_accessibility_score": np.nan,
                    "best_histone_score": np.nan,
                    "best_tf_binding_score": np.nan,
                    "top_expression_gene": np.nan,
                    "top_splicing_gene": np.nan,
                    "top_accessibility_track": np.nan,
                    "top_histone_track": np.nan,
                    "top_tf_track": np.nan,
                    "top_expression_track": np.nan,
                    "top_splicing_track": np.nan,
                }

            summary_row.update(
                {
                    "Subtype": row.Subtype,
                    "VAR_ID_HG19": var_id_hg19,
                    "VAR_ID_HG38": var_id_hg38,
                    "CHROM": chrom,
                    "POS": pos,
                    "REF": ref,
                    "ALT": alt,
                    "HGVS_ID": getattr(row, "HGVS_ID", np.nan),
                    "GENE_NAME": getattr(row, "GENE_NAME", np.nan),
                    "EFFECT": getattr(row, "EFFECT", np.nan),
                    "IMPACT": getattr(row, "IMPACT", np.nan),
                    "RSID": getattr(row, "RSID", np.nan),
                    "CADD_PHRED": getattr(row, "CADD_PHRED", np.nan),
                    "delta_mean_dosage": row.delta_mean_dosage,
                    "carrier_rate_diff": row.carrier_rate_diff,
                    "p_value": row.p_value,
                    "fdr_bh": row.fdr_bh,
                    "selection_reason": row.selection_reason,
                    "alphagenome_interval": f"{interval.chromosome}:{interval.start}-{interval.end}",
                }
            )
            variant_level_summary_rows.append(summary_row)

        except Exception as e:
            variant_level_summary_rows.append(
                {
                    "Subtype": row.Subtype,
                    "VAR_ID_HG19": var_id_hg19,
                    "VAR_ID_HG38": var_id_hg38,
                    "CHROM": chrom,
                    "POS": pos,
                    "REF": ref,
                    "ALT": alt,
                    "HGVS_ID": getattr(row, "HGVS_ID", np.nan),
                    "GENE_NAME": getattr(row, "GENE_NAME", np.nan),
                    "EFFECT": getattr(row, "EFFECT", np.nan),
                    "IMPACT": getattr(row, "IMPACT", np.nan),
                    "RSID": getattr(row, "RSID", np.nan),
                    "CADD_PHRED": getattr(row, "CADD_PHRED", np.nan),
                    "delta_mean_dosage": row.delta_mean_dosage,
                    "carrier_rate_diff": row.carrier_rate_diff,
                    "p_value": row.p_value,
                    "fdr_bh": row.fdr_bh,
                    "selection_reason": row.selection_reason,
                    "alphagenome_interval": f"{interval.chromosome}:{interval.start}-{interval.end}",
                    "alphagenome_error": str(e),
                }
            )

    full_scores = pd.concat(all_tidy_scores, axis=0, ignore_index=True) if all_tidy_scores else pd.DataFrame()
    variant_summary = pd.DataFrame(variant_level_summary_rows)

    full_scores_path = OUT_DIR / "step6_alphagenome_full_tidy_scores.csv"
    summary_path = OUT_DIR / "step6_alphagenome_variant_summary.csv"

    if not full_scores.empty:
        full_scores.to_csv(full_scores_path, index=False)
        print(f"Saved full AlphaGenome tidy scores to: {full_scores_path}")
    else:
        print("No full tidy score rows were returned by AlphaGenome.")

    variant_summary.to_csv(summary_path, index=False)
    print(f"Saved per-variant AlphaGenome summary to: {summary_path}")

    return full_scores, variant_summary


def build_subtype_mechanism_summary(variant_summary: pd.DataFrame) -> pd.DataFrame:
    print("\nBuilding subtype-level mechanism summary...")
    rows = []

    modality_cols = [
        "best_expression_score",
        "best_splicing_score",
        "best_accessibility_score",
        "best_histone_score",
        "best_tf_binding_score",
    ]

    for subtype, sub in variant_summary.groupby("Subtype", sort=True):
        row = {"Subtype": subtype, "n_variants_scored": int(sub.shape[0])}
        for col in modality_cols:
            vals = pd.to_numeric(sub[col], errors="coerce") if col in sub.columns else pd.Series(dtype=float)
            vals = vals.dropna()
            row[f"{col}_mean_abs"] = float(vals.abs().mean()) if len(vals) else np.nan
            row[f"{col}_max_abs"] = float(vals.abs().max()) if len(vals) else np.nan

        mean_abs_map = {
            "expression": row.get("best_expression_score_mean_abs", np.nan),
            "splicing": row.get("best_splicing_score_mean_abs", np.nan),
            "accessibility": row.get("best_accessibility_score_mean_abs", np.nan),
            "histone": row.get("best_histone_score_mean_abs", np.nan),
            "tf_binding": row.get("best_tf_binding_score_mean_abs", np.nan),
        }
        valid_items = {k: v for k, v in mean_abs_map.items() if pd.notna(v)}
        row["dominant_mechanism_by_mean_abs_score"] = (
            max(valid_items, key=valid_items.get) if valid_items else np.nan
        )
        rows.append(row)

    subtype_summary = pd.DataFrame(rows)
    out_path = OUT_DIR / "step6_alphagenome_subtype_mechanism_summary.csv"
    subtype_summary.to_csv(out_path, index=False)
    print(f"Saved subtype mechanism summary to: {out_path}")
    return subtype_summary


def build_project_ready_shortlist(variant_summary: pd.DataFrame) -> pd.DataFrame:
    print("\nBuilding project-ready shortlist table...")
    if variant_summary.empty:
        shortlist = pd.DataFrame()
    else:
        tmp = variant_summary.copy()
        score_cols = [
            c for c in [
                "best_expression_score",
                "best_splicing_score",
                "best_accessibility_score",
                "best_histone_score",
                "best_tf_binding_score",
            ] if c in tmp.columns
        ]
        for c in score_cols:
            tmp[c] = pd.to_numeric(tmp[c], errors="coerce")

        if score_cols:
            tmp["mechanistic_strength"] = tmp[score_cols].abs().max(axis=1)
        else:
            tmp["mechanistic_strength"] = np.nan

        shortlist = (
            tmp.sort_values(
                by=["Subtype", "mechanistic_strength", "fdr_bh", "delta_mean_dosage"],
                ascending=[True, False, True, False]
            )
            .groupby("Subtype", as_index=False, sort=True)
            .head(5)
            .reset_index(drop=True)
        )

    out_path = OUT_DIR / "step6_alphagenome_project_shortlist.csv"
    shortlist.to_csv(out_path, index=False)
    print(f"Saved project shortlist to: {out_path}")
    return shortlist


def main():
    print("=" * 70)
    print("STEP 6: ALPHAGENOME MECHANISTIC SCORING OF TOP SUBTYPE VARIANTS")
    print("=" * 70)

    df, snp_cols, variant_meta = load_inputs()
    assoc = compute_subtype_associations(df, snp_cols)
    top_df = select_top_variants(assoc, variant_meta)
    _, variant_summary = score_variants_with_alphagenome(top_df)
    build_subtype_mechanism_summary(variant_summary)
    build_project_ready_shortlist(variant_summary)

    print("\nDone.")
    print(f"Output directory: {OUT_DIR}")


if __name__ == "__main__":
    main()