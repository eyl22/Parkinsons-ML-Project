
#!/usr/bin/env python3
"""
Preprocess BioFIND Project 108 NeuroX PLINK data into the same
patient-by-gene and patient-by-pathway feature space used by the
user's Project 115 Parkinson's pipeline.

What this script does
---------------------
1. Loads the target gene list from the original Project 115 patient_by_gene_matrix.csv
2. Loads the retained pathway list from the original patient_by_pathway_burden.csv
3. Reads a gene annotation GTF (or downloads a default GENCODE GRCh37 GTF)
4. Builds target-gene genomic intervals (optionally gene +/- window)
5. Maps BioFIND SNPs from the .bim file to target genes by position
6. Uses PLINK 1.9 to extract only mapped SNPs and export additive genotype counts
7. Collapses mapped SNPs to a binary patient-by-gene matrix:
      gene = 1 if the patient has >=1 non-reference allele at any SNP mapped to that gene
      gene = 0 otherwise
8. Rebuilds pathway burdens using the SAME Reactome pathway definitions and
   the SAME normalization logic as the original training pipeline
9. Standardizes BioFIND pathway burdens using training-set means/stds derived
   from the original Project 115 patient_by_gene_matrix.csv

Assumptions
-----------
- Default genome build: GRCh37 / hg19
- Default SNP->gene rule: SNP falls inside gene +/- 10 kb
- PLINK 1.9 is available on PATH (or provided via --plink-exec)
- Missing additive genotypes are treated as 0 when collapsing to binary gene features

Important
---------
This script creates preprocessing outputs only. If you want full external subtype
assignment afterward, you will still need your original subtype labels/model
assignment step.
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_GENCODE_GRCH37_GTF = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
    "release_45/GRCh37_mapping/gencode.v45lift37.annotation.gtf.gz"
)


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_chrom(value) -> str | None:
    """Normalize chromosome codes to strings like 1..22, X, Y, MT."""
    if pd.isna(value):
        return None
    s = str(value).strip()
    if not s:
        return None
    s = s.replace("chr", "").replace("CHR", "").strip()
    mapping = {"23": "X", "24": "Y", "25": "XY", "26": "MT", "M": "MT"}
    s = mapping.get(s, s)
    if s in {"0", "XY"}:
        return None
    return s


def download_file(url: str, dest: Path) -> None:
    import requests

    log(f"Downloading gene annotation: {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    log(f"Saved downloaded file to: {dest}")


def parse_gtf_attributes(attr: str) -> dict:
    items = {}
    # Handles standard GTF key "value"; pairs
    for m in re.finditer(r'(\S+)\s+"([^"]+)"', attr):
        items[m.group(1)] = m.group(2)
    return items


def load_target_genes(project_gene_matrix: Path) -> list[str]:
    df = pd.read_csv(project_gene_matrix)
    first_col = df.columns[0]
    genes = [str(c).strip().upper() for c in df.columns if c != first_col]
    log(f"Loaded {len(genes)} target genes from {project_gene_matrix.name}")
    return genes


def load_training_pathways(training_pathway_matrix: Path) -> list[str]:
    df = pd.read_csv(training_pathway_matrix)
    pathways = [c for c in df.columns if c != df.columns[0]]
    log(f"Loaded {len(pathways)} target pathways from {training_pathway_matrix.name}")
    return pathways


def load_gene_coordinates_from_gtf(
    gtf_path: Path,
    target_genes: set[str],
    gene_window_bp: int,
) -> pd.DataFrame:
    """Extract target gene coordinates from a GTF using gene_name."""
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    rows = []

    log(f"Reading GTF: {gtf_path}")
    with opener(gtf_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 9:
                continue

            chrom, _source, feature, start, end, _score, _strand, _frame, attrs = parts

            # Use only gene features when available
            if feature != "gene":
                continue

            a = parse_gtf_attributes(attrs)
            gene_name = (
                a.get("gene_name")
                or a.get("gene")
                or a.get("Name")
                or a.get("gene_id")
            )
            if not gene_name:
                continue

            gene_name = gene_name.strip().upper()
            if gene_name not in target_genes:
                continue

            chrom_norm = normalize_chrom(chrom)
            if chrom_norm is None:
                continue

            start_i = int(start)
            end_i = int(end)
            rows.append(
                {
                    "gene_symbol": gene_name,
                    "chr": chrom_norm,
                    "start": start_i,
                    "end": end_i,
                }
            )

    if not rows:
        raise ValueError(
            "No target genes were found in the gene annotation file. "
            "This usually means the genome build / gene symbols do not match."
        )

    coords = pd.DataFrame(rows)
    # Some genes can appear multiple times; collapse to one interval per gene/chrom
    coords = (
        coords.groupby(["gene_symbol", "chr"], as_index=False)
        .agg(start=("start", "min"), end=("end", "max"))
        .copy()
    )

    coords["start_window"] = (coords["start"] - gene_window_bp).clip(lower=0)
    coords["end_window"] = coords["end"] + gene_window_bp

    log(f"Matched {coords['gene_symbol'].nunique()} / {len(target_genes)} target genes in the GTF")
    return coords


def load_bim(bim_path: Path) -> pd.DataFrame:
    bim = pd.read_csv(
        bim_path,
        sep=r"\s+",
        header=None,
        names=["chr", "snp_id", "cm", "pos", "a1", "a2"],
        dtype={"chr": str, "snp_id": str, "cm": str, "pos": str, "a1": str, "a2": str},
    )
    bim["chr"] = bim["chr"].map(normalize_chrom)
    bim["pos"] = pd.to_numeric(bim["pos"], errors="coerce")
    bim = bim.dropna(subset=["chr", "pos"]).copy()
    bim["pos"] = bim["pos"].astype(int)
    return bim


def map_snps_to_target_genes(
    bim_df: pd.DataFrame,
    gene_coords: pd.DataFrame,
) -> pd.DataFrame:
    """
    Position-based SNP->gene mapping.
    A SNP can map to multiple genes if intervals overlap.
    """
    mappings = []

    log("Mapping BioFIND SNPs to target genes by genomic position...")
    for chrom, genes_chr in gene_coords.groupby("chr"):
        snps_chr = bim_df[bim_df["chr"] == chrom]
        if snps_chr.empty:
            continue

        # Loop over genes (small target gene set) and capture interval overlaps
        for _, gene_row in genes_chr.iterrows():
            hits = snps_chr[
                (snps_chr["pos"] >= int(gene_row["start_window"]))
                & (snps_chr["pos"] <= int(gene_row["end_window"]))
            ][["snp_id", "chr", "pos"]].copy()

            if hits.empty:
                continue

            hits["gene_symbol"] = gene_row["gene_symbol"]
            mappings.append(hits)

    if not mappings:
        raise ValueError(
            "No BioFIND SNPs mapped to target genes under the chosen mapping rule."
        )

    snp_to_gene = pd.concat(mappings, ignore_index=True).drop_duplicates()
    log(
        f"Mapped {snp_to_gene['snp_id'].nunique()} SNPs to "
        f"{snp_to_gene['gene_symbol'].nunique()} target genes"
    )
    return snp_to_gene


def run_plink_recode_A(
    plink_exec: str,
    plink_prefix: Path,
    extract_file: Path,
    out_prefix: Path,
) -> Path:
    """
    Use PLINK 1.9 to export additive genotype counts as .raw.
    """
    cmd = [
        plink_exec,
        "--bfile",
        str(plink_prefix),
        "--extract",
        str(extract_file),
        "--recode",
        "A",
        "--out",
        str(out_prefix),
    ]
    log("Running PLINK:")
    log(" ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Could not find PLINK executable '{plink_exec}'. Install PLINK 1.9 "
            "and either add it to PATH or pass --plink-exec."
        ) from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError("PLINK command failed. Check the PLINK log for details.") from e

    raw_file = out_prefix.with_suffix(".raw")
    if not raw_file.exists():
        raise FileNotFoundError(f"Expected PLINK output not found: {raw_file}")
    return raw_file


def plink_raw_col_to_snp_id(raw_col: str, known_snp_ids: set[str]) -> str | None:
    """
    PLINK --recode A commonly names genotype columns like 'rs123_A'.
    Recover the original SNP ID by stripping the trailing allele suffix when possible.
    """
    if raw_col in known_snp_ids:
        return raw_col
    if "_" in raw_col:
        prefix = raw_col.rsplit("_", 1)[0]
        if prefix in known_snp_ids:
            return prefix
    return None


def build_binary_gene_matrix_from_raw(
    raw_file: Path,
    snp_to_gene: pd.DataFrame,
    target_genes: list[str],
) -> pd.DataFrame:
    raw = pd.read_csv(raw_file, sep=r"\s+")
    if "IID" not in raw.columns:
        raise ValueError("PLINK .raw file is missing IID column.")

    meta_cols = ["FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE"]
    genotype_cols = [c for c in raw.columns if c not in meta_cols]
    known_snp_ids = set(snp_to_gene["snp_id"])

    col_map = {}
    unmatched_cols = []
    for c in genotype_cols:
        snp_id = plink_raw_col_to_snp_id(c, known_snp_ids)
        if snp_id is None:
            unmatched_cols.append(c)
        else:
            col_map[c] = snp_id

    if not col_map:
        raise ValueError(
            "None of the PLINK .raw genotype columns matched the mapped SNP IDs."
        )

    if unmatched_cols:
        log(f"Warning: {len(unmatched_cols)} genotype columns could not be mapped back to SNP IDs.")

    snp_to_genes = (
        snp_to_gene.groupby("snp_id")["gene_symbol"]
        .apply(list)
        .to_dict()
    )

    geno = raw[["IID"] + list(col_map.keys())].copy()
    geno = geno.rename(columns={"IID": "Patient_ID"})
    geno["Patient_ID"] = geno["Patient_ID"].astype(str)

    # Initialize all target gene columns to 0 in the original gene order
    gene_matrix = pd.DataFrame({"Patient_ID": geno["Patient_ID"]})
    for gene in target_genes:
        gene_matrix[gene] = 0

    # Collapse SNP genotypes -> binary gene features
    for raw_col, snp_id in col_map.items():
        values = pd.to_numeric(geno[raw_col], errors="coerce").fillna(0)
        carriers = (values > 0).astype(np.int8)
        genes = snp_to_genes.get(snp_id, [])
        for gene in genes:
            if gene in gene_matrix.columns:
                # binary OR across all SNPs assigned to the gene
                gene_matrix[gene] = np.maximum(gene_matrix[gene].values, carriers.values)

    return gene_matrix


def load_reactome_mapping(reactome_mapping_file: Path) -> pd.DataFrame:
    m = pd.read_csv(reactome_mapping_file)
    expected = {"pathway_name", "gene_symbol"}
    missing = expected - set(m.columns)
    if missing:
        raise ValueError(
            f"{reactome_mapping_file} is missing required columns: {sorted(missing)}"
        )
    m["pathway_name"] = m["pathway_name"].astype(str)
    m["gene_symbol"] = m["gene_symbol"].astype(str).str.upper()
    return m


def build_pathway_to_genes_for_training_space(
    reactome_mapping: pd.DataFrame,
    target_genes: list[str],
    target_pathways: list[str],
) -> dict[str, list[str]]:
    target_gene_set = set(target_genes)
    target_pathway_set = set(target_pathways)

    subset = reactome_mapping[
        reactome_mapping["gene_symbol"].isin(target_gene_set)
        & reactome_mapping["pathway_name"].isin(target_pathway_set)
    ][["pathway_name", "gene_symbol"]].drop_duplicates()

    pathway_to_genes = (
        subset.groupby("pathway_name")["gene_symbol"]
        .apply(lambda s: sorted(set(s.tolist())))
        .to_dict()
    )

    # Preserve training pathway order exactly
    ordered = {
        p: pathway_to_genes[p]
        for p in target_pathways
        if p in pathway_to_genes and len(pathway_to_genes[p]) > 0
    }
    return ordered


def compute_raw_pathway_scores(
    gene_df: pd.DataFrame,
    pathway_to_genes: dict[str, list[str]],
) -> pd.DataFrame:
    out = pd.DataFrame({"Patient_ID": gene_df["Patient_ID"].astype(str)})
    for pathway, genes in pathway_to_genes.items():
        vals = gene_df[genes].apply(pd.to_numeric, errors="coerce").fillna(0)
        out[pathway] = vals.sum(axis=1) / len(genes)
    return out


def fit_training_pathway_scaler(
    training_gene_matrix_path: Path,
    pathway_to_genes: dict[str, list[str]],
) -> tuple[pd.Series, pd.Series]:
    g = pd.read_csv(training_gene_matrix_path)
    g = g.rename(columns={g.columns[0]: "Patient_ID"})
    g["Patient_ID"] = g["Patient_ID"].astype(str)

    gene_cols = [c for c in g.columns if c != "Patient_ID"]
    rename_map = {c: str(c).strip().upper() for c in gene_cols}
    g = g.rename(columns=rename_map)

    raw_scores = compute_raw_pathway_scores(g, pathway_to_genes)
    X = raw_scores.drop(columns=["Patient_ID"])
    means = X.mean(axis=0)
    stds = X.std(axis=0).replace(0, 1)
    return means, stds


def standardize_pathway_scores(
    raw_pathway_df: pd.DataFrame,
    training_means: pd.Series,
    training_stds: pd.Series,
) -> pd.DataFrame:
    out = raw_pathway_df.copy()
    pathway_cols = [c for c in out.columns if c != "Patient_ID"]

    # Force exact pathway order from training stats
    missing = [c for c in training_means.index if c not in pathway_cols]
    for c in missing:
        out[c] = 0.0

    out = out[["Patient_ID"] + list(training_means.index)]
    out.loc[:, training_means.index] = (
        out.loc[:, training_means.index] - training_means
    ) / training_stds

    return out


def save_series_as_table(means: pd.Series, stds: pd.Series, out_path: Path) -> None:
    df = pd.DataFrame(
        {
            "pathway_name": means.index,
            "training_mean_raw_score": means.values,
            "training_std_raw_score": stds.values,
        }
    )
    df.to_csv(out_path, index=False)


def resolve_gtf_path(args, output_dir: Path) -> Path:
    if args.gene_annotation_gtf:
        gtf_path = Path(args.gene_annotation_gtf)
        if not gtf_path.exists():
            raise FileNotFoundError(f"Gene annotation GTF not found: {gtf_path}")
        return gtf_path

    gtf_path = output_dir / Path(DEFAULT_GENCODE_GRCH37_GTF).name
    if not gtf_path.exists():
        download_file(DEFAULT_GENCODE_GRCH37_GTF, gtf_path)
    else:
        log(f"Using existing downloaded GTF: {gtf_path}")
    return gtf_path


def parse_args():
    p = argparse.ArgumentParser(
        description="Preprocess BioFIND Project 108 NeuroX PLINK data into the Project 115 gene/pathway space."
    )
    p.add_argument("--plink-prefix", required=True, help="Prefix of BioFIND PLINK files (without .bed/.bim/.fam)")
    p.add_argument("--project-gene-matrix", required=True, help="Original Project 115 patient_by_gene_matrix.csv")
    p.add_argument("--training-pathway-matrix", required=True, help="Original patient_by_pathway_burden.csv")
    p.add_argument("--reactome-mapping", required=True, help="reactome_gene_to_pathway_mapping.csv from the original pipeline")
    p.add_argument("--output-dir", required=True, help="Directory for outputs")
    p.add_argument("--plink-exec", default="plink", help="PLINK 1.9 executable (default: plink)")
    p.add_argument(
        "--gene-annotation-gtf",
        default="",
        help="Optional local GTF/GTF.GZ file. If omitted, the script downloads a default GENCODE GRCh37 GTF."
    )
    p.add_argument(
        "--gene-window-bp",
        type=int,
        default=10_000,
        help="Map SNPs to genes using gene +/- this many base pairs (default: 10000)"
    )
    return p.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    plink_prefix = Path(args.plink_prefix)
    if plink_prefix.suffix:
        # remove .bed/.bim/.fam if someone passed one accidentally
        plink_prefix = plink_prefix.with_suffix("")
    bim_path = plink_prefix.with_suffix(".bim")
    bed_path = plink_prefix.with_suffix(".bed")
    fam_path = plink_prefix.with_suffix(".fam")

    for path in [bim_path, bed_path, fam_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing PLINK file: {path}")

    project_gene_matrix = Path(args.project_gene_matrix)
    training_pathway_matrix = Path(args.training_pathway_matrix)
    reactome_mapping_file = Path(args.reactome_mapping)

    for path in [project_gene_matrix, training_pathway_matrix, reactome_mapping_file]:
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    target_genes = load_target_genes(project_gene_matrix)
    target_pathways = load_training_pathways(training_pathway_matrix)
    reactome_mapping = load_reactome_mapping(reactome_mapping_file)

    gtf_path = resolve_gtf_path(args, output_dir)
    gene_coords = load_gene_coordinates_from_gtf(
        gtf_path=gtf_path,
        target_genes=set(target_genes),
        gene_window_bp=args.gene_window_bp,
    )
    gene_coords.to_csv(output_dir / "target_gene_coordinates.csv", index=False)

    bim_df = load_bim(bim_path)
    snp_to_gene = map_snps_to_target_genes(bim_df, gene_coords)
    snp_to_gene.to_csv(output_dir / "biofind_snp_to_gene_mapping.csv", index=False)

    mapped_snps = sorted(snp_to_gene["snp_id"].unique().tolist())
    mapped_snps_file = output_dir / "biofind_mapped_snps.txt"
    pd.Series(mapped_snps).to_csv(mapped_snps_file, index=False, header=False)

    raw_prefix = output_dir / "biofind_mapped_additive"
    raw_file = run_plink_recode_A(
        plink_exec=args.plink_exec,
        plink_prefix=plink_prefix,
        extract_file=mapped_snps_file,
        out_prefix=raw_prefix,
    )

    biofind_gene_matrix = build_binary_gene_matrix_from_raw(
        raw_file=raw_file,
        snp_to_gene=snp_to_gene,
        target_genes=target_genes,
    )
    biofind_gene_matrix.to_csv(output_dir / "biofind_patient_by_gene_matrix.csv", index=False)

    pathway_to_genes = build_pathway_to_genes_for_training_space(
        reactome_mapping=reactome_mapping,
        target_genes=target_genes,
        target_pathways=target_pathways,
    )
    if not pathway_to_genes:
        raise ValueError("No target pathways could be rebuilt from the provided Reactome mapping and target gene list.")

    training_means, training_stds = fit_training_pathway_scaler(
        training_gene_matrix_path=project_gene_matrix,
        pathway_to_genes=pathway_to_genes,
    )
    save_series_as_table(
        training_means,
        training_stds,
        output_dir / "training_pathway_scaler_stats.csv",
    )

    biofind_raw_pathway = compute_raw_pathway_scores(biofind_gene_matrix, pathway_to_genes)
    biofind_raw_pathway.to_csv(output_dir / "biofind_patient_by_pathway_raw_scores.csv", index=False)

    biofind_scaled_pathway = standardize_pathway_scores(
        raw_pathway_df=biofind_raw_pathway,
        training_means=training_means,
        training_stds=training_stds,
    )
    biofind_scaled_pathway.to_csv(output_dir / "biofind_patient_by_pathway_burden.csv", index=False)

    summary = pd.DataFrame(
        {
            "metric": [
                "n_biofind_samples",
                "n_total_bim_snps_with_positions",
                "n_mapped_snps",
                "n_target_genes_requested",
                "n_target_genes_found_in_gtf",
                "n_target_genes_with_mapped_snps",
                "n_target_pathways",
            ],
            "value": [
                len(biofind_gene_matrix),
                len(bim_df),
                snp_to_gene["snp_id"].nunique(),
                len(target_genes),
                gene_coords["gene_symbol"].nunique(),
                snp_to_gene["gene_symbol"].nunique(),
                len(training_means.index),
            ],
        }
    )
    summary.to_csv(output_dir / "preprocessing_summary.csv", index=False)

    log("\nDone.")
    log(f"Outputs written to: {output_dir}")
    log("Main files:")
    log(f"  - {output_dir / 'biofind_patient_by_gene_matrix.csv'}")
    log(f"  - {output_dir / 'biofind_patient_by_pathway_burden.csv'}")
    log(f"  - {output_dir / 'biofind_snp_to_gene_mapping.csv'}")


if __name__ == "__main__":
    main()
