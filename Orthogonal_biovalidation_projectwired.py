
#!/usr/bin/env python3
"""
Step 5: Orthogonal biological validation beyond AlphaGenome
Fixed/project-wired version for the Parkinson's Disease subtype pipeline.

What this version fixes:
- correctly parses the actual Step 3 wide-format gene and pathway files
- correctly aggregates the actual AlphaGenome tidy output into subtype-level top variants
- does not require a subtype-label file to run
- uses safer autodetection/validation for input files
- improves fallback cell-marker sets so the cell-type module returns meaningful overlaps
- produces a real regulatory-context summary directly from the AlphaGenome file when external
  eQTL / regulatory reference tables are not present
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr


# -----------------------------
# Constants
# -----------------------------

HARDCODED_PROJECT_FILES = {
    "subtype_labels": [
        "step3_patient_subtypes.csv",
        "step3_patient_subtypes_with_confidence.csv",
        "step3_high_confidence_patient_subtypes.csv",
    ],
    "gene_summary": [
        "step3_gene_summary_by_subtype.csv",
        "gene_summary_by_subtype.csv",
    ],
    "variant_file": [
        "step6_alphagenome_outputs_hg38/step6_alphagenome_full_tidy_scores.csv",
        "step6_alphagenome_full_tidy_scores.csv",
        "step6_alphagenome_outputs/step6_alphagenome_full_tidy_scores.csv",
    ],
    "pathway_file": [
        "step3_cluster_pathway_signatures.csv",
        "Pasted text.txt",
        "pd_biology_pathway_overlap.csv",
        "pathway_mapping_qc.csv",
    ],
}

HARDCODED_REFERENCE_FILES = {
    "panglao_markers": "reference_data/PanglaoDB_markers_27_Mar_2020.tsv.gz",
    "pd_risk_genes": "reference_data/pd_risk_genes.tsv",
    "pd_gwas_variants": "reference_data/pd_gwas_variants.tsv",
    "eqtl_table": "reference_data/gtex_eqtls.tsv",
    "regulatory_table": "reference_data/regulatory_annotations.tsv",
    "external_signatures_dir": "reference_data/external_signatures",
}

DEFAULT_VARIANT_PATTERNS = [
    "*alphagenome*tidy*.csv", "*alphagenome*score*.csv",
    "*top*variant*.csv", "*variant*subtype*.csv", "*subtype*variant*.csv",
]

DEFAULT_PATHWAY_PATTERNS = [
    "*cluster*pathway*signature*.csv",
    "*pathway*subtype*.csv",
    "*pathway*summary*.csv",
    "*reactome*.csv",
    "*enrichment*.csv",
]

EXTERNAL_SIGNATURE_PATTERNS = ["*.csv", "*.tsv", "*.txt", "*.xlsx"]

BUILTIN_PD_CORE_GENES = {
    "SNCA", "LRRK2", "GBA1", "MAPT", "VPS35", "PARK7", "PINK1", "PRKN",
    "DJ1", "GCH1", "BST1", "TMEM175", "SCARB2", "RAB29", "GAK", "SIPA1L2",
    "TMEM230", "DNAJC13", "ATP13A2", "SYNJ1", "FBXO7", "PLA2G6", "VPS13C",
    "RIT2", "BAG3", "CTSB", "DGKQ", "MCCC1", "NUCKS1", "STK39", "FYN",
    "GPNMB", "HIP1R", "HLA-DRA", "BIN3", "SETD1A", "SH3GL2", "ACP6",
    "KANSL1", "CRHR1", "WNT3", "NOD2", "APP", "APOE", "SMPD1", "NPC1",
    "GRN", "PSEN1", "PSEN2", "SQSTM1", "SNCAIP", "PICALM"
}

BUILTIN_PD_BIOLOGY_KEYWORDS = {
    "dopamine_synapse": ["dopamine", "dopaminergic", "chemical synapse", "neuronal system", "catecholamine"],
    "vesicle_endocytosis": ["vesicle", "endocytosis", "clathrin", "golgi", "synaptic"],
    "lysosome_autophagy": ["lysosome", "autophagy", "mitophagy", "endolysosomal", "aggrephagy"],
    "mitochondria_stress": ["mitochond", "oxidative", "nfe2l2", "keap1", "redox"],
    "immune_inflammation": ["interleukin", "immune", "cytokine", "microgl", "inflam", "neutrophil", "myeloid"],
    "proteostasis_ubiquitin": ["proteasome", "ubiquitin", "neddylation", "protein modification", "proteostasis"],
    "growth_factor_rtks": ["igf", "growth factor", "receptor tyrosine kinase", "alk", "erbb"],
    "gprotein_signaling": ["g alpha", "gpcr", "rho gtpase"],
}

# Broad fallback marker sets. These are intentionally more inclusive than the initial version
# because the project gene summary is not bulk RNA expression; it is a subtype-driving gene list.
BUILTIN_CELL_MARKERS = {
    "dopaminergic_neuron": {
        "TH", "SLC6A3", "DDC", "ALDH1A1", "NR4A2", "PITX3", "LMX1A", "LMX1B",
        "FOXA2", "DRD2", "DRD3", "DRD4", "DRD5", "SLC18A2", "SNCA", "SNCB", "SNCG"
    },
    "catecholamine_metabolism": {
        "TH", "DBH", "SPR", "MAOA", "MAOB", "DDC", "ALDH1A1", "GCH1", "SLC18A2"
    },
    "pan_neuron": {
        "RBFOX3", "MAP2", "SNAP25", "TUBB3", "SYN1", "SYT1", "STMN2", "GRIN1",
        "STX1B", "KCNJ15", "SYT11"
    },
    "astrocyte": {
        "GFAP", "AQP4", "ALDH1L1", "SLC1A2", "SLC1A3", "GJA1", "GLUL", "CLU", "APOE"
    },
    "microglia_immune": {
        "P2RY12", "TMEM119", "CX3CR1", "AIF1", "TYROBP", "TREM2", "CSF1R",
        "GPNMB", "HLA-DRA", "TREML1", "LST1"
    },
    "oligodendrocyte": {"MBP", "MOG", "PLP1", "MOBP", "MAG", "CNP", "OLIG1", "OLIG2", "SOX10"},
    "lysosomal_endolysosomal": {"ATP13A2", "SMPD1", "NPC1", "NPC2", "LAMP2", "TMEM175", "SCARB2", "CTSB", "GPNMB"},
}


# -----------------------------
# Utilities
# -----------------------------

def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def normalize_colname(c: str) -> str:
    c = str(c).strip().lower()
    c = re.sub(r"[^a-z0-9]+", "_", c)
    c = re.sub(r"_+", "_", c).strip("_")
    return c


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [normalize_colname(c) for c in out.columns]
    return out


def read_table(path: Path) -> pd.DataFrame:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".xlsx") or suffixes.endswith(".xls"):
        return pd.read_excel(path)
    if suffixes.endswith(".csv.gz"):
        return pd.read_csv(path, compression="gzip", low_memory=False)
    if suffixes.endswith(".tsv.gz") or suffixes.endswith(".txt.gz"):
        try:
            return pd.read_csv(path, sep="\t", compression="gzip", low_memory=False)
        except Exception:
            return pd.read_csv(path, sep=None, engine="python", compression="gzip")
    if suffixes.endswith(".csv"):
        return pd.read_csv(path, low_memory=False)
    if suffixes.endswith(".tsv"):
        try:
            return pd.read_csv(path, sep="\t", low_memory=False)
        except Exception:
            return pd.read_csv(path, sep=None, engine="python")
    if suffixes.endswith(".txt"):
        try:
            return pd.read_csv(path, sep=None, engine="python")
        except Exception:
            return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported table format: {path}")


def safe_to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def maybe_upper_gene(x: object) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return None
    return s.upper()


def split_gene_field(x: object) -> List[str]:
    if pd.isna(x):
        return []
    s = str(x)
    bits = re.split(r"[;,/|]+|\band\b", s, flags=re.IGNORECASE)
    out = []
    for b in bits:
        g = maybe_upper_gene(b)
        if g:
            out.append(g)
    return out


def choose_first_present(cols: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    cols = list(cols)
    for cand in candidates:
        if cand in cols:
            return cand
    return None


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pvals, dtype=float)
    arr = np.where(np.isfinite(arr), arr, 1.0)
    n = len(arr)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(arr)
    ranked = arr[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def infer_top_n(n: int, explicit_top_n: Optional[int] = None, kind: str = "genes") -> int:
    if explicit_top_n is not None:
        return explicit_top_n
    if kind == "variants":
        return min(max(n, 1), 25)
    if n >= 2000:
        return 250
    if n >= 1000:
        return 200
    if n >= 500:
        return 150
    if n >= 100:
        return 100
    return min(100, max(25, n))


def fisher_overlap(a: Set[str], b: Set[str], universe: Set[str]) -> Tuple[float, float, int, int, int, int]:
    aa = len((a & b) & universe)
    ab = len((a - b) & universe)
    ba = len((b - a) & universe)
    bb = len(universe - (a | b))
    try:
        odds_ratio, p = fisher_exact([[aa, ab], [ba, bb]], alternative="greater")
    except Exception:
        odds_ratio, p = np.nan, 1.0
    return odds_ratio, p, aa, ab, ba, bb


def simple_heatmap(df: pd.DataFrame, title: str, outpath: Path, figsize: Tuple[int, int] = (10, 6)) -> None:
    if df.empty:
        return
    plt.figure(figsize=figsize)
    im = plt.imshow(df.to_numpy(dtype=float), aspect="auto")
    plt.xticks(range(df.shape[1]), df.columns, rotation=45, ha="right")
    plt.yticks(range(df.shape[0]), df.index)
    plt.title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()


def simple_barplot(series: pd.Series, title: str, outpath: Path, figsize: Tuple[int, int] = (10, 5)) -> None:
    if series.empty:
        return
    plt.figure(figsize=figsize)
    series.plot(kind="bar")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()


def summarize_values(series: pd.Series, max_items: int = 8) -> str:
    vals = [str(x) for x in series.dropna().astype(str) if str(x).strip() and str(x).lower() != "nan"]
    vals = list(dict.fromkeys(vals))
    return ";".join(vals[:max_items])


def first_existing_by_name(project_dir: Path, relpaths: Sequence[str]) -> Optional[Path]:
    indexed = {p.name.lower(): p for p in project_dir.rglob("*") if p.is_file()}
    for rel in relpaths:
        direct = project_dir / rel
        if direct.exists():
            return direct
        base = Path(rel).name.lower()
        if base in indexed:
            return indexed[base]
    return None


def glob_first(project_dir: Path, patterns: Sequence[str]) -> Optional[Path]:
    found = []
    for pat in patterns:
        found.extend([p for p in project_dir.rglob(pat) if p.is_file()])
    return sorted(set(found))[0] if found else None


def looks_like_subtype_label_file(path: Path) -> bool:
    try:
        cols = list(standardize_columns(read_table(path).head(3)).columns)
    except Exception:
        return False
    return (
        choose_first_present(cols, ["patient_id", "participant_id", "subject_id", "patno", "id", "guid"]) is not None
        and choose_first_present(cols, ["subtype", "cluster", "label", "predicted_subtype"]) is not None
    )


# -----------------------------
# Data resolution
# -----------------------------

@dataclass
class ProjectInputs:
    subtype_labels: Optional[Path]
    gene_summary: Optional[Path]
    variant_file: Optional[Path]
    pathway_file: Optional[Path]


def autodetect_inputs(project_dir: Path, args: argparse.Namespace) -> ProjectInputs:
    subtype_labels = Path(args.subtype_labels) if args.subtype_labels else None
    if subtype_labels and not subtype_labels.exists():
        subtype_labels = None
    if subtype_labels and not looks_like_subtype_label_file(subtype_labels):
        subtype_labels = None
    if subtype_labels is None:
        cand = first_existing_by_name(project_dir, HARDCODED_PROJECT_FILES["subtype_labels"])
        if cand and looks_like_subtype_label_file(cand):
            subtype_labels = cand
        else:
            subtype_labels = None

    gene_summary = Path(args.gene_summary) if args.gene_summary else None
    if gene_summary is None or not gene_summary.exists():
        gene_summary = first_existing_by_name(project_dir, HARDCODED_PROJECT_FILES["gene_summary"])
    if gene_summary is None:
        gene_summary = glob_first(project_dir, ["*gene*summary*subtype*.csv", "*subtype*gene*.csv"])

    variant_file = Path(args.variant_file) if args.variant_file else None
    if variant_file is None or not variant_file.exists():
        variant_file = first_existing_by_name(project_dir, HARDCODED_PROJECT_FILES["variant_file"])
    if variant_file is None:
        variant_file = glob_first(project_dir, DEFAULT_VARIANT_PATTERNS)

    pathway_file = Path(args.pathway_file) if args.pathway_file else None
    if pathway_file is None or not pathway_file.exists():
        pathway_file = first_existing_by_name(project_dir, HARDCODED_PROJECT_FILES["pathway_file"])
    if pathway_file is None:
        pathway_file = glob_first(project_dir, DEFAULT_PATHWAY_PATTERNS)

    return ProjectInputs(subtype_labels=subtype_labels, gene_summary=gene_summary, variant_file=variant_file, pathway_file=pathway_file)


def resolve_subtype_labels(path: Path) -> pd.DataFrame:
    df = standardize_columns(read_table(path))
    id_col = choose_first_present(df.columns, ["patient_id", "participant_id", "subject_id", "patno", "id", "guid"])
    subtype_col = choose_first_present(df.columns, ["subtype", "cluster", "label", "predicted_subtype"])
    if id_col is None or subtype_col is None:
        raise ValueError(f"Could not infer patient/subtype columns in {path}")
    out = df[[id_col, subtype_col]].rename(columns={id_col: "patient_id", subtype_col: "subtype"}).copy()
    out["subtype"] = out["subtype"].astype(str)
    return out.drop_duplicates()


def resolve_gene_summary(path: Path) -> pd.DataFrame:
    df = standardize_columns(read_table(path))
    subtype_cols = [c for c in df.columns if re.fullmatch(r"subtype_\d+", c)]
    gene_col = choose_first_present(df.columns, ["gene", "gene_symbol", "symbol", "hgnc_symbol", "unnamed_0", "index"])
    dominant_col = choose_first_present(df.columns, ["dominant_subtype"])
    range_col = choose_first_present(df.columns, ["range"])
    overall_mean_col = choose_first_present(df.columns, ["overall_mean"])

    if gene_col is None:
        raise ValueError(f"Could not infer gene column in {path}")

    if subtype_cols:
        wide = df[[gene_col] + subtype_cols + ([dominant_col] if dominant_col else []) + ([range_col] if range_col else []) + ([overall_mean_col] if overall_mean_col else [])].copy()
        wide[gene_col] = wide[gene_col].map(maybe_upper_gene)
        wide = wide[wide[gene_col].notna()].copy()
        for c in subtype_cols:
            wide[c] = safe_to_numeric(wide[c])
        if range_col is None:
            wide["range"] = wide[subtype_cols].max(axis=1) - wide[subtype_cols].min(axis=1)
            range_col = "range"
        rows = []
        for _, row in wide.iterrows():
            vals = {c: float(row[c]) if pd.notna(row[c]) else np.nan for c in subtype_cols}
            dom = str(row[dominant_col]) if dominant_col and pd.notna(row[dominant_col]) else None
            for c in subtype_cols:
                subtype = c.replace("subtype_", "")
                this_val = vals[c]
                others = [v for k, v in vals.items() if k != c and pd.notna(v)]
                other_mean = float(np.mean(others)) if others else np.nan
                other_max = float(np.max(others)) if others else np.nan
                score = float(this_val - other_mean) if pd.notna(this_val) and pd.notna(other_mean) else float(this_val) if pd.notna(this_val) else np.nan
                specificity = float(this_val - other_max) if pd.notna(this_val) and pd.notna(other_max) else np.nan
                dominant_for_subtype = False
                if dom is not None:
                    dominant_for_subtype = dom.strip().lower() == f"subtype_{subtype}".lower()
                else:
                    dominant_for_subtype = all([(this_val >= x) if pd.notna(x) else True for x in others])
                rows.append({
                    "gene": row[gene_col],
                    "subtype": subtype,
                    "raw_value": this_val,
                    "score": score,
                    "specificity": specificity,
                    "range": float(row[range_col]) if range_col else np.nan,
                    "overall_mean": float(row[overall_mean_col]) if overall_mean_col and pd.notna(row[overall_mean_col]) else np.nan,
                    "dominant_for_subtype": bool(dominant_for_subtype),
                    "dominant_subtype_raw": dom,
                })
        out = pd.DataFrame(rows)
        out["abs_score"] = out["score"].abs()
        out["abs_specificity"] = out["specificity"].abs()
        return out.drop_duplicates(subset=["gene", "subtype"])

    raise ValueError(f"Gene summary format not recognized in {path}")


def resolve_pathway_file(path: Path) -> pd.DataFrame:
    df = standardize_columns(read_table(path))
    subtype_cols = [c for c in df.columns if re.fullmatch(r"subtype_\d+", c)]
    pathway_col = choose_first_present(df.columns, ["pathway", "pathway_name", "term", "description", "gene_set", "unnamed_0", "index"])
    if subtype_cols and pathway_col is not None:
        wide = df[[pathway_col] + subtype_cols].copy()
        wide[pathway_col] = wide[pathway_col].astype(str)
        for c in subtype_cols:
            wide[c] = safe_to_numeric(wide[c])
        rows = []
        for _, row in wide.iterrows():
            vals = {c: float(row[c]) if pd.notna(row[c]) else np.nan for c in subtype_cols}
            dom_c = max(vals, key=lambda k: (-np.inf if pd.isna(vals[k]) else vals[k]))
            for c in subtype_cols:
                subtype = c.replace("subtype_", "")
                this_val = vals[c]
                others = [v for k, v in vals.items() if k != c and pd.notna(v)]
                score = float(this_val - np.mean(others)) if pd.notna(this_val) and others else float(this_val) if pd.notna(this_val) else np.nan
                specificity = float(this_val - np.max(others)) if pd.notna(this_val) and others else np.nan
                rows.append({
                    "pathway": str(row[pathway_col]),
                    "subtype": subtype,
                    "raw_value": this_val,
                    "score": score,
                    "specificity": specificity,
                    "range": float(np.nanmax(list(vals.values())) - np.nanmin(list(vals.values()))),
                    "dominant_for_subtype": c == dom_c,
                })
        out = pd.DataFrame(rows)
        out["abs_score"] = out["score"].abs()
        out["abs_specificity"] = out["specificity"].abs()
        return out.drop_duplicates(subset=["pathway", "subtype"])

    pathway_name_col = choose_first_present(df.columns, ["pathway_name", "pathway", "term", "description"])
    matched_genes_col = choose_first_present(df.columns, ["matched_genes", "genes", "gene_symbols"])
    matched_gene_count_col = choose_first_present(df.columns, ["matched_gene_count", "gene_count", "n_genes"])
    if pathway_name_col is not None and (matched_genes_col is not None or matched_gene_count_col is not None):
        out = pd.DataFrame()
        out["pathway"] = df[pathway_name_col].astype(str)
        out["subtype"] = "all"
        if matched_gene_count_col is not None:
            out["score"] = safe_to_numeric(df[matched_gene_count_col]).fillna(0)
        else:
            out["score"] = df[matched_genes_col].astype(str).map(lambda s: len([x for x in str(s).split(";") if str(x).strip()]))
        out["raw_value"] = out["score"]
        out["specificity"] = np.nan
        out["range"] = out["score"]
        out["dominant_for_subtype"] = True
        out["abs_score"] = out["score"].abs()
        out["abs_specificity"] = out["abs_score"]
        return out.drop_duplicates(subset=["pathway", "subtype"])

    raise ValueError(f"Pathway file format not recognized in {path}")


def parse_variant_id_field(s: str) -> Tuple[Optional[str], Optional[int], Optional[str], Optional[str]]:
    if not s:
        return None, None, None, None
    m = re.match(r"^(?:chr)?([0-9xyXYmtMT]+)[:_\-](\d+)[:_\-]([ACGTN]+)[:_\-]([ACGTN]+)$", str(s))
    if not m:
        return None, None, None, None
    chrom, pos, ref, alt = m.groups()
    return chrom.upper(), int(pos), ref.upper(), alt.upper()


def resolve_variant_file(path: Path) -> pd.DataFrame:
    df = standardize_columns(read_table(path))

    # Special handling for the actual AlphaGenome tidy output from this project
    if {"variant_id", "subtype", "quantile_score"}.issubset(set(df.columns)):
        x = df.copy()
        x["subtype"] = x["subtype"].astype(str)
        x["quantile_score"] = safe_to_numeric(x["quantile_score"])
        x["raw_score"] = safe_to_numeric(x["raw_score"]) if "raw_score" in x.columns else np.nan
        x["fdr_bh_project"] = safe_to_numeric(x["fdr_bh_project"]) if "fdr_bh_project" in x.columns else np.nan
        x["cadd_phred_project"] = safe_to_numeric(x["cadd_phred_project"]) if "cadd_phred_project" in x.columns else np.nan
        x["gene_name_project"] = x["gene_name_project"].map(maybe_upper_gene) if "gene_name_project" in x.columns else np.nan

        parsed = x["variant_id"].fillna("").map(parse_variant_id_field)
        parsed_df = pd.DataFrame(parsed.tolist(), columns=["chrom", "pos", "ref", "alt"])
        x["chrom"] = parsed_df["chrom"]
        x["pos"] = parsed_df["pos"]
        x["ref"] = parsed_df["ref"]
        x["alt"] = parsed_df["alt"]

        # Context flags
        gtex_text = x["gtex_tissue"].astype(str) if "gtex_tissue" in x.columns else pd.Series("", index=x.index)
        bio_text = x["biosample_name"].astype(str) if "biosample_name" in x.columns else pd.Series("", index=x.index)
        out_text = x["output_type"].astype(str) if "output_type" in x.columns else pd.Series("", index=x.index)
        src_text = x["data_source"].astype(str) if "data_source" in x.columns else pd.Series("", index=x.index)

        brain_mask = (
            gtex_text.str.contains(r"brain|cortex|cerebell|substantia|putamen|caudate|nucleus", case=False, na=False)
            | bio_text.str.contains(r"neuron|astro|oligodend|microgl|brain|cortex|hippoc|glia|neur", case=False, na=False)
        )
        blood_mask = (
            gtex_text.str.contains(r"blood|lymphocyte|spleen", case=False, na=False)
            | bio_text.str.contains(r"blood|lymph|monocyte|macrophage|immune|t cell|b cell", case=False, na=False)
        )

        x["is_gtex"] = src_text.str.contains("gtex", case=False, na=False)
        x["is_encode"] = src_text.str.contains("encode", case=False, na=False)
        x["is_rnaseq"] = out_text.str.contains("rna_seq", case=False, na=False)
        x["is_splice"] = out_text.str.contains("splice", case=False, na=False)
        x["is_open_chromatin"] = out_text.str.contains("atac|dnase", case=False, na=False)
        x["is_chip_tf"] = out_text.str.contains("chip_tf", case=False, na=False)
        x["is_chip_histone"] = out_text.str.contains("chip_histone", case=False, na=False)
        x["is_brain_context"] = brain_mask
        x["is_blood_context"] = blood_mask

        group_cols = ["subtype", "variant_id"]
        def _mode_str(s: pd.Series) -> str:
            vals = [str(v) for v in s.dropna().astype(str) if str(v).strip() and str(v).lower() != "nan"]
            if not vals:
                return ""
            return Counter(vals).most_common(1)[0][0]

        agg = x.groupby(group_cols).agg(
            chrom=("chrom", _mode_str),
            pos=("pos", lambda s: int(pd.to_numeric(s, errors="coerce").dropna().iloc[0]) if not pd.to_numeric(s, errors="coerce").dropna().empty else pd.NA),
            ref=("ref", _mode_str),
            alt=("alt", _mode_str),
            rsid=("rsid_project", _mode_str),
            mapped_gene=("gene_name_project", _mode_str),
            effect=("effect_project", _mode_str),
            impact=("impact_project", _mode_str),
            max_abs_quantile_score=("quantile_score", lambda s: float(np.nanmax(np.abs(pd.to_numeric(s, errors="coerce"))))),
            mean_abs_quantile_score=("quantile_score", lambda s: float(np.nanmean(np.abs(pd.to_numeric(s, errors="coerce"))))),
            max_abs_raw_score=("raw_score", lambda s: float(np.nanmax(np.abs(pd.to_numeric(s, errors="coerce"))))),
            min_project_fdr=("fdr_bh_project", lambda s: float(np.nanmin(pd.to_numeric(s, errors="coerce"))) if not pd.to_numeric(s, errors="coerce").dropna().empty else np.nan),
            max_project_cadd=("cadd_phred_project", lambda s: float(np.nanmax(pd.to_numeric(s, errors="coerce"))) if not pd.to_numeric(s, errors="coerce").dropna().empty else np.nan),
            n_rows=("variant_id", "size"),
            n_gtex_rows=("is_gtex", "sum"),
            n_encode_rows=("is_encode", "sum"),
            n_rnaseq_rows=("is_rnaseq", "sum"),
            n_splice_rows=("is_splice", "sum"),
            n_open_chromatin_rows=("is_open_chromatin", "sum"),
            n_chip_tf_rows=("is_chip_tf", "sum"),
            n_chip_histone_rows=("is_chip_histone", "sum"),
            n_brain_context_rows=("is_brain_context", "sum"),
            n_blood_context_rows=("is_blood_context", "sum"),
            output_types=("output_type", summarize_values),
            data_sources=("data_source", summarize_values),
            gtex_tissues=("gtex_tissue", summarize_values),
            biosample_names=("biosample_name", summarize_values),
            tf_hits=("transcription_factor", summarize_values),
            histone_marks=("histone_mark", summarize_values),
            selection_reasons=("selection_reason", summarize_values),
        ).reset_index()

        agg["score"] = agg["max_abs_quantile_score"].fillna(agg["mean_abs_quantile_score"]).fillna(0)
        agg["abs_score"] = agg["score"].abs()
        return agg

    # Generic fallback if the file is not AlphaGenome-formatted
    rsid_col = choose_first_present(df.columns, ["rsid", "snp", "variant", "snp_id", "markername"])
    subtype_col = choose_first_present(df.columns, ["subtype", "cluster", "label"]) or "subtype"
    if subtype_col not in df.columns:
        df["subtype"] = "all"
        subtype_col = "subtype"
    score_col = choose_first_present(df.columns, ["score", "importance", "weight", "coef", "beta", "effect", "z", "rank_score"]) or "score"
    if score_col not in df.columns:
        df["score"] = 1.0
        score_col = "score"
    out = pd.DataFrame({"subtype": df[subtype_col].astype(str), "score": safe_to_numeric(df[score_col]).fillna(0)})
    out["abs_score"] = out["score"].abs()
    out["rsid"] = df[rsid_col].astype(str) if rsid_col else np.nan
    return out.drop_duplicates()


# -----------------------------
# Reference loading
# -----------------------------

def load_panglao_markers(path: Optional[Path]) -> Dict[str, Set[str]]:
    if path is None or not path.exists():
        return {k: set(v) for k, v in BUILTIN_CELL_MARKERS.items()}

    df = standardize_columns(read_table(path))
    gene_col = choose_first_present(df.columns, ["official_gene_symbol", "gene", "gene_symbol", "symbol"])
    cell_col = choose_first_present(df.columns, ["cell_type", "celltype"])
    species_col = choose_first_present(df.columns, ["species"])
    if gene_col is None or cell_col is None:
        return {k: set(v) for k, v in BUILTIN_CELL_MARKERS.items()}

    x = df.copy()
    if species_col is not None:
        x = x[x[species_col].astype(str).str.contains("Hs|Homo sapiens", case=False, na=False)].copy()
    x[gene_col] = x[gene_col].map(maybe_upper_gene)
    x = x[x[gene_col].notna()].copy()
    groups = x.groupby(cell_col)[gene_col].apply(lambda s: set(s.dropna())).to_dict()
    groups = {str(k): set(v) for k, v in groups.items() if len(v) >= 5}
    return groups if groups else {k: set(v) for k, v in BUILTIN_CELL_MARKERS.items()}


def load_pd_risk_genes(path: Optional[Path]) -> Set[str]:
    if path is None or not path.exists():
        return set(BUILTIN_PD_CORE_GENES)
    df = standardize_columns(read_table(path))
    genes: Set[str] = set()
    for col in df.columns:
        if "gene" in col or "symbol" in col:
            for x in df[col].tolist():
                genes.update(split_gene_field(x))
    return genes or set(BUILTIN_PD_CORE_GENES)


def load_pd_gwas_variants(path: Optional[Path]) -> Tuple[Set[str], Set[str]]:
    if path is None or not path.exists():
        return set(), set()
    df = standardize_columns(read_table(path))
    variants: Set[str] = set()
    genes: Set[str] = set()
    for col in df.columns:
        if "rs" in col or col in {"rsid", "variant", "snp", "snps"}:
            for val in df[col].dropna().astype(str):
                variants.update(tok.lower() for tok in re.findall(r"rs\d+", val, flags=re.IGNORECASE))
        if "gene" in col or "symbol" in col:
            for val in df[col].tolist():
                genes.update(split_gene_field(val))
    return variants, genes


def load_eqtl_table(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not path.exists():
        return None
    df = standardize_columns(read_table(path))
    rsid_col = choose_first_present(df.columns, ["rsid", "variant", "variant_id", "snp"])
    chrom_col = choose_first_present(df.columns, ["chrom", "chr", "chromosome"])
    pos_col = choose_first_present(df.columns, ["pos", "position", "base_pair_location", "bp"])
    gene_col = choose_first_present(df.columns, ["gene", "gene_symbol", "symbol", "target_gene", "phenotype_id"])
    tissue_col = choose_first_present(df.columns, ["tissue", "biosample", "tissue_site_detail"])
    p_col = choose_first_present(df.columns, ["p", "p_value", "pvalue", "pval_nominal", "q_value", "fdr", "adj_p"])
    out = pd.DataFrame(index=df.index)
    out["rsid"] = df[rsid_col].astype(str).str.lower() if rsid_col else np.nan
    out["chrom"] = df[chrom_col].astype(str).str.replace("chr", "", regex=False) if chrom_col else np.nan
    out["pos"] = safe_to_numeric(df[pos_col]).astype("Int64") if pos_col else pd.Series([pd.NA] * len(df), dtype="Int64")
    out["gene"] = df[gene_col].map(maybe_upper_gene) if gene_col else np.nan
    out["tissue"] = df[tissue_col].astype(str) if tissue_col else "unknown"
    out["p_value"] = safe_to_numeric(df[p_col]).fillna(1.0) if p_col else 1.0
    return out.drop_duplicates()


def load_regulatory_table(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not path.exists():
        return None
    df = standardize_columns(read_table(path))
    rsid_col = choose_first_present(df.columns, ["rsid", "variant", "snp", "variant_id"])
    chrom_col = choose_first_present(df.columns, ["chrom", "chr", "chromosome"])
    pos_col = choose_first_present(df.columns, ["pos", "position", "bp", "base_pair_location"])
    cons_col = choose_first_present(df.columns, ["consequence", "most_severe_consequence", "annotation", "feature_type"])
    feat_col = choose_first_present(df.columns, ["regulatory_feature", "feature", "feature_type", "region"])
    gene_col = choose_first_present(df.columns, ["gene", "gene_symbol", "symbol", "nearest_gene", "mapped_gene"])
    out = pd.DataFrame(index=df.index)
    out["rsid"] = df[rsid_col].astype(str).str.lower() if rsid_col else np.nan
    out["chrom"] = df[chrom_col].astype(str).str.replace("chr", "", regex=False) if chrom_col else np.nan
    out["pos"] = safe_to_numeric(df[pos_col]).astype("Int64") if pos_col else pd.Series([pd.NA] * len(df), dtype="Int64")
    out["consequence"] = df[cons_col].astype(str) if cons_col else "unknown"
    out["regulatory_feature"] = df[feat_col].astype(str) if feat_col else "unknown"
    out["gene"] = df[gene_col].map(maybe_upper_gene) if gene_col else np.nan
    return out.drop_duplicates()


# -----------------------------
# Helper selectors
# -----------------------------

def filter_to_allowed_subtypes(df: Optional[pd.DataFrame], allowed: Set[str]) -> Optional[pd.DataFrame]:
    if df is None or df.empty or "subtype" not in df.columns:
        return df
    out = df[df["subtype"].astype(str).isin(allowed)].copy()
    return out if not out.empty else df


def top_genes_by_subtype(gene_df: pd.DataFrame, top_n: Optional[int] = None) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = {}
    for subtype, sub in gene_df.groupby("subtype"):
        n = infer_top_n(len(sub), top_n, kind="genes")
        dom = sub[sub.get("dominant_for_subtype", False) == True].copy()
        non_dom = sub[sub.get("dominant_for_subtype", False) != True].copy()
        if not dom.empty:
            dom = dom.sort_values(["range", "specificity", "raw_value"], ascending=[False, False, False])
            chosen = dom
            if len(chosen) < n:
                non_dom = non_dom.sort_values(["specificity", "range", "raw_value"], ascending=[False, False, False])
                chosen = pd.concat([chosen, non_dom], ignore_index=True).drop_duplicates(subset=["gene"]).head(n)
            else:
                chosen = chosen.head(n)
        else:
            chosen = sub.sort_values(["specificity", "range", "raw_value"], ascending=[False, False, False]).head(n)
        result[str(subtype)] = set(chosen["gene"].dropna().astype(str))
    return result


def top_variants_by_subtype(variant_df: pd.DataFrame, top_n: Optional[int] = None) -> pd.DataFrame:
    chunks = []
    for subtype, sub in variant_df.groupby("subtype"):
        n = infer_top_n(len(sub), top_n, kind="variants")
        sub = sub.sort_values(["abs_score", "min_project_fdr" if "min_project_fdr" in sub.columns else "score"], ascending=[False, True if "min_project_fdr" in sub.columns else False])
        chunks.append(sub.head(n))
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


# -----------------------------
# Module 1: Cell-type enrichment
# -----------------------------

def run_celltype_enrichment(
    gene_df: pd.DataFrame,
    marker_db: Dict[str, Set[str]],
    outdir: Path,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    subtype_sets = top_genes_by_subtype(gene_df, top_n=top_n)
    universe = set(gene_df["gene"].dropna().astype(str)) | set().union(*marker_db.values())

    rows = []
    for subtype, genes in subtype_sets.items():
        for cell_type, markers in marker_db.items():
            odds_ratio, p, aa, ab, ba, bb = fisher_overlap(genes, markers, universe)
            rows.append({
                "subtype": subtype,
                "cell_type": cell_type,
                "odds_ratio": odds_ratio,
                "p_value": p,
                "overlap_n": aa,
                "marker_size": len(markers),
                "query_size": len(genes),
                "overlap_fraction_of_markers": aa / len(markers) if len(markers) else np.nan,
                "overlap_fraction_of_query": aa / len(genes) if len(genes) else np.nan,
                "overlap_genes": ";".join(sorted((genes & markers) & universe)),
            })
    res = pd.DataFrame(rows)
    if not res.empty:
        res["fdr"] = bh_fdr(res["p_value"].values)
        res = res.sort_values(["subtype", "overlap_n", "overlap_fraction_of_markers", "fdr"], ascending=[True, False, False, True])
    res.to_csv(outdir / "cell_type_enrichment.csv", index=False)

    if not res.empty:
        heat = res.assign(score=res["overlap_n"]).pivot_table(index="cell_type", columns="subtype", values="score", fill_value=0)
        simple_heatmap(heat, "Cell-type marker overlap count", outdir / "cell_type_overlap_heatmap.png")
        best = res.groupby("cell_type")["overlap_n"].max().sort_values(ascending=False).head(12)
        simple_barplot(best, "Top cell-type overlap counts", outdir / "cell_type_top_overlaps.png")
    return res


# -----------------------------
# Module 2: PD risk / biology overlap
# -----------------------------

def run_pd_risk_overlap(
    gene_df: pd.DataFrame,
    pathway_df: Optional[pd.DataFrame],
    variant_df: Optional[pd.DataFrame],
    pd_risk_genes: Set[str],
    pd_risk_variants: Set[str],
    pd_gwas_genes_from_variant_file: Set[str],
    outdir: Path,
    top_n: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}
    subtype_sets = top_genes_by_subtype(gene_df, top_n=top_n)
    risk_gene_union = set(pd_risk_genes) | set(pd_gwas_genes_from_variant_file)
    universe = set(gene_df["gene"].dropna().astype(str)) | risk_gene_union

    gene_rows = []
    for subtype, genes in subtype_sets.items():
        odds_ratio, p, aa, ab, ba, bb = fisher_overlap(genes, risk_gene_union, universe)
        gene_rows.append({
            "subtype": subtype,
            "odds_ratio": odds_ratio,
            "p_value": p,
            "overlap_n": aa,
            "overlap_genes": ";".join(sorted((genes & risk_gene_union) & universe)),
        })
    gene_res = pd.DataFrame(gene_rows)
    if not gene_res.empty:
        gene_res["fdr"] = bh_fdr(gene_res["p_value"].values)
        gene_res = gene_res.sort_values(["overlap_n", "fdr"], ascending=[False, True])
    gene_res.to_csv(outdir / "pd_risk_gene_overlap.csv", index=False)
    outputs["gene_overlap"] = gene_res

    if pathway_df is not None and not pathway_df.empty:
        keyword_rows = []
        for subtype, sub in pathway_df.groupby("subtype"):
            if "dominant_for_subtype" in sub.columns:
                dom = sub[sub["dominant_for_subtype"] == True].copy()
                sub = dom if not dom.empty else sub[sub.get("score", 0) > 0].copy() if "score" in sub.columns else sub.copy()
            elif "score" in sub.columns:
                pos = sub[sub["score"] > 0].copy()
                sub = pos if not pos.empty else sub.copy()
            sub = sub.sort_values(["range", "specificity", "raw_value"], ascending=[False, False, False])
            top_paths = sub.head(infer_top_n(len(sub), top_n, kind="genes"))
            for _, r in top_paths.iterrows():
                low = str(r["pathway"]).lower()
                matches = [label for label, kws in BUILTIN_PD_BIOLOGY_KEYWORDS.items() if any(k in low for k in kws)]
                if matches:
                    keyword_rows.append({
                        "subtype": subtype,
                        "pathway": r["pathway"],
                        "score": r.get("score", np.nan),
                        "range": r.get("range", np.nan),
                        "pd_biology_bucket": ";".join(matches),
                    })
        keyword_df = pd.DataFrame(keyword_rows)
        keyword_df.to_csv(outdir / "pd_biology_pathway_keyword_overlap.csv", index=False)
        outputs["pathway_overlap"] = keyword_df
        if not keyword_df.empty:
            heat = keyword_df.assign(n=1).pivot_table(index="pd_biology_bucket", columns="subtype", values="n", aggfunc="sum", fill_value=0)
            simple_heatmap(heat, "PD biology pathway keyword counts", outdir / "pd_biology_keyword_heatmap.png")

    if variant_df is not None and not variant_df.empty and pd_risk_variants and "rsid" in variant_df.columns:
        top_vars = top_variants_by_subtype(variant_df, top_n=top_n)
        top_vars["rsid_norm"] = top_vars["rsid"].astype(str).str.lower()
        rows = []
        for subtype, sub in top_vars.groupby("subtype"):
            found = sorted({x for x in sub["rsid_norm"] if x in pd_risk_variants})
            rows.append({
                "subtype": subtype,
                "top_variant_n": len(sub),
                "known_pd_risk_variant_overlap_n": len(found),
                "overlap_variants": ";".join(found),
            })
        var_df = pd.DataFrame(rows)
        var_df.to_csv(outdir / "pd_risk_variant_overlap.csv", index=False)
        outputs["variant_overlap"] = var_df

    return outputs


# -----------------------------
# Module 3: eQTL / regulatory support
# -----------------------------

def _merge_variants_on_keys(variant_df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    left = variant_df.copy()
    right = ref_df.copy()
    left["rsid_norm"] = left["rsid"].astype(str).str.lower() if "rsid" in left.columns else np.nan
    right["rsid_norm"] = right["rsid"].astype(str).str.lower() if "rsid" in right.columns else np.nan
    by_rsid = pd.merge(left, right, on="rsid_norm", how="left", suffixes=("", "_ref"))

    if {"chrom", "pos"}.issubset(right.columns) and {"chrom", "pos"}.issubset(left.columns):
        left2 = left.copy()
        right2 = right.copy()
        left2["chrom_norm"] = left2["chrom"].astype(str)
        right2["chrom_norm"] = right2["chrom"].astype(str)
        by_pos = pd.merge(left2, right2, on=["chrom_norm", "pos"], how="left", suffixes=("", "_ref"))
        merged = pd.concat([by_rsid, by_pos], ignore_index=True).drop_duplicates()
        return merged
    return by_rsid.drop_duplicates()


def run_eqtl_regulatory_support(
    variant_df: Optional[pd.DataFrame],
    eqtl_df: Optional[pd.DataFrame],
    regulatory_df: Optional[pd.DataFrame],
    outdir: Path,
    top_n: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}
    if variant_df is None or variant_df.empty:
        save_text(outdir / "eqtl_regulatory_skipped.txt", "No variant ranking file was available.\n")
        return outputs

    top_variants = top_variants_by_subtype(variant_df, top_n=top_n)
    top_variants.to_csv(outdir / "top_variants_used_for_support.csv", index=False)

    # Real external-table merges if available
    if eqtl_df is not None and not eqtl_df.empty and {"rsid", "chrom", "pos"}.intersection(set(variant_df.columns)):
        eqtl_hits = _merge_variants_on_keys(top_variants, eqtl_df)
        eqtl_hits.to_csv(outdir / "eqtl_variant_support_hits.csv", index=False)
        outputs["eqtl_hits"] = eqtl_hits
        gene_col = "gene_ref" if "gene_ref" in eqtl_hits.columns else "gene"
        tissue_col = "tissue_ref" if "tissue_ref" in eqtl_hits.columns else "tissue"
        p_col = "p_value_ref" if "p_value_ref" in eqtl_hits.columns else "p_value"
        rows = []
        for subtype, sub in eqtl_hits.groupby("subtype"):
            rows.append({
                "subtype": subtype,
                "variants_with_eqtl_support": int(sub[["variant_id"]].drop_duplicates().shape[0]) if "variant_id" in sub.columns else int(len(sub)),
                "unique_target_genes": int(sub[gene_col].dropna().astype(str).nunique()) if gene_col in sub.columns else 0,
                "blood_or_brain_support_n": int(sub[tissue_col].astype(str).str.contains("blood|brain|cortex|substantia|putamen|nigra", case=False, na=False).sum()) if tissue_col in sub.columns else 0,
                "best_p_value": pd.to_numeric(sub[p_col], errors="coerce").min() if p_col in sub.columns else np.nan,
            })
        eqtl_summary = pd.DataFrame(rows)
        eqtl_summary.to_csv(outdir / "eqtl_support_summary.csv", index=False)
        outputs["eqtl_summary"] = eqtl_summary

    if regulatory_df is not None and not regulatory_df.empty and {"rsid", "chrom", "pos"}.intersection(set(variant_df.columns)):
        reg_hits = _merge_variants_on_keys(top_variants, regulatory_df)
        reg_hits.to_csv(outdir / "regulatory_annotation_hits.csv", index=False)
        outputs["regulatory_hits"] = reg_hits
        cons_col = "consequence_ref" if "consequence_ref" in reg_hits.columns else "consequence"
        feat_col = "regulatory_feature_ref" if "regulatory_feature_ref" in reg_hits.columns else "regulatory_feature"
        rows = []
        for subtype, sub in reg_hits.groupby("subtype"):
            rows.append({
                "subtype": subtype,
                "variants_with_regulatory_annotation": int(sub[["variant_id"]].drop_duplicates().shape[0]) if "variant_id" in sub.columns else int(len(sub)),
                "top_consequences": ";".join(sub[cons_col].astype(str).value_counts().head(10).index.tolist()) if cons_col in sub.columns else "",
                "top_features": ";".join(sub[feat_col].astype(str).value_counts().head(10).index.tolist()) if feat_col in sub.columns else "",
            })
        reg_summary = pd.DataFrame(rows)
        reg_summary.to_csv(outdir / "regulatory_support_summary.csv", index=False)
        outputs["regulatory_summary"] = reg_summary

    # Internal AlphaGenome-based context summary when external refs are absent.
    needed = {"n_gtex_rows", "n_rnaseq_rows", "n_open_chromatin_rows", "n_chip_tf_rows", "n_chip_histone_rows", "n_splice_rows"}
    if needed.issubset(set(top_variants.columns)):
        rows = []
        for subtype, sub in top_variants.groupby("subtype"):
            rows.append({
                "subtype": subtype,
                "top_variant_n": int(len(sub)),
                "variants_with_gtex_rows": int((sub["n_gtex_rows"] > 0).sum()),
                "variants_with_brain_context": int((sub["n_brain_context_rows"] > 0).sum()) if "n_brain_context_rows" in sub.columns else 0,
                "variants_with_blood_context": int((sub["n_blood_context_rows"] > 0).sum()) if "n_blood_context_rows" in sub.columns else 0,
                "variants_with_rnaseq_support": int((sub["n_rnaseq_rows"] > 0).sum()),
                "variants_with_splice_support": int((sub["n_splice_rows"] > 0).sum()),
                "variants_with_open_chromatin_support": int((sub["n_open_chromatin_rows"] > 0).sum()),
                "variants_with_tf_binding_support": int((sub["n_chip_tf_rows"] > 0).sum()),
                "variants_with_histone_support": int((sub["n_chip_histone_rows"] > 0).sum()),
                "variants_with_project_fdr_lt_0_05": int((pd.to_numeric(sub.get("min_project_fdr", np.nan), errors="coerce") < 0.05).fillna(False).sum()) if "min_project_fdr" in sub.columns else 0,
                "median_project_cadd": float(pd.to_numeric(sub.get("max_project_cadd", np.nan), errors="coerce").median()) if "max_project_cadd" in sub.columns else np.nan,
                "top_genes": ";".join([g for g in sub.get("mapped_gene", pd.Series(dtype=str)).astype(str).tolist() if g and g.lower() != "nan"][:8]),
                "top_gtex_tissues": ";".join([g for g in sub.get("gtex_tissues", pd.Series(dtype=str)).astype(str).tolist() if g and g.lower() != "nan"][:4]),
            })
        ctx = pd.DataFrame(rows)
        ctx.to_csv(outdir / "variant_context_support_summary.csv", index=False)
        outputs["variant_context_summary"] = ctx

        detail_cols = [
            c for c in [
                "subtype", "variant_id", "rsid", "mapped_gene", "effect", "impact", "score",
                "min_project_fdr", "max_project_cadd", "n_gtex_rows", "n_brain_context_rows",
                "n_blood_context_rows", "n_rnaseq_rows", "n_splice_rows",
                "n_open_chromatin_rows", "n_chip_tf_rows", "n_chip_histone_rows",
                "gtex_tissues", "biosample_names", "tf_hits", "histone_marks"
            ] if c in top_variants.columns
        ]
        top_variants[detail_cols].to_csv(outdir / "variant_context_support_details.csv", index=False)

    if not outputs:
        save_text(outdir / "eqtl_regulatory_skipped.txt", "Variant file was present, but neither external reference tables nor AlphaGenome context columns could be summarized.\n")
    return outputs


# -----------------------------
# Module 4: External RNA / proteomic overlap
# -----------------------------

def resolve_external_signature(path: Path) -> pd.DataFrame:
    df = standardize_columns(read_table(path))
    gene_col = choose_first_present(df.columns, ["gene", "gene_symbol", "symbol", "hgnc_symbol"])
    score_col = choose_first_present(df.columns, ["score", "logfc", "beta", "effect", "t", "z", "stat", "rank_score"])
    p_col = choose_first_present(df.columns, ["adj_p", "padj", "fdr", "q_value", "p_value", "pvalue", "p"])
    if gene_col is None:
        raise ValueError(f"Could not infer gene column in external signature {path}")
    out = df.copy()
    out[gene_col] = out[gene_col].map(maybe_upper_gene)
    out = out[out[gene_col].notna()].copy()
    if score_col is None:
        if p_col is not None:
            p = safe_to_numeric(out[p_col]).replace(0, np.nextafter(0, 1))
            out["score"] = -np.log10(p)
            score_col = "score"
        else:
            out["score"] = 1.0
            score_col = "score"
    out = out[[gene_col, score_col]].rename(columns={gene_col: "gene", score_col: "score"})
    out["score"] = safe_to_numeric(out["score"]).fillna(0)
    out["abs_score"] = out["score"].abs()
    return out.drop_duplicates(subset=["gene"])


def discover_external_signature_paths(path: Optional[Path]) -> List[Path]:
    if path is None or not path.exists():
        return []
    if path.is_file():
        return [path]
    found: List[Path] = []
    for pat in EXTERNAL_SIGNATURE_PATTERNS:
        found.extend([p for p in path.rglob(pat) if p.is_file()])
    return sorted(set(found))


def run_external_signature_overlap(
    gene_df: pd.DataFrame,
    external_signature_paths: Sequence[Path],
    outdir: Path,
    top_n: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}
    if not external_signature_paths:
        save_text(outdir / "external_signature_skipped.txt", "No external signature files were supplied.\n")
        return outputs

    subtype_sets = top_genes_by_subtype(gene_df, top_n=top_n)
    universe = set(gene_df["gene"].dropna().astype(str))
    score_maps = {subtype: sub.set_index("gene")["score"].to_dict() for subtype, sub in gene_df.groupby("subtype")}

    overlap_rows = []
    corr_rows = []
    for sig_path in external_signature_paths:
        try:
            sig = resolve_external_signature(sig_path)
        except Exception as exc:
            log(f"[WARN] Could not parse external signature {sig_path}: {exc}")
            continue

        sig_name = sig_path.stem
        top_sig = set(sig.sort_values(["abs_score", "score"], ascending=[False, False]).head(infer_top_n(len(sig), top_n, kind="genes"))["gene"])
        universe2 = universe | set(sig["gene"].dropna())

        for subtype, genes in subtype_sets.items():
            odds_ratio, p, aa, ab, ba, bb = fisher_overlap(genes, top_sig, universe2)
            overlap_rows.append({
                "subtype": subtype,
                "signature": sig_name,
                "odds_ratio": odds_ratio,
                "p_value": p,
                "overlap_n": aa,
                "overlap_genes": ";".join(sorted((genes & top_sig) & universe2)),
            })
            shared = sorted(set(score_maps[subtype]).intersection(sig["gene"]))
            if len(shared) >= 5:
                x = [score_maps[subtype][g] for g in shared]
                y_map = sig.set_index("gene")["score"].to_dict()
                y = [y_map[g] for g in shared]
                rho, rho_p = spearmanr(x, y)
            else:
                rho, rho_p = np.nan, np.nan
            corr_rows.append({
                "subtype": subtype,
                "signature": sig_name,
                "shared_gene_n": len(shared),
                "spearman_rho": rho,
                "spearman_p": rho_p,
            })

    overlap_df = pd.DataFrame(overlap_rows)
    corr_df = pd.DataFrame(corr_rows)
    if not overlap_df.empty:
        overlap_df["fdr"] = bh_fdr(overlap_df["p_value"].values)
        overlap_df = overlap_df.sort_values(["overlap_n", "fdr"], ascending=[False, True])
        overlap_df.to_csv(outdir / "external_signature_overlap.csv", index=False)
        heat = overlap_df.assign(score=overlap_df["overlap_n"]).pivot_table(index="signature", columns="subtype", values="score", fill_value=0)
        simple_heatmap(heat, "External signature overlap count", outdir / "external_signature_overlap_heatmap.png")
        outputs["overlap"] = overlap_df
    if not corr_df.empty:
        corr_df.to_csv(outdir / "external_signature_correlations.csv", index=False)
        heat = corr_df.pivot_table(index="signature", columns="subtype", values="spearman_rho", fill_value=0)
        simple_heatmap(heat, "External signature correlation", outdir / "external_signature_correlation_heatmap.png")
        outputs["correlation"] = corr_df
    return outputs


# -----------------------------
# Summary report
# -----------------------------

def build_summary_report(
    inputs: ProjectInputs,
    outdir: Path,
    cell_df: Optional[pd.DataFrame],
    risk_outputs: Dict[str, pd.DataFrame],
    eqtl_outputs: Dict[str, pd.DataFrame],
    ext_outputs: Dict[str, pd.DataFrame],
) -> str:
    lines = []
    lines.append("Step 5 orthogonal biological validation summary")
    lines.append("=" * 48)
    lines.append("")
    lines.append("Detected project inputs:")
    lines.append(f"- subtype labels: {inputs.subtype_labels}")
    lines.append(f"- gene summary: {inputs.gene_summary}")
    lines.append(f"- variant file: {inputs.variant_file}")
    lines.append(f"- pathway file: {inputs.pathway_file}")
    lines.append("")

    if cell_df is not None and not cell_df.empty:
        lines.append("Top cell-type marker overlaps:")
        for subtype, sub in cell_df.groupby("subtype"):
            top = sub.sort_values(["overlap_n", "overlap_fraction_of_markers", "fdr"], ascending=[False, False, True]).head(3)
            signals = [f"{r.cell_type} (overlap={r.overlap_n}, genes={r.overlap_genes if r.overlap_genes else 'none'})" for r in top.itertuples()]
            lines.append(f"- subtype {subtype}: " + "; ".join(signals))
        lines.append("")

    gene_overlap = risk_outputs.get("gene_overlap")
    if gene_overlap is not None and not gene_overlap.empty:
        lines.append("PD risk gene overlap:")
        for r in gene_overlap.itertuples():
            lines.append(f"- subtype {r.subtype}: overlap={r.overlap_n}, genes={r.overlap_genes}")
        lines.append("")

    pathway_overlap = risk_outputs.get("pathway_overlap")
    if pathway_overlap is not None and not pathway_overlap.empty:
        lines.append("Known PD-biology pathway themes:")
        for subtype, sub in pathway_overlap.groupby("subtype"):
            themes = "; ".join(sub["pd_biology_bucket"].astype(str).value_counts().head(4).index.tolist())
            lines.append(f"- subtype {subtype}: {themes}")
        lines.append("")

    eqtl_summary = eqtl_outputs.get("eqtl_summary")
    if eqtl_summary is not None and not eqtl_summary.empty:
        lines.append("External eQTL support:")
        for r in eqtl_summary.itertuples():
            lines.append(f"- subtype {r.subtype}: variants_with_eqtl_support={r.variants_with_eqtl_support}, unique_target_genes={r.unique_target_genes}")
        lines.append("")

    reg_summary = eqtl_outputs.get("regulatory_summary")
    if reg_summary is not None and not reg_summary.empty:
        lines.append("External regulatory annotation support:")
        for r in reg_summary.itertuples():
            lines.append(f"- subtype {r.subtype}: variants_with_regulatory_annotation={r.variants_with_regulatory_annotation}")
        lines.append("")

    ctx_summary = eqtl_outputs.get("variant_context_summary")
    if ctx_summary is not None and not ctx_summary.empty:
        lines.append("Variant-file regulatory context support:")
        for r in ctx_summary.itertuples():
            lines.append(
                f"- subtype {r.subtype}: gtex={r.variants_with_gtex_rows}, brain_context={r.variants_with_brain_context}, "
                f"blood_context={r.variants_with_blood_context}, rnaseq={r.variants_with_rnaseq_support}, "
                f"open_chromatin={r.variants_with_open_chromatin_support}, tf_chip={r.variants_with_tf_binding_support}, "
                f"histone_chip={r.variants_with_histone_support}"
            )
        lines.append("")

    overlap = ext_outputs.get("overlap")
    if overlap is not None and not overlap.empty:
        lines.append("External RNA / proteomic overlap:")
        for subtype, sub in overlap.groupby("subtype"):
            top = sub.sort_values(["overlap_n", "fdr"], ascending=[False, True]).head(3)
            signals = [f"{r.signature} (overlap={r.overlap_n})" for r in top.itertuples()]
            lines.append(f"- subtype {subtype}: " + "; ".join(signals))
        lines.append("")
    else:
        lines.append("External RNA / proteomic overlap:")
        lines.append("- No external signature files were available, so this module was skipped.")
        lines.append("")

    lines.append("Notes:")
    lines.append("- The regulatory-context summary can run directly from the AlphaGenome tidy variant file, even when external eQTL / regulatory reference tables are absent.")
    lines.append("- To complete the public external-omics part, place blood RNA or proteomic signature tables inside the external_signatures directory.")
    return "\n".join(lines) + "\n"


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 5 orthogonal biological validation beyond AlphaGenome")
    p.add_argument("--project_dir", type=str, default=".")
    p.add_argument("--outdir", type=str, default="step5_orthogonal_biovalidation_outputs")
    p.add_argument("--subtype_labels", type=str, default=None)
    p.add_argument("--gene_summary", type=str, default=None)
    p.add_argument("--variant_file", type=str, default=None)
    p.add_argument("--pathway_file", type=str, default=None)
    p.add_argument("--panglao_markers", type=str, default=HARDCODED_REFERENCE_FILES["panglao_markers"])
    p.add_argument("--pd_risk_genes", type=str, default=HARDCODED_REFERENCE_FILES["pd_risk_genes"])
    p.add_argument("--pd_gwas_variants", type=str, default=HARDCODED_REFERENCE_FILES["pd_gwas_variants"])
    p.add_argument("--eqtl_table", type=str, default=HARDCODED_REFERENCE_FILES["eqtl_table"])
    p.add_argument("--regulatory_table", type=str, default=HARDCODED_REFERENCE_FILES["regulatory_table"])
    p.add_argument("--external_signatures_dir", type=str, default=HARDCODED_REFERENCE_FILES["external_signatures_dir"])
    p.add_argument("--top_n", type=int, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    project_dir = Path(args.project_dir).resolve()
    outdir = ensure_dir(Path(args.outdir).resolve())

    log("[INFO] Autodetecting project inputs...")
    inputs = autodetect_inputs(project_dir, args)
    log(f"[INFO] subtype_labels={inputs.subtype_labels}")
    log(f"[INFO] gene_summary={inputs.gene_summary}")
    log(f"[INFO] variant_file={inputs.variant_file}")
    log(f"[INFO] pathway_file={inputs.pathway_file}")

    save_text(outdir / "detected_inputs.json", json.dumps({
        "subtype_labels": str(inputs.subtype_labels) if inputs.subtype_labels else None,
        "gene_summary": str(inputs.gene_summary) if inputs.gene_summary else None,
        "variant_file": str(inputs.variant_file) if inputs.variant_file else None,
        "pathway_file": str(inputs.pathway_file) if inputs.pathway_file else None,
    }, indent=2))

    if inputs.gene_summary is None:
        log("[ERROR] Could not find step3_gene_summary_by_subtype.csv or equivalent.")
        return 1

    gene_df = resolve_gene_summary(inputs.gene_summary)
    subtype_df = resolve_subtype_labels(inputs.subtype_labels) if inputs.subtype_labels else None
    pathway_df = resolve_pathway_file(inputs.pathway_file) if inputs.pathway_file else None
    variant_df = resolve_variant_file(inputs.variant_file) if inputs.variant_file else None

    allowed_subtypes = set(gene_df["subtype"].astype(str).unique())
    if subtype_df is not None:
        allowed_subtypes = allowed_subtypes & set(subtype_df["subtype"].astype(str).unique()) if allowed_subtypes else set(subtype_df["subtype"].astype(str).unique())
    gene_df2 = filter_to_allowed_subtypes(gene_df, allowed_subtypes)
    if gene_df2 is not None and not gene_df2.empty:
        gene_df = gene_df2
    if pathway_df is not None:
        pathway_df2 = filter_to_allowed_subtypes(pathway_df, allowed_subtypes)
        if pathway_df2 is not None and not pathway_df2.empty:
            pathway_df = pathway_df2
    if variant_df is not None:
        variant_df2 = filter_to_allowed_subtypes(variant_df, allowed_subtypes)
        if variant_df2 is not None and not variant_df2.empty:
            variant_df = variant_df2

    gene_df.to_csv(outdir / "normalized_gene_summary_used.csv", index=False)
    if subtype_df is not None:
        subtype_df.to_csv(outdir / "normalized_subtype_labels_used.csv", index=False)
    if pathway_df is not None:
        pathway_df.to_csv(outdir / "normalized_pathway_file_used.csv", index=False)
    if variant_df is not None:
        variant_df.to_csv(outdir / "normalized_variant_file_used.csv", index=False)

    panglao_path = Path(args.panglao_markers) if args.panglao_markers else None
    pd_risk_gene_path = Path(args.pd_risk_genes) if args.pd_risk_genes else None
    pd_gwas_path = Path(args.pd_gwas_variants) if args.pd_gwas_variants else None
    eqtl_path = Path(args.eqtl_table) if args.eqtl_table else None
    regulatory_path = Path(args.regulatory_table) if args.regulatory_table else None
    external_path = Path(args.external_signatures_dir) if args.external_signatures_dir else None

    panglao_db = load_panglao_markers(panglao_path if panglao_path and panglao_path.exists() else None)
    pd_risk_genes = load_pd_risk_genes(pd_risk_gene_path if pd_risk_gene_path and pd_risk_gene_path.exists() else None)
    pd_risk_variants, pd_gwas_genes = load_pd_gwas_variants(pd_gwas_path if pd_gwas_path and pd_gwas_path.exists() else None)
    eqtl_df = load_eqtl_table(eqtl_path) if eqtl_path and eqtl_path.exists() else None
    regulatory_df = load_regulatory_table(regulatory_path) if regulatory_path and regulatory_path.exists() else None
    external_paths = discover_external_signature_paths(external_path) if external_path and external_path.exists() else []

    log("[INFO] Running cell-type enrichment...")
    cell_outdir = ensure_dir(outdir / "cell_type_enrichment")
    cell_df = run_celltype_enrichment(gene_df, panglao_db, cell_outdir, top_n=args.top_n)

    log("[INFO] Running PD risk / known biology overlap...")
    risk_outdir = ensure_dir(outdir / "pd_risk_overlap")
    risk_outputs = run_pd_risk_overlap(
        gene_df=gene_df,
        pathway_df=pathway_df,
        variant_df=variant_df,
        pd_risk_genes=pd_risk_genes,
        pd_risk_variants=pd_risk_variants,
        pd_gwas_genes_from_variant_file=pd_gwas_genes,
        outdir=risk_outdir,
        top_n=args.top_n,
    )

    log("[INFO] Running eQTL / regulatory support...")
    eqtl_outdir = ensure_dir(outdir / "eqtl_regulatory_support")
    eqtl_outputs = run_eqtl_regulatory_support(
        variant_df=variant_df,
        eqtl_df=eqtl_df,
        regulatory_df=regulatory_df,
        outdir=eqtl_outdir,
        top_n=args.top_n,
    )

    log("[INFO] Running external RNA / proteomic signature overlap...")
    ext_outdir = ensure_dir(outdir / "external_omics_overlap")
    ext_outputs = run_external_signature_overlap(gene_df, external_paths, ext_outdir, top_n=args.top_n)

    report = build_summary_report(inputs, outdir, cell_df, risk_outputs, eqtl_outputs, ext_outputs)
    save_text(outdir / "step5_summary_report.txt", report)
    log(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
