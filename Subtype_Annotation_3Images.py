import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ============================================================
# PAPER FIGURE GENERATION FILE
# ============================================================
# This file creates all 3 paper figures:
#
# 1. annotation_gene_pipeline.png
# 2. top_genes_by_subtype.png
# 3. pathway_summary_subtypes.png
#
# Make sure gene_summary_by_subtype.csv is in the same folder
# as this script before running it.
# ============================================================


# ============================================================
# FONT SIZE SETTINGS
# All non-title text is now the same size.
# Titles are larger.
# ============================================================

BODY_FS = 24
TITLE_FS = 34
SUBTITLE_FS = 26


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def add_box(ax, xy, w, h, text, fc, ec="black", fontsize=BODY_FS, lw=2, rounding=0.02):
    x, y = xy
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True
    )
    return box


def add_arrow(ax, start, end, color="#4A7EBB", lw=2.5, style="-|>", mutation_scale=18):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=mutation_scale,
        linewidth=lw,
        color=color,
        connectionstyle="arc3"
    )
    ax.add_patch(arrow)


def add_panel(ax, x, y, w, h, title, body, facecolor, edgecolor="black"):
    panel = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=2,
        edgecolor=edgecolor,
        facecolor=facecolor
    )
    ax.add_patch(panel)

    ax.text(
        x + w / 2,
        y + h - 0.04,
        title,
        ha="center",
        va="top",
        fontsize=BODY_FS,
        fontweight="bold"
    )

    ax.text(
        x + 0.03,
        y + h - 0.12,
        body,
        ha="left",
        va="top",
        fontsize=BODY_FS,
        wrap=True
    )


# ============================================================
# FIGURE 1: annotation_gene_pipeline.png
# ============================================================

def make_annotation_gene_pipeline():
    fig, ax = plt.subplots(figsize=(28, 16))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(
        0.5, 0.97,
        "Biological Interpretation Pipeline After Genetic Subtyping",
        ha="center", va="center",
        fontsize=TITLE_FS, fontweight="bold"
    )
    ax.text(
        0.5, 0.935,
        "From subtype labels to gene-level comparison and pathway-based mechanistic interpretation",
        ha="center", va="center",
        fontsize=SUBTITLE_FS
    )

    # Colors
    c_subtype = "#DCEAF7"
    c_annot = "#FCE5CD"
    c_gene = "#E2F0D9"
    c_stats = "#FFF2CC"
    c_enrich = "#EADCF8"
    c_final = "#F4CCCC"

    # Larger boxes
    w, h = 0.18, 0.16
    y1 = 0.70

    # Top row
    add_box(
        ax, (0.03, y1), w, h,
        "Subtype Labels\nfrom t-SNE + KMeans\n\n3 inferred groups:\n0, 1, 2",
        c_subtype, fontsize=BODY_FS
    )

    add_box(
        ax, (0.27, y1), w, h,
        "Variant Annotation\nwith MyVariant\n\n6,895 usable variants\nHGVS conversion + gene/effect info",
        c_annot, fontsize=BODY_FS
    )

    add_box(
        ax, (0.51, y1), w, h,
        "SNP-to-Gene Mapping\n\n5,079 variant columns\nlinked to gene names",
        c_gene, fontsize=BODY_FS
    )

    add_box(
        ax, (0.75, y1), w, h,
        "Patient-by-Gene Matrix\n\n733 patients × 141 genes\n1 = at least one variant\nin that gene",
        c_gene, fontsize=BODY_FS
    )

    # Bottom row
    y2 = 0.38

    add_box(
        ax, (0.06, y2), w, h,
        "Gene-Level Subtype Comparison\n\nCompare carrier frequency\nacross subtype 0, 1, and 2",
        c_stats, fontsize=BODY_FS
    )

    add_box(
        ax, (0.30, y2), w, h,
        "Fisher Exact Testing\n\nTest whether genes are\nenriched in one subtype\nvs the others",
        c_stats, fontsize=BODY_FS
    )

    add_box(
        ax, (0.54, y2), w, h,
        "Subtype Gene Lists\n\nCreate a ranked gene list\nfor each subtype",
        c_enrich, fontsize=BODY_FS
    )

    add_box(
        ax, (0.78, y2), w, h,
        "Pathway Enrichment\nwith GSEApy / Enrichr\n\nGO, KEGG, Reactome",
        c_enrich, fontsize=BODY_FS
    )

    # Final box
    add_box(
        ax, (0.20, 0.08), 0.60, 0.18,
        "Candidate Mechanistic Subtypes\n\n"
        "Subtype 0: autophagy / mitophagy\n"
        "Subtype 1: vesicle trafficking / Golgi biology\n"
        "Subtype 2: dopamine signaling / lysosomal-autophagy / ion homeostasis",
        c_final, fontsize=BODY_FS
    )

    # Arrows
    add_arrow(ax, (0.21, y1 + h / 2), (0.27, y1 + h / 2))
    add_arrow(ax, (0.45, y1 + h / 2), (0.51, y1 + h / 2))
    add_arrow(ax, (0.69, y1 + h / 2), (0.75, y1 + h / 2))

    add_arrow(ax, (0.84, y1), (0.16, y2 + h), style="-|>", mutation_scale=18)
    add_arrow(ax, (0.24, y2 + h / 2), (0.30, y2 + h / 2))
    add_arrow(ax, (0.48, y2 + h / 2), (0.54, y2 + h / 2))
    add_arrow(ax, (0.72, y2 + h / 2), (0.78, y2 + h / 2))

    add_arrow(ax, (0.87, y2), (0.80, 0.17), style="-|>", mutation_scale=18)

    ax.text(
        0.5, 0.02,
        "This stage translates mathematical clusters into biologically interpretable subtype themes.",
        ha="center", va="center",
        fontsize=BODY_FS
    )

    plt.tight_layout()
    plt.savefig("annotation_gene_pipeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# FIGURE 2: top_genes_by_subtype.png
# ============================================================

def make_top_genes_by_subtype():
    df = pd.read_csv("gene_summary_by_subtype.csv")

    required_cols = {"GENE", "Dominant_Subtype", "MaxMinFreqDiff"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in gene_summary_by_subtype.csv: {missing}")

    TOP_N_PER_SUBTYPE = 6

    subtype_dfs = {}
    for subtype in [0, 1, 2]:
        sub_df = (
            df[df["Dominant_Subtype"] == subtype]
            .sort_values("MaxMinFreqDiff", ascending=False)
            .head(TOP_N_PER_SUBTYPE)
            .sort_values("MaxMinFreqDiff", ascending=True)
        )
        subtype_dfs[subtype] = sub_df

    fig, axes = plt.subplots(1, 3, figsize=(28, 14), sharex=True)

    color_map = {
        0: "#D55E5E",
        1: "#4C9F70",
        2: "#4A7EBB"
    }

    for ax, subtype in zip(axes, [0, 1, 2]):
        sub_df = subtype_dfs[subtype]

        ax.barh(
            sub_df["GENE"],
            sub_df["MaxMinFreqDiff"],
            color=color_map[subtype],
            edgecolor="black"
        )

        ax.set_title(f"Subtype {subtype}", fontsize=BODY_FS, fontweight="bold")
        ax.set_xlabel("Max subtype frequency difference", fontsize=BODY_FS)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.tick_params(axis="y", labelsize=BODY_FS)
        ax.tick_params(axis="x", labelsize=BODY_FS)

        for i, v in enumerate(sub_df["MaxMinFreqDiff"]):
            ax.text(v + 0.0015, i, f"{v:.3f}", va="center", fontsize=BODY_FS)

    axes[0].set_ylabel("Gene", fontsize=BODY_FS)

    fig.suptitle(
        "Top Genes by Subtype Frequency Difference",
        fontsize=TITLE_FS, fontweight="bold", y=0.98
    )
    fig.text(
        0.5, 0.93,
        f"Top {TOP_N_PER_SUBTYPE} genes per subtype from gene_summary_by_subtype.csv, grouped by dominant subtype",
        ha="center", fontsize=SUBTITLE_FS
    )

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig("top_genes_by_subtype.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# FIGURE 3: pathway_summary_subtypes.png
# ============================================================

def make_pathway_summary_subtypes():
    fig, ax = plt.subplots(figsize=(30, 16))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.97,
        "Pathway Summary of Candidate Mechanistic Subtypes",
        ha="center", va="center",
        fontsize=TITLE_FS, fontweight="bold"
    )
    ax.text(
        0.5, 0.93,
        "Top enrichment patterns after variant annotation, gene mapping, and subtype-specific pathway analysis",
        ha="center", va="center",
        fontsize=SUBTITLE_FS
    )

    sub0_text = (
        "Main theme:\n"
        "Autophagy / Mitophagy\n\n"
        "Top pathways:\n"
        "• Selective autophagy\n"
        "• Macroautophagy\n"
        "• Autophagy\n"
        "• Pexophagy\n"
        "• Chaperone-mediated autophagy\n"
        "• PINK1-PRKN mediated mitophagy\n\n"
        "Interpretation:\n"
        "Subtype 0 is most consistent with altered\n"
        "intracellular waste removal and recycling."
    )

    sub1_text = (
        "Main theme:\n"
        "Vesicle Trafficking / Golgi Biology\n\n"
        "Top pathways:\n"
        "• Trans-Golgi network vesicle budding\n"
        "• Golgi-associated vesicle biogenesis\n"
        "• Innate immune system\n"
        "• Neutrophil degranulation\n"
        "• Dopamine receptor-associated signaling\n"
        "• Protein handling\n\n"
        "Interpretation:\n"
        "Subtype 1 is most consistent with altered\n"
        "protein sorting, trafficking, and cellular stress."
    )

    sub2_text = (
        "Main theme:\n"
        "Dopamine Signaling / Lysosomal-Autophagy /\n"
        "Ion Homeostasis\n\n"
        "Top pathways:\n"
        "• Dopamine receptors\n"
        "• Chaperone-mediated autophagy\n"
        "• Other interleukin signaling\n"
        "• Amine ligand-binding receptors\n"
        "• Ion homeostasis\n"
        "• Ion transport by P-type ATPases\n\n"
        "Interpretation:\n"
        "Subtype 2 is most consistent with neuronal\n"
        "signaling and cellular maintenance biology."
    )

    add_panel(ax, 0.03, 0.10, 0.29, 0.78, "Subtype 0", sub0_text, "#F4CCCC")
    add_panel(ax, 0.355, 0.10, 0.29, 0.78, "Subtype 1", sub1_text, "#D9EAD3")
    add_panel(ax, 0.68, 0.10, 0.29, 0.78, "Subtype 2", sub2_text, "#CFE2F3")

    plt.tight_layout()
    plt.savefig("pathway_summary_subtypes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# RUN ALL 3 FIGURE FUNCTIONS
# ============================================================

if __name__ == "__main__":
    make_annotation_gene_pipeline()
    make_top_genes_by_subtype()
    make_pathway_summary_subtypes()
    print("Saved annotation_gene_pipeline.png")
    print("Saved top_genes_by_subtype.png")
    print("Saved pathway_summary_subtypes.png")