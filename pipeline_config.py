from pathlib import Path

# ============================================================
# FROZEN PIPELINE CONFIG
# Parkinson's Disease genetic subtype project
# Final frozen choice: k = 3
# ============================================================

# Project root. Change this if your scripts/data live elsewhere.
PROJECT_ROOT = Path(".")

# Optional explicit Python executable. Leave as None to use the same Python
# that launches run_frozen_pipeline.py.
PYTHON_EXECUTABLE = None

# ----------------------------
# Frozen scientific choices
# ----------------------------
FINAL_K = 3
RANDOM_STATE = 123
HIGH_CONFIDENCE_THRESHOLD = 0.80
PRIMARY_STEP4_SCRIPT = "Step4_with_ancestry.py"

# External validation is intentionally kept OUTSIDE the frozen core runner.
# Run it separately as a standalone validation analysis when needed.
STANDALONE_EXTERNAL_VALIDATION_SCRIPT = "External_validation_2.py"

# ----------------------------
# Stage toggles
# ----------------------------
RUN_STEP1 = True
RUN_STEP2 = True
RUN_STEP3 = True
RUN_STEP4_PRIMARY = True
RUN_STEP5 = True
RUN_STEP6_LOCKED_MODEL = True
RUN_STEP6_ALPHAGENOME = False   # expensive / API-key dependent by default
RUN_ORTHOGONAL_BIOVALIDATION = True

# Whether the runner should stop immediately on the first failed stage.
STOP_ON_ERROR = True

# Whether the runner should create compatibility copies for older scripts that
# still expect legacy file names.
ALLOW_COMPATIBILITY_ALIASES = True

# ----------------------------
# Canonical scripts used by the frozen core pipeline
# ----------------------------
SCRIPTS = {
    "step1": "Step1.py",
    "step2": "Step2.py",
    "step3": "Step3.py",
    "step4_primary": PRIMARY_STEP4_SCRIPT,
    "step5": "Step5.py",
    "step6_locked_model": "locked_subtype_model.py",
    "step6_alphagenome": "step6_AlphaGenome.py",
    "step6_orthogonal_biovalidation": "Orthogonal_biovalidation_projectwired.py",
}

# ----------------------------
# Canonical file names
# These are the names the frozen project should conceptually use.
# ----------------------------
CANONICAL_FILES = {
    # Step 1 outputs
    "reactome_mapping": "reactome_gene_to_pathway_mapping.csv",
    "pathway_mapping_qc": "pathway_mapping_qc.csv",
    "pathway_burden_matrix": "patient_by_pathway_burden.csv",

    # Step 2 outputs
    "clinical_dataset_final": "step2_clinical_utility_dataset_expanded.csv",
    "longitudinal_updrs3": "step2_longitudinal_updrs3_dataset.csv",
    "baseline_year2_updrs3": "step2_updrs3_baseline_year2_dataset.csv",
    "baseline_nonmotor": "step2_baseline_nonmotor_dataset.csv",

    # Step 3 outputs (final k=3)
    "subtypes": "step3_patient_subtypes.csv",
    "subtypes_with_confidence": "step3_patient_subtypes_with_confidence.csv",
    "subtypes_high_confidence": "step3_high_confidence_patient_subtypes.csv",
    "pathway_signatures": "step3_cluster_pathway_signatures.csv",
    "gene_summary_by_subtype": "step3_gene_summary_by_subtype.csv",
    "subtypes_with_genes": "step3_patient_subtypes_with_genes.csv",
    "tsne_tuning_summary": "step3_tsne_tuning_summary.csv",
    "k_comparison_summary": "step3_k3_k4_model_comparison.csv",

    # Step 4 / Step 5 / Step 6 key outputs
    "step4_output_dir": "step4_outputs",
    "step5_output_dir": "step5_outputs_k=3",
    "locked_model_output_dir": "step6_locked_outputs_k3",
    "alphagenome_output_dir": "step6_alphagenome_outputs_hg38",
}

# ----------------------------
# Compatibility aliases
# These are copies the runner can create so older scripts still run while you
# transition everything to the canonical filenames above.
#
# Format: (source_filename, alias_filename)
# ----------------------------
COMPATIBILITY_ALIASES = [
    # Step 2 -> older Step 4 scripts may look for this shorter name
    ("step2_clinical_utility_dataset_expanded.csv", "step2_clinical_utility_dataset.csv"),

    # Helpful explicit k=3 aliases
    ("step3_patient_subtypes.csv", "step3_k3_patient_subtypes.csv"),
    ("step3_patient_subtypes_with_confidence.csv", "step3_k3_patient_subtypes_with_confidence.csv"),
    ("step3_high_confidence_patient_subtypes.csv", "step3_k3_high_confidence_patient_subtypes.csv"),

    # Temporary legacy compatibility for scripts that still hardcode k=4 names.
    # These are only aliases so old scripts keep running; the actual frozen
    # scientific choice remains k = 3.
    ("step3_patient_subtypes.csv", "step3_k4_patient_subtypes.csv"),
    ("step3_patient_subtypes_with_confidence.csv", "step3_k4_patient_subtypes_with_confidence.csv"),
]

# ----------------------------
# Simple sanity checks the runner can use.
# Format: script_name -> expected text snippet(s) that should appear.
# ----------------------------
SANITY_TEXT_CHECKS = {
    "Step3.py": ["final_k_chosen = 3"],
    "Step5.py": ["final_k_chosen = 3"],
    "locked_subtype_model.py": ["step6_locked_outputs_k3"],
}

# ----------------------------
# Manifest written by the runner at the end.
# ----------------------------
MANIFEST_FILENAME = "frozen_pipeline_manifest.json"
