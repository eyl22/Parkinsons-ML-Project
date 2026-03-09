# ============================================================
# MINI DEBUG BLOCK FOR MoCA, UPSIT, AND FALLS/FREEZING
# ============================================================

import pandas as pd

subtypes = pd.read_csv("patient_level_subtype_assignments.csv")
subtypes["PATNO"] = pd.to_numeric(subtypes["PATNO"], errors="coerce")
subtypes = subtypes.dropna(subset=["PATNO"]).copy()
subtypes["PATNO"] = subtypes["PATNO"].astype(int)

def debug_file(df, name, score_cols):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print("\nColumns:")
    print(df.columns.tolist())

    if "EVENT_ID" in df.columns:
        print("\nEVENT_ID counts:")
        print(df["EVENT_ID"].value_counts(dropna=False).head(30))

    for col in score_cols:
        if col in df.columns:
            print(f"\nNon-missing counts for {col} by EVENT_ID:")
            print(df.groupby("EVENT_ID")[col].apply(lambda x: x.notna().sum()).sort_values(ascending=False).head(30))
        else:
            print(f"\nColumn not found: {col}")


# -------------------------
# MoCA
# -------------------------
moca_debug = pd.read_csv("Montreal_Cognitive_Assessment__MoCA__08Mar2026.csv", low_memory=False)
moca_debug["PATNO"] = pd.to_numeric(moca_debug["PATNO"], errors="coerce")
moca_debug = moca_debug[moca_debug["PATNO"].isin(subtypes["PATNO"])].copy()

debug_file(
    moca_debug,
    "MoCA DEBUG",
    ["MCATOT"]
)


# -------------------------
# UPSIT
# -------------------------
upsit_debug = pd.read_csv("University_of_Pennsylvania_Smell_Identification_Test_UPSIT_08Mar2026.csv", low_memory=False)
upsit_debug["PATNO"] = pd.to_numeric(upsit_debug["PATNO"], errors="coerce")
upsit_debug = upsit_debug[upsit_debug["PATNO"].isin(subtypes["PATNO"])].copy()

debug_file(
    upsit_debug,
    "UPSIT DEBUG",
    ["TOTAL_CORRECT", "UPSIT_PRCNTGE"]
)


# -------------------------
# Falls / Freezing
# -------------------------
falls_debug = pd.read_csv("Determination_of_Freezing_and_Falls_08Mar2026.csv", low_memory=False)
falls_debug["PATNO"] = pd.to_numeric(falls_debug["PATNO"], errors="coerce")
falls_debug = falls_debug[falls_debug["PATNO"].isin(subtypes["PATNO"])].copy()

debug_file(
    falls_debug,
    "Falls / Freezing DEBUG",
    ["FRZGT1W", "FLNFR1W", "FRZGT12M", "FLNFR12M"]
)