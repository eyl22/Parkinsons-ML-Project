import pandas as pd
import numpy as np

# ============================================================
# STEP 2: CLINICAL DATA INTEGRATION & PREPROCESSING
# Expanded version with motor, non-motor, covariates, ancestry PCs,
# LEDD, and medication-state information
# ============================================================

# ------------------------------------------------------------
# 1. FILE PATHS
# ------------------------------------------------------------
SUBTYPE_FILE = "patient_level_subtype_assignments.csv"

UPDRS3_FILE = "MDS-UPDRS_Part_III_08Mar2026.csv"
DEMOGRAPHICS_FILE = "Demographics_08Mar2026.csv"
AGE_FILE = "Age_at_visit_08Mar2026.csv"
PDHX_FILE = "PD_Diagnosis_History_08Mar2026.csv"
LEDD_FILE = "LEDD_Concomitant_Medication_Log_08Mar2026.csv"
ANCESTRY_FILE = "PPMI_Project_9001_20250624_08Mar2026.csv"

MOCA_FILE = "Montreal_Cognitive_Assessment__MoCA__08Mar2026.csv"
SCOPA_FILE = "SCOPA-AUT_08Mar2026.csv"
EPWORTH_FILE = "Epworth_Sleepiness_Scale_08Mar2026.csv"
RBD_FILE = "REM_Sleep_Behavior_Disorder_Questionnaire_08Mar2026.csv"
GDS_FILE = "Geriatric_Depression_Scale__Short_Version__08Mar2026.csv"
UPSIT_FILE = "University_of_Pennsylvania_Smell_Identification_Test_UPSIT_08Mar2026.csv"
FALLS_FILE = "Determination_of_Freezing_and_Falls_08Mar2026.csv"

OUTPUT_FINAL = "step2_clinical_utility_dataset_expanded.csv"
OUTPUT_LONG = "step2_longitudinal_updrs3_dataset.csv"
OUTPUT_WIDE = "step2_updrs3_baseline_year2_dataset.csv"
OUTPUT_NONMOTOR = "step2_baseline_nonmotor_dataset.csv"


# ------------------------------------------------------------
# 2. HELPERS
# ------------------------------------------------------------
def parse_mmYYYY(series):
    return pd.to_datetime(series, format="%m/%Y", errors="coerce")


def print_shape(name, df):
    print(f"{name}: {df.shape[0]} rows x {df.shape[1]} cols")


def safe_read_csv(path, low_memory=False):
    try:
        return pd.read_csv(path, low_memory=low_memory)
    except FileNotFoundError:
        print(f"WARNING: file not found -> {path}")
        return None


def choose_best_updrs3_visit_row(df):
    """
    Choose one row per PATNO + EVENT_ID from MDS-UPDRS Part III.

    Ranking logic:
    1. Prefer OFF exam rows if available
    2. Prefer rows with non-missing NP3TOT
    3. Prefer rows with non-missing EXAMDT
    4. Keep first remaining row after sorting
    """
    temp = df.copy()

    temp["prefer_off"] = 0
    temp.loc[temp["OFFEXAM"] == 1, "prefer_off"] = 2
    temp.loc[temp["PDSTATE"].astype(str).str.upper() == "OFF", "prefer_off"] = 2

    temp["has_np3tot"] = temp["NP3TOT"].notna().astype(int)
    temp["has_examdt"] = temp["EXAMDT"].notna().astype(int)

    sort_cols = ["PATNO", "EVENT_ID", "prefer_off", "has_np3tot", "has_examdt"]
    ascending = [True, True, False, False, False]

    temp = temp.sort_values(sort_cols, ascending=ascending)
    temp = temp.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first")

    temp = temp.drop(columns=["prefer_off", "has_np3tot", "has_examdt"])
    return temp


def choose_best_generic_visit_row(df, score_col=None, date_col=None):
    """
    Generic chooser for one row per PATNO + EVENT_ID.
    Prefer non-missing score, then non-missing date.
    """
    temp = df.copy()

    if score_col is not None and score_col in temp.columns:
        temp["has_score"] = temp[score_col].notna().astype(int)
    else:
        temp["has_score"] = 0

    if date_col is not None and date_col in temp.columns:
        temp["has_date"] = temp[date_col].notna().astype(int)
    else:
        temp["has_date"] = 0

    temp = temp.sort_values(
        ["PATNO", "EVENT_ID", "has_score", "has_date"],
        ascending=[True, True, False, False]
    )
    temp = temp.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first")
    temp = temp.drop(columns=["has_score", "has_date"])
    return temp


def find_first_existing_column(df, candidates, required=False, label="column"):
    for col in candidates:
        if col in df.columns:
            return col
    if required:
        raise ValueError(f"Could not find {label}. Tried: {candidates}")
    return None


def extract_baseline_score(file_path, dataset_name, candidate_score_cols):
    """
    Reads a clinical file, identifies a likely score column, keeps BL rows,
    and returns PATNO + baseline score.
    """
    df = safe_read_csv(file_path, low_memory=False)
    if df is None:
        return pd.DataFrame(columns=["PATNO", f"{dataset_name}_BL"])

    patno_col = find_first_existing_column(df, ["PATNO"], required=True, label=f"{dataset_name} PATNO")
    event_col = find_first_existing_column(df, ["EVENT_ID"], required=True, label=f"{dataset_name} EVENT_ID")
    info_col = find_first_existing_column(df, ["INFODT", "EXAMDT"], required=False)

    score_col = find_first_existing_column(df, candidate_score_cols, required=False, label=f"{dataset_name} score")
    if score_col is None:
        print(f"WARNING: Could not find score column for {dataset_name}. Available columns include:")
        print(df.columns.tolist())
        return pd.DataFrame(columns=["PATNO", f"{dataset_name}_BL"])

    keep_cols = [patno_col, event_col, score_col]
    if info_col is not None:
        keep_cols.append(info_col)

    df = df[keep_cols].copy()
    df[patno_col] = pd.to_numeric(df[patno_col], errors="coerce")
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")

    if info_col is not None:
        df[f"{info_col}_PARSED"] = parse_mmYYYY(df[info_col])

    df = df[df[event_col] == "BL"].copy()

    date_for_choice = f"{info_col}_PARSED" if info_col is not None else None
    df = choose_best_generic_visit_row(df, score_col=score_col, date_col=date_for_choice)

    out = df[[patno_col, score_col]].copy()
    out.columns = ["PATNO", f"{dataset_name}_BL"]
    return out


def summarize_exam_state(pdstate, offexam, onexam, pdmedyn):
    if pd.notna(pdstate):
        return str(pdstate)
    if pd.notna(offexam) and offexam == 1:
        return "OFF"
    if pd.notna(onexam) and onexam == 1:
        return "ON"
    if pd.notna(pdmedyn):
        return f"PDMEDYN_{pdmedyn}"
    return np.nan


# ------------------------------------------------------------
# 3. LOAD FILES
# ------------------------------------------------------------
subtypes = pd.read_csv(SUBTYPE_FILE)
updrs3 = pd.read_csv(UPDRS3_FILE, low_memory=False)
demo = pd.read_csv(DEMOGRAPHICS_FILE)
age = pd.read_csv(AGE_FILE)
pdhx = pd.read_csv(PDHX_FILE)

ledd = safe_read_csv(LEDD_FILE, low_memory=False)
ancestry = safe_read_csv(ANCESTRY_FILE, low_memory=False)

print_shape("Subtype file", subtypes)
print_shape("UPDRS III raw", updrs3)
print_shape("Demographics raw", demo)
print_shape("Age raw", age)
print_shape("PD diagnosis history raw", pdhx)
if ledd is not None:
    print_shape("LEDD raw", ledd)
if ancestry is not None:
    print_shape("Ancestry / Project 9001 raw", ancestry)


# ------------------------------------------------------------
# 4. CLEAN SUBTYPE FILE
# ------------------------------------------------------------
subtypes = subtypes[["PATNO", "Subtype"]].copy()
subtypes["PATNO"] = pd.to_numeric(subtypes["PATNO"], errors="coerce")
subtypes = subtypes.dropna(subset=["PATNO"]).copy()
subtypes["PATNO"] = subtypes["PATNO"].astype(int)
subtypes = subtypes.drop_duplicates(subset=["PATNO"]).sort_values("PATNO").reset_index(drop=True)

print("\nSubtype counts:")
print(subtypes["Subtype"].value_counts(dropna=False).sort_index())


# ------------------------------------------------------------
# 5. CLEAN MDS-UPDRS PART III
# ------------------------------------------------------------
updrs3_cols_needed = [
    "PATNO", "EVENT_ID", "INFODT", "EXAMDT", "PDSTATE",
    "PDMEDYN", "OFFEXAM", "ONEXAM", "NP3TOT"
]
updrs3 = updrs3[updrs3_cols_needed].copy()

updrs3["PATNO"] = pd.to_numeric(updrs3["PATNO"], errors="coerce")
updrs3["NP3TOT"] = pd.to_numeric(updrs3["NP3TOT"], errors="coerce")
updrs3["EXAMDT_PARSED"] = parse_mmYYYY(updrs3["EXAMDT"])
updrs3["INFODT_PARSED"] = parse_mmYYYY(updrs3["INFODT"])

updrs3 = updrs3[updrs3["PATNO"].isin(subtypes["PATNO"])].copy()

print("\nUPDRS III rows before visit-level dedup:", len(updrs3))

updrs3_best = choose_best_updrs3_visit_row(updrs3).reset_index(drop=True)

print("UPDRS III rows after visit-level dedup:", len(updrs3_best))
print("Unique patients in UPDRS III after dedup:", updrs3_best["PATNO"].nunique())

# Longitudinal motor dataset
updrs3_long = updrs3_best.merge(subtypes, on="PATNO", how="left")
updrs3_long = updrs3_long.sort_values(["PATNO", "EXAMDT_PARSED", "EVENT_ID"]).reset_index(drop=True)
updrs3_long.to_csv(OUTPUT_LONG, index=False)
print(f"Saved {OUTPUT_LONG}")

# Baseline + Year 2 motor outcomes
bl = updrs3_best[updrs3_best["EVENT_ID"] == "BL"][[
    "PATNO", "NP3TOT", "EXAMDT_PARSED", "EXAMDT", "PDSTATE", "PDMEDYN", "OFFEXAM", "ONEXAM"
]].copy()
bl = bl.rename(columns={
    "NP3TOT": "UPDRS3_BL",
    "EXAMDT_PARSED": "BL_DATE",
    "EXAMDT": "BL_DATE_RAW",
    "PDSTATE": "PDSTATE_BL",
    "PDMEDYN": "PDMEDYN_BL",
    "OFFEXAM": "OFFEXAM_BL",
    "ONEXAM": "ONEXAM_BL"
})

y2 = updrs3_best[updrs3_best["EVENT_ID"] == "V06"][[
    "PATNO", "NP3TOT", "EXAMDT_PARSED", "EXAMDT", "PDSTATE", "PDMEDYN", "OFFEXAM", "ONEXAM"
]].copy()
y2 = y2.rename(columns={
    "NP3TOT": "UPDRS3_Y2",
    "EXAMDT_PARSED": "Y2_DATE",
    "EXAMDT": "Y2_DATE_RAW",
    "PDSTATE": "PDSTATE_Y2",
    "PDMEDYN": "PDMEDYN_Y2",
    "OFFEXAM": "OFFEXAM_Y2",
    "ONEXAM": "ONEXAM_Y2"
})

updrs3_wide = subtypes.merge(bl, on="PATNO", how="left").merge(y2, on="PATNO", how="left")
updrs3_wide["Delta_UPDRS3"] = updrs3_wide["UPDRS3_Y2"] - updrs3_wide["UPDRS3_BL"]

updrs3_wide.to_csv(OUTPUT_WIDE, index=False)
print(f"Saved {OUTPUT_WIDE}")


# ------------------------------------------------------------
# 6. CLEAN AGE FILE
# ------------------------------------------------------------
age = age[["PATNO", "EVENT_ID", "AGE_AT_VISIT"]].copy()
age["PATNO"] = pd.to_numeric(age["PATNO"], errors="coerce")
age["AGE_AT_VISIT"] = pd.to_numeric(age["AGE_AT_VISIT"], errors="coerce")
age = age[age["PATNO"].isin(subtypes["PATNO"])].copy()

age_agg = age.groupby(["PATNO", "EVENT_ID"], as_index=False)["AGE_AT_VISIT"].median()

age_bl = age_agg[age_agg["EVENT_ID"] == "BL"][["PATNO", "AGE_AT_VISIT"]].copy()
age_bl = age_bl.rename(columns={"AGE_AT_VISIT": "Age_BL"})

print("\nPatients with baseline age:", age_bl["PATNO"].nunique())


# ------------------------------------------------------------
# 7. CLEAN DEMOGRAPHICS FILE
# ------------------------------------------------------------
demo = demo[["PATNO", "BIRTHDT", "SEX"]].copy()
demo["PATNO"] = pd.to_numeric(demo["PATNO"], errors="coerce")
demo = demo[demo["PATNO"].isin(subtypes["PATNO"])].copy()
demo = demo.drop_duplicates(subset=["PATNO"]).copy()

sex_map = {0: "Female", 1: "Male"}
demo["Sex"] = demo["SEX"].map(sex_map)
demo["BIRTHDT_PARSED"] = parse_mmYYYY(demo["BIRTHDT"])

demo = demo[["PATNO", "Sex", "BIRTHDT", "BIRTHDT_PARSED"]].copy()

print("Patients with demographics:", demo["PATNO"].nunique())


# ------------------------------------------------------------
# 8. CLEAN PD DIAGNOSIS HISTORY FILE
# ------------------------------------------------------------
pdhx = pdhx[["PATNO", "SXDT", "PDDXDT"]].copy()
pdhx["PATNO"] = pd.to_numeric(pdhx["PATNO"], errors="coerce")
pdhx = pdhx[pdhx["PATNO"].isin(subtypes["PATNO"])].copy()
pdhx = pdhx.drop_duplicates(subset=["PATNO"]).copy()

pdhx["SXDT_PARSED"] = parse_mmYYYY(pdhx["SXDT"])
pdhx["PDDXDT_PARSED"] = parse_mmYYYY(pdhx["PDDXDT"])

print("Patients with PD diagnosis history:", pdhx["PATNO"].nunique())


# ------------------------------------------------------------
# 9. BASELINE LEDD
# ------------------------------------------------------------
if ledd is not None:
    print("\nLEDD columns:")
    print(ledd.columns.tolist())

    ledd["PATNO"] = pd.to_numeric(ledd["PATNO"], errors="coerce")
    ledd = ledd[ledd["PATNO"].isin(subtypes["PATNO"])].copy()

    if "EVENT_ID" in ledd.columns:
        print("\nTop LEDD EVENT_ID values:")
        print(ledd["EVENT_ID"].value_counts(dropna=False).head(20))

    ledd_value_col = find_first_existing_column(
        ledd,
        ["LEDD", "TOTLEDD", "LEDD_TOTAL", "TOTAL_LEDD", "TOTDDA"],
        required=False,
        label="LEDD value"
    )

    if ledd_value_col is None:
        print("WARNING: Could not find LEDD value column.")
        ledd_bl = pd.DataFrame(columns=["PATNO", "LEDD_BL"])
    else:
        ledd[ledd_value_col] = pd.to_numeric(ledd[ledd_value_col], errors="coerce")

        if "EVENT_ID" in ledd.columns and (ledd["EVENT_ID"] == "BL").any():
            ledd_bl = ledd[ledd["EVENT_ID"] == "BL"].copy()
        else:
            date_col = find_first_existing_column(ledd, ["STARTDT", "INFODT", "EXAMDT"], required=False)
            if date_col is not None:
                ledd[f"{date_col}_PARSED"] = parse_mmYYYY(ledd[date_col])
                ledd = ledd.sort_values(["PATNO", f"{date_col}_PARSED"])
            else:
                ledd = ledd.sort_values(["PATNO"])

            ledd_bl = ledd.drop_duplicates(subset=["PATNO"], keep="first").copy()

        ledd_bl = ledd_bl[["PATNO", ledd_value_col]].copy()
        ledd_bl = ledd_bl.rename(columns={ledd_value_col: "LEDD_BL"})
else:
    ledd_bl = pd.DataFrame(columns=["PATNO", "LEDD_BL"])

print("Patients with baseline LEDD:", ledd_bl["PATNO"].nunique())


# ------------------------------------------------------------
# 10. ANCESTRY PCs
# ------------------------------------------------------------
if ancestry is not None:
    print("\nAncestry columns:")
    print(ancestry.columns[:30].tolist(), "...")

    ancestry["PATNO"] = pd.to_numeric(ancestry["PATNO"], errors="coerce")
    ancestry = ancestry[ancestry["PATNO"].isin(subtypes["PATNO"])].copy()

    pc_cols = [c for c in ancestry.columns if c.startswith("Genetic_PRS_PC")]
    print("Detected ancestry PC columns:", pc_cols)

    keep_cols = ["PATNO"] + pc_cols
    ancestry_bl = ancestry[keep_cols].copy()
    ancestry_bl = ancestry_bl.drop_duplicates(subset=["PATNO"], keep="first")
else:
    ancestry_bl = pd.DataFrame(columns=["PATNO"])

print("Patients with ancestry PCs:", ancestry_bl["PATNO"].nunique() if "PATNO" in ancestry_bl.columns else 0)


# ------------------------------------------------------------
# 11. BASELINE NON-MOTOR OUTCOMES
# ------------------------------------------------------------

# ---------- MoCA ----------
moca = safe_read_csv(MOCA_FILE, low_memory=False)
if moca is not None:
    moca = moca[["PATNO", "EVENT_ID", "INFODT", "MCATOT"]].copy()
    moca["PATNO"] = pd.to_numeric(moca["PATNO"], errors="coerce")
    moca["MCATOT"] = pd.to_numeric(moca["MCATOT"], errors="coerce")
    moca = moca[moca["PATNO"].isin(subtypes["PATNO"])].copy()
    moca["INFODT_PARSED"] = parse_mmYYYY(moca["INFODT"])

    sc_rows = moca[moca["EVENT_ID"] == "SC"].copy()
    sc_rows = choose_best_generic_visit_row(
        sc_rows,
        score_col="MCATOT",
        date_col="INFODT_PARSED"
    )

    moca_sorted = moca.sort_values(["PATNO", "INFODT_PARSED"])
    earliest_rows = moca_sorted.drop_duplicates(subset=["PATNO"], keep="first").copy()

    moca_bl = (
        subtypes[["PATNO"]]
        .merge(
            sc_rows[["PATNO", "MCATOT"]].rename(columns={"MCATOT": "MoCA_BL"}),
            on="PATNO",
            how="left"
        )
        .merge(
            earliest_rows[["PATNO", "MCATOT"]].rename(columns={"MCATOT": "MoCA_EARLIEST"}),
            on="PATNO",
            how="left"
        )
    )

    moca_bl["MoCA_BL"] = moca_bl["MoCA_BL"].fillna(moca_bl["MoCA_EARLIEST"])
    moca_bl = moca_bl[["PATNO", "MoCA_BL"]].copy()
else:
    moca_bl = pd.DataFrame(columns=["PATNO", "MoCA_BL"])


# ---------- SCOPA-AUT ----------
scopa = safe_read_csv(SCOPA_FILE, low_memory=False)
if scopa is not None:
    scopa["PATNO"] = pd.to_numeric(scopa["PATNO"], errors="coerce")
    scopa = scopa[scopa["PATNO"].isin(subtypes["PATNO"])].copy()
    scopa = scopa[scopa["EVENT_ID"] == "BL"].copy()

    scopa_item_cols = [
        c for c in scopa.columns
        if c.startswith("SCAU")
        and c not in ["SCAU23AT", "SCAU26AT", "SCAU26BT", "SCAU26CT", "SCAU26DT"]
    ]

    for c in scopa_item_cols:
        scopa[c] = pd.to_numeric(scopa[c], errors="coerce")

    scopa["SCOPA_AUT_BL"] = scopa[scopa_item_cols].sum(axis=1, min_count=1)

    date_col = "INFODT" if "INFODT" in scopa.columns else None
    if date_col is not None:
        scopa[f"{date_col}_PARSED"] = parse_mmYYYY(scopa[date_col])

    scopa = choose_best_generic_visit_row(
        scopa,
        score_col="SCOPA_AUT_BL",
        date_col=f"{date_col}_PARSED" if date_col is not None else None
    )

    scopa_bl = scopa[["PATNO", "SCOPA_AUT_BL"]].copy()
else:
    scopa_bl = pd.DataFrame(columns=["PATNO", "SCOPA_AUT_BL"])


# ---------- Epworth ----------
epworth = safe_read_csv(EPWORTH_FILE, low_memory=False)
if epworth is not None:
    epworth["PATNO"] = pd.to_numeric(epworth["PATNO"], errors="coerce")
    epworth = epworth[epworth["PATNO"].isin(subtypes["PATNO"])].copy()
    epworth = epworth[epworth["EVENT_ID"] == "BL"].copy()

    ess_cols = [f"ESS{i}" for i in range(1, 9) if f"ESS{i}" in epworth.columns]
    for c in ess_cols:
        epworth[c] = pd.to_numeric(epworth[c], errors="coerce")

    epworth["Epworth_BL"] = epworth[ess_cols].sum(axis=1, min_count=1)

    date_col = "INFODT" if "INFODT" in epworth.columns else None
    if date_col is not None:
        epworth[f"{date_col}_PARSED"] = parse_mmYYYY(epworth[date_col])

    epworth = choose_best_generic_visit_row(
        epworth,
        score_col="Epworth_BL",
        date_col=f"{date_col}_PARSED" if date_col is not None else None
    )

    epworth_bl = epworth[["PATNO", "Epworth_BL"]].copy()
else:
    epworth_bl = pd.DataFrame(columns=["PATNO", "Epworth_BL"])


# ---------- RBD ----------
rbd_bl = extract_baseline_score(
    RBD_FILE,
    "RBD",
    ["DRMVIVID", "RBDSQ", "RBDSCORE", "TOTAL", "TOTSCORE"]
)


# ---------- GDS ----------
gds = safe_read_csv(GDS_FILE, low_memory=False)
if gds is not None:
    gds["PATNO"] = pd.to_numeric(gds["PATNO"], errors="coerce")
    gds = gds[gds["PATNO"].isin(subtypes["PATNO"])].copy()
    gds = gds[gds["EVENT_ID"] == "BL"].copy()

    gds_item_cols = [c for c in gds.columns if c.startswith("GDS")]
    gds_item_cols = [c for c in gds_item_cols if c not in ["GDSSHORT", "GDS_TOTAL"]]

    for c in gds_item_cols:
        gds[c] = pd.to_numeric(gds[c], errors="coerce")

    gds["GDS_BL"] = gds[gds_item_cols].sum(axis=1, min_count=1)

    date_col = "INFODT" if "INFODT" in gds.columns else None
    if date_col is not None:
        gds[f"{date_col}_PARSED"] = parse_mmYYYY(gds[date_col])

    gds = choose_best_generic_visit_row(
        gds,
        score_col="GDS_BL",
        date_col=f"{date_col}_PARSED" if date_col is not None else None
    )

    gds_bl = gds[["PATNO", "GDS_BL"]].copy()
else:
    gds_bl = pd.DataFrame(columns=["PATNO", "GDS_BL"])


# ---------- UPSIT ----------
upsit = safe_read_csv(UPSIT_FILE, low_memory=False)
if upsit is not None:
    upsit = upsit[["PATNO", "EVENT_ID", "INFODT", "TOTAL_CORRECT"]].copy()
    upsit["PATNO"] = pd.to_numeric(upsit["PATNO"], errors="coerce")
    upsit["TOTAL_CORRECT"] = pd.to_numeric(upsit["TOTAL_CORRECT"], errors="coerce")
    upsit["INFODT_PARSED"] = parse_mmYYYY(upsit["INFODT"])

    # keep UPSIT in the dataset; attempt cohort overlap and use BL then SC then earliest
    subtype_patnos = set(subtypes["PATNO"].tolist())
    upsit_patnos = set(upsit["PATNO"].dropna().astype(int).tolist())
    overlap_patnos = subtype_patnos.intersection(upsit_patnos)

    print("\nUPSIT overlap patients:", len(overlap_patnos))

    if len(overlap_patnos) > 0:
        upsit = upsit[upsit["PATNO"].isin(overlap_patnos)].copy()

        bl_rows = upsit[upsit["EVENT_ID"] == "BL"].copy()
        sc_rows = upsit[upsit["EVENT_ID"] == "SC"].copy()

        bl_rows = choose_best_generic_visit_row(
            bl_rows,
            score_col="TOTAL_CORRECT",
            date_col="INFODT_PARSED"
        )
        sc_rows = choose_best_generic_visit_row(
            sc_rows,
            score_col="TOTAL_CORRECT",
            date_col="INFODT_PARSED"
        )

        upsit_sorted = upsit.sort_values(["PATNO", "INFODT_PARSED"])
        earliest_rows = upsit_sorted.drop_duplicates(subset=["PATNO"], keep="first").copy()

        upsit_bl = (
            subtypes[["PATNO"]]
            .merge(
                bl_rows[["PATNO", "TOTAL_CORRECT"]].rename(columns={"TOTAL_CORRECT": "UPSIT_BL"}),
                on="PATNO",
                how="left"
            )
            .merge(
                sc_rows[["PATNO", "TOTAL_CORRECT"]].rename(columns={"TOTAL_CORRECT": "UPSIT_SC"}),
                on="PATNO",
                how="left"
            )
            .merge(
                earliest_rows[["PATNO", "TOTAL_CORRECT"]].rename(columns={"TOTAL_CORRECT": "UPSIT_EARLIEST"}),
                on="PATNO",
                how="left"
            )
        )

        upsit_bl["UPSIT_BL"] = upsit_bl["UPSIT_BL"].fillna(upsit_bl["UPSIT_SC"])
        upsit_bl["UPSIT_BL"] = upsit_bl["UPSIT_BL"].fillna(upsit_bl["UPSIT_EARLIEST"])
        upsit_bl = upsit_bl[["PATNO", "UPSIT_BL"]].copy()
    else:
        upsit_bl = subtypes[["PATNO"]].copy()
        upsit_bl["UPSIT_BL"] = np.nan
else:
    upsit_bl = pd.DataFrame(columns=["PATNO", "UPSIT_BL"])


# ---------- Falls / Freezing ----------
falls = safe_read_csv(FALLS_FILE, low_memory=False)
if falls is not None:
    print("\nFalls/freezing columns:")
    print(falls.columns.tolist())

    falls = falls[[
        "PATNO", "EVENT_ID", "INFODT",
        "FRZGT1W", "FLNFR1W", "FRZGT12M", "FLNFR12M"
    ]].copy()

    falls["PATNO"] = pd.to_numeric(falls["PATNO"], errors="coerce")
    falls = falls[falls["PATNO"].isin(subtypes["PATNO"])].copy()

    for c in ["FRZGT1W", "FLNFR1W", "FRZGT12M", "FLNFR12M"]:
        falls[c] = pd.to_numeric(falls[c], errors="coerce")

    falls["INFODT_PARSED"] = parse_mmYYYY(falls["INFODT"])
    falls["falls_or_freezing_present"] = falls[["FRZGT1W", "FLNFR1W", "FRZGT12M", "FLNFR12M"]].notna().sum(axis=1)

    falls = falls.sort_values(
        ["PATNO", "INFODT_PARSED", "falls_or_freezing_present"],
        ascending=[True, True, False]
    )
    falls = falls.drop_duplicates(subset=["PATNO"], keep="first").copy()

    falls_bl = falls[[
        "PATNO", "FRZGT1W", "FLNFR1W", "FRZGT12M", "FLNFR12M"
    ]].copy()

    falls_bl = falls_bl.rename(columns={
        "FRZGT1W": "FreezingPastWeek_BL",
        "FLNFR1W": "FallsPastWeek_BL",
        "FRZGT12M": "FreezingPast12M_BL",
        "FLNFR12M": "FallsPast12M_BL"
    })
else:
    falls_bl = pd.DataFrame(columns=[
        "PATNO", "FreezingPastWeek_BL", "FallsPastWeek_BL",
        "FreezingPast12M_BL", "FallsPast12M_BL"
    ])


# ------------------------------------------------------------
# 12. BUILD BASELINE NON-MOTOR DATASET
# ------------------------------------------------------------
baseline_nonmotor = subtypes.copy()
for df_part in [moca_bl, scopa_bl, epworth_bl, rbd_bl, gds_bl, upsit_bl, falls_bl]:
    baseline_nonmotor = baseline_nonmotor.merge(df_part, on="PATNO", how="left")

baseline_nonmotor.to_csv(OUTPUT_NONMOTOR, index=False)
print(f"Saved {OUTPUT_NONMOTOR}")


# ------------------------------------------------------------
# 13. MERGE INTO FINAL EXPANDED STEP 2 DATASET
# ------------------------------------------------------------
final_df = subtypes.copy()

# Motor outcomes
final_df = final_df.merge(bl, on="PATNO", how="left")
final_df = final_df.merge(y2, on="PATNO", how="left")

# Basic covariates
final_df = final_df.merge(age_bl, on="PATNO", how="left")
final_df = final_df.merge(demo, on="PATNO", how="left")
final_df = final_df.merge(pdhx, on="PATNO", how="left")

# LEDD + ancestry PCs
final_df = final_df.merge(ledd_bl, on="PATNO", how="left")
final_df = final_df.merge(ancestry_bl, on="PATNO", how="left")

# Non-motor baseline outcomes
final_df = final_df.merge(baseline_nonmotor.drop(columns=["Subtype"]), on="PATNO", how="left")

# Main motor outcome
final_df["Delta_UPDRS3"] = final_df["UPDRS3_Y2"] - final_df["UPDRS3_BL"]

# Disease duration at baseline
final_df["Disease_Duration_Years"] = (
    (final_df["BL_DATE"] - final_df["PDDXDT_PARSED"]).dt.days / 365.25
)

# Symptom duration at baseline
final_df["Symptom_Duration_Years"] = (
    (final_df["BL_DATE"] - final_df["SXDT_PARSED"]).dt.days / 365.25
)

# Binary progression outcome
final_df["Fast_Progressor_Y2"] = np.where(final_df["Delta_UPDRS3"] >= 5, 1, 0)
final_df.loc[final_df["Delta_UPDRS3"].isna(), "Fast_Progressor_Y2"] = np.nan

# Medication-state summary variables
final_df["ExamState_BL"] = final_df.apply(
    lambda r: summarize_exam_state(r.get("PDSTATE_BL"), r.get("OFFEXAM_BL"), r.get("ONEXAM_BL"), r.get("PDMEDYN_BL")),
    axis=1
)
final_df["ExamState_Y2"] = final_df.apply(
    lambda r: summarize_exam_state(r.get("PDSTATE_Y2"), r.get("OFFEXAM_Y2"), r.get("ONEXAM_Y2"), r.get("PDMEDYN_Y2")),
    axis=1
)

pc_cols_final = [c for c in final_df.columns if c.startswith("Genetic_PRS_PC")]

final_cols = [
    "PATNO",
    "Subtype",
    "UPDRS3_BL",
    "UPDRS3_Y2",
    "Delta_UPDRS3",
    "Fast_Progressor_Y2",
    "Age_BL",
    "Sex",
    "Disease_Duration_Years",
    "Symptom_Duration_Years",
    "LEDD_BL",
    "ExamState_BL",
    "ExamState_Y2",
    "PDMEDYN_BL",
    "PDMEDYN_Y2",
    "OFFEXAM_BL",
    "ONEXAM_BL",
    "OFFEXAM_Y2",
    "ONEXAM_Y2",
    "MoCA_BL",
    "SCOPA_AUT_BL",
    "Epworth_BL",
    "RBD_BL",
    "GDS_BL",
    "UPSIT_BL",
    "FreezingPastWeek_BL",
    "FallsPastWeek_BL",
    "FreezingPast12M_BL",
    "FallsPast12M_BL",
] + pc_cols_final + [
    "BL_DATE_RAW",
    "Y2_DATE_RAW",
    "BL_DATE",
    "Y2_DATE",
    "PDDXDT",
    "SXDT",
    "BIRTHDT"
]

final_cols = [c for c in final_cols if c in final_df.columns]
final_df = final_df[final_cols].copy()
final_df = final_df.sort_values("PATNO").reset_index(drop=True)

final_df.to_csv(OUTPUT_FINAL, index=False)
print(f"Saved {OUTPUT_FINAL}")


# ------------------------------------------------------------
# 14. SUMMARY CHECKS
# ------------------------------------------------------------
print("\n================ STEP 2 EXPANDED SUMMARY ================")
print("Patients in subtype file:", subtypes["PATNO"].nunique())
print("Patients with baseline UPDRS3:", final_df["UPDRS3_BL"].notna().sum())
print("Patients with Year 2 UPDRS3:", final_df["UPDRS3_Y2"].notna().sum())
print("Patients with Delta_UPDRS3:", final_df["Delta_UPDRS3"].notna().sum())
print("Patients with baseline age:", final_df["Age_BL"].notna().sum())
print("Patients with sex:", final_df["Sex"].notna().sum())
print("Patients with disease duration:", final_df["Disease_Duration_Years"].notna().sum())

if "LEDD_BL" in final_df.columns:
    print("Patients with baseline LEDD:", final_df["LEDD_BL"].notna().sum())

for col in [
    "MoCA_BL",
    "SCOPA_AUT_BL",
    "Epworth_BL",
    "RBD_BL",
    "GDS_BL",
    "UPSIT_BL",
    "FreezingPastWeek_BL",
    "FallsPastWeek_BL",
    "FreezingPast12M_BL",
    "FallsPast12M_BL"
]:
    if col in final_df.columns:
        print(f"Patients with {col}:", final_df[col].notna().sum())

if len(pc_cols_final) > 0:
    print("Patients with ancestry PCs:", final_df[pc_cols_final[0]].notna().sum())

print("\nSubtype counts:")
print(final_df["Subtype"].value_counts(dropna=False).sort_index())

print("\nMissing values by column:")
print(final_df.isna().sum().sort_values())

print("\nPreview:")
print(final_df.head(10))

print("\nDone.")