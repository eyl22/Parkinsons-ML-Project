# ============================================================
# STEP 4B: ANCESTRY-SENSITIVE VALIDATION
# Based on your Step 4 framework, but kept as a separate file
# so your original Step 4 code stays unchanged.
#
# GOAL:
# Test whether subtype-related clinical results remain similar
# after adjustment for ancestry principal components (PCs).
#
# MAIN IDEA:
# 1. Load Step 3 subtype files
# 2. Load Step 2 expanded baseline + longitudinal datasets
# 3. Optionally restrict to PD-only patients
# 4. Fit the key subtype models twice:
#       - without ancestry PCs
#       - with ancestry PCs
# 5. Compare subtype significance and subtype mean/rate patterns
# 6. Repeat for:
#       - all patients
#       - high-confidence subtype patients only
#
# OUTPUTS:
#   step4b_outputs/
#       step4b_all_key_model_comparison.csv
#       step4b_highconf_key_model_comparison.csv
#       step4b_all_motor_baseline_no_pcs.csv
#       step4b_all_motor_baseline_with_pcs.csv
#       step4b_highconf_motor_baseline_no_pcs.csv
#       step4b_highconf_motor_baseline_with_pcs.csv
#       step4b_all_nonmotor_baseline_no_pcs.csv
#       step4b_all_nonmotor_baseline_with_pcs.csv
#       step4b_highconf_nonmotor_baseline_no_pcs.csv
#       step4b_highconf_nonmotor_baseline_with_pcs.csv
#       step4b_all_mixed_model_no_pcs.txt
#       step4b_all_mixed_model_with_pcs.txt
#       step4b_highconf_mixed_model_no_pcs.txt
#       step4b_highconf_mixed_model_with_pcs.txt
#       step4b_all_rapid_progressor_y2_no_pcs.txt
#       step4b_all_rapid_progressor_y2_with_pcs.txt
#       step4b_highconf_rapid_progressor_y2_no_pcs.txt
#       step4b_highconf_rapid_progressor_y2_with_pcs.txt
#       step4b_all_rapid_progressor_slope_no_pcs.txt
#       step4b_all_rapid_progressor_slope_with_pcs.txt
#       step4b_highconf_rapid_progressor_slope_no_pcs.txt
#       step4b_highconf_rapid_progressor_slope_with_pcs.txt
#       step4b_overview_summary.txt
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd

from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

# ============================================================
# 0. SETTINGS
# ============================================================

DATA_DIR = "."
OUT_DIR = "step4b_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_FOLLOWUP_YEARS = 1.5
RAPID_PROGRESSOR_THRESHOLD = 3.0   # annualized UPDRS III worsening points/year
YEAR2_EVENT_ID = "V06"

RESTRICT_TO_PD_ONLY = True
USE_OFF_PREFERRED_LONGITUDINAL = True

ANCESTRY_PC_PREFIX = "Genetic_PRS_PC"
MIN_PCS_FOR_ANCESTRY_SENSITIVITY = 3
MAX_PCS_TO_USE = 3

# ============================================================
# 1. FILE PATHS
# ============================================================

# ---------- Step 3 outputs ----------
SUBTYPE_FILE_ALL = os.path.join(DATA_DIR, "step3_k4_patient_subtypes_with_confidence.csv")
SUBTYPE_FILE_HIGHCONF = os.path.join(DATA_DIR, "step3_high_confidence_patient_subtypes.csv")

# ---------- Step 2 outputs ----------
STEP2_FINAL = os.path.join(DATA_DIR, "step2_clinical_utility_dataset_expanded.csv")
STEP2_LONG = os.path.join(DATA_DIR, "step2_longitudinal_updrs3_dataset.csv")

# ---------- Raw status / ancestry files ----------
STATUS_FILE = os.path.join(DATA_DIR, "Participant_Status_08Mar2026.csv")
OPTIONAL_ANCESTRY_FILE = os.path.join(DATA_DIR, "PPMI_Project_9001_20250624_08Mar2026.csv")

# ============================================================
# 2. HELPERS
# ============================================================

def load_subtype_file(path):
    df = pd.read_csv(path, low_memory=False)

    if "Patient_ID" in df.columns and "PATNO" not in df.columns:
        df = df.rename(columns={"Patient_ID": "PATNO"})

    if "PATNO" not in df.columns:
        raise ValueError(f"PATNO not found in subtype file: {path}")

    if "Subtype" not in df.columns:
        raise ValueError(f"Subtype not found in subtype file: {path}")

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df["Subtype"] = pd.to_numeric(df["Subtype"], errors="coerce")

    df = df.dropna(subset=["PATNO", "Subtype"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)
    df["Subtype"] = df["Subtype"].astype(int)

    df = df.drop_duplicates(subset=["PATNO"]).sort_values("PATNO").reset_index(drop=True)
    return df


def load_step2_final(path):
    df = pd.read_csv(path, low_memory=False)

    if "PATNO" not in df.columns:
        raise ValueError(f"PATNO not found in Step 2 final file: {path}")

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)

    numeric_cols = [
        "UPDRS3_BL", "UPDRS3_Y2", "Delta_UPDRS3", "Fast_Progressor_Y2",
        "Age_BL", "Disease_Duration_Years", "Symptom_Duration_Years", "LEDD_BL",
        "MoCA_BL", "SCOPA_AUT_BL", "Epworth_BL", "RBD_BL", "GDS_BL", "UPSIT_BL",
        "FreezingPastWeek_BL", "FallsPastWeek_BL", "FreezingPast12M_BL", "FallsPast12M_BL",
        "OFFEXAM_BL", "ONEXAM_BL", "OFFEXAM_Y2", "ONEXAM_Y2",
        "PDMEDYN_BL", "PDMEDYN_Y2"
    ]

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    date_cols = ["BL_DATE", "Y2_DATE"]
    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    pc_cols = [c for c in df.columns if c.startswith(ANCESTRY_PC_PREFIX)]
    for c in pc_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def load_step2_long(path):
    df = pd.read_csv(path, low_memory=False)

    if "PATNO" not in df.columns:
        raise ValueError(f"PATNO not found in Step 2 longitudinal file: {path}")

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)

    for c in ["Subtype", "NP3TOT", "OFFEXAM", "ONEXAM", "PDMEDYN"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["EXAMDT", "INFODT", "EXAMDT_PARSED", "INFODT_PARSED"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    return df


def load_status(path):
    df = pd.read_csv(path, low_memory=False)

    if "PATNO" not in df.columns:
        raise ValueError(f"PATNO not found in status file: {path}")

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)
    return df


def load_optional_ancestry_file(path):
    if not os.path.exists(path):
        return None

    df = pd.read_csv(path, low_memory=False)

    if "PATNO" not in df.columns:
        return None

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)

    pc_cols = [c for c in df.columns if c.startswith(ANCESTRY_PC_PREFIX)]
    if len(pc_cols) == 0:
        return None

    keep_cols = ["PATNO"] + pc_cols
    df = df[keep_cols].copy()

    for c in pc_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.drop_duplicates(subset=["PATNO"]).copy()
    return df


def attach_ancestry_pcs_if_available(step2_final_df, ancestry_df=None):
    out = step2_final_df.copy()

    existing_pc_cols = [c for c in out.columns if c.startswith(ANCESTRY_PC_PREFIX)]
    if len(existing_pc_cols) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
        return out

    if ancestry_df is None:
        return out

    ancestry_pc_cols = [c for c in ancestry_df.columns if c.startswith(ANCESTRY_PC_PREFIX)]
    if len(ancestry_pc_cols) == 0:
        return out

    merge_cols = ["PATNO"] + ancestry_pc_cols
    out = out.merge(
        ancestry_df[merge_cols].drop_duplicates("PATNO"),
        on="PATNO",
        how="left",
        suffixes=("", "_anc")
    )

    for c in ancestry_pc_cols:
        anc_col = f"{c}_anc"
        if anc_col in out.columns:
            if c not in out.columns:
                out[c] = out[anc_col]
            else:
                out[c] = out[c].fillna(out[anc_col])
            out = out.drop(columns=[anc_col])

    return out


def get_pc_cols(df):
    pc_cols = [c for c in df.columns if c.startswith(ANCESTRY_PC_PREFIX)]
    pc_cols_sorted = sorted(
        pc_cols,
        key=lambda x: int(x.replace(ANCESTRY_PC_PREFIX, "")) if x.replace(ANCESTRY_PC_PREFIX, "").isdigit() else 999
    )
    return pc_cols_sorted


def pd_only_patnos(status_df):
    if "COHORT_DEFINITION" not in status_df.columns:
        return None
    return set(
        status_df.loc[
            status_df["COHORT_DEFINITION"] == "Parkinson's Disease",
            "PATNO"
        ].astype(int).tolist()
    )


def build_exam_state(df):
    out = df.copy()

    if "PDSTATE" in out.columns:
        pdstate = out["PDSTATE"].astype(str).str.upper()
    else:
        pdstate = pd.Series(index=out.index, dtype=object)

    out["ExamState"] = np.nan

    if "PDSTATE" in out.columns:
        out.loc[pdstate == "OFF", "ExamState"] = "OFF"
        out.loc[pdstate == "ON", "ExamState"] = "ON"

    if "OFFEXAM" in out.columns:
        out.loc[out["ExamState"].isna() & (out["OFFEXAM"] == 1), "ExamState"] = "OFF"

    if "ONEXAM" in out.columns:
        out.loc[out["ExamState"].isna() & (out["ONEXAM"] == 1), "ExamState"] = "ON"

    return out


def choose_best_updrs3_visit_row(df):
    """
    One row per PATNO + EVENT_ID
    preference:
    1. OFF
    2. non-missing NP3TOT
    3. non-missing date
    """
    temp = df.copy()
    temp = build_exam_state(temp)

    temp["prefer_off"] = 0
    temp.loc[temp["ExamState"] == "OFF", "prefer_off"] = 2
    temp.loc[temp["ExamState"].isna(), "prefer_off"] = 1

    temp["has_np3tot"] = temp["NP3TOT"].notna().astype(int)

    if "EXAMDT_PARSED" in temp.columns:
        temp["has_date"] = temp["EXAMDT_PARSED"].notna().astype(int)
        date_col = "EXAMDT_PARSED"
    elif "INFODT_PARSED" in temp.columns:
        temp["has_date"] = temp["INFODT_PARSED"].notna().astype(int)
        date_col = "INFODT_PARSED"
    else:
        temp["has_date"] = 0
        date_col = None

    sort_cols = ["PATNO", "EVENT_ID", "prefer_off", "has_np3tot", "has_date"]
    ascending = [True, True, False, False, False]

    if date_col is not None:
        sort_cols.append(date_col)
        ascending.append(True)

    temp = temp.sort_values(sort_cols, ascending=ascending)
    temp = temp.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first").copy()
    temp = temp.drop(columns=["prefer_off", "has_np3tot", "has_date"])
    return temp


def add_longitudinal_time(df):
    temp = df.copy()

    if "EXAMDT_PARSED" in temp.columns:
        temp["visit_dt"] = temp["EXAMDT_PARSED"]
    elif "INFODT_PARSED" in temp.columns:
        temp["visit_dt"] = temp["INFODT_PARSED"]
    else:
        raise ValueError("No parsed visit date column found in longitudinal UPDRS file.")

    first_dt = temp.groupby("PATNO")["visit_dt"].transform("min")
    temp["time_years"] = (temp["visit_dt"] - first_dt).dt.days / 365.25
    return temp


def require_followup(df, min_followup_years=1.5):
    temp = df.copy()
    follow = temp.groupby("PATNO")["time_years"].agg(["count", "max"]).reset_index()
    good_ids = follow.loc[
        (follow["count"] >= 2) & (follow["max"] >= min_followup_years),
        "PATNO"
    ]
    return temp[temp["PATNO"].isin(good_ids)].copy()


def fit_kw_anova(data, outcome):
    d = data.dropna(subset=[outcome, "Subtype"]).copy()

    groups = [g[outcome].dropna().values for _, g in d.groupby("Subtype")]
    groups = [x for x in groups if len(x) > 0]

    kw_p = np.nan
    anova_p = np.nan

    if len(groups) >= 2:
        try:
            kw_p = stats.kruskal(*groups).pvalue
        except Exception:
            pass
        try:
            anova_p = stats.f_oneway(*groups).pvalue
        except Exception:
            pass

    means = d.groupby("Subtype")[outcome].mean().to_dict()
    ns = d.groupby("Subtype")[outcome].size().to_dict()

    return kw_p, anova_p, means, ns


def fit_ols_omnibus(data, outcome, extra_terms=""):
    d = data.dropna(subset=[outcome, "Subtype"]).copy()

    formula = f"{outcome} ~ C(Subtype)"
    if extra_terms:
        formula += " + " + extra_terms

    needed = [outcome, "Subtype"]

    candidate_numeric = [
        "Age_BL", "Disease_Duration_Years", "Symptom_Duration_Years", "LEDD_BL",
        "GMM_Max_Prob", "High_Confidence"
    ]
    for col in candidate_numeric:
        if col in formula and col in d.columns:
            needed.append(col)

    if "C(Sex)" in formula and "Sex" in d.columns:
        needed.append("Sex")

    pc_cols = [c for c in d.columns if c.startswith(ANCESTRY_PC_PREFIX)]
    for c in pc_cols:
        if c in formula:
            needed.append(c)

    needed = [c for c in needed if c in d.columns]
    d = d.dropna(subset=needed)

    if d.shape[0] == 0:
        return None, None, np.nan, 0

    try:
        model = smf.ols(formula, data=d).fit()
        anova = sm.stats.anova_lm(model, typ=2)

        p_sub = np.nan
        if "C(Subtype)" in anova.index:
            p_sub = anova.loc["C(Subtype)", "PR(>F)"]

        return model, anova, p_sub, d.shape[0]
    except Exception:
        return None, None, np.nan, d.shape[0]


def fit_logit_omnibus(data, outcome, extra_terms=""):
    d = data.dropna(subset=[outcome, "Subtype"]).copy()

    formula = f"{outcome} ~ C(Subtype)"
    if extra_terms:
        formula += " + " + extra_terms

    needed = [outcome, "Subtype"]

    candidate_numeric = ["Age_BL", "Disease_Duration_Years", "LEDD_BL"]
    for col in candidate_numeric:
        if col in formula and col in d.columns:
            needed.append(col)

    if "C(Sex)" in formula and "Sex" in d.columns:
        needed.append("Sex")

    pc_cols = [c for c in d.columns if c.startswith(ANCESTRY_PC_PREFIX)]
    for c in pc_cols:
        if c in formula:
            needed.append(c)

    needed = [c for c in needed if c in d.columns]
    d = d.dropna(subset=needed)

    if d.shape[0] == 0 or d[outcome].nunique() < 2:
        return None, np.nan, 0, "Logistic model not fit: insufficient usable rows or binary variation."

    try:
        model = smf.logit(formula, data=d).fit(disp=False)
        wald = model.wald_test_terms()

        p_sub = np.nan
        if "C(Subtype)" in wald.table.index:
            p_sub = float(wald.table.loc["C(Subtype)", "pvalue"])

        return model, p_sub, d.shape[0], str(model.summary())
    except Exception as e:
        return None, np.nan, d.shape[0], f"Logistic model failed: {e}"


def patient_slopes(df, outcome="NP3TOT"):
    rows = []

    for patno, g in df.dropna(subset=[outcome, "time_years"]).groupby("PATNO"):
        g = g.sort_values("time_years")
        if g.shape[0] < 2:
            continue

        X = sm.add_constant(g["time_years"])
        y = g[outcome]

        try:
            fit = sm.OLS(y, X).fit()
            slope = fit.params["time_years"]
        except Exception:
            slope = np.nan

        rows.append({
            "PATNO": patno,
            "annual_slope": slope,
            "n_visits": g.shape[0],
            "max_followup_years": g["time_years"].max()
        })

    return pd.DataFrame(rows)


def baseline_test_table(df, outcomes, covariates_formula):
    rows = []

    for outcome in outcomes:
        if outcome not in df.columns:
            continue

        kw_p, anova_p, means, ns = fit_kw_anova(df, outcome)
        _, _, adj_p, n_adj = fit_ols_omnibus(df, outcome, extra_terms=covariates_formula)

        row = {
            "outcome": outcome,
            "n_nonmissing": int(df[outcome].notna().sum()),
            "kw_p": kw_p,
            "anova_p": anova_p,
            "adj_subtype_p": adj_p,
            "n_adjusted": n_adj
        }

        subtype_values = sorted(df["Subtype"].dropna().unique().tolist())
        for s in subtype_values:
            row[f"mean_subtype_{s}"] = means.get(s, np.nan)
            row[f"n_subtype_{s}"] = ns.get(s, 0)

        rows.append(row)

    return pd.DataFrame(rows)


def prepare_mixed_model_df(long_df, final_df, pc_cols):
    mixed_cols = ["PATNO", "NP3TOT", "time_years", "Subtype", "Age_BL", "Sex", "Disease_Duration_Years"]
    baseline_covars_for_mixed = ["PATNO", "Age_BL", "Sex", "Disease_Duration_Years"]

    use_ledd = "LEDD_BL" in final_df.columns
    if use_ledd:
        mixed_cols.append("LEDD_BL")
        baseline_covars_for_mixed.append("LEDD_BL")

    use_pcs = len(pc_cols) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY and all(c in final_df.columns for c in pc_cols[:MAX_PCS_TO_USE])
    if use_pcs:
        mixed_cols += pc_cols[:MAX_PCS_TO_USE]
        baseline_covars_for_mixed += pc_cols[:MAX_PCS_TO_USE]

    mixed_df = long_df.merge(
        final_df[baseline_covars_for_mixed].drop_duplicates("PATNO"),
        on="PATNO",
        how="left"
    )

    if "Subtype" not in mixed_df.columns:
        if "Subtype_x" in mixed_df.columns:
            mixed_df["Subtype"] = mixed_df["Subtype_x"]
        elif "Subtype_y" in mixed_df.columns:
            mixed_df["Subtype"] = mixed_df["Subtype_y"]

    mixed_cols = [c for c in mixed_cols if c in mixed_df.columns]
    mixed_df = mixed_df[mixed_cols].copy()

    needed = ["PATNO", "NP3TOT", "time_years", "Subtype", "Age_BL", "Sex", "Disease_Duration_Years"]
    if use_ledd:
        needed.append("LEDD_BL")
    if use_pcs:
        needed += pc_cols[:MAX_PCS_TO_USE]

    needed = [c for c in needed if c in mixed_df.columns]
    mixed_df = mixed_df.dropna(subset=needed).copy()

    mixed_df["Subtype"] = pd.to_numeric(mixed_df["Subtype"], errors="coerce")
    mixed_df = mixed_df.dropna(subset=["Subtype"]).copy()
    mixed_df["Subtype"] = mixed_df["Subtype"].astype(int).astype("category")

    mixed_df["Sex"] = mixed_df["Sex"].astype(str).str.strip()
    mixed_df = mixed_df[mixed_df["Sex"].notna()].copy()
    mixed_df["Sex"] = mixed_df["Sex"].astype("category")

    visit_counts = mixed_df.groupby("PATNO").size()
    good_ids = visit_counts[visit_counts >= 2].index
    mixed_df = mixed_df[mixed_df["PATNO"].isin(good_ids)].copy()

    mixed_df = mixed_df.sort_values(["PATNO", "time_years"]).reset_index(drop=True)

    return mixed_df, use_ledd, use_pcs


def fit_mixed_model_robust(mixed_df, use_ledd=True, use_pcs=True):
    """
    Try several increasingly simpler mixed-model specifications.
    Returns:
        fit, summary_text, interaction_p, model_tag
    """
    if mixed_df.shape[0] == 0:
        return None, "Mixed model failed: no usable rows after cleaning.", np.nan, "failed_no_rows"

    if mixed_df["PATNO"].nunique() < 2:
        return None, "Mixed model failed: fewer than 2 patients available.", np.nan, "failed_too_few_patients"

    base_formula = "NP3TOT ~ time_years * C(Subtype) + Age_BL + C(Sex) + Disease_Duration_Years"
    if use_ledd and "LEDD_BL" in mixed_df.columns:
        base_formula += " + LEDD_BL"
    if use_pcs and all(c in mixed_df.columns for c in [f"{ANCESTRY_PC_PREFIX}1", f"{ANCESTRY_PC_PREFIX}2", f"{ANCESTRY_PC_PREFIX}3"]):
        base_formula += f" + {ANCESTRY_PC_PREFIX}1 + {ANCESTRY_PC_PREFIX}2 + {ANCESTRY_PC_PREFIX}3"

    simple_formula = "NP3TOT ~ time_years * C(Subtype) + Age_BL + C(Sex) + Disease_Duration_Years"
    if use_ledd and "LEDD_BL" in mixed_df.columns:
        simple_formula += " + LEDD_BL"

    candidate_models = [
        ("random_slope_full", base_formula, "~time_years"),
        ("random_intercept_full", base_formula, "1"),
        ("random_intercept_simple", simple_formula, "1"),
    ]

    last_error = None

    for model_tag, formula, re_formula in candidate_models:
        try:
            fit = smf.mixedlm(
                formula=formula,
                data=mixed_df,
                groups=mixed_df["PATNO"],
                re_formula=re_formula
            ).fit(method="lbfgs", maxiter=500, disp=False)

            interaction_terms = [name for name in fit.params.index if "time_years:C(Subtype)" in name]
            interaction_p = np.nan

            if len(interaction_terms) > 0:
                R = np.zeros((len(interaction_terms), len(fit.params)))
                param_index = list(fit.params.index)
                for i, term in enumerate(interaction_terms):
                    if term in param_index:
                        R[i, param_index.index(term)] = 1.0

                if R.sum() > 0:
                    try:
                        wald = fit.wald_test(R)
                        interaction_p = float(wald.pvalue)
                    except Exception:
                        interaction_p = np.nan

            summary_text = []
            summary_text.append(f"Mixed model succeeded using: {model_tag}")
            summary_text.append(f"Formula: {formula}")
            summary_text.append(f"Random effects formula: {re_formula}")
            summary_text.append(f"Rows used: {mixed_df.shape[0]}")
            summary_text.append(f"Patients used: {mixed_df['PATNO'].nunique()}")
            summary_text.append("")
            summary_text.append(str(fit.summary()))

            return fit, "\n".join(summary_text), interaction_p, model_tag

        except Exception as e:
            last_error = f"{model_tag} failed: {e}"

    return None, f"Mixed model failed: {last_error}", np.nan, "failed_all"


# ============================================================
# 3. CORE ANALYSIS FUNCTIONS
# ============================================================

def prepare_analysis_data(subtype_df, step2_final_df, step2_long_df, status_df=None):
    final_df = step2_final_df.merge(subtype_df, on="PATNO", how="inner", suffixes=("", "_sub"))
    long_df = step2_long_df.merge(subtype_df, on="PATNO", how="inner", suffixes=("", "_sub"))

    if "Subtype_sub" in final_df.columns:
        final_df["Subtype"] = final_df["Subtype_sub"]
        final_df = final_df.drop(columns=["Subtype_sub"])

    if "Subtype_sub" in long_df.columns:
        long_df["Subtype"] = long_df["Subtype_sub"]
        long_df = long_df.drop(columns=["Subtype_sub"])

    if RESTRICT_TO_PD_ONLY and status_df is not None:
        pd_ids = pd_only_patnos(status_df)
        if pd_ids is not None:
            final_df = final_df[final_df["PATNO"].isin(pd_ids)].copy()
            long_df = long_df[long_df["PATNO"].isin(pd_ids)].copy()

    long_df = build_exam_state(long_df)
    long_df = choose_best_updrs3_visit_row(long_df)
    long_df = add_longitudinal_time(long_df)
    long_df = require_followup(long_df, MIN_FOLLOWUP_YEARS)

    return final_df, long_df


def run_model_set(final_df, long_df, include_pcs=True, label="with_pcs"):
    result = {
        "label": label,
        "include_pcs": include_pcs,
        "pc_cols_used": [],
        "motor_baseline": pd.DataFrame(),
        "nonmotor_baseline": pd.DataFrame(),
        "year2_delta": pd.DataFrame(),
        "annual_slope": pd.DataFrame(),
        "rapid_progressor_y2": {},
        "rapid_progressor_slope": {},
        "mixed_model": {},
        "summary": {}
    }

    pc_cols = get_pc_cols(final_df)
    use_pcs = include_pcs and len(pc_cols) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY

    if use_pcs:
        pcs_for_formula = pc_cols[:MAX_PCS_TO_USE]
    else:
        pcs_for_formula = []

    result["pc_cols_used"] = pcs_for_formula

    # --------------------------------------------------------
    # Baseline motor
    # --------------------------------------------------------
    motor_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
    if "LEDD_BL" in final_df.columns:
        motor_covars += " + LEDD_BL"
    if len(pcs_for_formula) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
        motor_covars += " + " + " + ".join(pcs_for_formula)

    motor_baseline_outcomes = [c for c in ["UPDRS3_BL"] if c in final_df.columns]
    result["motor_baseline"] = baseline_test_table(final_df, motor_baseline_outcomes, motor_covars)

    # --------------------------------------------------------
    # Baseline non-motor
    # --------------------------------------------------------
    nonmotor_outcomes = [
        "MoCA_BL", "SCOPA_AUT_BL", "Epworth_BL", "RBD_BL",
        "GDS_BL", "UPSIT_BL",
        "FreezingPastWeek_BL", "FallsPastWeek_BL",
        "FreezingPast12M_BL", "FallsPast12M_BL"
    ]

    nonmotor_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
    if len(pcs_for_formula) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
        nonmotor_covars += " + " + " + ".join(pcs_for_formula)

    result["nonmotor_baseline"] = baseline_test_table(final_df, nonmotor_outcomes, nonmotor_covars)

    # --------------------------------------------------------
    # Year-2 delta
    # --------------------------------------------------------
    if "Delta_UPDRS3" in final_df.columns:
        kw_p, anova_p, means, ns = fit_kw_anova(final_df, "Delta_UPDRS3")

        delta_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in final_df.columns:
            delta_covars += " + LEDD_BL"
        if len(pcs_for_formula) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
            delta_covars += " + " + " + ".join(pcs_for_formula)

        _, _, adj_p, n_adj = fit_ols_omnibus(final_df, "Delta_UPDRS3", extra_terms=delta_covars)

        row = {
            "outcome": "Delta_UPDRS3",
            "n_nonmissing": int(final_df["Delta_UPDRS3"].notna().sum()),
            "kw_p": kw_p,
            "anova_p": anova_p,
            "adj_subtype_p": adj_p,
            "n_adjusted": n_adj
        }

        subtype_values = sorted(final_df["Subtype"].dropna().unique().tolist())
        for s in subtype_values:
            row[f"mean_subtype_{s}"] = means.get(s, np.nan)
            row[f"n_subtype_{s}"] = ns.get(s, 0)

        result["year2_delta"] = pd.DataFrame([row])

    # --------------------------------------------------------
    # Rapid progressor from Year 2 outcome
    # --------------------------------------------------------
    if "Fast_Progressor_Y2" in final_df.columns:
        rapid_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in final_df.columns:
            rapid_covars += " + LEDD_BL"
        if len(pcs_for_formula) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
            rapid_covars += " + " + " + ".join(pcs_for_formula)

        rapid_model, rapid_p, rapid_n, rapid_txt = fit_logit_omnibus(
            final_df,
            "Fast_Progressor_Y2",
            extra_terms=rapid_covars
        )

        rapid_rates = final_df.groupby("Subtype")["Fast_Progressor_Y2"].mean().to_dict()

        result["rapid_progressor_y2"] = {
            "model": rapid_model,
            "omnibus_p": rapid_p,
            "n_used": rapid_n,
            "rates_by_subtype": rapid_rates,
            "summary_text": rapid_txt
        }

    # --------------------------------------------------------
    # Annualized slope from longitudinal motor
    # --------------------------------------------------------
    slopes_df = patient_slopes(long_df, outcome="NP3TOT")

    slope_merge_cols = ["PATNO", "Subtype", "Age_BL", "Sex", "Disease_Duration_Years"]
    if "LEDD_BL" in final_df.columns:
        slope_merge_cols.append("LEDD_BL")
    if len(pcs_for_formula) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
        slope_merge_cols += pcs_for_formula

    slope_merge_cols = [c for c in slope_merge_cols if c in final_df.columns]

    if slopes_df.shape[0] > 0:
        slopes_df = slopes_df.merge(
            final_df[slope_merge_cols].drop_duplicates("PATNO"),
            on="PATNO",
            how="left"
        )

        slope_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in slopes_df.columns:
            slope_covars += " + LEDD_BL"
        if len(pcs_for_formula) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
            slope_covars += " + " + " + ".join(pcs_for_formula)

        kw_p_slopes, anova_p_slopes, means_slopes, ns_slopes = fit_kw_anova(slopes_df, "annual_slope")
        _, _, adj_p_slopes, n_adj_slopes = fit_ols_omnibus(slopes_df, "annual_slope", extra_terms=slope_covars)

        slope_row = {
            "outcome": "annual_slope",
            "n_nonmissing": int(slopes_df["annual_slope"].notna().sum()),
            "kw_p": kw_p_slopes,
            "anova_p": anova_p_slopes,
            "adj_subtype_p": adj_p_slopes,
            "n_adjusted": n_adj_slopes
        }

        subtype_values = sorted(slopes_df["Subtype"].dropna().unique().tolist())
        for s in subtype_values:
            slope_row[f"mean_subtype_{s}"] = means_slopes.get(s, np.nan)
            slope_row[f"n_subtype_{s}"] = ns_slopes.get(s, 0)

        result["annual_slope"] = pd.DataFrame([slope_row])

        # Rapid slope progressor
        rapid_slope = slopes_df.copy()
        rapid_slope["rapid_progressor_slope"] = (rapid_slope["annual_slope"] >= RAPID_PROGRESSOR_THRESHOLD).astype(float)
        rapid_slope.loc[rapid_slope["annual_slope"].isna(), "rapid_progressor_slope"] = np.nan

        rapid_slope_model, rapid_slope_p, rapid_slope_n, rapid_slope_txt = fit_logit_omnibus(
            rapid_slope,
            "rapid_progressor_slope",
            extra_terms=slope_covars
        )

        rapid_slope_rates = rapid_slope.groupby("Subtype")["rapid_progressor_slope"].mean().to_dict()

        result["rapid_progressor_slope"] = {
            "model": rapid_slope_model,
            "omnibus_p": rapid_slope_p,
            "n_used": rapid_slope_n,
            "rates_by_subtype": rapid_slope_rates,
            "summary_text": rapid_slope_txt
        }

    # --------------------------------------------------------
    # Mixed-effects longitudinal model
    # --------------------------------------------------------
    mixed_df, mixed_use_ledd, mixed_use_pcs = prepare_mixed_model_df(long_df, final_df, pcs_for_formula)

    mixed_fit, mixed_summary_text, mixed_p_interaction, mixed_model_tag = fit_mixed_model_robust(
        mixed_df=mixed_df,
        use_ledd=mixed_use_ledd,
        use_pcs=(len(pcs_for_formula) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY)
    )

    result["mixed_model"] = {
        "model": mixed_fit,
        "summary_text": mixed_summary_text,
        "interaction_p": mixed_p_interaction,
        "model_tag": mixed_model_tag,
        "n_rows": mixed_df.shape[0],
        "n_patients": mixed_df["PATNO"].nunique() if mixed_df.shape[0] > 0 else 0
    }

    result["summary"] = {
        "n_final_patients": final_df["PATNO"].nunique(),
        "n_long_patients": long_df["PATNO"].nunique(),
        "subtype_counts": final_df["Subtype"].value_counts().sort_index().to_dict(),
        "include_pcs": include_pcs,
        "pcs_used": pcs_for_formula
    }

    return result


def summarize_key_model_comparison(res_no, res_yes, analysis_set_label):
    rows = []

    def extract_table_p(res, table_name):
        table = res.get(table_name, pd.DataFrame())
        if isinstance(table, pd.DataFrame) and table.shape[0] > 0:
            return table["adj_subtype_p"].iloc[0]
        return np.nan

    row = {
        "analysis_set": analysis_set_label,
        "outcome": "UPDRS3_BL",
        "model_type": "OLS",
        "subtype_p_without_pcs": extract_table_p(res_no, "motor_baseline"),
        "subtype_p_with_pcs": extract_table_p(res_yes, "motor_baseline")
    }
    rows.append(row)

    row = {
        "analysis_set": analysis_set_label,
        "outcome": "Delta_UPDRS3",
        "model_type": "OLS",
        "subtype_p_without_pcs": np.nan,
        "subtype_p_with_pcs": np.nan
    }
    if isinstance(res_no["year2_delta"], pd.DataFrame) and res_no["year2_delta"].shape[0] > 0:
        row["subtype_p_without_pcs"] = res_no["year2_delta"]["adj_subtype_p"].iloc[0]
    if isinstance(res_yes["year2_delta"], pd.DataFrame) and res_yes["year2_delta"].shape[0] > 0:
        row["subtype_p_with_pcs"] = res_yes["year2_delta"]["adj_subtype_p"].iloc[0]
    rows.append(row)

    row = {
        "analysis_set": analysis_set_label,
        "outcome": "Fast_Progressor_Y2",
        "model_type": "Logit",
        "subtype_p_without_pcs": res_no["rapid_progressor_y2"].get("omnibus_p", np.nan),
        "subtype_p_with_pcs": res_yes["rapid_progressor_y2"].get("omnibus_p", np.nan)
    }
    rows.append(row)

    row = {
        "analysis_set": analysis_set_label,
        "outcome": "annual_slope",
        "model_type": "OLS",
        "subtype_p_without_pcs": np.nan,
        "subtype_p_with_pcs": np.nan
    }
    if isinstance(res_no["annual_slope"], pd.DataFrame) and res_no["annual_slope"].shape[0] > 0:
        row["subtype_p_without_pcs"] = res_no["annual_slope"]["adj_subtype_p"].iloc[0]
    if isinstance(res_yes["annual_slope"], pd.DataFrame) and res_yes["annual_slope"].shape[0] > 0:
        row["subtype_p_with_pcs"] = res_yes["annual_slope"]["adj_subtype_p"].iloc[0]
    rows.append(row)

    row = {
        "analysis_set": analysis_set_label,
        "outcome": "rapid_progressor_slope",
        "model_type": "Logit",
        "subtype_p_without_pcs": res_no["rapid_progressor_slope"].get("omnibus_p", np.nan),
        "subtype_p_with_pcs": res_yes["rapid_progressor_slope"].get("omnibus_p", np.nan)
    }
    rows.append(row)

    row = {
        "analysis_set": analysis_set_label,
        "outcome": "mixed_model_time_by_subtype",
        "model_type": "MixedLM",
        "subtype_p_without_pcs": res_no["mixed_model"].get("interaction_p", np.nan),
        "subtype_p_with_pcs": res_yes["mixed_model"].get("interaction_p", np.nan)
    }
    rows.append(row)

    return pd.DataFrame(rows)


def write_result_set_outputs(prefix, res_no, res_yes):
    # Tables
    if isinstance(res_no["motor_baseline"], pd.DataFrame):
        res_no["motor_baseline"].to_csv(os.path.join(OUT_DIR, f"{prefix}_motor_baseline_no_pcs.csv"), index=False)
    if isinstance(res_yes["motor_baseline"], pd.DataFrame):
        res_yes["motor_baseline"].to_csv(os.path.join(OUT_DIR, f"{prefix}_motor_baseline_with_pcs.csv"), index=False)

    if isinstance(res_no["nonmotor_baseline"], pd.DataFrame):
        res_no["nonmotor_baseline"].to_csv(os.path.join(OUT_DIR, f"{prefix}_nonmotor_baseline_no_pcs.csv"), index=False)
    if isinstance(res_yes["nonmotor_baseline"], pd.DataFrame):
        res_yes["nonmotor_baseline"].to_csv(os.path.join(OUT_DIR, f"{prefix}_nonmotor_baseline_with_pcs.csv"), index=False)

    if isinstance(res_no["year2_delta"], pd.DataFrame):
        res_no["year2_delta"].to_csv(os.path.join(OUT_DIR, f"{prefix}_year2_delta_no_pcs.csv"), index=False)
    if isinstance(res_yes["year2_delta"], pd.DataFrame):
        res_yes["year2_delta"].to_csv(os.path.join(OUT_DIR, f"{prefix}_year2_delta_with_pcs.csv"), index=False)

    if isinstance(res_no["annual_slope"], pd.DataFrame):
        res_no["annual_slope"].to_csv(os.path.join(OUT_DIR, f"{prefix}_annual_slope_no_pcs.csv"), index=False)
    if isinstance(res_yes["annual_slope"], pd.DataFrame):
        res_yes["annual_slope"].to_csv(os.path.join(OUT_DIR, f"{prefix}_annual_slope_with_pcs.csv"), index=False)

    # Mixed model text
    with open(os.path.join(OUT_DIR, f"{prefix}_mixed_model_no_pcs.txt"), "w", encoding="utf-8") as f:
        f.write(res_no["mixed_model"].get("summary_text", ""))

    with open(os.path.join(OUT_DIR, f"{prefix}_mixed_model_with_pcs.txt"), "w", encoding="utf-8") as f:
        f.write(res_yes["mixed_model"].get("summary_text", ""))

    # Rapid progressor text
    with open(os.path.join(OUT_DIR, f"{prefix}_rapid_progressor_y2_no_pcs.txt"), "w", encoding="utf-8") as f:
        f.write(res_no["rapid_progressor_y2"].get("summary_text", ""))

    with open(os.path.join(OUT_DIR, f"{prefix}_rapid_progressor_y2_with_pcs.txt"), "w", encoding="utf-8") as f:
        f.write(res_yes["rapid_progressor_y2"].get("summary_text", ""))

    with open(os.path.join(OUT_DIR, f"{prefix}_rapid_progressor_slope_no_pcs.txt"), "w", encoding="utf-8") as f:
        f.write(res_no["rapid_progressor_slope"].get("summary_text", ""))

    with open(os.path.join(OUT_DIR, f"{prefix}_rapid_progressor_slope_with_pcs.txt"), "w", encoding="utf-8") as f:
        f.write(res_yes["rapid_progressor_slope"].get("summary_text", ""))

    # Comparison table
    comp_df = summarize_key_model_comparison(res_no, res_yes, prefix)
    comp_df.to_csv(os.path.join(OUT_DIR, f"{prefix}_key_model_comparison.csv"), index=False)

    return comp_df


# ============================================================
# 4. LOAD INPUTS
# ============================================================

sub_all = load_subtype_file(SUBTYPE_FILE_ALL)
sub_high = load_subtype_file(SUBTYPE_FILE_HIGHCONF)

step2_final = load_step2_final(STEP2_FINAL)
step2_long = load_step2_long(STEP2_LONG)

status_df = None
if os.path.exists(STATUS_FILE):
    status_df = load_status(STATUS_FILE)

ancestry_df = load_optional_ancestry_file(OPTIONAL_ANCESTRY_FILE)
step2_final = attach_ancestry_pcs_if_available(step2_final, ancestry_df=ancestry_df)

pc_cols_found = get_pc_cols(step2_final)

print("Loaded all required files.")
print("Patients in full subtype file:", sub_all["PATNO"].nunique())
print("Patients in high-confidence subtype file:", sub_high["PATNO"].nunique())
print("Patients in Step 2 final file:", step2_final["PATNO"].nunique())
print("Patients in Step 2 longitudinal file:", step2_long["PATNO"].nunique())
print("Ancestry PC columns found:", pc_cols_found)

# ============================================================
# 5. PREPARE DATASETS
# ============================================================

final_all, long_all = prepare_analysis_data(
    subtype_df=sub_all,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df
)

final_high, long_high = prepare_analysis_data(
    subtype_df=sub_high,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df
)

# ============================================================
# 6. RUN ANALYSES: ALL PATIENTS
# ============================================================

results_all_no_pcs = run_model_set(
    final_df=final_all,
    long_df=long_all,
    include_pcs=False,
    label="all_patients_no_pcs"
)

results_all_with_pcs = run_model_set(
    final_df=final_all,
    long_df=long_all,
    include_pcs=True,
    label="all_patients_with_pcs"
)

# ============================================================
# 7. RUN ANALYSES: HIGH-CONFIDENCE PATIENTS
# ============================================================

results_high_no_pcs = run_model_set(
    final_df=final_high,
    long_df=long_high,
    include_pcs=False,
    label="highconf_no_pcs"
)

results_high_with_pcs = run_model_set(
    final_df=final_high,
    long_df=long_high,
    include_pcs=True,
    label="highconf_with_pcs"
)

# ============================================================
# 8. WRITE OUTPUTS
# ============================================================

comp_all = write_result_set_outputs("step4b_all", results_all_no_pcs, results_all_with_pcs)
comp_high = write_result_set_outputs("step4b_highconf", results_high_no_pcs, results_high_with_pcs)

combined_comp = pd.concat([comp_all, comp_high], axis=0, ignore_index=True)
combined_comp.to_csv(os.path.join(OUT_DIR, "step4b_combined_key_model_comparison.csv"), index=False)

# ============================================================
# 9. OVERVIEW SUMMARY
# ============================================================

lines = []
lines.append("STEP 4B: ANCESTRY-SENSITIVE VALIDATION SUMMARY")
lines.append("=" * 80)
lines.append("")
lines.append("INPUT FILES")
lines.append(f"SUBTYPE_FILE_ALL: {SUBTYPE_FILE_ALL}")
lines.append(f"SUBTYPE_FILE_HIGHCONF: {SUBTYPE_FILE_HIGHCONF}")
lines.append(f"STEP2_FINAL: {STEP2_FINAL}")
lines.append(f"STEP2_LONG: {STEP2_LONG}")
lines.append(f"STATUS_FILE: {STATUS_FILE}")
lines.append(f"OPTIONAL_ANCESTRY_FILE: {OPTIONAL_ANCESTRY_FILE}")
lines.append("")
lines.append("GLOBAL SUMMARY")
lines.append(f"Ancestry PC columns found in final dataset: {pc_cols_found}")
lines.append(f"Number of ancestry PCs found: {len(pc_cols_found)}")
lines.append(f"PD-only restriction enabled: {RESTRICT_TO_PD_ONLY}")
lines.append(f"Minimum follow-up years for longitudinal analysis: {MIN_FOLLOWUP_YEARS}")
lines.append(f"Rapid-progressor slope threshold: {RAPID_PROGRESSOR_THRESHOLD}")
lines.append("")

lines.append("ALL PATIENTS")
lines.append(f"Baseline/final patients: {results_all_no_pcs['summary']['n_final_patients']}")
lines.append(f"Longitudinal patients: {results_all_no_pcs['summary']['n_long_patients']}")
lines.append(f"Subtype counts: {results_all_no_pcs['summary']['subtype_counts']}")
lines.append(f"PCs used in with-PC models: {results_all_with_pcs['summary']['pcs_used']}")
lines.append("")

lines.append("HIGH-CONFIDENCE PATIENTS")
lines.append(f"Baseline/final patients: {results_high_no_pcs['summary']['n_final_patients']}")
lines.append(f"Longitudinal patients: {results_high_no_pcs['summary']['n_long_patients']}")
lines.append(f"Subtype counts: {results_high_no_pcs['summary']['subtype_counts']}")
lines.append(f"PCs used in with-PC models: {results_high_with_pcs['summary']['pcs_used']}")
lines.append("")

lines.append("KEY MODEL COMPARISON: ALL PATIENTS")
lines.append(str(comp_all))
lines.append("")
lines.append("KEY MODEL COMPARISON: HIGH-CONFIDENCE PATIENTS")
lines.append(str(comp_high))
lines.append("")

with open(os.path.join(OUT_DIR, "step4b_overview_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# ============================================================
# 10. FINAL CONSOLE SUMMARY
# ============================================================

print("\n================ STEP 4B COMPLETE ================")
print("Output directory:", OUT_DIR)
print("Ancestry PC columns found:", pc_cols_found)
print("\nAll-patients key comparison:")
print(comp_all)
print("\nHigh-confidence key comparison:")
print(comp_high)
print("\nSaved overview summary:",
      os.path.join(OUT_DIR, "step4b_overview_summary.txt"))
print("Done.")