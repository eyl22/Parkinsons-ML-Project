# ============================================================
# STEP 4: CLINICAL UTILITY & OUTCOME PREDICTION
# GENE-LEVEL BASELINE VERSION
# Based on the original Step 4 code, but uses the
# gene-level baseline subtype files instead of the
# pathway-based Step 3 subtype files.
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
OUT_DIR = "step4_outputs_baseline_gene"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_FOLLOWUP_YEARS = 1.5
RAPID_PROGRESSOR_THRESHOLD = 3.0   # annualized UPDRS III worsening points/year
YEAR2_EVENT_ID = "V06"

# whether to restrict to PD-only cohort using Participant_Status
RESTRICT_TO_PD_ONLY = True

# whether to keep only OFF visits for longitudinal motor analyses
USE_OFF_PREFERRED_LONGITUDINAL = True

# ============================================================
# 1. FILE PATHS
# ============================================================

# ---------- Gene-level baseline subtype outputs ----------
SUBTYPE_FILE_ALL = os.path.join(DATA_DIR, "baseline_gene_patient_subtypes_with_confidence.csv")
SUBTYPE_FILE_HIGHCONF = os.path.join(DATA_DIR, "baseline_gene_high_confidence_patient_subtypes.csv")

# ---------- Step 2 outputs ----------
STEP2_FINAL = os.path.join(DATA_DIR, "step2_clinical_utility_dataset_expanded.csv")
STEP2_LONG = os.path.join(DATA_DIR, "step2_longitudinal_updrs3_dataset.csv")
STEP2_NONMOTOR = os.path.join(DATA_DIR, "step2_baseline_nonmotor_dataset.csv")

# ---------- Raw status file for PD-only filtering ----------
STATUS_FILE = os.path.join(DATA_DIR, "Participant_Status_08Mar2026.csv")

# ============================================================
# 2. HELPERS
# ============================================================

def load_subtype_file(path):
    df = pd.read_csv(path)

    if "Patient_ID" in df.columns and "PATNO" not in df.columns:
        df = df.rename(columns={"Patient_ID": "PATNO"})

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)

    df["Subtype"] = pd.to_numeric(df["Subtype"], errors="coerce")
    df = df.dropna(subset=["Subtype"]).copy()
    df["Subtype"] = df["Subtype"].astype(int)

    df = df.drop_duplicates(subset=["PATNO"]).sort_values("PATNO").reset_index(drop=True)
    return df


def load_step2_final(path):
    df = pd.read_csv(path, low_memory=False)

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)

    numeric_cols = [
        "UPDRS3_BL", "UPDRS3_Y2", "Delta_UPDRS3", "Fast_Progressor_Y2",
        "Age_BL", "Disease_Duration_Years", "Symptom_Duration_Years", "LEDD_BL",
        "MoCA_BL", "SCOPA_AUT_BL", "Epworth_BL", "RBD_BL", "GDS_BL", "UPSIT_BL",
        "FreezingPastWeek_BL", "FallsPastWeek_BL", "FreezingPast12M_BL", "FallsPast12M_BL"
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    pc_cols = [c for c in df.columns if c.startswith("Genetic_PRS_PC")]
    for c in pc_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def load_step2_long(path):
    df = pd.read_csv(path, low_memory=False)

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)

    if "Subtype" in df.columns:
        df["Subtype"] = pd.to_numeric(df["Subtype"], errors="coerce")

    for c in ["NP3TOT", "OFFEXAM", "ONEXAM", "PDMEDYN"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["EXAMDT", "INFODT", "EXAMDT_PARSED", "INFODT_PARSED"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    return df


def load_status(path):
    df = pd.read_csv(path)
    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)
    return df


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

    pdstate = (
        out["PDSTATE"].astype(str).str.upper()
        if "PDSTATE" in out.columns
        else pd.Series(index=out.index, dtype=object)
    )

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


def get_baseline_rows(df):
    temp = df.copy()
    temp["is_BL"] = (temp["EVENT_ID"] == "BL").astype(int)
    temp = temp.sort_values(["PATNO", "is_BL", "visit_dt"], ascending=[True, False, True])
    out = temp.drop_duplicates(subset=["PATNO"], keep="first").copy()
    return out


def get_year2_rows(df, event_id="V06"):
    temp = df.copy()
    temp = temp[temp["EVENT_ID"] == event_id].copy()
    temp = temp.sort_values(["PATNO", "visit_dt"])
    temp = temp.drop_duplicates(subset=["PATNO"], keep="first").copy()
    return temp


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

    for col in [
        "Age_BL", "Disease_Duration_Years", "Symptom_Duration_Years", "LEDD_BL",
        "GMM_Max_Prob", "High_Confidence"
    ]:
        if col in formula:
            needed.append(col)

    if "C(Sex)" in formula and "Sex" in d.columns:
        needed.append("Sex")

    pc_cols = [c for c in d.columns if c.startswith("Genetic_PRS_PC")]
    for c in pc_cols:
        if c in formula:
            needed.append(c)

    needed = [c for c in needed if c in d.columns]
    d = d.dropna(subset=needed)

    if d.shape[0] == 0:
        return None, None, np.nan, 0

    model = smf.ols(formula, data=d).fit()
    anova = sm.stats.anova_lm(model, typ=2)

    p_sub = np.nan
    if "C(Subtype)" in anova.index:
        p_sub = anova.loc["C(Subtype)", "PR(>F)"]

    return model, anova, p_sub, d.shape[0]


def fit_logit_omnibus(data, outcome, extra_terms=""):
    d = data.dropna(subset=[outcome, "Subtype"]).copy()

    formula = f"{outcome} ~ C(Subtype)"
    if extra_terms:
        formula += " + " + extra_terms

    needed = [outcome, "Subtype"]

    for col in ["Age_BL", "Disease_Duration_Years", "LEDD_BL"]:
        if col in formula:
            needed.append(col)

    if "C(Sex)" in formula and "Sex" in d.columns:
        needed.append("Sex")

    pc_cols = [c for c in d.columns if c.startswith("Genetic_PRS_PC")]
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

    use_pcs = len(pc_cols) >= 3 and all(c in final_df.columns for c in pc_cols[:3])
    if use_pcs:
        mixed_cols += pc_cols[:3]
        baseline_covars_for_mixed += pc_cols[:3]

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
        needed += pc_cols[:3]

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
    if use_pcs and all(c in mixed_df.columns for c in ["Genetic_PRS_PC1", "Genetic_PRS_PC2", "Genetic_PRS_PC3"]):
        base_formula += " + Genetic_PRS_PC1 + Genetic_PRS_PC2 + Genetic_PRS_PC3"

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


def run_analysis_set(
    label,
    subtype_df,
    step2_final_df,
    step2_long_df,
    status_df=None
):
    results = {}

    # --------------------------------------------------------
    # Merge subtype labels onto step2 datasets
    # --------------------------------------------------------
    final_df = step2_final_df.merge(subtype_df, on="PATNO", how="inner", suffixes=("", "_sub"))
    long_df = step2_long_df.merge(subtype_df, on="PATNO", how="inner", suffixes=("", "_sub"))

    if "Subtype_sub" in final_df.columns:
        final_df["Subtype"] = final_df["Subtype_sub"]
        final_df = final_df.drop(columns=["Subtype_sub"])

    if "Subtype_sub" in long_df.columns:
        long_df["Subtype"] = long_df["Subtype_sub"]
        long_df = long_df.drop(columns=["Subtype_sub"])

    # --------------------------------------------------------
    # Optional PD-only restriction
    # --------------------------------------------------------
    if RESTRICT_TO_PD_ONLY and status_df is not None:
        pd_ids = pd_only_patnos(status_df)
        if pd_ids is not None:
            final_df = final_df[final_df["PATNO"].isin(pd_ids)].copy()
            long_df = long_df[long_df["PATNO"].isin(pd_ids)].copy()
            subtype_df = subtype_df[subtype_df["PATNO"].isin(pd_ids)].copy()

    # --------------------------------------------------------
    # Build longitudinal motor dataset
    # --------------------------------------------------------
    long_df = build_exam_state(long_df)
    long_df = choose_best_updrs3_visit_row(long_df)

    if USE_OFF_PREFERRED_LONGITUDINAL:
        pass

    long_df = add_longitudinal_time(long_df)
    long_df = require_followup(long_df, MIN_FOLLOWUP_YEARS)

    # --------------------------------------------------------
    # Baseline motor
    # --------------------------------------------------------
    baseline_motor_covars = "Age_BL + C(Sex) + Disease_Duration_Years + LEDD_BL"
    pc_cols = [c for c in final_df.columns if c.startswith("Genetic_PRS_PC")]
    if len(pc_cols) >= 3:
        baseline_motor_covars += " + Genetic_PRS_PC1 + Genetic_PRS_PC2 + Genetic_PRS_PC3"

    motor_baseline_outcomes = [c for c in ["UPDRS3_BL"] if c in final_df.columns]
    motor_baseline_results = baseline_test_table(final_df, motor_baseline_outcomes, baseline_motor_covars)
    results["motor_baseline"] = motor_baseline_results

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
    if len(pc_cols) >= 3:
        nonmotor_covars += " + Genetic_PRS_PC1 + Genetic_PRS_PC2 + Genetic_PRS_PC3"

    nonmotor_results = baseline_test_table(final_df, nonmotor_outcomes, nonmotor_covars)
    results["nonmotor_baseline"] = nonmotor_results

    # --------------------------------------------------------
    # Year-2 delta motor
    # --------------------------------------------------------
    delta_results = pd.DataFrame()
    if "Delta_UPDRS3" in final_df.columns:
        kw_p, anova_p, means, ns = fit_kw_anova(final_df, "Delta_UPDRS3")

        delta_covars = "Age_BL + C(Sex) + Disease_Duration_Years + LEDD_BL"
        if len(pc_cols) >= 3:
            delta_covars += " + Genetic_PRS_PC1 + Genetic_PRS_PC2 + Genetic_PRS_PC3"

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

        delta_results = pd.DataFrame([row])

    results["year2_delta"] = delta_results

    # --------------------------------------------------------
    # Rapid progressor from Step 2 wide outcome
    # --------------------------------------------------------
    rapid_results = {}
    if "Fast_Progressor_Y2" in final_df.columns:
        rapid_covars = "Age_BL + C(Sex) + Disease_Duration_Years + LEDD_BL"
        if len(pc_cols) >= 3:
            rapid_covars += " + Genetic_PRS_PC1 + Genetic_PRS_PC2 + Genetic_PRS_PC3"

        rapid_model, rapid_p, rapid_n, rapid_txt = fit_logit_omnibus(
            final_df,
            "Fast_Progressor_Y2",
            extra_terms=rapid_covars
        )

        rapid_rates = final_df.groupby("Subtype")["Fast_Progressor_Y2"].mean().to_dict()

        rapid_results = {
            "model": rapid_model,
            "omnibus_p": rapid_p,
            "n_used": rapid_n,
            "rates_by_subtype": rapid_rates,
            "summary_text": rapid_txt
        }

    results["rapid_progressor"] = rapid_results

    # --------------------------------------------------------
    # Annualized slope from longitudinal motor
    # --------------------------------------------------------
    slope_merge_cols = ["PATNO", "Subtype", "Age_BL", "Sex", "Disease_Duration_Years"] + pc_cols
    if "LEDD_BL" in final_df.columns:
        slope_merge_cols.append("LEDD_BL")

    slopes_df = patient_slopes(long_df, outcome="NP3TOT")
    slopes_df = slopes_df.merge(
        final_df[slope_merge_cols].drop_duplicates("PATNO"),
        on="PATNO",
        how="left"
    )

    slope_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
    if "LEDD_BL" in slopes_df.columns:
        slope_covars += " + LEDD_BL"
    if len(pc_cols) >= 3:
        slope_covars += " + Genetic_PRS_PC1 + Genetic_PRS_PC2 + Genetic_PRS_PC3"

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

    slope_results = pd.DataFrame([slope_row])
    results["annual_slope"] = slope_results
    results["slopes_df"] = slopes_df

    # --------------------------------------------------------
    # Rapid progressor from annual slope
    # --------------------------------------------------------
    rapid_slope = slopes_df.copy()
    rapid_slope["rapid_progressor_slope"] = (rapid_slope["annual_slope"] >= RAPID_PROGRESSOR_THRESHOLD).astype(float)
    rapid_slope.loc[rapid_slope["annual_slope"].isna(), "rapid_progressor_slope"] = np.nan

    rapid_slope_covars = slope_covars
    rapid_slope_model, rapid_slope_p, rapid_slope_n, rapid_slope_txt = fit_logit_omnibus(
        rapid_slope,
        "rapid_progressor_slope",
        extra_terms=rapid_slope_covars
    )

    rapid_slope_rates = rapid_slope.groupby("Subtype")["rapid_progressor_slope"].mean().to_dict()

    results["rapid_progressor_slope"] = {
        "model": rapid_slope_model,
        "omnibus_p": rapid_slope_p,
        "n_used": rapid_slope_n,
        "rates_by_subtype": rapid_slope_rates,
        "summary_text": rapid_slope_txt
    }

    # --------------------------------------------------------
    # Mixed-effects longitudinal model
    # --------------------------------------------------------
    mixed_df, mixed_use_ledd, mixed_use_pcs = prepare_mixed_model_df(long_df, final_df, pc_cols)

    mixed_fit, mixed_summary_text, mixed_p_interaction, mixed_model_tag = fit_mixed_model_robust(
        mixed_df=mixed_df,
        use_ledd=mixed_use_ledd,
        use_pcs=mixed_use_pcs
    )

    results["mixed_model"] = {
        "model": mixed_fit,
        "summary_text": mixed_summary_text,
        "interaction_p": mixed_p_interaction,
        "model_tag": mixed_model_tag,
        "n_rows": mixed_df.shape[0],
        "n_patients": mixed_df["PATNO"].nunique() if mixed_df.shape[0] > 0 else 0
    }

    # --------------------------------------------------------
    # Summary info
    # --------------------------------------------------------
    results["summary"] = {
        "analysis_label": label,
        "n_subtype_patients": subtype_df["PATNO"].nunique(),
        "n_final_patients": final_df["PATNO"].nunique(),
        "n_long_patients": long_df["PATNO"].nunique(),
        "subtype_counts": final_df["Subtype"].value_counts().sort_index().to_dict()
    }

    return results


def write_results_set(results, out_prefix):
    if isinstance(results["motor_baseline"], pd.DataFrame):
        results["motor_baseline"].to_csv(os.path.join(OUT_DIR, f"{out_prefix}_motor_baseline_results.csv"), index=False)

    if isinstance(results["nonmotor_baseline"], pd.DataFrame):
        results["nonmotor_baseline"].to_csv(os.path.join(OUT_DIR, f"{out_prefix}_nonmotor_baseline_results.csv"), index=False)

    if isinstance(results["year2_delta"], pd.DataFrame):
        results["year2_delta"].to_csv(os.path.join(OUT_DIR, f"{out_prefix}_year2_delta_results.csv"), index=False)

    if isinstance(results["annual_slope"], pd.DataFrame):
        results["annual_slope"].to_csv(os.path.join(OUT_DIR, f"{out_prefix}_annual_slope_results.csv"), index=False)

    if isinstance(results["slopes_df"], pd.DataFrame):
        results["slopes_df"].to_csv(os.path.join(OUT_DIR, f"{out_prefix}_patient_slopes.csv"), index=False)

    with open(os.path.join(OUT_DIR, f"{out_prefix}_mixed_model_summary.txt"), "w", encoding="utf-8") as f:
        f.write(results["mixed_model"]["summary_text"])

    with open(os.path.join(OUT_DIR, f"{out_prefix}_rapid_progressor_y2_model.txt"), "w", encoding="utf-8") as f:
        f.write(results["rapid_progressor"].get("summary_text", ""))

    with open(os.path.join(OUT_DIR, f"{out_prefix}_rapid_progressor_slope_model.txt"), "w", encoding="utf-8") as f:
        f.write(results["rapid_progressor_slope"].get("summary_text", ""))

    lines = []
    lines.append(f"STEP 4 SUMMARY: {results['summary']['analysis_label']}")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Subtype-file patients: {results['summary']['n_subtype_patients']}")
    lines.append(f"Patients in baseline final dataset: {results['summary']['n_final_patients']}")
    lines.append(f"Patients in longitudinal motor dataset: {results['summary']['n_long_patients']}")
    lines.append("Subtype counts:")
    lines.append(str(results["summary"]["subtype_counts"]))
    lines.append("")

    lines.append("MOTOR BASELINE RESULTS")
    lines.append(str(results["motor_baseline"]))
    lines.append("")

    lines.append("NON-MOTOR BASELINE RESULTS")
    lines.append(str(results["nonmotor_baseline"]))
    lines.append("")

    lines.append("YEAR 2 DELTA RESULTS")
    lines.append(str(results["year2_delta"]))
    lines.append("")

    lines.append("ANNUAL SLOPE RESULTS")
    lines.append(str(results["annual_slope"]))
    lines.append("")

    lines.append("RAPID PROGRESSOR (YEAR 2) OMNIBUS P")
    lines.append(str(results["rapid_progressor"].get("omnibus_p", np.nan)))
    lines.append("Rates by subtype:")
    lines.append(str(results["rapid_progressor"].get("rates_by_subtype", {})))
    lines.append("")

    lines.append("RAPID PROGRESSOR (ANNUAL SLOPE) OMNIBUS P")
    lines.append(str(results["rapid_progressor_slope"].get("omnibus_p", np.nan)))
    lines.append("Rates by subtype:")
    lines.append(str(results["rapid_progressor_slope"].get("rates_by_subtype", {})))
    lines.append("")

    lines.append("MIXED MODEL INTERACTION P")
    lines.append(str(results["mixed_model"]["interaction_p"]))
    lines.append(f"Mixed model version: {results['mixed_model'].get('model_tag', 'NA')}")
    lines.append(f"Mixed model rows: {results['mixed_model']['n_rows']}")
    lines.append(f"Mixed model patients: {results['mixed_model']['n_patients']}")
    lines.append("")

    with open(os.path.join(OUT_DIR, f"{out_prefix}_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# 3. LOAD INPUTS
# ============================================================

sub_all = load_subtype_file(SUBTYPE_FILE_ALL)
sub_high = load_subtype_file(SUBTYPE_FILE_HIGHCONF)

step2_final = load_step2_final(STEP2_FINAL)
step2_long = load_step2_long(STEP2_LONG)

status_df = None
if os.path.exists(STATUS_FILE):
    status_df = load_status(STATUS_FILE)

# ============================================================
# 4. RUN ANALYSES
# ============================================================

results_all = run_analysis_set(
    label="all_patients",
    subtype_df=sub_all,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df
)

results_high = run_analysis_set(
    label="high_confidence_only",
    subtype_df=sub_high,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df
)

# ============================================================
# 5. WRITE OUTPUTS
# ============================================================

write_results_set(results_all, "step4_baseline_gene_all")
write_results_set(results_high, "step4_baseline_gene_highconf")

comparison_rows = []

for tag, res in [("all_patients", results_all), ("high_confidence_only", results_high)]:
    row = {
        "analysis_set": tag,
        "n_subtype_patients": res["summary"]["n_subtype_patients"],
        "n_baseline_final": res["summary"]["n_final_patients"],
        "n_longitudinal": res["summary"]["n_long_patients"],
        "mixed_model_interaction_p": res["mixed_model"]["interaction_p"],
        "mixed_model_version": res["mixed_model"].get("model_tag", "NA"),
        "rapid_progressor_y2_p": res["rapid_progressor"].get("omnibus_p", np.nan),
        "rapid_progressor_slope_p": res["rapid_progressor_slope"].get("omnibus_p", np.nan)
    }

    if isinstance(res["motor_baseline"], pd.DataFrame) and res["motor_baseline"].shape[0] > 0:
        row["baseline_updrs3_adj_p"] = res["motor_baseline"].loc[
            res["motor_baseline"]["outcome"] == "UPDRS3_BL", "adj_subtype_p"
        ].iloc[0]

    if isinstance(res["year2_delta"], pd.DataFrame) and res["year2_delta"].shape[0] > 0:
        row["delta_updrs3_adj_p"] = res["year2_delta"]["adj_subtype_p"].iloc[0]

    if isinstance(res["annual_slope"], pd.DataFrame) and res["annual_slope"].shape[0] > 0:
        row["annual_slope_adj_p"] = res["annual_slope"]["adj_subtype_p"].iloc[0]

    comparison_rows.append(row)

comparison_df = pd.DataFrame(comparison_rows)
comparison_df.to_csv(os.path.join(OUT_DIR, "step4_baseline_gene_all_vs_highconf_comparison.csv"), index=False)

print("Done.")
print("Outputs saved to:", OUT_DIR)