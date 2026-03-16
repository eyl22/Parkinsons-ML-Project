# ============================================================
# STEP 4: CLINICAL UTILITY, OUTCOME PREDICTION,
# STRONGER ANCESTRY-SENSITIVE VALIDATION,
# AND INCREMENTAL PREDICTIVE VALUE TESTING
# Updated to use new Step 2 + Step 3 outputs directly
# Robust mixed-model version
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd

from scipy import stats
from scipy.optimize import linear_sum_assignment
import statsmodels.api as sm
import statsmodels.formula.api as smf

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import (
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ============================================================
# 0. SETTINGS
# ============================================================

DATA_DIR = "."
OUT_DIR = "step4_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_FOLLOWUP_YEARS = 1.5
RAPID_PROGRESSOR_THRESHOLD = 3.0   # annualized UPDRS III worsening points/year
YEAR2_EVENT_ID = "V06"

# whether to restrict to PD-only cohort using Participant_Status
RESTRICT_TO_PD_ONLY = True

# whether to keep only OFF visits for longitudinal motor analyses
USE_OFF_PREFERRED_LONGITUDINAL = True

# ancestry validation settings
ANCESTRY_PC_PREFIX = "Genetic_PRS_PC"
MIN_PCS_FOR_ANCESTRY_SENSITIVITY = 3
MAX_PCS_FOR_ANCESTRY_DIAGNOSTICS = 10
PCS_FOR_PC_ONLY_SUBTYPE_MODEL = 10
PCS_FOR_PC_DEFINED_GROUPS = 5
PC_DEFINED_GROUP_K_OPTIONS = [2, 3, 4]
MIN_MAIN_GROUP_SIZE = 50

# optional external ancestry file if PCs are not already in Step 2 final dataset
OPTIONAL_ANCESTRY_FILE = os.path.join(DATA_DIR, "PPMI_Project_9001_20250624_08Mar2026.csv")

# optional feature matrix for subgroup-only re-clustering check
# point this to the SAME patient-by-feature matrix used in Step 3 if possible
OPTIONAL_FEATURE_MATRIX_FILE = os.path.join(DATA_DIR, "patient_by_pathway_burden.csv")
EXPECTED_N_SUBTYPES = 4
RANDOM_STATE = 42

# predictive-value add-on settings
PREDICTION_CV_SPLITS = 5
PREDICTION_CV_REPEATS = 10
PREDICTION_PC_COUNT = 3
PREDICTION_MIN_PER_CLASS = 2
PREDICTION_CALIBRATION_BINS = 10
PREDICTION_REGRESSION_ALPHA = 1.0

# use a cleaner, publication-style baseline model
# age + sex + duration + baseline motor + cognition + medication + ancestry PCs
USE_CLEAN_PRIMARY_BASELINE = True

# interaction anchors for subtype-modified clinical effects
INTERACTION_ANCHOR_PRIORITY = [
    "UPDRS3_BL",
    "Disease_Duration_Years",
    "Symptom_Duration_Years",
    "MoCA_BL",
    "LEDD_BL",
]
MAX_INTERACTION_ANCHORS = 3

# ============================================================
# 1. FILE PATHS
# ============================================================

# ---------- Step 3 outputs ----------
SUBTYPE_FILE_ALL = os.path.join(DATA_DIR, "step3_k4_patient_subtypes_with_confidence.csv")
SUBTYPE_FILE_HIGHCONF = os.path.join(DATA_DIR, "step3_high_confidence_patient_subtypes.csv")

# ---------- Step 2 outputs ----------
STEP2_FINAL = os.path.join(DATA_DIR, "step2_clinical_utility_dataset.csv")
STEP2_LONG = os.path.join(DATA_DIR, "step2_longitudinal_updrs3_dataset.csv")

# ---------- Raw status file for PD-only filtering ----------
STATUS_FILE = os.path.join(DATA_DIR, "Participant_Status_08Mar2026.csv")

# ============================================================
# 2. HELPERS
# ============================================================

def make_logistic_model():
    return LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_STATE
    )


def get_best_visit_date_col(df):
    for c in ["EXAMDT_PARSED", "EXAMDT", "INFODT_PARSED", "INFODT"]:
        if c in df.columns:
            return c
    return None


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

    # coerce any probability / confidence columns if they exist
    for c in df.columns:
        if c in ["PATNO", "Subtype"]:
            continue
        cu = str(c).upper()
        if (
            ("PROB" in cu)
            or ("POSTERIOR" in cu)
            or ("CONF" in cu)
            or ("GMM" in cu)
        ):
            df[c] = pd.to_numeric(df[c], errors="coerce")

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

    pc_cols = [c for c in df.columns if c.startswith(ANCESTRY_PC_PREFIX)]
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

    if "EXAMDT_PARSED" not in df.columns and "EXAMDT" in df.columns:
        df["EXAMDT_PARSED"] = df["EXAMDT"]
    if "INFODT_PARSED" not in df.columns and "INFODT" in df.columns:
        df["INFODT_PARSED"] = df["INFODT"]

    return df


def load_status(path):
    df = pd.read_csv(path)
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


def load_optional_feature_matrix(path):
    if not os.path.exists(path):
        return None

    df = pd.read_csv(path, low_memory=False)

    if "PATNO" not in df.columns:
        if "Patient_ID" in df.columns:
            df = df.rename(columns={"Patient_ID": "PATNO"})
        else:
            return None

    df["PATNO"] = pd.to_numeric(df["PATNO"], errors="coerce")
    df = df.dropna(subset=["PATNO"]).copy()
    df["PATNO"] = df["PATNO"].astype(int)

    feature_cols = [c for c in df.columns if c != "PATNO"]
    if len(feature_cols) == 0:
        return None

    for c in feature_cols:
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


def has_minimum_pcs(df, min_n=3):
    return len(get_pc_cols(df)) >= min_n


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

    out["ExamState"] = pd.Series(pd.NA, index=out.index, dtype="object")

    if "PDSTATE" in out.columns:
        out.loc[pdstate == "OFF", "ExamState"] = "OFF"
        out.loc[pdstate == "ON", "ExamState"] = "ON"

    if "OFFEXAM" in out.columns:
        out.loc[out["ExamState"].isna() & (out["OFFEXAM"] == 1), "ExamState"] = "OFF"

    if "ONEXAM" in out.columns:
        out.loc[out["ExamState"].isna() & (out["ONEXAM"] == 1), "ExamState"] = "ON"

    return out


def choose_best_updrs3_visit_row(df):
    temp = df.copy()
    temp = build_exam_state(temp)

    temp["prefer_off"] = 0
    temp.loc[temp["ExamState"] == "OFF", "prefer_off"] = 2
    temp.loc[temp["ExamState"].isna(), "prefer_off"] = 1

    temp["has_np3tot"] = temp["NP3TOT"].notna().astype(int)

    date_col = get_best_visit_date_col(temp)
    if date_col is not None:
        temp["has_date"] = temp[date_col].notna().astype(int)
    else:
        temp["has_date"] = 0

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

    date_col = get_best_visit_date_col(temp)
    if date_col is None:
        raise ValueError(
            "No usable visit date column found. Expected one of: "
            "EXAMDT_PARSED, EXAMDT, INFODT_PARSED, INFODT."
        )

    temp["visit_dt"] = temp[date_col]
    temp = temp.dropna(subset=["visit_dt"]).copy()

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

    pc_cols = [c for c in d.columns if c.startswith(ANCESTRY_PC_PREFIX)]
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

    mixed_df["Sex"] = mixed_df["Sex"].astype("string").str.strip()
    mixed_df["Sex"] = mixed_df["Sex"].replace({
        "": pd.NA,
        "nan": pd.NA,
        "None": pd.NA,
        "<NA>": pd.NA
    })
    mixed_df = mixed_df.dropna(subset=["Sex"]).copy()
    mixed_df["Sex"] = mixed_df["Sex"].astype("category")

    visit_counts = mixed_df.groupby("PATNO").size()
    good_ids = visit_counts[visit_counts >= 2].index
    mixed_df = mixed_df[mixed_df["PATNO"].isin(good_ids)].copy()

    mixed_df = mixed_df.sort_values(["PATNO", "time_years"]).reset_index(drop=True)

    return mixed_df, use_ledd, use_pcs


def fit_mixed_model_robust(mixed_df, use_ledd=True, use_pcs=True):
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


def prepare_analysis_frames(subtype_df, step2_final_df, step2_long_df, status_df=None):
    subtype_local = subtype_df.copy()

    final_df = step2_final_df.merge(subtype_local, on="PATNO", how="inner", suffixes=("", "_sub"))
    long_df = step2_long_df.merge(subtype_local, on="PATNO", how="inner", suffixes=("", "_sub"))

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
            subtype_local = subtype_local[subtype_local["PATNO"].isin(pd_ids)].copy()

    long_df = build_exam_state(long_df)
    long_df = choose_best_updrs3_visit_row(long_df)

    if USE_OFF_PREFERRED_LONGITUDINAL:
        pass

    long_df = add_longitudinal_time(long_df)
    long_df = require_followup(long_df, MIN_FOLLOWUP_YEARS)

    return subtype_local, final_df, long_df


def fit_pc_as_outcome_by_subtype(data, pc_name):
    model, anova, p_sub, n_used = fit_ols_omnibus(data, pc_name, extra_terms="")
    eta_sq = np.nan
    if anova is not None and "C(Subtype)" in anova.index and "sum_sq" in anova.columns:
        ss_sub = anova.loc["C(Subtype)", "sum_sq"]
        ss_total = anova["sum_sq"].sum()
        if ss_total > 0:
            eta_sq = ss_sub / ss_total
    return model, anova, p_sub, n_used, eta_sq


def ancestry_pc_by_subtype_table(final_df, max_pcs=10):
    rows = []
    pc_cols = get_pc_cols(final_df)[:max_pcs]

    for pc in pc_cols:
        kw_p, anova_p, means, ns = fit_kw_anova(final_df, pc)
        _, _, ols_p, n_used, eta_sq = fit_pc_as_outcome_by_subtype(final_df, pc)

        row = {
            "pc": pc,
            "n_nonmissing": int(final_df[pc].notna().sum()),
            "kw_p": kw_p,
            "anova_p": anova_p,
            "ols_subtype_p": ols_p,
            "eta_sq": eta_sq,
            "n_used": n_used,
        }

        subtype_values = sorted(final_df["Subtype"].dropna().unique().tolist())
        for s in subtype_values:
            row[f"mean_subtype_{s}"] = means.get(s, np.nan)
            row[f"n_subtype_{s}"] = ns.get(s, 0)

        rows.append(row)

    return pd.DataFrame(rows)


def subtype_prediction_from_pcs(final_df, max_pcs=10):
    result = {
        "status": "skipped",
        "summary_text": "",
        "metrics_df": pd.DataFrame(),
        "confusion_df": pd.DataFrame(),
        "predictions_df": pd.DataFrame(),
    }

    pc_cols = get_pc_cols(final_df)[:max_pcs]
    if len(pc_cols) < MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
        result["summary_text"] = "Subtype prediction from PCs skipped: not enough ancestry PCs."
        return result

    cols = ["PATNO", "Subtype"] + pc_cols
    d = final_df[cols].dropna().copy()

    if d.shape[0] == 0 or d["Subtype"].nunique() < 2:
        result["summary_text"] = "Subtype prediction from PCs skipped: insufficient usable rows or subtype variation."
        return result

    counts = d["Subtype"].value_counts().sort_index()
    min_class_n = counts.min()
    if min_class_n < 2:
        result["summary_text"] = "Subtype prediction from PCs skipped: at least one subtype has fewer than 2 patients."
        return result

    n_splits = min(5, int(min_class_n))
    if n_splits < 2:
        result["summary_text"] = "Subtype prediction from PCs skipped: too few patients per subtype for stratified CV."
        return result

    X = d[pc_cols].values
    y = d["Subtype"].astype(int).values

    pipe = make_pipeline(
        StandardScaler(),
        make_logistic_model()
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    try:
        y_pred = cross_val_predict(pipe, X, y, cv=cv)
    except Exception as e:
        result["summary_text"] = f"Subtype prediction from PCs failed: {e}"
        return result

    majority_label = counts.idxmax()
    y_base = np.repeat(majority_label, len(y))

    metrics_row = {
        "n_patients": int(len(y)),
        "n_pcs_used": int(len(pc_cols)),
        "pcs_used": ",".join(pc_cols),
        "cv_folds": int(n_splits),
        "cv_accuracy": accuracy_score(y, y_pred),
        "cv_balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "cv_macro_f1": f1_score(y, y_pred, average="macro"),
        "majority_baseline_accuracy": accuracy_score(y, y_base),
        "majority_baseline_balanced_accuracy": balanced_accuracy_score(y, y_base),
    }

    labels = sorted(np.unique(y).tolist())
    cm = confusion_matrix(y, y_pred, labels=labels)
    confusion_df = pd.DataFrame(
        cm,
        index=[f"true_subtype_{x}" for x in labels],
        columns=[f"pred_subtype_{x}" for x in labels],
    )

    predictions_df = d[["PATNO"]].copy()
    predictions_df["true_subtype"] = y
    predictions_df["pred_subtype"] = y_pred

    lines = []
    lines.append("PC-ONLY SUBTYPE PREDICTION")
    lines.append("=" * 70)
    lines.append(f"Patients used: {len(y)}")
    lines.append(f"PCs used: {pc_cols}")
    lines.append(f"CV folds: {n_splits}")
    lines.append(f"CV accuracy: {metrics_row['cv_accuracy']:.4f}")
    lines.append(f"CV balanced accuracy: {metrics_row['cv_balanced_accuracy']:.4f}")
    lines.append(f"CV macro F1: {metrics_row['cv_macro_f1']:.4f}")
    lines.append(f"Majority-class baseline accuracy: {metrics_row['majority_baseline_accuracy']:.4f}")
    lines.append(f"Majority-class baseline balanced accuracy: {metrics_row['majority_baseline_balanced_accuracy']:.4f}")
    lines.append("")
    lines.append("Confusion matrix:")
    lines.append(str(confusion_df))

    result["status"] = "completed"
    result["summary_text"] = "\n".join(lines)
    result["metrics_df"] = pd.DataFrame([metrics_row])
    result["confusion_df"] = confusion_df
    result["predictions_df"] = predictions_df
    return result


def find_explicit_ancestry_column(df):
    candidate_cols = [
        "Genetic_Ancestry",
        "GENETIC_ANCESTRY",
        "Ancestry",
        "ANCESTRY",
        "Ancestry_Group",
        "Genetic_Ancestry_Group",
    ]
    for c in candidate_cols:
        if c in df.columns:
            return c

    for c in df.columns:
        cu = c.upper()
        if ("ANCESTR" in cu) and (ANCESTRY_PC_PREFIX.upper() not in cu):
            return c

    return None


def infer_pc_defined_groups(final_df, max_pcs=5):
    result = {
        "status": "skipped",
        "source": "pc_defined_groups",
        "label_col": "PC_DEFINED_ANCESTRY_GROUP",
        "labeled_df": pd.DataFrame(),
        "group_counts_df": pd.DataFrame(),
        "subtype_by_group_df": pd.DataFrame(),
        "summary_text": "",
        "best_k": np.nan,
        "best_silhouette": np.nan,
        "pcs_used": [],
    }

    pc_cols = get_pc_cols(final_df)[:max_pcs]
    if len(pc_cols) < MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
        result["summary_text"] = "PC-defined ancestry groups skipped: not enough ancestry PCs."
        return result

    d = final_df[["PATNO", "Subtype"] + pc_cols].dropna().copy()
    if d.shape[0] < 20:
        result["summary_text"] = "PC-defined ancestry groups skipped: too few complete rows."
        return result

    X = StandardScaler().fit_transform(d[pc_cols].values)

    best_model = None
    best_k = None
    best_sil = -np.inf

    for k in PC_DEFINED_GROUP_K_OPTIONS:
        if k < 2 or k >= d.shape[0]:
            continue
        try:
            km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE)
            labels = km.fit_predict(X)
            if len(np.unique(labels)) < 2:
                continue
            sil = silhouette_score(X, labels)
            if sil > best_sil:
                best_sil = sil
                best_k = k
                best_model = km
        except Exception:
            continue

    if best_model is None:
        result["summary_text"] = "PC-defined ancestry groups failed: no usable clustering solution."
        return result

    d[result["label_col"]] = best_model.predict(X)
    d[result["label_col"]] = d[result["label_col"]].astype(int)

    group_counts_df = (
        d[result["label_col"]]
        .value_counts()
        .sort_index()
        .rename_axis("group")
        .reset_index(name="n_patients")
    )

    subtype_by_group_df = pd.crosstab(
        d[result["label_col"]],
        d["Subtype"],
        rownames=["group"],
        colnames=["Subtype"]
    )

    lines = []
    lines.append("PC-DEFINED ANCESTRY GROUPS")
    lines.append("=" * 70)
    lines.append(f"Rows used: {d.shape[0]}")
    lines.append(f"PCs used: {pc_cols}")
    lines.append(f"Chosen k: {best_k}")
    lines.append(f"Silhouette: {best_sil:.4f}")
    lines.append("")
    lines.append("Group sizes:")
    lines.append(str(group_counts_df))
    lines.append("")
    lines.append("Subtype by group:")
    lines.append(str(subtype_by_group_df))

    result["status"] = "completed"
    result["labeled_df"] = d[["PATNO", result["label_col"]]].copy()
    result["group_counts_df"] = group_counts_df
    result["subtype_by_group_df"] = subtype_by_group_df.reset_index()
    result["summary_text"] = "\n".join(lines)
    result["best_k"] = best_k
    result["best_silhouette"] = best_sil
    result["pcs_used"] = pc_cols
    return result


def define_main_ancestry_subgroup(final_df):
    result = {
        "status": "skipped",
        "source": "",
        "label_col": "",
        "main_group_label": None,
        "main_group_patnos": [],
        "group_counts_df": pd.DataFrame(),
        "subtype_by_group_df": pd.DataFrame(),
        "labeled_df": pd.DataFrame(),
        "summary_text": "",
    }

    explicit_col = find_explicit_ancestry_column(final_df)

    if explicit_col is not None:
        d = final_df[["PATNO", "Subtype", explicit_col]].copy()
        d = d.dropna(subset=[explicit_col]).copy()

        if d.shape[0] > 0 and d[explicit_col].nunique() >= 2:
            d[explicit_col] = d[explicit_col].astype(str).str.strip()
            d = d[d[explicit_col] != ""].copy()

            if d.shape[0] > 0 and d[explicit_col].nunique() >= 2:
                group_counts_df = (
                    d[explicit_col]
                    .value_counts()
                    .rename_axis("group")
                    .reset_index(name="n_patients")
                )
                main_group_label = group_counts_df.iloc[0]["group"]
                main_group_patnos = d.loc[d[explicit_col] == main_group_label, "PATNO"].astype(int).tolist()

                subtype_by_group_df = pd.crosstab(
                    d[explicit_col],
                    d["Subtype"],
                    rownames=["group"],
                    colnames=["Subtype"]
                )

                lines = []
                lines.append("MAIN ANCESTRY SUBGROUP")
                lines.append("=" * 70)
                lines.append(f"Source: explicit ancestry column ({explicit_col})")
                lines.append(f"Main group label: {main_group_label}")
                lines.append(f"Main group size: {len(main_group_patnos)}")
                lines.append("")
                lines.append("Group sizes:")
                lines.append(str(group_counts_df))
                lines.append("")
                lines.append("Subtype by group:")
                lines.append(str(subtype_by_group_df))

                result["status"] = "completed"
                result["source"] = f"explicit_col:{explicit_col}"
                result["label_col"] = explicit_col
                result["main_group_label"] = main_group_label
                result["main_group_patnos"] = main_group_patnos
                result["group_counts_df"] = group_counts_df
                result["subtype_by_group_df"] = subtype_by_group_df.reset_index()
                result["labeled_df"] = d[["PATNO", explicit_col]].copy()
                result["summary_text"] = "\n".join(lines)
                return result

    pc_group_result = infer_pc_defined_groups(final_df, max_pcs=PCS_FOR_PC_DEFINED_GROUPS)
    if pc_group_result["status"] != "completed":
        result["summary_text"] = pc_group_result["summary_text"]
        return result

    group_counts_df = pc_group_result["group_counts_df"].copy()
    main_group_label = int(group_counts_df.iloc[0]["group"])
    label_col = pc_group_result["label_col"]
    labeled_df = pc_group_result["labeled_df"].copy()
    main_group_patnos = labeled_df.loc[labeled_df[label_col] == main_group_label, "PATNO"].astype(int).tolist()

    lines = []
    lines.append("MAIN ANCESTRY SUBGROUP")
    lines.append("=" * 70)
    lines.append("Source: PC-defined ancestry-like groups from ancestry PCs")
    lines.append(f"Main group label: {main_group_label}")
    lines.append(f"Main group size: {len(main_group_patnos)}")
    lines.append("")
    lines.append(pc_group_result["summary_text"])

    result["status"] = "completed"
    result["source"] = "pc_defined_groups"
    result["label_col"] = label_col
    result["main_group_label"] = main_group_label
    result["main_group_patnos"] = main_group_patnos
    result["group_counts_df"] = group_counts_df
    result["subtype_by_group_df"] = pc_group_result["subtype_by_group_df"]
    result["labeled_df"] = labeled_df
    result["summary_text"] = "\n".join(lines)
    return result


def approximate_subgroup_reclustering(feature_df, subgroup_patnos, original_subtype_df, n_clusters=4):
    result = {
        "status": "skipped",
        "summary_text": "",
        "metrics_df": pd.DataFrame(),
        "contingency_df": pd.DataFrame(),
        "assignments_df": pd.DataFrame(),
    }

    if feature_df is None:
        result["summary_text"] = (
            "Subgroup-only re-clustering skipped: optional feature matrix not found. "
            "Set OPTIONAL_FEATURE_MATRIX_FILE to the same patient-by-feature matrix used in Step 3."
        )
        return result

    d = feature_df[feature_df["PATNO"].isin(set(subgroup_patnos))].copy()
    d = d.merge(original_subtype_df[["PATNO", "Subtype"]].drop_duplicates("PATNO"), on="PATNO", how="inner")

    feature_cols = [c for c in d.columns if c not in ["PATNO", "Subtype"]]
    if len(feature_cols) == 0:
        result["summary_text"] = "Subgroup-only re-clustering skipped: no usable feature columns."
        return result

    d = d.dropna(subset=feature_cols + ["Subtype"]).copy()
    if d.shape[0] < max(n_clusters * 5, 20):
        result["summary_text"] = "Subgroup-only re-clustering skipped: too few subgroup patients with complete feature data."
        return result

    variances = d[feature_cols].var(axis=0)
    keep_features = variances[variances > 0].index.tolist()
    if len(keep_features) == 0:
        result["summary_text"] = "Subgroup-only re-clustering skipped: all feature columns are constant."
        return result

    X = d[keep_features].values
    X_scaled = StandardScaler().fit_transform(X)

    n_components = min(10, X_scaled.shape[0] - 1, X_scaled.shape[1])
    if n_components < 2:
        result["summary_text"] = "Subgroup-only re-clustering skipped: not enough dimensions for PCA."
        return result

    X_pca = PCA(n_components=n_components, random_state=RANDOM_STATE).fit_transform(X_scaled)

    try:
        km = KMeans(n_clusters=n_clusters, n_init=50, random_state=RANDOM_STATE)
        clusters = km.fit_predict(X_pca)
    except Exception as e:
        result["summary_text"] = f"Subgroup-only re-clustering failed: {e}"
        return result

    ari = adjusted_rand_score(d["Subtype"].astype(int).values, clusters)
    sil = np.nan
    if len(np.unique(clusters)) > 1:
        try:
            sil = silhouette_score(X_pca, clusters)
        except Exception:
            sil = np.nan

    contingency = pd.crosstab(
        d["Subtype"].astype(int),
        clusters,
        rownames=["original_subtype"],
        colnames=["subgroup_recluster"]
    )

    best_match_acc = np.nan
    if contingency.values.sum() > 0:
        cost = contingency.values.max() - contingency.values
        row_ind, col_ind = linear_sum_assignment(cost)
        matched = contingency.values[row_ind, col_ind].sum()
        best_match_acc = matched / contingency.values.sum()

    metrics_df = pd.DataFrame([{
        "n_patients": int(d.shape[0]),
        "n_features_used": int(len(keep_features)),
        "n_pca_components_used": int(n_components),
        "n_clusters": int(n_clusters),
        "adjusted_rand_index_vs_original_subtypes": ari,
        "best_match_accuracy_vs_original_subtypes": best_match_acc,
        "silhouette_in_subgroup_recluster": sil,
        "note": "Approximate subgroup-only re-clustering. Best if OPTIONAL_FEATURE_MATRIX_FILE matches the Step 3 input matrix."
    }])

    assignments_df = d[["PATNO", "Subtype"]].copy()
    assignments_df["subgroup_recluster"] = clusters

    lines = []
    lines.append("APPROXIMATE SUBGROUP-ONLY RE-CLUSTERING")
    lines.append("=" * 70)
    lines.append(f"Patients used: {d.shape[0]}")
    lines.append(f"Features used: {len(keep_features)}")
    lines.append(f"PCA components used: {n_components}")
    lines.append(f"Clusters used: {n_clusters}")
    lines.append(f"Adjusted Rand Index vs original subtype labels: {ari:.4f}")
    lines.append(f"Best-match accuracy vs original subtype labels: {best_match_acc:.4f}" if pd.notna(best_match_acc) else "Best-match accuracy: NA")
    lines.append(f"Silhouette: {sil:.4f}" if pd.notna(sil) else "Silhouette: NA")
    lines.append("")
    lines.append(str(contingency))

    result["status"] = "completed"
    result["summary_text"] = "\n".join(lines)
    result["metrics_df"] = metrics_df
    result["contingency_df"] = contingency.reset_index()
    result["assignments_df"] = assignments_df
    return result


def run_analysis_set(
    label,
    subtype_df,
    step2_final_df,
    step2_long_df,
    status_df=None
):
    results = {}

    subtype_df, final_df, long_df = prepare_analysis_frames(
        subtype_df=subtype_df,
        step2_final_df=step2_final_df,
        step2_long_df=step2_long_df,
        status_df=status_df
    )

    pc_cols = get_pc_cols(final_df)

    baseline_motor_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
    if "LEDD_BL" in final_df.columns:
        baseline_motor_covars += " + LEDD_BL"
    if len(pc_cols) >= 3:
        baseline_motor_covars += " + " + " + ".join(pc_cols[:3])

    motor_baseline_outcomes = [c for c in ["UPDRS3_BL"] if c in final_df.columns]
    motor_baseline_results = baseline_test_table(final_df, motor_baseline_outcomes, baseline_motor_covars)
    results["motor_baseline"] = motor_baseline_results

    nonmotor_outcomes = [
        "MoCA_BL", "SCOPA_AUT_BL", "Epworth_BL", "RBD_BL",
        "GDS_BL", "UPSIT_BL",
        "FreezingPastWeek_BL", "FallsPastWeek_BL",
        "FreezingPast12M_BL", "FallsPast12M_BL"
    ]
    nonmotor_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
    if len(pc_cols) >= 3:
        nonmotor_covars += " + " + " + ".join(pc_cols[:3])

    nonmotor_results = baseline_test_table(final_df, nonmotor_outcomes, nonmotor_covars)
    results["nonmotor_baseline"] = nonmotor_results

    delta_results = pd.DataFrame()
    if "Delta_UPDRS3" in final_df.columns:
        kw_p, anova_p, means, ns = fit_kw_anova(final_df, "Delta_UPDRS3")

        delta_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in final_df.columns:
            delta_covars += " + LEDD_BL"
        if len(pc_cols) >= 3:
            delta_covars += " + " + " + ".join(pc_cols[:3])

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

    rapid_results = {}
    if "Fast_Progressor_Y2" in final_df.columns:
        rapid_covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in final_df.columns:
            rapid_covars += " + LEDD_BL"
        if len(pc_cols) >= 3:
            rapid_covars += " + " + " + ".join(pc_cols[:3])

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

    slope_merge_cols = ["PATNO", "Subtype", "Age_BL", "Sex", "Disease_Duration_Years"] + pc_cols[:3]
    if "LEDD_BL" in final_df.columns:
        slope_merge_cols.append("LEDD_BL")

    slope_merge_cols = [c for c in slope_merge_cols if c in final_df.columns]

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
        slope_covars += " + " + " + ".join(pc_cols[:3])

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

    mixed_df, mixed_use_ledd, mixed_use_pcs = prepare_mixed_model_df(long_df, final_df, pc_cols[:3])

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

    results["summary"] = {
        "analysis_label": label,
        "n_subtype_patients": subtype_df["PATNO"].nunique(),
        "n_final_patients": final_df["PATNO"].nunique(),
        "n_long_patients": long_df["PATNO"].nunique(),
        "subtype_counts": final_df["Subtype"].value_counts().sort_index().to_dict(),
        "pc_cols_found": pc_cols,
        "n_pc_cols_found": len(pc_cols)
    }

    return results


# ============================================================
# 2B. STRONGER PREDICTIVE VALUE HELPERS
# - hard subtype vs soft subtype probabilities/confidence
# - binary + continuous outcomes
# - repeated CV with interval summaries
# - subtype interaction features
# ============================================================

def choose_duration_col(df):
    if "Disease_Duration_Years" in df.columns:
        return "Disease_Duration_Years"
    if "Symptom_Duration_Years" in df.columns:
        return "Symptom_Duration_Years"
    return None


def sort_cols_by_numeric_suffix(cols):
    def key_fn(x):
        digits = "".join(ch for ch in str(x) if ch.isdigit())
        return (0, int(digits)) if digits != "" else (1, str(x))
    return sorted(cols, key=key_fn)


def get_soft_subtype_prob_cols(df):
    exclude = {"PATNO", "Subtype", "GMM_Max_Prob", "High_Confidence"}
    candidates = []

    # first pass: explicit probability-like columns
    for c in df.columns:
        if c in exclude:
            continue
        cu = str(c).upper()
        if ("PROB" in cu or "POSTERIOR" in cu) and ("MAX" not in cu) and ("CONF" not in cu):
            s = pd.to_numeric(df[c], errors="coerce")
            valid = s.dropna()
            if len(valid) == 0:
                continue
            frac_in_unit = ((valid >= 0) & (valid <= 1)).mean()
            if frac_in_unit >= 0.95:
                candidates.append(c)

    # fallback: subtype-like columns in [0,1]
    if len(candidates) < 2:
        fallback = []
        for c in df.columns:
            if c in exclude:
                continue
            cu = str(c).upper()
            if "SUBTYPE" in cu:
                s = pd.to_numeric(df[c], errors="coerce")
                valid = s.dropna()
                if len(valid) == 0:
                    continue
                frac_in_unit = ((valid >= 0) & (valid <= 1)).mean()
                if frac_in_unit >= 0.95:
                    fallback.append(c)
        if len(fallback) >= 2:
            candidates = fallback

    candidates = list(dict.fromkeys(candidates))
    return sort_cols_by_numeric_suffix(candidates)


def get_soft_subtype_feature_cols(df):
    cols = get_soft_subtype_prob_cols(df)

    if "GMM_Max_Prob" in df.columns:
        s = pd.to_numeric(df["GMM_Max_Prob"], errors="coerce")
        if s.notna().sum() > 0 and s.nunique(dropna=True) > 1:
            cols.append("GMM_Max_Prob")

    cols = list(dict.fromkeys([c for c in cols if c in df.columns]))
    return cols


def get_clean_primary_baseline_cols(df, include_pcs=True):
    cols = []

    for c in ["Age_BL", "Sex"]:
        if c in df.columns:
            cols.append(c)

    duration_col = choose_duration_col(df)
    if duration_col is not None:
        cols.append(duration_col)

    # cleaner publication-style baseline
    for c in ["UPDRS3_BL", "MoCA_BL", "LEDD_BL"]:
        if c in df.columns:
            cols.append(c)

    if include_pcs:
        cols += get_pc_cols(df)[:PREDICTION_PC_COUNT]

    return list(dict.fromkeys(cols))


def get_anchor_cols_for_interactions(feature_cols):
    anchors = []
    for c in INTERACTION_ANCHOR_PRIORITY:
        if c in feature_cols:
            anchors.append(c)
    return anchors[:MAX_INTERACTION_ANCHORS]


def add_soft_subtype_interaction_features(df, base_feature_cols, soft_feature_cols):
    temp = df.copy()
    interaction_cols = []

    anchor_cols = get_anchor_cols_for_interactions(base_feature_cols)
    soft_cols = [c for c in soft_feature_cols if c in temp.columns]

    for a in anchor_cols:
        a_num = pd.to_numeric(temp[a], errors="coerce")
        for s in soft_cols:
            s_num = pd.to_numeric(temp[s], errors="coerce")
            new_col = f"INT__{a}__x__{s}"
            temp[new_col] = a_num * s_num
            interaction_cols.append(new_col)

    return temp, interaction_cols


def add_hard_subtype_interaction_features(df, base_feature_cols):
    temp = df.copy()
    interaction_cols = []
    dummy_cols = []

    if "Subtype" not in temp.columns:
        return temp, dummy_cols, interaction_cols

    subtype_numeric = pd.to_numeric(temp["Subtype"], errors="coerce")
    dummies = pd.get_dummies(subtype_numeric, prefix="SubtypeDummy")
    if dummies.shape[1] == 0:
        return temp, dummy_cols, interaction_cols

    temp = pd.concat([temp, dummies], axis=1)
    dummy_cols = list(dummies.columns)

    anchor_cols = get_anchor_cols_for_interactions(base_feature_cols)
    for a in anchor_cols:
        a_num = pd.to_numeric(temp[a], errors="coerce")
        for dcol in dummy_cols:
            d_num = pd.to_numeric(temp[dcol], errors="coerce")
            new_col = f"INT__{a}__x__{dcol}"
            temp[new_col] = a_num * d_num
            interaction_cols.append(new_col)

    return temp, dummy_cols, interaction_cols


def make_prediction_pipeline(X_df, task="binary"):
    categorical_cols = []
    for c in X_df.columns:
        if c in ["Sex", "Subtype"]:
            categorical_cols.append(c)
        elif pd.api.types.is_object_dtype(X_df[c]) or pd.api.types.is_string_dtype(X_df[c]):
            categorical_cols.append(c)

    numeric_cols = [c for c in X_df.columns if c not in categorical_cols]

    transformers = []

    if len(numeric_cols) > 0:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_cols
        ))

    if len(categorical_cols) > 0:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_cols
        ))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if task == "binary":
        model = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE
        )
    else:
        model = Ridge(alpha=PREDICTION_REGRESSION_ALPHA)

    return Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])


def clip_probs(p):
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)


def calibration_intercept_slope(y_true, pred_prob):
    y_true = np.asarray(y_true).astype(int)
    pred_prob = clip_probs(pred_prob)

    try:
        lp = np.log(pred_prob / (1 - pred_prob))
        X = sm.add_constant(lp, has_constant="add")
        fit = sm.GLM(y_true, X, family=sm.families.Binomial()).fit()
        intercept = float(fit.params[0])
        slope = float(fit.params[1])
        return intercept, slope
    except Exception:
        return np.nan, np.nan


def build_calibration_table(y_true, pred_prob, n_bins=10):
    y_true = np.asarray(y_true).astype(int)
    pred_prob = clip_probs(pred_prob)

    d = pd.DataFrame({
        "y_true": y_true,
        "pred_prob": pred_prob
    }).sort_values("pred_prob").reset_index(drop=True)

    if d.shape[0] < 2:
        return pd.DataFrame()

    q = min(n_bins, d.shape[0])
    try:
        d["bin"] = pd.qcut(d["pred_prob"], q=q, duplicates="drop")
    except Exception:
        return pd.DataFrame()

    cal = (
        d.groupby("bin", observed=False)
        .agg(
            n=("y_true", "size"),
            mean_pred=("pred_prob", "mean"),
            observed_rate=("y_true", "mean")
        )
        .reset_index(drop=True)
    )

    cal["abs_calibration_error"] = np.abs(cal["observed_rate"] - cal["mean_pred"])
    return cal


def compute_binary_prediction_metrics(y_true, pred_prob):
    y_true = np.asarray(y_true).astype(int)
    pred_prob = clip_probs(pred_prob)
    pred_class = (pred_prob >= 0.5).astype(int)

    metrics = {
        "n_patients": int(len(y_true)),
        "n_events": int(y_true.sum()),
        "event_rate": float(np.mean(y_true)),
        "brier_score": float(brier_score_loss(y_true, pred_prob)),
        "log_loss": float(log_loss(y_true, pred_prob)),
        "accuracy_0p50": float(accuracy_score(y_true, pred_class)),
        "balanced_accuracy_0p50": float(balanced_accuracy_score(y_true, pred_class)),
    }

    if len(np.unique(y_true)) >= 2:
        metrics["auroc"] = float(roc_auc_score(y_true, pred_prob))
        metrics["average_precision"] = float(average_precision_score(y_true, pred_prob))
        intercept, slope = calibration_intercept_slope(y_true, pred_prob)
        metrics["calibration_intercept"] = intercept
        metrics["calibration_slope"] = slope
    else:
        metrics["auroc"] = np.nan
        metrics["average_precision"] = np.nan
        metrics["calibration_intercept"] = np.nan
        metrics["calibration_slope"] = np.nan

    return metrics


def compute_continuous_prediction_metrics(y_true, pred_value):
    y_true = np.asarray(y_true, dtype=float)
    pred_value = np.asarray(pred_value, dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_true, pred_value)))
    mae = float(mean_absolute_error(y_true, pred_value))
    r2 = float(r2_score(y_true, pred_value))

    try:
        spearman_r = float(stats.spearmanr(y_true, pred_value, nan_policy="omit").correlation)
    except Exception:
        spearman_r = np.nan

    return {
        "n_patients": int(len(y_true)),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "spearman_r": spearman_r,
    }


def summarize_split_metric_distribution(split_df, metric_cols):
    out = {}

    for m in metric_cols:
        vals = pd.to_numeric(split_df[m], errors="coerce").dropna()
        if len(vals) == 0:
            out[f"{m}_split_mean"] = np.nan
            out[f"{m}_split_sd"] = np.nan
            out[f"{m}_split_ci_lower"] = np.nan
            out[f"{m}_split_ci_upper"] = np.nan
        else:
            out[f"{m}_split_mean"] = float(vals.mean())
            out[f"{m}_split_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            out[f"{m}_split_ci_lower"] = float(np.percentile(vals, 2.5))
            out[f"{m}_split_ci_upper"] = float(np.percentile(vals, 97.5))

    return out


def prepare_prediction_dataset(df, outcome, feature_cols):
    needed_cols = ["PATNO", outcome] + [c for c in feature_cols if c in df.columns]
    needed_cols = list(dict.fromkeys([c for c in needed_cols if c in df.columns]))
    d = df[needed_cols].copy()
    return d


def run_repeated_binary_prediction(df, outcome, feature_cols, analysis_name, model_name):
    result = {
        "status": "skipped",
        "summary_row": None,
        "splitwise_df": pd.DataFrame(),
        "predictions_df": pd.DataFrame(),
        "calibration_df": pd.DataFrame(),
        "summary_text": "",
    }

    d = prepare_prediction_dataset(df, outcome, feature_cols)
    d[outcome] = pd.to_numeric(d[outcome], errors="coerce")
    d = d.dropna(subset=[outcome]).copy()

    if d.shape[0] == 0:
        result["summary_text"] = f"{analysis_name} / {model_name}: no usable rows after outcome filtering."
        return result

    d = d[d[outcome].isin([0, 1, 0.0, 1.0])].copy()
    if d.shape[0] == 0:
        result["summary_text"] = f"{analysis_name} / {model_name}: outcome not binary after cleaning."
        return result

    d[outcome] = d[outcome].astype(int)

    if d[outcome].nunique() < 2:
        result["summary_text"] = f"{analysis_name} / {model_name}: only one outcome class available."
        return result

    counts = d[outcome].value_counts()
    min_class_n = int(counts.min())
    if min_class_n < PREDICTION_MIN_PER_CLASS:
        result["summary_text"] = (
            f"{analysis_name} / {model_name}: too few cases in at least one class "
            f"(min class count = {min_class_n})."
        )
        return result

    n_splits = min(PREDICTION_CV_SPLITS, min_class_n)
    if n_splits < 2:
        result["summary_text"] = f"{analysis_name} / {model_name}: not enough data for repeated stratified CV."
        return result

    X_df = d[[c for c in feature_cols if c in d.columns]].copy()
    if X_df.shape[1] == 0:
        result["summary_text"] = f"{analysis_name} / {model_name}: no usable predictor columns."
        return result

    y = d[outcome].values.astype(int)
    patnos = d["PATNO"].values

    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=PREDICTION_CV_REPEATS,
        random_state=RANDOM_STATE
    )

    split_rows = []
    pred_rows = []

    for split_idx, (train_idx, test_idx) in enumerate(cv.split(X_df, y)):
        repeat_idx = split_idx // n_splits
        fold_idx = split_idx % n_splits

        X_train = X_df.iloc[train_idx].copy()
        X_test = X_df.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        pipe = make_prediction_pipeline(X_train, task="binary")
        pipe.fit(X_train, y_train)
        pred_prob = pipe.predict_proba(X_test)[:, 1]

        fold_metrics = compute_binary_prediction_metrics(y_test, pred_prob)
        fold_metrics.update({
            "analysis": analysis_name,
            "outcome": outcome,
            "outcome_type": "binary",
            "model_name": model_name,
            "repeat_idx": int(repeat_idx),
            "fold_idx": int(fold_idx),
            "n_test": int(len(test_idx)),
        })
        split_rows.append(fold_metrics)

        fold_pred = pd.DataFrame({
            "PATNO": patnos[test_idx],
            "analysis": analysis_name,
            "outcome": outcome,
            "outcome_type": "binary",
            "model_name": model_name,
            "repeat_idx": int(repeat_idx),
            "fold_idx": int(fold_idx),
            "true_y": y_test,
            "pred_mean": pred_prob,
        })
        pred_rows.append(fold_pred)

    splitwise_df = pd.DataFrame(split_rows)
    pred_long_df = pd.concat(pred_rows, ignore_index=True)

    predictions_df = (
        pred_long_df
        .groupby(["PATNO", "analysis", "outcome", "outcome_type", "model_name", "true_y"], as_index=False)["pred_mean"]
        .mean()
    )
    predictions_df["pred_class_0p50"] = (predictions_df["pred_mean"] >= 0.5).astype(int)

    agg_metrics = compute_binary_prediction_metrics(
        predictions_df["true_y"].values,
        predictions_df["pred_mean"].values
    )

    split_summary = summarize_split_metric_distribution(
        splitwise_df,
        metric_cols=[
            "auroc", "average_precision", "brier_score", "log_loss",
            "accuracy_0p50", "balanced_accuracy_0p50",
            "calibration_intercept", "calibration_slope"
        ]
    )

    summary_row = {
        "analysis": analysis_name,
        "outcome": outcome,
        "outcome_type": "binary",
        "model_name": model_name,
        "n_patients": int(predictions_df["PATNO"].nunique()),
        "n_events": int(predictions_df["true_y"].sum()),
        "event_rate": float(predictions_df["true_y"].mean()),
        "n_features": int(X_df.shape[1]),
        "features_used": ",".join(list(X_df.columns)),
        "cv_folds": int(n_splits),
        "cv_repeats": int(PREDICTION_CV_REPEATS),
        "n_total_splits": int(splitwise_df.shape[0]),
        "patient_agg_auroc": agg_metrics["auroc"],
        "patient_agg_average_precision": agg_metrics["average_precision"],
        "patient_agg_brier_score": agg_metrics["brier_score"],
        "patient_agg_log_loss": agg_metrics["log_loss"],
        "patient_agg_accuracy_0p50": agg_metrics["accuracy_0p50"],
        "patient_agg_balanced_accuracy_0p50": agg_metrics["balanced_accuracy_0p50"],
        "patient_agg_calibration_intercept": agg_metrics["calibration_intercept"],
        "patient_agg_calibration_slope": agg_metrics["calibration_slope"],
    }
    summary_row.update(split_summary)

    calibration_df = build_calibration_table(
        y_true=predictions_df["true_y"].values,
        pred_prob=predictions_df["pred_mean"].values,
        n_bins=PREDICTION_CALIBRATION_BINS
    )
    if calibration_df.shape[0] > 0:
        calibration_df["analysis"] = analysis_name
        calibration_df["outcome"] = outcome
        calibration_df["outcome_type"] = "binary"
        calibration_df["model_name"] = model_name

    lines = []
    lines.append(f"{analysis_name} / {model_name}")
    lines.append("-" * 70)
    lines.append(f"N patients: {summary_row['n_patients']}")
    lines.append(f"N events: {summary_row['n_events']}")
    lines.append(f"CV: {summary_row['cv_folds']} folds x {summary_row['cv_repeats']} repeats")
    lines.append(f"Features: {list(X_df.columns)}")
    lines.append(f"Patient-aggregated AUROC: {summary_row['patient_agg_auroc']:.4f}")
    lines.append(f"Patient-aggregated average precision: {summary_row['patient_agg_average_precision']:.4f}")
    lines.append(f"Patient-aggregated Brier score: {summary_row['patient_agg_brier_score']:.4f}")
    lines.append(f"Patient-aggregated log loss: {summary_row['patient_agg_log_loss']:.4f}")
    lines.append(
        f"Splitwise AUROC mean [95% interval]: "
        f"{summary_row['auroc_split_mean']:.4f} "
        f"[{summary_row['auroc_split_ci_lower']:.4f}, {summary_row['auroc_split_ci_upper']:.4f}]"
        if pd.notna(summary_row["auroc_split_mean"]) else
        "Splitwise AUROC mean [95% interval]: NA"
    )
    lines.append(
        f"Splitwise average precision mean [95% interval]: "
        f"{summary_row['average_precision_split_mean']:.4f} "
        f"[{summary_row['average_precision_split_ci_lower']:.4f}, {summary_row['average_precision_split_ci_upper']:.4f}]"
        if pd.notna(summary_row["average_precision_split_mean"]) else
        "Splitwise average precision mean [95% interval]: NA"
    )
    lines.append(
        f"Patient-aggregated calibration intercept: {summary_row['patient_agg_calibration_intercept']:.4f}"
        if pd.notna(summary_row["patient_agg_calibration_intercept"]) else
        "Patient-aggregated calibration intercept: NA"
    )
    lines.append(
        f"Patient-aggregated calibration slope: {summary_row['patient_agg_calibration_slope']:.4f}"
        if pd.notna(summary_row["patient_agg_calibration_slope"]) else
        "Patient-aggregated calibration slope: NA"
    )

    result["status"] = "completed"
    result["summary_row"] = summary_row
    result["splitwise_df"] = splitwise_df
    result["predictions_df"] = predictions_df
    result["calibration_df"] = calibration_df
    result["summary_text"] = "\n".join(lines)
    return result


def run_repeated_continuous_prediction(df, outcome, feature_cols, analysis_name, model_name):
    result = {
        "status": "skipped",
        "summary_row": None,
        "splitwise_df": pd.DataFrame(),
        "predictions_df": pd.DataFrame(),
        "summary_text": "",
    }

    d = prepare_prediction_dataset(df, outcome, feature_cols)
    d[outcome] = pd.to_numeric(d[outcome], errors="coerce")
    d = d.dropna(subset=[outcome]).copy()

    if d.shape[0] < 20:
        result["summary_text"] = f"{analysis_name} / {model_name}: too few usable rows for repeated CV."
        return result

    X_df = d[[c for c in feature_cols if c in d.columns]].copy()
    if X_df.shape[1] == 0:
        result["summary_text"] = f"{analysis_name} / {model_name}: no usable predictor columns."
        return result

    y = d[outcome].values.astype(float)
    patnos = d["PATNO"].values

    n_splits = min(PREDICTION_CV_SPLITS, max(2, d.shape[0] // 10))
    cv = RepeatedKFold(
        n_splits=n_splits,
        n_repeats=PREDICTION_CV_REPEATS,
        random_state=RANDOM_STATE
    )

    split_rows = []
    pred_rows = []

    for split_idx, (train_idx, test_idx) in enumerate(cv.split(X_df)):
        repeat_idx = split_idx // n_splits
        fold_idx = split_idx % n_splits

        X_train = X_df.iloc[train_idx].copy()
        X_test = X_df.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        pipe = make_prediction_pipeline(X_train, task="continuous")
        pipe.fit(X_train, y_train)
        pred_value = pipe.predict(X_test)

        fold_metrics = compute_continuous_prediction_metrics(y_test, pred_value)
        fold_metrics.update({
            "analysis": analysis_name,
            "outcome": outcome,
            "outcome_type": "continuous",
            "model_name": model_name,
            "repeat_idx": int(repeat_idx),
            "fold_idx": int(fold_idx),
            "n_test": int(len(test_idx)),
        })
        split_rows.append(fold_metrics)

        fold_pred = pd.DataFrame({
            "PATNO": patnos[test_idx],
            "analysis": analysis_name,
            "outcome": outcome,
            "outcome_type": "continuous",
            "model_name": model_name,
            "repeat_idx": int(repeat_idx),
            "fold_idx": int(fold_idx),
            "true_y": y_test,
            "pred_mean": pred_value,
        })
        pred_rows.append(fold_pred)

    splitwise_df = pd.DataFrame(split_rows)
    pred_long_df = pd.concat(pred_rows, ignore_index=True)

    predictions_df = (
        pred_long_df
        .groupby(["PATNO", "analysis", "outcome", "outcome_type", "model_name", "true_y"], as_index=False)["pred_mean"]
        .mean()
    )

    agg_metrics = compute_continuous_prediction_metrics(
        predictions_df["true_y"].values,
        predictions_df["pred_mean"].values
    )

    split_summary = summarize_split_metric_distribution(
        splitwise_df,
        metric_cols=["rmse", "mae", "r2", "spearman_r"]
    )

    summary_row = {
        "analysis": analysis_name,
        "outcome": outcome,
        "outcome_type": "continuous",
        "model_name": model_name,
        "n_patients": int(predictions_df["PATNO"].nunique()),
        "n_features": int(X_df.shape[1]),
        "features_used": ",".join(list(X_df.columns)),
        "cv_folds": int(n_splits),
        "cv_repeats": int(PREDICTION_CV_REPEATS),
        "n_total_splits": int(splitwise_df.shape[0]),
        "patient_agg_rmse": agg_metrics["rmse"],
        "patient_agg_mae": agg_metrics["mae"],
        "patient_agg_r2": agg_metrics["r2"],
        "patient_agg_spearman_r": agg_metrics["spearman_r"],
    }
    summary_row.update(split_summary)

    lines = []
    lines.append(f"{analysis_name} / {model_name}")
    lines.append("-" * 70)
    lines.append(f"N patients: {summary_row['n_patients']}")
    lines.append(f"CV: {summary_row['cv_folds']} folds x {summary_row['cv_repeats']} repeats")
    lines.append(f"Features: {list(X_df.columns)}")
    lines.append(f"Patient-aggregated RMSE: {summary_row['patient_agg_rmse']:.4f}")
    lines.append(f"Patient-aggregated MAE: {summary_row['patient_agg_mae']:.4f}")
    lines.append(f"Patient-aggregated R^2: {summary_row['patient_agg_r2']:.4f}")
    lines.append(
        f"Splitwise RMSE mean [95% interval]: "
        f"{summary_row['rmse_split_mean']:.4f} "
        f"[{summary_row['rmse_split_ci_lower']:.4f}, {summary_row['rmse_split_ci_upper']:.4f}]"
        if pd.notna(summary_row["rmse_split_mean"]) else
        "Splitwise RMSE mean [95% interval]: NA"
    )
    lines.append(
        f"Splitwise R^2 mean [95% interval]: "
        f"{summary_row['r2_split_mean']:.4f} "
        f"[{summary_row['r2_split_ci_lower']:.4f}, {summary_row['r2_split_ci_upper']:.4f}]"
        if pd.notna(summary_row["r2_split_mean"]) else
        "Splitwise R^2 mean [95% interval]: NA"
    )

    result["status"] = "completed"
    result["summary_row"] = summary_row
    result["splitwise_df"] = splitwise_df
    result["predictions_df"] = predictions_df
    result["summary_text"] = "\n".join(lines)
    return result


def build_predictive_model_specs(df):
    specs = []

    base_cols = get_clean_primary_baseline_cols(df, include_pcs=True)
    base_cols = [c for c in base_cols if c in df.columns]

    if len(base_cols) > 0:
        specs.append({
            "model_name": "clinical_only",
            "df": df.copy(),
            "feature_cols": base_cols
        })

    if "Subtype" in df.columns:
        specs.append({
            "model_name": "clinical_plus_hard_subtype",
            "df": df.copy(),
            "feature_cols": list(dict.fromkeys(base_cols + ["Subtype"]))
        })

    soft_cols = get_soft_subtype_feature_cols(df)

    if len(soft_cols) > 0:
        specs.append({
            "model_name": "clinical_plus_soft_subtype",
            "df": df.copy(),
            "feature_cols": list(dict.fromkeys(base_cols + soft_cols))
        })

        df_soft_int, soft_int_cols = add_soft_subtype_interaction_features(
            df=df,
            base_feature_cols=base_cols,
            soft_feature_cols=soft_cols
        )

        if len(soft_int_cols) > 0:
            specs.append({
                "model_name": "clinical_plus_soft_subtype_interactions",
                "df": df_soft_int,
                "feature_cols": list(dict.fromkeys(base_cols + soft_cols + soft_int_cols))
            })

    elif "Subtype" in df.columns:
        df_hard_int, dummy_cols, hard_int_cols = add_hard_subtype_interaction_features(
            df=df,
            base_feature_cols=base_cols
        )
        if len(dummy_cols) > 0 and len(hard_int_cols) > 0:
            specs.append({
                "model_name": "clinical_plus_hard_subtype_interactions",
                "df": df_hard_int,
                "feature_cols": list(dict.fromkeys(base_cols + ["Subtype"] + dummy_cols + hard_int_cols))
            })

    return specs


def compare_predictive_models(base_row, compare_row):
    if base_row is None or compare_row is None:
        return None

    out = {
        "analysis": base_row["analysis"],
        "outcome": base_row["outcome"],
        "outcome_type": base_row["outcome_type"],
        "baseline_model": base_row["model_name"],
        "comparison_model": compare_row["model_name"],
        "n_patients": base_row["n_patients"],
    }

    if base_row["outcome_type"] == "binary":
        out.update({
            "delta_patient_agg_auroc": compare_row["patient_agg_auroc"] - base_row["patient_agg_auroc"],
            "delta_patient_agg_average_precision": compare_row["patient_agg_average_precision"] - base_row["patient_agg_average_precision"],
            "delta_patient_agg_brier_improvement": base_row["patient_agg_brier_score"] - compare_row["patient_agg_brier_score"],
            "delta_patient_agg_log_loss_improvement": base_row["patient_agg_log_loss"] - compare_row["patient_agg_log_loss"],
            "delta_split_mean_auroc": compare_row["auroc_split_mean"] - base_row["auroc_split_mean"],
            "delta_split_mean_average_precision": compare_row["average_precision_split_mean"] - base_row["average_precision_split_mean"],
            "delta_split_mean_brier_improvement": base_row["brier_score_split_mean"] - compare_row["brier_score_split_mean"],
            "delta_split_mean_log_loss_improvement": base_row["log_loss_split_mean"] - compare_row["log_loss_split_mean"],
            "baseline_features": base_row["features_used"],
            "comparison_features": compare_row["features_used"],
        })
    else:
        out.update({
            "delta_patient_agg_r2": compare_row["patient_agg_r2"] - base_row["patient_agg_r2"],
            "delta_patient_agg_rmse_improvement": base_row["patient_agg_rmse"] - compare_row["patient_agg_rmse"],
            "delta_patient_agg_mae_improvement": base_row["patient_agg_mae"] - compare_row["patient_agg_mae"],
            "delta_split_mean_r2": compare_row["r2_split_mean"] - base_row["r2_split_mean"],
            "delta_split_mean_rmse_improvement": base_row["rmse_split_mean"] - compare_row["rmse_split_mean"],
            "delta_split_mean_mae_improvement": base_row["mae_split_mean"] - compare_row["mae_split_mean"],
            "baseline_features": base_row["features_used"],
            "comparison_features": compare_row["features_used"],
        })

    return out


def run_incremental_predictive_value_analysis(
    label,
    subtype_df,
    step2_final_df,
    step2_long_df,
    status_df=None
):
    result = {
        "analysis_label": label,
        "metrics_df": pd.DataFrame(),
        "comparison_df": pd.DataFrame(),
        "splitwise_metrics_df": pd.DataFrame(),
        "predictions_df": pd.DataFrame(),
        "calibration_df": pd.DataFrame(),
        "summary_text": "",
    }

    subtype_local, final_df, long_df = prepare_analysis_frames(
        subtype_df=subtype_df,
        step2_final_df=step2_final_df,
        step2_long_df=step2_long_df,
        status_df=status_df
    )

    metric_rows = []
    comparison_rows = []
    splitwise_frames = []
    prediction_frames = []
    calibration_frames = []

    outcome_jobs = []

    # -----------------------------
    # Binary outcome: fast progressor at year 2
    # -----------------------------
    if "Fast_Progressor_Y2" in final_df.columns:
        outcome_jobs.append({
            "analysis_name": "fast_progressor_y2",
            "outcome": "Fast_Progressor_Y2",
            "outcome_type": "binary",
            "df": final_df.copy()
        })

    # -----------------------------
    # Continuous outcome: year-2 delta UPDRS3
    # -----------------------------
    if "Delta_UPDRS3" in final_df.columns:
        outcome_jobs.append({
            "analysis_name": "delta_updrs3_continuous",
            "outcome": "Delta_UPDRS3",
            "outcome_type": "continuous",
            "df": final_df.copy()
        })

    # build slope dataset for longitudinal prediction
    slopes_df = patient_slopes(long_df, outcome="NP3TOT")
    if slopes_df.shape[0] > 0:
        merge_cols = ["PATNO", "Subtype"] + get_clean_primary_baseline_cols(final_df, include_pcs=True) + get_soft_subtype_feature_cols(final_df)
        merge_cols = [c for c in list(dict.fromkeys(merge_cols)) if c in final_df.columns]

        slopes_df = slopes_df.merge(
            final_df[merge_cols].drop_duplicates("PATNO"),
            on="PATNO",
            how="left"
        )

        # Binary outcome: rapid slope progressor
        slopes_binary = slopes_df.copy()
        slopes_binary["rapid_progressor_slope"] = np.where(
            slopes_binary["annual_slope"].notna(),
            (slopes_binary["annual_slope"] >= RAPID_PROGRESSOR_THRESHOLD).astype(int),
            np.nan
        )

        outcome_jobs.append({
            "analysis_name": "rapid_progressor_slope",
            "outcome": "rapid_progressor_slope",
            "outcome_type": "binary",
            "df": slopes_binary
        })

        # Continuous outcome: annual slope itself
        outcome_jobs.append({
            "analysis_name": "annual_slope_continuous",
            "outcome": "annual_slope",
            "outcome_type": "continuous",
            "df": slopes_df.copy()
        })

    lines = []
    lines.append(f"INCREMENTAL PREDICTIVE VALUE ANALYSIS: {label}")
    lines.append("=" * 90)
    lines.append("")
    lines.append("This section compares:")
    lines.append("1. clinical_only")
    lines.append("2. clinical_plus_hard_subtype")
    lines.append("3. clinical_plus_soft_subtype")
    lines.append("4. clinical_plus_soft_subtype_interactions (when available)")
    lines.append("")
    lines.append("It also includes continuous / longitudinal outcomes and repeated CV intervals.")
    lines.append("")

    for job in outcome_jobs:
        analysis_name = job["analysis_name"]
        outcome = job["outcome"]
        outcome_type = job["outcome_type"]
        job_df = job["df"].copy()

        model_specs = build_predictive_model_specs(job_df)

        lines.append(f"OUTCOME: {analysis_name} ({outcome_type})")
        lines.append("-" * 90)

        completed_rows_for_comparison = {}

        for spec in model_specs:
            model_name = spec["model_name"]
            model_df = spec["df"]
            feature_cols = spec["feature_cols"]

            if outcome_type == "binary":
                run_res = run_repeated_binary_prediction(
                    df=model_df,
                    outcome=outcome,
                    feature_cols=feature_cols,
                    analysis_name=analysis_name,
                    model_name=model_name
                )
            else:
                run_res = run_repeated_continuous_prediction(
                    df=model_df,
                    outcome=outcome,
                    feature_cols=feature_cols,
                    analysis_name=analysis_name,
                    model_name=model_name
                )

            lines.append(run_res.get("summary_text", f"{analysis_name} / {model_name}: no summary available."))
            lines.append("")

            if run_res.get("status") == "completed":
                metric_rows.append(run_res["summary_row"])
                splitwise_frames.append(run_res["splitwise_df"])
                prediction_frames.append(run_res["predictions_df"])

                if outcome_type == "binary":
                    calibration_frames.append(run_res["calibration_df"])

                completed_rows_for_comparison[model_name] = run_res["summary_row"]

        base_row = completed_rows_for_comparison.get("clinical_only")
        for compare_name in [
            "clinical_plus_hard_subtype",
            "clinical_plus_soft_subtype",
            "clinical_plus_soft_subtype_interactions",
            "clinical_plus_hard_subtype_interactions",
        ]:
            if compare_name in completed_rows_for_comparison and base_row is not None:
                comp_row = compare_predictive_models(base_row, completed_rows_for_comparison[compare_name])
                if comp_row is not None:
                    comparison_rows.append(comp_row)

                    if outcome_type == "binary":
                        lines.append(
                            f"Comparison vs clinical_only -> {compare_name}: "
                            f"delta patient-agg AUROC = {comp_row['delta_patient_agg_auroc']:.4f}, "
                            f"delta patient-agg average precision = {comp_row['delta_patient_agg_average_precision']:.4f}, "
                            f"Brier improvement = {comp_row['delta_patient_agg_brier_improvement']:.4f}, "
                            f"log-loss improvement = {comp_row['delta_patient_agg_log_loss_improvement']:.4f}"
                        )
                    else:
                        lines.append(
                            f"Comparison vs clinical_only -> {compare_name}: "
                            f"delta patient-agg R^2 = {comp_row['delta_patient_agg_r2']:.4f}, "
                            f"RMSE improvement = {comp_row['delta_patient_agg_rmse_improvement']:.4f}, "
                            f"MAE improvement = {comp_row['delta_patient_agg_mae_improvement']:.4f}"
                        )

        lines.append("")

    metrics_df = pd.DataFrame(metric_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    splitwise_metrics_df = pd.concat(splitwise_frames, ignore_index=True) if len(splitwise_frames) > 0 else pd.DataFrame()
    predictions_df = pd.concat(prediction_frames, ignore_index=True) if len(prediction_frames) > 0 else pd.DataFrame()
    calibration_df = pd.concat(calibration_frames, ignore_index=True) if len(calibration_frames) > 0 else pd.DataFrame()

    result["metrics_df"] = metrics_df
    result["comparison_df"] = comparison_df
    result["splitwise_metrics_df"] = splitwise_metrics_df
    result["predictions_df"] = predictions_df
    result["calibration_df"] = calibration_df
    result["summary_text"] = "\n".join(lines)

    return result


def write_incremental_prediction_results(result, out_prefix):
    with open(os.path.join(OUT_DIR, f"{out_prefix}_incremental_prediction_summary.txt"), "w", encoding="utf-8") as f:
        f.write(result.get("summary_text", ""))

    if isinstance(result.get("metrics_df"), pd.DataFrame) and result["metrics_df"].shape[0] > 0:
        result["metrics_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_incremental_prediction_metrics.csv"),
            index=False
        )

    if isinstance(result.get("comparison_df"), pd.DataFrame) and result["comparison_df"].shape[0] > 0:
        result["comparison_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_incremental_prediction_comparison.csv"),
            index=False
        )

    if isinstance(result.get("splitwise_metrics_df"), pd.DataFrame) and result["splitwise_metrics_df"].shape[0] > 0:
        result["splitwise_metrics_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_incremental_prediction_splitwise_metrics.csv"),
            index=False
        )

    if isinstance(result.get("predictions_df"), pd.DataFrame) and result["predictions_df"].shape[0] > 0:
        result["predictions_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_incremental_prediction_predictions.csv"),
            index=False
        )

    if isinstance(result.get("calibration_df"), pd.DataFrame) and result["calibration_df"].shape[0] > 0:
        result["calibration_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_incremental_prediction_calibration.csv"),
            index=False
        )


# ============================================================
# 3. ANCESTRY-SENSITIVE VALIDATION HELPERS
# ============================================================

def fit_key_models_with_or_without_pcs(
    final_df,
    long_df,
    include_pcs=True,
    label="with_pcs"
):
    out = {
        "label": label,
        "include_pcs": include_pcs,
        "pcs_used": [],
        "results": []
    }

    pc_cols = get_pc_cols(final_df)
    use_pcs = include_pcs and len(pc_cols) >= MIN_PCS_FOR_ANCESTRY_SENSITIVITY

    if use_pcs:
        pcs_for_formula = pc_cols[:3]
        out["pcs_used"] = pcs_for_formula
    else:
        pcs_for_formula = []

    if "UPDRS3_BL" in final_df.columns:
        covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in final_df.columns:
            covars += " + LEDD_BL"
        if len(pcs_for_formula) >= 3:
            covars += " + " + " + ".join(pcs_for_formula)

        _, _, p_sub, n_used = fit_ols_omnibus(final_df, "UPDRS3_BL", covars)
        means = final_df.groupby("Subtype")["UPDRS3_BL"].mean().to_dict()

        out["results"].append({
            "analysis": "baseline_updrs3",
            "model_type": "OLS",
            "include_pcs": use_pcs,
            "pcs_used": ",".join(pcs_for_formula),
            "outcome": "UPDRS3_BL",
            "subtype_omnibus_p": p_sub,
            "n_used": n_used,
            "means_by_subtype": str(means)
        })

    if "Delta_UPDRS3" in final_df.columns:
        covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in final_df.columns:
            covars += " + LEDD_BL"
        if len(pcs_for_formula) >= 3:
            covars += " + " + " + ".join(pcs_for_formula)

        _, _, p_sub, n_used = fit_ols_omnibus(final_df, "Delta_UPDRS3", covars)
        means = final_df.groupby("Subtype")["Delta_UPDRS3"].mean().to_dict()

        out["results"].append({
            "analysis": "year2_delta_updrs3",
            "model_type": "OLS",
            "include_pcs": use_pcs,
            "pcs_used": ",".join(pcs_for_formula),
            "outcome": "Delta_UPDRS3",
            "subtype_omnibus_p": p_sub,
            "n_used": n_used,
            "means_by_subtype": str(means)
        })

    if "Fast_Progressor_Y2" in final_df.columns:
        covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in final_df.columns:
            covars += " + LEDD_BL"
        if len(pcs_for_formula) >= 3:
            covars += " + " + " + ".join(pcs_for_formula)

        _, p_sub, n_used, _ = fit_logit_omnibus(final_df, "Fast_Progressor_Y2", covars)
        rates = final_df.groupby("Subtype")["Fast_Progressor_Y2"].mean().to_dict()

        out["results"].append({
            "analysis": "rapid_progressor_y2",
            "model_type": "Logit",
            "include_pcs": use_pcs,
            "pcs_used": ",".join(pcs_for_formula),
            "outcome": "Fast_Progressor_Y2",
            "subtype_omnibus_p": p_sub,
            "n_used": n_used,
            "means_by_subtype": str(rates)
        })

    slopes_df = patient_slopes(long_df, outcome="NP3TOT")

    merge_cols = ["PATNO", "Subtype", "Age_BL", "Sex", "Disease_Duration_Years"]
    if "LEDD_BL" in final_df.columns:
        merge_cols.append("LEDD_BL")
    if len(pcs_for_formula) >= 3:
        merge_cols += pcs_for_formula

    merge_cols = [c for c in merge_cols if c in final_df.columns]

    if slopes_df.shape[0] > 0:
        slopes_df = slopes_df.merge(
            final_df[merge_cols].drop_duplicates("PATNO"),
            on="PATNO",
            how="left"
        )

        covars = "Age_BL + C(Sex) + Disease_Duration_Years"
        if "LEDD_BL" in slopes_df.columns:
            covars += " + LEDD_BL"
        if len(pcs_for_formula) >= 3:
            covars += " + " + " + ".join(pcs_for_formula)

        _, _, p_sub, n_used = fit_ols_omnibus(slopes_df, "annual_slope", covars)
        means = slopes_df.groupby("Subtype")["annual_slope"].mean().to_dict()

        out["results"].append({
            "analysis": "annual_slope",
            "model_type": "OLS",
            "include_pcs": use_pcs,
            "pcs_used": ",".join(pcs_for_formula),
            "outcome": "annual_slope",
            "subtype_omnibus_p": p_sub,
            "n_used": n_used,
            "means_by_subtype": str(means)
        })

        slopes_df["rapid_progressor_slope"] = (slopes_df["annual_slope"] >= RAPID_PROGRESSOR_THRESHOLD).astype(float)
        slopes_df.loc[slopes_df["annual_slope"].isna(), "rapid_progressor_slope"] = np.nan

        _, p_sub, n_used, _ = fit_logit_omnibus(slopes_df, "rapid_progressor_slope", covars)
        rates = slopes_df.groupby("Subtype")["rapid_progressor_slope"].mean().to_dict()

        out["results"].append({
            "analysis": "rapid_progressor_slope",
            "model_type": "Logit",
            "include_pcs": use_pcs,
            "pcs_used": ",".join(pcs_for_formula),
            "outcome": "rapid_progressor_slope",
            "subtype_omnibus_p": p_sub,
            "n_used": n_used,
            "means_by_subtype": str(rates)
        })

    mixed_pc_cols = pcs_for_formula if len(pcs_for_formula) >= 3 else []
    mixed_df, mixed_use_ledd, mixed_use_pcs = prepare_mixed_model_df(long_df, final_df, mixed_pc_cols)

    mixed_fit, mixed_summary_text, mixed_p_interaction, mixed_model_tag = fit_mixed_model_robust(
        mixed_df=mixed_df,
        use_ledd=mixed_use_ledd,
        use_pcs=(len(mixed_pc_cols) >= 3)
    )

    out["results"].append({
        "analysis": "mixed_model_time_by_subtype",
        "model_type": "MixedLM",
        "include_pcs": use_pcs,
        "pcs_used": ",".join(mixed_pc_cols),
        "outcome": "NP3TOT_over_time",
        "subtype_omnibus_p": mixed_p_interaction,
        "n_used": mixed_df["PATNO"].nunique() if mixed_df.shape[0] > 0 else 0,
        "means_by_subtype": f"model_tag={mixed_model_tag}; rows={mixed_df.shape[0]}; patients={mixed_df['PATNO'].nunique() if mixed_df.shape[0] > 0 else 0}"
    })

    return out


def run_ancestry_sensitivity_analysis(
    label,
    subtype_df,
    step2_final_df,
    step2_long_df,
    status_df=None
):
    result = {
        "analysis_label": label,
        "pc_status": "",
        "pc_cols_found": [],
        "comparison_df": pd.DataFrame(),
        "summary_text": ""
    }

    subtype_df, final_df, long_df = prepare_analysis_frames(
        subtype_df=subtype_df,
        step2_final_df=step2_final_df,
        step2_long_df=step2_long_df,
        status_df=status_df
    )

    pc_cols = get_pc_cols(final_df)
    result["pc_cols_found"] = pc_cols

    if len(pc_cols) < MIN_PCS_FOR_ANCESTRY_SENSITIVITY:
        msg = (
            f"Ancestry-sensitive validation skipped for {label}: "
            f"found only {len(pc_cols)} ancestry PC columns. "
            f"Need at least {MIN_PCS_FOR_ANCESTRY_SENSITIVITY} "
            f"columns named like {ANCESTRY_PC_PREFIX}1, {ANCESTRY_PC_PREFIX}2, {ANCESTRY_PC_PREFIX}3."
        )
        result["pc_status"] = "skipped_no_pcs"
        result["summary_text"] = msg
        return result

    no_pc = fit_key_models_with_or_without_pcs(
        final_df=final_df,
        long_df=long_df,
        include_pcs=False,
        label="without_pcs"
    )

    yes_pc = fit_key_models_with_or_without_pcs(
        final_df=final_df,
        long_df=long_df,
        include_pcs=True,
        label="with_pcs"
    )

    df_no = pd.DataFrame(no_pc["results"])
    df_yes = pd.DataFrame(yes_pc["results"])

    comp = df_no.merge(
        df_yes,
        on="analysis",
        how="outer",
        suffixes=("_no_pcs", "_with_pcs")
    )

    result["comparison_df"] = comp
    result["pc_status"] = "completed"

    lines = []
    lines.append(f"ANCESTRY-SENSITIVE VALIDATION: {label}")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"PC columns found: {pc_cols}")
    lines.append("")

    if comp.shape[0] > 0:
        for _, row in comp.iterrows():
            lines.append(f"Analysis: {row['analysis']}")
            lines.append(f"  No PCs   -> p = {row.get('subtype_omnibus_p_no_pcs', np.nan)}, n = {row.get('n_used_no_pcs', np.nan)}")
            lines.append(f"  With PCs -> p = {row.get('subtype_omnibus_p_with_pcs', np.nan)}, n = {row.get('n_used_with_pcs', np.nan)}")
            lines.append(f"  Means/rates no PCs: {row.get('means_by_subtype_no_pcs', '')}")
            lines.append(f"  Means/rates with PCs: {row.get('means_by_subtype_with_pcs', '')}")
            lines.append("")

    result["summary_text"] = "\n".join(lines)
    return result


def run_extended_ancestry_diagnostics(
    label,
    subtype_df,
    step2_final_df,
    step2_long_df,
    status_df=None,
    feature_df=None
):
    result = {
        "analysis_label": label,
        "pc_by_subtype_df": pd.DataFrame(),
        "subtype_from_pcs": {},
        "main_group_info": {},
        "restricted_results": None,
        "restricted_ancestry_sensitivity": None,
        "restricted_reclustering": {},
        "summary_text": "",
    }

    subtype_local, final_df, long_df = prepare_analysis_frames(
        subtype_df=subtype_df,
        step2_final_df=step2_final_df,
        step2_long_df=step2_long_df,
        status_df=status_df
    )

    pc_table = ancestry_pc_by_subtype_table(final_df, max_pcs=MAX_PCS_FOR_ANCESTRY_DIAGNOSTICS)
    result["pc_by_subtype_df"] = pc_table

    pc_model = subtype_prediction_from_pcs(final_df, max_pcs=PCS_FOR_PC_ONLY_SUBTYPE_MODEL)
    result["subtype_from_pcs"] = pc_model

    main_group_info = define_main_ancestry_subgroup(final_df)
    result["main_group_info"] = main_group_info

    restricted_results = None
    restricted_anc = None
    restricted_recluster = {
        "status": "skipped",
        "summary_text": "Restricted subgroup analysis not run."
    }

    main_patnos = main_group_info.get("main_group_patnos", [])
    if len(main_patnos) >= MIN_MAIN_GROUP_SIZE:
        restricted_subtype_df = subtype_local[subtype_local["PATNO"].isin(set(main_patnos))].copy()

        restricted_results = run_analysis_set(
            label=f"{label}_main_ancestry_group",
            subtype_df=restricted_subtype_df,
            step2_final_df=step2_final_df,
            step2_long_df=step2_long_df,
            status_df=status_df
        )

        restricted_anc = run_ancestry_sensitivity_analysis(
            label=f"{label}_main_ancestry_group",
            subtype_df=restricted_subtype_df,
            step2_final_df=step2_final_df,
            step2_long_df=step2_long_df,
            status_df=status_df
        )

        restricted_recluster = approximate_subgroup_reclustering(
            feature_df=feature_df,
            subgroup_patnos=main_patnos,
            original_subtype_df=restricted_subtype_df,
            n_clusters=max(EXPECTED_N_SUBTYPES, int(restricted_subtype_df["Subtype"].nunique()))
        )
    else:
        restricted_recluster["summary_text"] = (
            f"Restricted subgroup analyses skipped: main ancestry subgroup size was {len(main_patnos)}, "
            f"below MIN_MAIN_GROUP_SIZE={MIN_MAIN_GROUP_SIZE}."
        )

    result["restricted_results"] = restricted_results
    result["restricted_ancestry_sensitivity"] = restricted_anc
    result["restricted_reclustering"] = restricted_recluster

    lines = []
    lines.append(f"EXTENDED ANCESTRY DIAGNOSTICS: {label}")
    lines.append("=" * 80)
    lines.append("")

    if isinstance(pc_table, pd.DataFrame) and pc_table.shape[0] > 0:
        lines.append("PC BY SUBTYPE TESTS")
        lines.append(str(pc_table))
        lines.append("")

    lines.append("PC-ONLY SUBTYPE PREDICTION")
    lines.append(result["subtype_from_pcs"].get("summary_text", "No PC-only subtype prediction summary available."))
    lines.append("")

    lines.append("MAIN ANCESTRY SUBGROUP")
    lines.append(main_group_info.get("summary_text", "No main ancestry subgroup summary available."))
    lines.append("")

    lines.append("RESTRICTED SUBGROUP RE-CLUSTERING")
    lines.append(restricted_recluster.get("summary_text", "No restricted re-clustering summary available."))
    lines.append("")

    result["summary_text"] = "\n".join(lines)
    return result


def write_ancestry_results(result, out_prefix):
    with open(os.path.join(OUT_DIR, f"{out_prefix}_ancestry_sensitivity_summary.txt"), "w", encoding="utf-8") as f:
        f.write(result["summary_text"])

    if isinstance(result["comparison_df"], pd.DataFrame) and result["comparison_df"].shape[0] > 0:
        result["comparison_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_ancestry_sensitivity_comparison.csv"),
            index=False
        )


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
    lines.append(f"PC columns found: {results['summary'].get('pc_cols_found', [])}")
    lines.append(f"Number of PC columns found: {results['summary'].get('n_pc_cols_found', 0)}")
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


def write_extended_ancestry_diagnostics(result, out_prefix):
    with open(os.path.join(OUT_DIR, f"{out_prefix}_extended_ancestry_summary.txt"), "w", encoding="utf-8") as f:
        f.write(result["summary_text"])

    if isinstance(result["pc_by_subtype_df"], pd.DataFrame) and result["pc_by_subtype_df"].shape[0] > 0:
        result["pc_by_subtype_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_pc_by_subtype_tests.csv"),
            index=False
        )

    subtype_from_pcs = result.get("subtype_from_pcs", {})
    if isinstance(subtype_from_pcs.get("metrics_df"), pd.DataFrame) and subtype_from_pcs["metrics_df"].shape[0] > 0:
        subtype_from_pcs["metrics_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_subtype_prediction_from_pcs_metrics.csv"),
            index=False
        )
    if isinstance(subtype_from_pcs.get("confusion_df"), pd.DataFrame) and subtype_from_pcs["confusion_df"].shape[0] > 0:
        subtype_from_pcs["confusion_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_subtype_prediction_from_pcs_confusion.csv")
        )
    if isinstance(subtype_from_pcs.get("predictions_df"), pd.DataFrame) and subtype_from_pcs["predictions_df"].shape[0] > 0:
        subtype_from_pcs["predictions_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_subtype_prediction_from_pcs_predictions.csv"),
            index=False
        )

    main_group_info = result.get("main_group_info", {})
    if isinstance(main_group_info.get("group_counts_df"), pd.DataFrame) and main_group_info["group_counts_df"].shape[0] > 0:
        main_group_info["group_counts_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_main_ancestry_group_counts.csv"),
            index=False
        )
    if isinstance(main_group_info.get("subtype_by_group_df"), pd.DataFrame) and main_group_info["subtype_by_group_df"].shape[0] > 0:
        main_group_info["subtype_by_group_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_subtype_by_ancestry_group.csv"),
            index=False
        )
    if isinstance(main_group_info.get("labeled_df"), pd.DataFrame) and main_group_info["labeled_df"].shape[0] > 0:
        main_group_info["labeled_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_ancestry_group_labels_by_patient.csv"),
            index=False
        )

    restricted_results = result.get("restricted_results")
    if restricted_results is not None:
        write_results_set(restricted_results, f"{out_prefix}_main_ancestry")

    restricted_anc = result.get("restricted_ancestry_sensitivity")
    if restricted_anc is not None:
        write_ancestry_results(restricted_anc, f"{out_prefix}_main_ancestry")

    restricted_recluster = result.get("restricted_reclustering", {})
    if isinstance(restricted_recluster.get("metrics_df"), pd.DataFrame) and restricted_recluster["metrics_df"].shape[0] > 0:
        restricted_recluster["metrics_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_main_ancestry_recluster_metrics.csv"),
            index=False
        )
    if isinstance(restricted_recluster.get("contingency_df"), pd.DataFrame) and restricted_recluster["contingency_df"].shape[0] > 0:
        restricted_recluster["contingency_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_main_ancestry_recluster_contingency.csv"),
            index=False
        )
    if isinstance(restricted_recluster.get("assignments_df"), pd.DataFrame) and restricted_recluster["assignments_df"].shape[0] > 0:
        restricted_recluster["assignments_df"].to_csv(
            os.path.join(OUT_DIR, f"{out_prefix}_main_ancestry_recluster_assignments.csv"),
            index=False
        )
    with open(os.path.join(OUT_DIR, f"{out_prefix}_main_ancestry_recluster_summary.txt"), "w", encoding="utf-8") as f:
        f.write(restricted_recluster.get("summary_text", ""))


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

feature_df = load_optional_feature_matrix(OPTIONAL_FEATURE_MATRIX_FILE)

# ============================================================
# 5. RUN STANDARD STEP 4 ANALYSES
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
# 6. RUN ANCESTRY-SENSITIVE VALIDATION
# ============================================================

ancestry_all = run_ancestry_sensitivity_analysis(
    label="all_patients",
    subtype_df=sub_all,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df
)

ancestry_high = run_ancestry_sensitivity_analysis(
    label="high_confidence_only",
    subtype_df=sub_high,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df
)

# ============================================================
# 7. RUN EXTENDED ANCESTRY DIAGNOSTICS
# ============================================================

extended_ancestry_all = run_extended_ancestry_diagnostics(
    label="all_patients",
    subtype_df=sub_all,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df,
    feature_df=feature_df
)

extended_ancestry_high = run_extended_ancestry_diagnostics(
    label="high_confidence_only",
    subtype_df=sub_high,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df,
    feature_df=feature_df
)

# ============================================================
# 8. RUN STRONGER INCREMENTAL PREDICTIVE VALUE ANALYSIS
# ============================================================

incremental_all = run_incremental_predictive_value_analysis(
    label="all_patients",
    subtype_df=sub_all,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df
)

incremental_high = run_incremental_predictive_value_analysis(
    label="high_confidence_only",
    subtype_df=sub_high,
    step2_final_df=step2_final,
    step2_long_df=step2_long,
    status_df=status_df
)

# ============================================================
# 9. WRITE OUTPUTS
# ============================================================

write_results_set(results_all, "step4_all")
write_results_set(results_high, "step4_highconf")

write_ancestry_results(ancestry_all, "step4_all")
write_ancestry_results(ancestry_high, "step4_highconf")

write_extended_ancestry_diagnostics(extended_ancestry_all, "step4_all")
write_extended_ancestry_diagnostics(extended_ancestry_high, "step4_highconf")

write_incremental_prediction_results(incremental_all, "step4_all")
write_incremental_prediction_results(incremental_high, "step4_highconf")

comparison_rows = []

for tag, res in [("all_patients", results_all), ("high_confidence_only", results_high)]:
    row = {
        "analysis_set": tag,
        "n_subtype_patients": res["summary"]["n_subtype_patients"],
        "n_baseline_final": res["summary"]["n_final_patients"],
        "n_longitudinal": res["summary"]["n_long_patients"],
        "n_pc_cols_found": res["summary"].get("n_pc_cols_found", 0),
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
comparison_df.to_csv(os.path.join(OUT_DIR, "step4_all_vs_highconf_comparison.csv"), index=False)

ancestry_summary_rows = []
for tag, anc in [("all_patients", ancestry_all), ("high_confidence_only", ancestry_high)]:
    ancestry_summary_rows.append({
        "analysis_set": tag,
        "pc_status": anc["pc_status"],
        "pc_cols_found": str(anc["pc_cols_found"])
    })

ancestry_summary_df = pd.DataFrame(ancestry_summary_rows)
ancestry_summary_df.to_csv(os.path.join(OUT_DIR, "step4_ancestry_sensitivity_overview.csv"), index=False)

extended_rows = []
for tag, ext in [("all_patients", extended_ancestry_all), ("high_confidence_only", extended_ancestry_high)]:
    pc_metrics = ext.get("subtype_from_pcs", {}).get("metrics_df", pd.DataFrame())
    main_group_info = ext.get("main_group_info", {})
    recluster_metrics = ext.get("restricted_reclustering", {}).get("metrics_df", pd.DataFrame())

    row = {
        "analysis_set": tag,
        "pc_only_prediction_status": ext.get("subtype_from_pcs", {}).get("status", "unknown"),
        "main_group_source": main_group_info.get("source", ""),
        "main_group_label": main_group_info.get("main_group_label", ""),
        "main_group_n": len(main_group_info.get("main_group_patnos", [])),
        "restricted_recluster_status": ext.get("restricted_reclustering", {}).get("status", "unknown"),
    }

    if isinstance(pc_metrics, pd.DataFrame) and pc_metrics.shape[0] > 0:
        row["pc_only_cv_accuracy"] = pc_metrics["cv_accuracy"].iloc[0]
        row["pc_only_cv_balanced_accuracy"] = pc_metrics["cv_balanced_accuracy"].iloc[0]
        row["pc_only_cv_macro_f1"] = pc_metrics["cv_macro_f1"].iloc[0]

    if isinstance(recluster_metrics, pd.DataFrame) and recluster_metrics.shape[0] > 0:
        row["main_group_recluster_ari"] = recluster_metrics["adjusted_rand_index_vs_original_subtypes"].iloc[0]
        row["main_group_recluster_best_match_accuracy"] = recluster_metrics["best_match_accuracy_vs_original_subtypes"].iloc[0]
        row["main_group_recluster_silhouette"] = recluster_metrics["silhouette_in_subgroup_recluster"].iloc[0]

    extended_rows.append(row)

extended_overview_df = pd.DataFrame(extended_rows)
extended_overview_df.to_csv(os.path.join(OUT_DIR, "step4_extended_ancestry_overview.csv"), index=False)

incremental_overview_rows = []

for tag, inc in [("all_patients", incremental_all), ("high_confidence_only", incremental_high)]:
    comp = inc.get("comparison_df", pd.DataFrame())

    if isinstance(comp, pd.DataFrame) and comp.shape[0] > 0:
        temp = comp.copy()
        temp["analysis_set"] = tag
        incremental_overview_rows.append(temp)

if len(incremental_overview_rows) > 0:
    incremental_overview_df = pd.concat(incremental_overview_rows, ignore_index=True)
else:
    incremental_overview_df = pd.DataFrame()

incremental_overview_df.to_csv(
    os.path.join(OUT_DIR, "step4_incremental_prediction_overview.csv"),
    index=False
)

print("Done.")
print("Outputs saved to:", OUT_DIR)