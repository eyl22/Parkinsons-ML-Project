
# ============================================================
# STEP 7: PRIMARY CLINICAL-UTILITY PREDICTION
# Baseline clinical model vs subtype-augmented models
# - Main cohort: PD-only
# - Primary endpoint: Fast_Progressor_Y2
# - Main comparison: clinical_only vs clinical_plus_hard_subtype
#   vs clinical_plus_subtype_probabilities
# - Repeated outer CV + nested tuning
# - Calibration, Brier score, and decision-curve outputs
# - High-confidence subtype subset as sensitivity analysis
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ============================================================
# 0. SETTINGS
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_DIR = SCRIPT_DIR
OUT_DIR = os.path.join(DATA_DIR, "step7_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42

# File names
STEP2_FINAL_FILE = "step2_clinical_utility_dataset_expanded.csv"
STEP2_LONG_FILE = "step2_longitudinal_updrs3_dataset.csv"  # optional; retained for future extension
STEP2_BL_Y2_FILE = "step2_updrs3_baseline_year2_dataset.csv"  # optional; retained for future extension
STEP3_ALL_FILE = "step3_patient_subtypes_with_confidence.csv"
STEP3_HIGHCONF_FILE = "step3_high_confidence_patient_subtypes.csv"
STATUS_FILE = "Participant_Status_08Mar2026.csv"

# Cohort restriction
RESTRICT_TO_PD_ONLY = True
PD_LABEL = "Parkinson's Disease"

# Prediction settings
PRIMARY_BINARY_OUTCOME = "Fast_Progressor_Y2"
SECONDARY_CONTINUOUS_OUTCOME = "Delta_UPDRS3"

OUTER_CV_SPLITS = 5
OUTER_CV_REPEATS = 5  # increase to 10 for the final locked paper run if desired
INNER_CV_SPLITS = 3

LOGISTIC_C_GRID = np.logspace(-3, 3, 9)
USE_NESTED_LOGISTIC_TUNING = False  # set True for a slower nested-tuning run
RIDGE_ALPHA_GRID = np.logspace(-3, 3, 13)

CALIBRATION_BINS = 10
DECISION_THRESHOLDS = np.arange(0.05, 0.55, 0.05)

# Model settings
ANCESTRY_PC_COUNT = 3
RUN_HIGHCONF_SENSITIVITY = True
RUN_SECONDARY_CONTINUOUS = True

# ============================================================
# 1. HELPERS
# ============================================================

def safe_read_csv(path, **kwargs):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, low_memory=False, **kwargs)

def ensure_patno(df):
    out = df.copy()
    if "Patient_ID" in out.columns and "PATNO" not in out.columns:
        out = out.rename(columns={"Patient_ID": "PATNO"})
    if "PATNO" not in out.columns:
        raise ValueError("Required ID column PATNO not found.")
    out["PATNO"] = pd.to_numeric(out["PATNO"], errors="coerce")
    out = out.dropna(subset=["PATNO"]).copy()
    out["PATNO"] = out["PATNO"].astype(int)
    return out

def get_pc_cols(df):
    pcs = [c for c in df.columns if c.startswith("Genetic_PRS_PC")]
    pcs = sorted(
        pcs,
        key=lambda x: int(x.replace("Genetic_PRS_PC", "")) if x.replace("Genetic_PRS_PC", "").isdigit() else 999
    )
    return pcs

def choose_duration_col(df):
    if "Disease_Duration_Years" in df.columns:
        return "Disease_Duration_Years"
    if "Symptom_Duration_Years" in df.columns:
        return "Symptom_Duration_Years"
    return None

def build_baseline_feature_set(df):
    cols = []
    for c in ["Age_BL", "Sex", "UPDRS3_BL", "MoCA_BL", "LEDD_BL"]:
        if c in df.columns:
            cols.append(c)

    duration_col = choose_duration_col(df)
    if duration_col is not None:
        cols.append(duration_col)

    pc_cols = get_pc_cols(df)[:ANCESTRY_PC_COUNT]
    cols += pc_cols
    return list(dict.fromkeys(cols))

def detect_probability_columns(df):
    prob_cols = [c for c in df.columns if str(c).startswith("GMM_Prob_Subtype_")]
    def sort_key(x):
        tail = str(x).replace("GMM_Prob_Subtype_", "")
        return int(tail) if tail.isdigit() else 999
    prob_cols = sorted(prob_cols, key=sort_key)
    return prob_cols

def reference_dropped_probability_columns(df):
    prob_cols = detect_probability_columns(df)
    if len(prob_cols) <= 1:
        return prob_cols
    return prob_cols[:-1]

def restrict_to_pd_only(df, status_df):
    if status_df is None or not RESTRICT_TO_PD_ONLY:
        return df.copy()

    if "COHORT_DEFINITION" not in status_df.columns:
        return df.copy()

    pd_ids = set(
        status_df.loc[status_df["COHORT_DEFINITION"] == PD_LABEL, "PATNO"]
        .dropna()
        .astype(int)
        .tolist()
    )
    return df[df["PATNO"].isin(pd_ids)].copy()

def load_and_merge_analysis_frame(step3_file):
    step2 = safe_read_csv(os.path.join(DATA_DIR, STEP2_FINAL_FILE))
    if step2 is None:
        raise FileNotFoundError(STEP2_FINAL_FILE)

    step3 = safe_read_csv(os.path.join(DATA_DIR, step3_file))
    if step3 is None:
        raise FileNotFoundError(step3_file)

    status_df = safe_read_csv(os.path.join(DATA_DIR, STATUS_FILE))

    step2 = ensure_patno(step2)
    step3 = ensure_patno(step3)
    if status_df is not None:
        status_df = ensure_patno(status_df)

    # Restrict step2/status to PD-only first
    step2 = restrict_to_pd_only(step2, status_df)
    step3 = restrict_to_pd_only(step3, status_df)

    # Standardize subtype columns from Step 3
    step3["Subtype"] = pd.to_numeric(step3["Subtype"], errors="coerce")
    step3 = step3.dropna(subset=["Subtype"]).copy()
    step3["Subtype"] = step3["Subtype"].astype(int)

    for c in detect_probability_columns(step3) + ["GMM_Max_Prob", "GMM_Second_Prob", "GMM_Prob_Margin", "High_Confidence", "Borderline"]:
        if c in step3.columns:
            step3[c] = pd.to_numeric(step3[c], errors="coerce")

    step3 = step3.drop_duplicates(subset=["PATNO"]).copy()

    # IMPORTANT: discard Step 2 subtype labels and replace with Step 3 labels
    step2 = step2.drop(columns=[c for c in ["Subtype"] if c in step2.columns])

    keep_cols = ["PATNO", "Subtype"] + detect_probability_columns(step3)
    for c in ["GMM_Max_Prob", "GMM_Second_Prob", "GMM_Prob_Margin", "High_Confidence", "Borderline"]:
        if c in step3.columns:
            keep_cols.append(c)

    merged = step2.merge(step3[keep_cols], on="PATNO", how="inner")
    merged = merged.drop_duplicates(subset=["PATNO"]).copy()

    # Coerce common numeric fields
    numeric_candidates = [
        PRIMARY_BINARY_OUTCOME, SECONDARY_CONTINUOUS_OUTCOME,
        "Age_BL", "UPDRS3_BL", "MoCA_BL", "LEDD_BL",
        "Disease_Duration_Years", "Symptom_Duration_Years"
    ] + get_pc_cols(merged)

    for c in numeric_candidates:
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors="coerce")

    if "Sex" in merged.columns:
        merged["Sex"] = merged["Sex"].astype("string")

    return merged, status_df

def make_preprocessor(X_df):
    categorical_cols = []
    for c in X_df.columns:
        if c in ["Sex", "Subtype"]:
            categorical_cols.append(c)
        elif pd.api.types.is_object_dtype(X_df[c]) or pd.api.types.is_string_dtype(X_df[c]):
            categorical_cols.append(c)

    numeric_cols = [c for c in X_df.columns if c not in categorical_cols]

    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_cols
        ))

    if categorical_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_cols
        ))

    return ColumnTransformer(transformers=transformers, remainder="drop")

def fit_binary_pipeline_nested(X_train, y_train):
    if USE_NESTED_LOGISTIC_TUNING:
        min_class_n = int(pd.Series(y_train).value_counts().min())
        if min_class_n >= 2:
            inner_splits = max(2, min(INNER_CV_SPLITS, min_class_n))
            model = LogisticRegressionCV(
                Cs=LOGISTIC_C_GRID,
                cv=inner_splits,
                class_weight="balanced",
                solver="lbfgs",
                penalty="l2",
                scoring="roc_auc",
                max_iter=5000,
                random_state=RANDOM_STATE,
                refit=True,
            )
        else:
            model = LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="lbfgs",
                penalty="l2",
                max_iter=5000,
                random_state=RANDOM_STATE,
            )
    else:
        model = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            penalty="l2",
            max_iter=5000,
            random_state=RANDOM_STATE,
        )

    pipe = Pipeline([
        ("preprocess", make_preprocessor(X_train)),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    return pipe

def fit_continuous_pipeline_nested(X_train, y_train):
    pipe = Pipeline([
        ("preprocess", make_preprocessor(X_train)),
        ("model", RidgeCV(alphas=RIDGE_ALPHA_GRID)),
    ])
    pipe.fit(X_train, y_train)
    return pipe

def clip_probs(p):
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)

def calibration_intercept_slope(y_true, pred_prob):
    y_true = np.asarray(y_true).astype(int)
    pred_prob = clip_probs(pred_prob)

    try:
        lp = np.log(pred_prob / (1 - pred_prob))
        X = sm.add_constant(lp, has_constant="add")
        fit = sm.GLM(y_true, X, family=sm.families.Binomial()).fit()
        return float(fit.params[0]), float(fit.params[1])
    except Exception:
        return np.nan, np.nan

def build_calibration_table(y_true, pred_prob, n_bins=10):
    d = pd.DataFrame({
        "y_true": np.asarray(y_true).astype(int),
        "pred_prob": clip_probs(pred_prob)
    }).sort_values("pred_prob").reset_index(drop=True)

    if d.shape[0] < 2:
        return pd.DataFrame()

    q = min(n_bins, d.shape[0])
    try:
        d["bin"] = pd.qcut(d["pred_prob"], q=q, duplicates="drop")
    except Exception:
        return pd.DataFrame()

    out = (
        d.groupby("bin", observed=False)
        .agg(
            n=("y_true", "size"),
            mean_pred=("pred_prob", "mean"),
            observed_rate=("y_true", "mean")
        )
        .reset_index(drop=True)
    )
    out["abs_calibration_error"] = np.abs(out["observed_rate"] - out["mean_pred"])
    return out

def build_decision_curve_table(y_true, pred_prob, thresholds):
    y_true = np.asarray(y_true).astype(int)
    pred_prob = clip_probs(pred_prob)
    n = len(y_true)
    if n == 0:
        return pd.DataFrame()

    prevalence = float(np.mean(y_true))
    rows = []
    for pt in thresholds:
        pred_class = (pred_prob >= pt).astype(int)
        tp = int(((pred_class == 1) & (y_true == 1)).sum())
        fp = int(((pred_class == 1) & (y_true == 0)).sum())
        weight = pt / (1 - pt)

        rows.append({
            "threshold": float(pt),
            "net_benefit_model": float((tp / n) - (fp / n) * weight),
            "net_benefit_treat_all": float(prevalence - (1 - prevalence) * weight),
            "net_benefit_treat_none": 0.0,
            "n_patients": int(n),
            "prevalence": prevalence,
        })
    return pd.DataFrame(rows)

def compute_binary_metrics(y_true, pred_prob):
    y_true = np.asarray(y_true).astype(int)
    pred_prob = clip_probs(pred_prob)
    pred_class = (pred_prob >= 0.5).astype(int)

    out = {
        "n_patients": int(len(y_true)),
        "n_events": int(y_true.sum()),
        "event_rate": float(np.mean(y_true)),
        "brier_score": float(brier_score_loss(y_true, pred_prob)),
        "log_loss": float(log_loss(y_true, pred_prob)),
        "accuracy_0p50": float(accuracy_score(y_true, pred_class)),
        "balanced_accuracy_0p50": float(balanced_accuracy_score(y_true, pred_class)),
    }

    if len(np.unique(y_true)) >= 2:
        out["auroc"] = float(roc_auc_score(y_true, pred_prob))
        out["average_precision"] = float(average_precision_score(y_true, pred_prob))
        intercept, slope = calibration_intercept_slope(y_true, pred_prob)
        out["calibration_intercept"] = intercept
        out["calibration_slope"] = slope
    else:
        out["auroc"] = np.nan
        out["average_precision"] = np.nan
        out["calibration_intercept"] = np.nan
        out["calibration_slope"] = np.nan
    return out

def compute_continuous_metrics(y_true, pred_value):
    y_true = np.asarray(y_true, dtype=float)
    pred_value = np.asarray(pred_value, dtype=float)
    return {
        "n_patients": int(len(y_true)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred_value))),
        "mae": float(mean_absolute_error(y_true, pred_value)),
        "r2": float(r2_score(y_true, pred_value)),
    }

def summarize_split_distribution(split_df, metric_cols):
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

def build_model_specs(df):
    baseline_cols = [c for c in build_baseline_feature_set(df) if c in df.columns]
    prob_cols = [c for c in reference_dropped_probability_columns(df) if c in df.columns]

    specs = []

    specs.append({
        "model_name": "clinical_only",
        "feature_cols": baseline_cols,
    })

    if "Subtype" in df.columns:
        specs.append({
            "model_name": "clinical_plus_hard_subtype",
            "feature_cols": list(dict.fromkeys(baseline_cols + ["Subtype"])),
        })

    if prob_cols:
        specs.append({
            "model_name": "clinical_plus_subtype_probabilities",
            "feature_cols": list(dict.fromkeys(baseline_cols + prob_cols)),
        })

    return specs

def run_binary_prediction(df, outcome, feature_cols, analysis_name, model_name):
    result = {
        "status": "skipped",
        "summary_row": None,
        "splitwise_df": pd.DataFrame(),
        "predictions_df": pd.DataFrame(),
        "calibration_df": pd.DataFrame(),
        "decision_curve_df": pd.DataFrame(),
        "summary_text": "",
    }

    needed = ["PATNO", outcome] + [c for c in feature_cols if c in df.columns]
    d = df[needed].copy()
    d[outcome] = pd.to_numeric(d[outcome], errors="coerce")
    d = d.dropna(subset=[outcome]).copy()
    if d.shape[0] == 0:
        result["summary_text"] = f"{analysis_name} / {model_name}: no usable rows."
        return result

    d = d[d[outcome].isin([0, 1, 0.0, 1.0])].copy()
    if d[outcome].nunique() < 2:
        result["summary_text"] = f"{analysis_name} / {model_name}: outcome has only one class."
        return result

    counts = d[outcome].value_counts()
    min_class_n = int(counts.min())
    if min_class_n < 2:
        result["summary_text"] = f"{analysis_name} / {model_name}: too few patients in one class."
        return result

    n_splits = min(OUTER_CV_SPLITS, min_class_n)
    if n_splits < 2:
        result["summary_text"] = f"{analysis_name} / {model_name}: not enough data for repeated CV."
        return result

    X_df = d[[c for c in feature_cols if c in d.columns]].copy()
    if X_df.shape[1] == 0:
        result["summary_text"] = f"{analysis_name} / {model_name}: no usable features."
        return result

    y = d[outcome].astype(int).values
    patnos = d["PATNO"].values

    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=OUTER_CV_REPEATS,
        random_state=RANDOM_STATE
    )

    split_rows = []
    pred_frames = []

    for split_idx, (train_idx, test_idx) in enumerate(cv.split(X_df, y)):
        repeat_idx = split_idx // n_splits
        fold_idx = split_idx % n_splits

        X_train = X_df.iloc[train_idx].copy()
        X_test = X_df.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        pipe = fit_binary_pipeline_nested(X_train, y_train)
        pred_prob = pipe.predict_proba(X_test)[:, 1]

        fold_metrics = compute_binary_metrics(y_test, pred_prob)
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

        pred_frames.append(pd.DataFrame({
            "PATNO": patnos[test_idx],
            "analysis": analysis_name,
            "outcome": outcome,
            "outcome_type": "binary",
            "model_name": model_name,
            "repeat_idx": int(repeat_idx),
            "fold_idx": int(fold_idx),
            "true_y": y_test,
            "pred_mean": pred_prob,
        }))

    splitwise_df = pd.DataFrame(split_rows)
    pred_long_df = pd.concat(pred_frames, ignore_index=True)

    predictions_df = (
        pred_long_df
        .groupby(["PATNO", "analysis", "outcome", "outcome_type", "model_name", "true_y"], as_index=False)["pred_mean"]
        .mean()
    )
    predictions_df["pred_class_0p50"] = (predictions_df["pred_mean"] >= 0.5).astype(int)

    agg_metrics = compute_binary_metrics(predictions_df["true_y"].values, predictions_df["pred_mean"].values)
    split_summary = summarize_split_distribution(
        splitwise_df,
        [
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
        "cv_repeats": int(OUTER_CV_REPEATS),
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
        predictions_df["true_y"].values,
        predictions_df["pred_mean"].values,
        n_bins=CALIBRATION_BINS
    )
    if calibration_df.shape[0] > 0:
        calibration_df["analysis"] = analysis_name
        calibration_df["outcome"] = outcome
        calibration_df["outcome_type"] = "binary"
        calibration_df["model_name"] = model_name

    decision_curve_df = build_decision_curve_table(
        predictions_df["true_y"].values,
        predictions_df["pred_mean"].values,
        thresholds=DECISION_THRESHOLDS
    )
    if decision_curve_df.shape[0] > 0:
        decision_curve_df["analysis"] = analysis_name
        decision_curve_df["outcome"] = outcome
        decision_curve_df["outcome_type"] = "binary"
        decision_curve_df["model_name"] = model_name

    lines = []
    lines.append(f"{analysis_name} / {model_name}")
    lines.append("-" * 70)
    lines.append(f"N patients: {summary_row['n_patients']}")
    lines.append(f"N events: {summary_row['n_events']}")
    lines.append(f"Outer CV: {summary_row['cv_folds']} folds x {summary_row['cv_repeats']} repeats")
    lines.append(f"Features: {list(X_df.columns)}")
    lines.append(f"Patient-aggregated AUROC: {summary_row['patient_agg_auroc']:.4f}")
    lines.append(f"Patient-aggregated average precision: {summary_row['patient_agg_average_precision']:.4f}")
    lines.append(f"Patient-aggregated Brier score: {summary_row['patient_agg_brier_score']:.4f}")
    lines.append(f"Patient-aggregated log loss: {summary_row['patient_agg_log_loss']:.4f}")
    lines.append(
        f"Patient-aggregated calibration slope: {summary_row['patient_agg_calibration_slope']:.4f}"
        if pd.notna(summary_row["patient_agg_calibration_slope"]) else "Patient-aggregated calibration slope: NA"
    )

    result["status"] = "completed"
    result["summary_row"] = summary_row
    result["splitwise_df"] = splitwise_df
    result["predictions_df"] = predictions_df
    result["calibration_df"] = calibration_df
    result["decision_curve_df"] = decision_curve_df
    result["summary_text"] = "\n".join(lines)
    return result

def run_continuous_prediction(df, outcome, feature_cols, analysis_name, model_name):
    result = {
        "status": "skipped",
        "summary_row": None,
        "splitwise_df": pd.DataFrame(),
        "predictions_df": pd.DataFrame(),
        "summary_text": "",
    }

    needed = ["PATNO", outcome] + [c for c in feature_cols if c in df.columns]
    d = df[needed].copy()
    d[outcome] = pd.to_numeric(d[outcome], errors="coerce")
    d = d.dropna(subset=[outcome]).copy()
    if d.shape[0] < 20:
        result["summary_text"] = f"{analysis_name} / {model_name}: too few usable rows."
        return result

    X_df = d[[c for c in feature_cols if c in d.columns]].copy()
    if X_df.shape[1] == 0:
        result["summary_text"] = f"{analysis_name} / {model_name}: no usable features."
        return result

    y = d[outcome].astype(float).values
    patnos = d["PATNO"].values

    n_splits = min(OUTER_CV_SPLITS, max(2, d.shape[0] // 10))
    cv = RepeatedKFold(
        n_splits=n_splits,
        n_repeats=OUTER_CV_REPEATS,
        random_state=RANDOM_STATE
    )

    split_rows = []
    pred_frames = []

    for split_idx, (train_idx, test_idx) in enumerate(cv.split(X_df)):
        repeat_idx = split_idx // n_splits
        fold_idx = split_idx % n_splits

        X_train = X_df.iloc[train_idx].copy()
        X_test = X_df.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        pipe = fit_continuous_pipeline_nested(X_train, y_train)
        pred_value = pipe.predict(X_test)

        fold_metrics = compute_continuous_metrics(y_test, pred_value)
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

        pred_frames.append(pd.DataFrame({
            "PATNO": patnos[test_idx],
            "analysis": analysis_name,
            "outcome": outcome,
            "outcome_type": "continuous",
            "model_name": model_name,
            "repeat_idx": int(repeat_idx),
            "fold_idx": int(fold_idx),
            "true_y": y_test,
            "pred_mean": pred_value,
        }))

    splitwise_df = pd.DataFrame(split_rows)
    pred_long_df = pd.concat(pred_frames, ignore_index=True)
    predictions_df = (
        pred_long_df
        .groupby(["PATNO", "analysis", "outcome", "outcome_type", "model_name", "true_y"], as_index=False)["pred_mean"]
        .mean()
    )

    agg_metrics = compute_continuous_metrics(predictions_df["true_y"].values, predictions_df["pred_mean"].values)
    split_summary = summarize_split_distribution(splitwise_df, ["rmse", "mae", "r2"])

    summary_row = {
        "analysis": analysis_name,
        "outcome": outcome,
        "outcome_type": "continuous",
        "model_name": model_name,
        "n_patients": int(predictions_df["PATNO"].nunique()),
        "n_features": int(X_df.shape[1]),
        "features_used": ",".join(list(X_df.columns)),
        "cv_folds": int(n_splits),
        "cv_repeats": int(OUTER_CV_REPEATS),
        "n_total_splits": int(splitwise_df.shape[0]),
        "patient_agg_rmse": agg_metrics["rmse"],
        "patient_agg_mae": agg_metrics["mae"],
        "patient_agg_r2": agg_metrics["r2"],
    }
    summary_row.update(split_summary)

    lines = []
    lines.append(f"{analysis_name} / {model_name}")
    lines.append("-" * 70)
    lines.append(f"N patients: {summary_row['n_patients']}")
    lines.append(f"Outer CV: {summary_row['cv_folds']} folds x {summary_row['cv_repeats']} repeats")
    lines.append(f"Features: {list(X_df.columns)}")
    lines.append(f"Patient-aggregated RMSE: {summary_row['patient_agg_rmse']:.4f}")
    lines.append(f"Patient-aggregated MAE: {summary_row['patient_agg_mae']:.4f}")
    lines.append(f"Patient-aggregated R^2: {summary_row['patient_agg_r2']:.4f}")

    result["status"] = "completed"
    result["summary_row"] = summary_row
    result["splitwise_df"] = splitwise_df
    result["predictions_df"] = predictions_df
    result["summary_text"] = "\n".join(lines)
    return result

def compare_models(base_row, compare_row):
    if base_row is None or compare_row is None:
        return None

    out = {
        "analysis": base_row["analysis"],
        "outcome": base_row["outcome"],
        "outcome_type": base_row["outcome_type"],
        "baseline_model": base_row["model_name"],
        "comparison_model": compare_row["model_name"],
        "n_patients": base_row["n_patients"],
        "baseline_features": base_row["features_used"],
        "comparison_features": compare_row["features_used"],
    }

    if base_row["outcome_type"] == "binary":
        out.update({
            "delta_patient_agg_auroc": compare_row["patient_agg_auroc"] - base_row["patient_agg_auroc"],
            "delta_patient_agg_average_precision": compare_row["patient_agg_average_precision"] - base_row["patient_agg_average_precision"],
            "delta_patient_agg_brier_improvement": base_row["patient_agg_brier_score"] - compare_row["patient_agg_brier_score"],
            "delta_patient_agg_log_loss_improvement": base_row["patient_agg_log_loss"] - compare_row["patient_agg_log_loss"],
            "delta_patient_agg_calibration_slope": compare_row["patient_agg_calibration_slope"] - base_row["patient_agg_calibration_slope"],
        })
    else:
        out.update({
            "delta_patient_agg_r2": compare_row["patient_agg_r2"] - base_row["patient_agg_r2"],
            "delta_patient_agg_rmse_improvement": base_row["patient_agg_rmse"] - compare_row["patient_agg_rmse"],
            "delta_patient_agg_mae_improvement": base_row["patient_agg_mae"] - compare_row["patient_agg_mae"],
        })

    return out

def run_analysis(analysis_label, df):
    outputs = {
        "metrics_df": pd.DataFrame(),
        "splitwise_df": pd.DataFrame(),
        "predictions_df": pd.DataFrame(),
        "calibration_df": pd.DataFrame(),
        "decision_curve_df": pd.DataFrame(),
        "comparison_df": pd.DataFrame(),
        "summary_text": "",
    }

    lines = []
    lines.append(f"STEP 7 CLINICAL-UTILITY ANALYSIS: {analysis_label}")
    lines.append("=" * 90)
    lines.append(f"N patients in merged analysis frame: {df.shape[0]}")
    lines.append(f"Subtype counts: {df['Subtype'].value_counts().sort_index().to_dict() if 'Subtype' in df.columns else {}}")
    lines.append(f"Primary endpoint rows available: {int(df[PRIMARY_BINARY_OUTCOME].notna().sum()) if PRIMARY_BINARY_OUTCOME in df.columns else 0}")
    if SECONDARY_CONTINUOUS_OUTCOME in df.columns:
        lines.append(f"Secondary continuous endpoint rows available: {int(df[SECONDARY_CONTINUOUS_OUTCOME].notna().sum())}")
    lines.append(f"Baseline feature set: {build_baseline_feature_set(df)}")
    lines.append(f"Subtype probability columns used (reference dropped): {reference_dropped_probability_columns(df)}")
    lines.append("")

    metric_rows = []
    splitwise_frames = []
    pred_frames = []
    cal_frames = []
    dca_frames = []
    comparison_rows = []

    # Primary binary outcome
    completed_primary = {}
    if PRIMARY_BINARY_OUTCOME in df.columns:
        for spec in build_model_specs(df):
            res = run_binary_prediction(
                df=df,
                outcome=PRIMARY_BINARY_OUTCOME,
                feature_cols=spec["feature_cols"],
                analysis_name=f"{analysis_label}_primary",
                model_name=spec["model_name"]
            )
            lines.append(res["summary_text"])
            lines.append("")
            if res["status"] == "completed":
                metric_rows.append(res["summary_row"])
                splitwise_frames.append(res["splitwise_df"])
                pred_frames.append(res["predictions_df"])
                cal_frames.append(res["calibration_df"])
                dca_frames.append(res["decision_curve_df"])
                completed_primary[spec["model_name"]] = res["summary_row"]

        base_row = completed_primary.get("clinical_only")
        for model_name in ["clinical_plus_hard_subtype", "clinical_plus_subtype_probabilities"]:
            comp_row = completed_primary.get(model_name)
            if base_row is not None and comp_row is not None:
                comparison_rows.append(compare_models(base_row, comp_row))

    # Secondary continuous outcome
    completed_secondary = {}
    if RUN_SECONDARY_CONTINUOUS and SECONDARY_CONTINUOUS_OUTCOME in df.columns:
        for spec in build_model_specs(df):
            res = run_continuous_prediction(
                df=df,
                outcome=SECONDARY_CONTINUOUS_OUTCOME,
                feature_cols=spec["feature_cols"],
                analysis_name=f"{analysis_label}_secondary",
                model_name=spec["model_name"]
            )
            lines.append(res["summary_text"])
            lines.append("")
            if res["status"] == "completed":
                metric_rows.append(res["summary_row"])
                splitwise_frames.append(res["splitwise_df"])
                pred_frames.append(res["predictions_df"])
                completed_secondary[spec["model_name"]] = res["summary_row"]

        base_row = completed_secondary.get("clinical_only")
        for model_name in ["clinical_plus_hard_subtype", "clinical_plus_subtype_probabilities"]:
            comp_row = completed_secondary.get(model_name)
            if base_row is not None and comp_row is not None:
                comparison_rows.append(compare_models(base_row, comp_row))

    outputs["metrics_df"] = pd.DataFrame(metric_rows)
    outputs["splitwise_df"] = pd.concat(splitwise_frames, ignore_index=True) if splitwise_frames else pd.DataFrame()
    outputs["predictions_df"] = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    outputs["calibration_df"] = pd.concat(cal_frames, ignore_index=True) if cal_frames else pd.DataFrame()
    outputs["decision_curve_df"] = pd.concat(dca_frames, ignore_index=True) if dca_frames else pd.DataFrame()
    outputs["comparison_df"] = pd.DataFrame([x for x in comparison_rows if x is not None])

    if outputs["comparison_df"].shape[0] > 0:
        lines.append("MODEL COMPARISON VS CLINICAL_ONLY")
        lines.append("-" * 90)
        lines.append(str(outputs["comparison_df"]))
        lines.append("")

    outputs["summary_text"] = "\n".join(lines)
    return outputs

def write_outputs(prefix, result):
    with open(os.path.join(OUT_DIR, f"{prefix}_summary.txt"), "w", encoding="utf-8") as f:
        f.write(result["summary_text"])

    if result["metrics_df"].shape[0] > 0:
        result["metrics_df"].to_csv(os.path.join(OUT_DIR, f"{prefix}_metrics.csv"), index=False)
    if result["splitwise_df"].shape[0] > 0:
        result["splitwise_df"].to_csv(os.path.join(OUT_DIR, f"{prefix}_splitwise_metrics.csv"), index=False)
    if result["predictions_df"].shape[0] > 0:
        result["predictions_df"].to_csv(os.path.join(OUT_DIR, f"{prefix}_patient_predictions.csv"), index=False)
    if result["calibration_df"].shape[0] > 0:
        result["calibration_df"].to_csv(os.path.join(OUT_DIR, f"{prefix}_calibration.csv"), index=False)
    if result["decision_curve_df"].shape[0] > 0:
        result["decision_curve_df"].to_csv(os.path.join(OUT_DIR, f"{prefix}_decision_curve.csv"), index=False)
    if result["comparison_df"].shape[0] > 0:
        result["comparison_df"].to_csv(os.path.join(OUT_DIR, f"{prefix}_model_comparison.csv"), index=False)

# ============================================================
# 2. MAIN
# ============================================================

if __name__ == "__main__":
    df_all, status_df = load_and_merge_analysis_frame(STEP3_ALL_FILE)
    result_all = run_analysis("all_patients_pd_only", df_all)
    write_outputs("step7_all_patients_pd_only", result_all)

    if RUN_HIGHCONF_SENSITIVITY:
        df_high, _ = load_and_merge_analysis_frame(STEP3_HIGHCONF_FILE)
        result_high = run_analysis("high_confidence_pd_only", df_high)
        write_outputs("step7_high_confidence_pd_only", result_high)

    overview_rows = []

    if result_all["comparison_df"].shape[0] > 0:
        temp = result_all["comparison_df"].copy()
        temp["analysis_set"] = "all_patients_pd_only"
        overview_rows.append(temp)

    if RUN_HIGHCONF_SENSITIVITY and result_high["comparison_df"].shape[0] > 0:
        temp = result_high["comparison_df"].copy()
        temp["analysis_set"] = "high_confidence_pd_only"
        overview_rows.append(temp)

    if overview_rows:
        pd.concat(overview_rows, ignore_index=True).to_csv(
            os.path.join(OUT_DIR, "step7_model_comparison_overview.csv"),
            index=False
        )

    print("Done.")
    print("Outputs saved to:", OUT_DIR)
