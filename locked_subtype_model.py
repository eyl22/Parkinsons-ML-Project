#!/usr/bin/env python3
"""
STEP 6A: LOCKED NEW-PATIENT SUBTYPE ASSIGNMENT MODEL

Purpose
-------
Freeze Step 3 subtype labels from the discovery cohort, train a supervised
multiclass classifier to assign new patients to those fixed subtypes from
pathway features, evaluate performance with nested stratified CV, and save a
locked final model for future external application.

Default inputs expected in the working directory
------------------------------------------------
- patient_by_pathway_burden.csv
- step3_patient_subtypes.csv
- step3_patient_subtypes_with_confidence.csv

Outputs
-------
Creates an output directory with:
- merged discovery dataset
- out-of-fold predictions and subtype probabilities
- fold-level best hyperparameters
- summary metrics and per-class metrics
- confusion matrices (csv + png)
- final locked model bundle (.joblib)
- locked feature order (.csv)
- final model coefficients
- sensitivity analysis using high-confidence-only labels when available

Recommended usage
-----------------
python locked_subtype_model.py
"""

import argparse
import json
import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
plt.ioff()

import numpy as np
import pandas as pd

from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42


@dataclass
class PreparedData:
    data: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    patient_ids: pd.Series
    feature_cols: List[str]
    classes_: List[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build locked PD subtype assignment model.")
    parser.add_argument("--pathway-file", default="patient_by_pathway_burden.csv")
    parser.add_argument("--subtype-file", default="step3_patient_subtypes.csv")
    parser.add_argument("--confidence-file", default="step3_patient_subtypes_with_confidence.csv")
    parser.add_argument("--out-dir", default="step6_locked_outputs_k3")
    parser.add_argument("--id-col", default="Patient_ID")
    parser.add_argument("--subtype-col", default="Subtype")
    parser.add_argument("--high-confidence-col", default="High_Confidence")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--main-scorer", default="balanced_accuracy")
    return parser.parse_args()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def normalize_binary(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)

    text = series.astype(str).str.strip().str.lower()
    mapping = {
        "1": 1, "0": 0,
        "true": 1, "false": 0,
        "yes": 1, "no": 0,
        "y": 1, "n": 0,
        "high": 1, "low": 0,
    }
    return text.map(mapping).fillna(0).astype(int)


def load_and_prepare(
    pathway_file: str,
    subtype_file: str,
    confidence_file: Optional[str],
    id_col: str,
    subtype_col: str,
    high_conf_col: str,
) -> PreparedData:
    pathway_df = pd.read_csv(pathway_file)
    subtype_df = pd.read_csv(subtype_file)

    if id_col not in pathway_df.columns:
        raise ValueError(f"ID column '{id_col}' not found in pathway file: {pathway_file}")
    if id_col not in subtype_df.columns:
        raise ValueError(f"ID column '{id_col}' not found in subtype file: {subtype_file}")
    if subtype_col not in subtype_df.columns:
        raise ValueError(f"Subtype column '{subtype_col}' not found in subtype file: {subtype_file}")

    merged = subtype_df[[id_col, subtype_col]].copy()

    if confidence_file and os.path.exists(confidence_file):
        conf_df = pd.read_csv(confidence_file)
        if id_col in conf_df.columns:
            keep_cols = [c for c in conf_df.columns if c not in merged.columns or c == id_col]
            merged = merged.merge(conf_df[keep_cols], on=id_col, how="left")
    else:
        print(f"[INFO] Confidence file not found or not provided: {confidence_file}")

    merged = merged.merge(pathway_df, on=id_col, how="inner")
    merged = merged.drop_duplicates(subset=[id_col]).reset_index(drop=True)

    feature_cols = [c for c in pathway_df.columns if c != id_col]
    if not feature_cols:
        raise ValueError("No pathway features found in pathway file.")

    missing_feature_cols = [c for c in feature_cols if c not in merged.columns]
    if missing_feature_cols:
        raise ValueError(f"Missing expected feature columns after merge: {missing_feature_cols[:10]}")

    merged = merged.dropna(subset=[subtype_col] + feature_cols).reset_index(drop=True)
    merged[subtype_col] = pd.to_numeric(merged[subtype_col], errors="raise").astype(int)

    if high_conf_col in merged.columns:
        merged[high_conf_col] = normalize_binary(merged[high_conf_col])
    else:
        merged[high_conf_col] = 1
        print(f"[INFO] '{high_conf_col}' not found. Sensitivity analysis will default to all patients.")

    classes_ = sorted(merged[subtype_col].unique().tolist())

    return PreparedData(
        data=merged,
        X=merged[feature_cols].copy(),
        y=merged[subtype_col].copy(),
        patient_ids=merged[id_col].copy(),
        feature_cols=feature_cols,
        classes_=classes_,
    )


def make_pipeline(random_state: int) -> Pipeline:
    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=5000,
        random_state=random_state,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def make_param_grid() -> List[Dict]:
    return [
        {
            "clf__C": [0.01, 0.1, 1, 10, 100],
            "clf__class_weight": [None, "balanced"],
        }
    ]


def choose_n_splits(y: pd.Series, requested_splits: int) -> int:
    min_class_size = int(y.value_counts().min())
    if min_class_size < 2:
        raise ValueError(
            "At least one subtype has fewer than 2 patients, so stratified CV cannot run."
        )
    return max(2, min(requested_splits, min_class_size))


def nested_cv_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    patient_ids: pd.Series,
    classes_: List[int],
    scorer: str,
    outer_folds: int,
    inner_folds: int,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    outer_splits = choose_n_splits(y, outer_folds)
    inner_splits = choose_n_splits(y, inner_folds)

    outer_cv = StratifiedKFold(
        n_splits=outer_splits, shuffle=True, random_state=random_state
    )

    oof_rows = []
    fold_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        pid_test = patient_ids.iloc[test_idx]

        inner_cv = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=random_state + fold_idx
        )

        search = GridSearchCV(
            estimator=make_pipeline(random_state=random_state + fold_idx),
            param_grid=make_param_grid(),
            scoring=scorer,
            cv=inner_cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)

        fold_row = {
            "Fold": fold_idx,
            "Train_N": len(train_idx),
            "Test_N": len(test_idx),
            "Best_Params": json.dumps(search.best_params_),
            "Inner_Best_Score": float(search.best_score_),
            "Fold_Accuracy": float(accuracy_score(y_test, y_pred)),
            "Fold_Balanced_Accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "Fold_Macro_F1": float(f1_score(y_test, y_pred, average="macro")),
        }
        fold_rows.append(fold_row)

        fold_df = pd.DataFrame({
            "Patient_ID": pid_test.values,
            "True_Subtype": y_test.values,
            "Predicted_Subtype": y_pred,
            "Fold": fold_idx,
        })

        prob_lookup = {cls: y_prob[:, i] for i, cls in enumerate(search.classes_)}
        for cls in classes_:
            fold_df[f"Pred_Prob_Subtype_{cls}"] = prob_lookup.get(cls, np.zeros(len(fold_df)))

        prob_matrix = np.column_stack([fold_df[f"Pred_Prob_Subtype_{cls}"] for cls in classes_])
        fold_df["Pred_Max_Prob"] = prob_matrix.max(axis=1)
        fold_df["Pred_Second_Prob"] = (
            np.sort(prob_matrix, axis=1)[:, -2] if prob_matrix.shape[1] > 1 else 0.0
        )
        fold_df["Pred_Prob_Margin"] = fold_df["Pred_Max_Prob"] - fold_df["Pred_Second_Prob"]
        oof_rows.append(fold_df)

    oof_df = (
        pd.concat(oof_rows, axis=0, ignore_index=True)
        .sort_values("Patient_ID")
        .reset_index(drop=True)
    )
    fold_df = pd.DataFrame(fold_rows)
    return oof_df, fold_df


def safe_macro_ovr_auc(y_true: pd.Series, prob_df: pd.DataFrame, classes_: List[int]) -> float:
    try:
        y_onehot = pd.get_dummies(y_true).reindex(columns=classes_, fill_value=0).values
        return float(roc_auc_score(y_onehot, prob_df.values, average="macro", multi_class="ovr"))
    except Exception:
        return np.nan


def compute_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    prob_df: pd.DataFrame,
    classes_: List[int],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    max_probs = prob_df.max(axis=1)

    summary = {
        "N": len(y_true),
        "Num_Subtypes": len(classes_),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro")),
        "Weighted_F1": float(f1_score(y_true, y_pred, average="weighted")),
        "Macro_OVR_AUROC": safe_macro_ovr_auc(y_true, prob_df, classes_),
        "Log_Loss": float(log_loss(y_true, prob_df.values, labels=classes_)),
        "Mean_Max_Pred_Prob": float(max_probs.mean()),
        "Median_Max_Pred_Prob": float(max_probs.median()),
        "Frac_Max_Prob_ge_0_70": float((max_probs >= 0.70).mean()),
        "Frac_Max_Prob_ge_0_80": float((max_probs >= 0.80).mean()),
        "Frac_Max_Prob_ge_0_90": float((max_probs >= 0.90).mean()),
    }
    summary_df = pd.DataFrame([summary])

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes_, zero_division=0
    )
    per_class_df = pd.DataFrame({
        "Subtype": classes_,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Support": support,
    })

    cm = confusion_matrix(y_true, y_pred, labels=classes_)
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in classes_],
        columns=[f"Pred_{c}" for c in classes_],
    )

    return summary_df, per_class_df, cm_df


def save_confusion_plot(cm_df: pd.DataFrame, out_png: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_df.values, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(cm_df.shape[1]))
    ax.set_xticklabels(cm_df.columns, rotation=45, ha="right")
    ax.set_yticks(range(cm_df.shape[0]))
    ax.set_yticklabels(cm_df.index)
    ax.set_xlabel("Predicted subtype")
    ax.set_ylabel("True subtype")
    ax.set_title(title)

    for i in range(cm_df.shape[0]):
        for j in range(cm_df.shape[1]):
            ax.text(j, i, str(cm_df.iloc[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fit_final_locked_model(
    X: pd.DataFrame,
    y: pd.Series,
    scorer: str,
    inner_folds: int,
    random_state: int,
) -> GridSearchCV:
    inner_splits = choose_n_splits(y, inner_folds)
    inner_cv = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=random_state
    )

    search = GridSearchCV(
        estimator=make_pipeline(random_state=random_state),
        param_grid=make_param_grid(),
        scoring=scorer,
        cv=inner_cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    return search


def save_coefficients(model: Pipeline, feature_cols: List[str], out_csv: str) -> None:
    clf = model.named_steps["clf"]
    coef_df = pd.DataFrame({"Feature": feature_cols})
    for idx, cls in enumerate(clf.classes_):
        coef_df[f"Coef_Subtype_{cls}"] = clf.coef_[idx]
    coef_df.to_csv(out_csv, index=False)


def save_top_coefficients(
    model: Pipeline,
    feature_cols: List[str],
    out_csv: str,
    top_n: int = 20,
) -> None:
    clf = model.named_steps["clf"]
    rows = []

    for idx, cls in enumerate(clf.classes_):
        coef_series = pd.Series(clf.coef_[idx], index=feature_cols)
        top_pos = coef_series.sort_values(ascending=False).head(top_n)
        top_neg = coef_series.sort_values(ascending=True).head(top_n)

        for feature, value in top_pos.items():
            rows.append({
                "Subtype": int(cls),
                "Direction": "Positive",
                "Feature": feature,
                "Coefficient": float(value),
            })
        for feature, value in top_neg.items():
            rows.append({
                "Subtype": int(cls),
                "Direction": "Negative",
                "Feature": feature,
                "Coefficient": float(value),
            })

    pd.DataFrame(rows).to_csv(out_csv, index=False)


def run_analysis(
    analysis_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    patient_ids: pd.Series,
    classes_: List[int],
    out_dir: str,
    scorer: str,
    outer_folds: int,
    inner_folds: int,
    random_state: int,
    feature_cols: List[str],
) -> Dict:
    print(f"\n================ {analysis_name.upper()} ================")
    print(f"N patients: {len(y)}")
    print(f"Subtype counts:\n{y.value_counts().sort_index()}")

    analysis_dir = os.path.join(out_dir, analysis_name)
    ensure_dir(analysis_dir)

    oof_df, fold_df = nested_cv_predictions(
        X=X,
        y=y,
        patient_ids=patient_ids,
        classes_=classes_,
        scorer=scorer,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        random_state=random_state,
    )

    prob_cols = [f"Pred_Prob_Subtype_{cls}" for cls in classes_]
    summary_df, per_class_df, cm_df = compute_metrics(
        y_true=oof_df["True_Subtype"],
        y_pred=oof_df["Predicted_Subtype"],
        prob_df=oof_df[prob_cols],
        classes_=classes_,
    )

    oof_df.to_csv(os.path.join(analysis_dir, f"{analysis_name}_oof_predictions.csv"), index=False)
    fold_df.to_csv(os.path.join(analysis_dir, f"{analysis_name}_fold_best_params.csv"), index=False)
    summary_df.to_csv(os.path.join(analysis_dir, f"{analysis_name}_metrics_summary.csv"), index=False)
    per_class_df.to_csv(os.path.join(analysis_dir, f"{analysis_name}_per_class_metrics.csv"), index=False)
    cm_df.to_csv(os.path.join(analysis_dir, f"{analysis_name}_confusion_matrix.csv"))
    save_confusion_plot(
        cm_df,
        os.path.join(analysis_dir, f"{analysis_name}_confusion_matrix.png"),
        f"{analysis_name}: out-of-fold confusion matrix",
    )

    final_search = fit_final_locked_model(
        X=X,
        y=y,
        scorer=scorer,
        inner_folds=inner_folds,
        random_state=random_state,
    )
    final_model = final_search.best_estimator_

    model_bundle = {
        "model": final_model,
        "feature_order": feature_cols,
        "classes": [int(x) for x in final_model.named_steps["clf"].classes_],
        "analysis_name": analysis_name,
        "training_n": int(len(y)),
        "best_params": final_search.best_params_,
        "best_inner_score": float(final_search.best_score_),
    }
    joblib.dump(model_bundle, os.path.join(analysis_dir, f"{analysis_name}_locked_model.joblib"))

    pd.DataFrame({"Feature": feature_cols}).to_csv(
        os.path.join(analysis_dir, f"{analysis_name}_locked_feature_order.csv"),
        index=False,
    )
    save_coefficients(
        final_model,
        feature_cols,
        os.path.join(analysis_dir, f"{analysis_name}_final_model_coefficients.csv"),
    )
    save_top_coefficients(
        final_model,
        feature_cols,
        os.path.join(analysis_dir, f"{analysis_name}_top_coefficients.csv"),
    )

    metadata = {
        "analysis_name": analysis_name,
        "n_patients": int(len(y)),
        "n_features": int(len(feature_cols)),
        "classes": [int(c) for c in classes_],
        "scorer": scorer,
        "outer_folds": int(choose_n_splits(y, outer_folds)),
        "inner_folds": int(choose_n_splits(y, inner_folds)),
        "best_params_full_refit": final_search.best_params_,
        "best_inner_score_full_refit": float(final_search.best_score_),
        "summary_metrics": summary_df.iloc[0].to_dict(),
    }
    with open(os.path.join(analysis_dir, f"{analysis_name}_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(summary_df.to_string(index=False))
    return metadata


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    prepared = load_and_prepare(
        pathway_file=args.pathway_file,
        subtype_file=args.subtype_file,
        confidence_file=args.confidence_file,
        id_col=args.id_col,
        subtype_col=args.subtype_col,
        high_conf_col=args.high_confidence_col,
    )

    prepared.data.to_csv(
        os.path.join(args.out_dir, "step6_discovery_merged_dataset.csv"),
        index=False,
    )

    dataset_summary = {
        "n_patients": int(prepared.data.shape[0]),
        "n_features": int(len(prepared.feature_cols)),
        "classes": prepared.classes_,
        "subtype_counts": prepared.y.value_counts().sort_index().to_dict(),
        "high_confidence_counts": prepared.data[args.high_confidence_col].value_counts(dropna=False).to_dict(),
        "pathway_file": args.pathway_file,
        "subtype_file": args.subtype_file,
        "confidence_file": args.confidence_file,
    }
    with open(os.path.join(args.out_dir, "step6_dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2)

    run_analysis(
        analysis_name="main_all_patients",
        X=prepared.X,
        y=prepared.y,
        patient_ids=prepared.patient_ids,
        classes_=prepared.classes_,
        out_dir=args.out_dir,
        scorer=args.main_scorer,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        random_state=args.random_state,
        feature_cols=prepared.feature_cols,
    )

    high_conf_mask = prepared.data[args.high_confidence_col] == 1
    n_high = int(high_conf_mask.sum())
    n_total = int(len(high_conf_mask))

    if n_high < n_total and n_high > 0:
        run_analysis(
            analysis_name="sensitivity_high_confidence_only",
            X=prepared.X.loc[high_conf_mask].reset_index(drop=True),
            y=prepared.y.loc[high_conf_mask].reset_index(drop=True),
            patient_ids=prepared.patient_ids.loc[high_conf_mask].reset_index(drop=True),
            classes_=sorted(prepared.y.loc[high_conf_mask].unique().tolist()),
            out_dir=args.out_dir,
            scorer=args.main_scorer,
            outer_folds=args.outer_folds,
            inner_folds=args.inner_folds,
            random_state=args.random_state + 100,
            feature_cols=prepared.feature_cols,
        )
    else:
        warning_text = (
            "Sensitivity analysis was not run because the supplied high-confidence flag "
            f"did not define a reduced subset. High-confidence count = {n_high} out of {n_total}."
        )
        print(f"[INFO] {warning_text}")
        with open(os.path.join(args.out_dir, "sensitivity_analysis_note.txt"), "w", encoding="utf-8") as f:
            f.write(warning_text + "\n")

    print("\n================ STEP 6A COMPLETE ================")
    print(f"Output directory: {args.out_dir}")


if __name__ == "__main__":
    main()