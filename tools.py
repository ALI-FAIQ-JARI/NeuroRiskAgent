# -*- coding: utf-8 -*-
"""tools.py
Backend utilities for MS CDMS prediction + explanations
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import shap

# ===============================
# Paths & constants
# ===============================
DATA_PATH  = Path("data/MS_Cleaned_Final_ForAgent.csv")
MODEL_PATH = Path("models/ms_best_lr_pipeline.pkl")
SHAP_PATH  = Path("models/ms_best_lr_shap_explainer.pkl")

TARGET_COL     = "group"         # 1 = CDMS, 2 = Non-CDMS (سيتم تحويلها داخليًا إلى 1/0)
PATIENT_ID_COL = "patient_id"    # اسم موحد للـ ID

LABEL_TO_NAME = {0: "Non-CDMS", 1: "CDMS"}

# ===============================
# Internal cached globals
# ===============================
_DATA         = None
_PIPELINE     = None
_EXPLAINER    = None
_FEATURE_COLS = None


# ===============================
# Helper: lazy loading
# ===============================
def _lazy_load():
    """
    Load data, model, explainer and feature columns once, and cache them.
    Returns: (_DATA, _PIPELINE, _EXPLAINER, _FEATURE_COLS)
    """
    global _DATA, _PIPELINE, _EXPLAINER, _FEATURE_COLS

    # 1) Load data
    if _DATA is None:
        df = pd.read_csv(DATA_PATH)

        # ----- توحيد عمود الـ ID -----
        if "patient_id" in df.columns:
            pass
        elif "Patient_ID" in df.columns:
            df = df.rename(columns={"Patient_ID": PATIENT_ID_COL})
        elif "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": PATIENT_ID_COL})
        else:
            df[PATIENT_ID_COL] = np.arange(len(df))

        df[PATIENT_ID_COL] = df[PATIENT_ID_COL].astype(int)

        _DATA = df

    # 2) Load trained LR pipeline
    if _PIPELINE is None:
        _PIPELINE = joblib.load(MODEL_PATH)

    # 3) Load SHAP explainer
    if _EXPLAINER is None:
        _EXPLAINER = joblib.load(SHAP_PATH)

    # 4) Determine feature columns in the correct order
    if _FEATURE_COLS is None:
        if hasattr(_PIPELINE, "feature_names_in_"):
            _FEATURE_COLS = list(_PIPELINE.feature_names_in_)
        else:
            drop_cols = {TARGET_COL, PATIENT_ID_COL}
            _FEATURE_COLS = [c for c in _DATA.columns if c not in drop_cols]

    return _DATA, _PIPELINE, _EXPLAINER, _FEATURE_COLS

# ===============================
# Public: load_data_and_model
# ===============================
# ===============================
# Public: load_data_and_model
# ===============================
def load_data_and_model():
    """
    Public API used by Streamlit:
    Returns: (dataframe, pipeline, explainer)
    """
    df, pipeline, explainer, _ = _lazy_load()
    return df, pipeline, explainer




# ===============================
# Helper: find patient row
# ===============================
def _get_row_by_patient_id(patient_id):
    """
    Try to find patient row by patient_id.
    If not found and patient_id is an integer index, use iloc.
    """
    df, _, _, _ = _lazy_load()

    if PATIENT_ID_COL in df.columns and patient_id in df[PATIENT_ID_COL].values:
        row = df[df[PATIENT_ID_COL] == patient_id].iloc[0]
    else:
        row = df.iloc[int(patient_id)]

    return row


# ===============================
# 1) get_patient_list
# ===============================
def get_patient_list(limit=None):
    """
    Return a dataframe of patients with ID, Age, Gender, Schooling, group.
    Used by GUI dropdowns & overview.
    """
    df, _, _, _ = _lazy_load()

    cols = [PATIENT_ID_COL, "Age", "Gender", "Schooling", TARGET_COL]
    cols = [c for c in cols if c in df.columns]

    out = df[cols].copy()
    out = out.rename(columns={TARGET_COL: "group"})
    out["TargetName"] = out["group"].map(LABEL_TO_NAME)

    if limit is not None:
        out = out.head(limit)

    return out


# ===============================
# 2) predict_patient
# ===============================
def predict_patient(patient_id):
    """
    Predict CDMS / Non-CDMS for a given patient_id.
    Returns a dict with probabilities and labels.
    Keys aligned مع ms_app.py:
      - proba_cdms
      - pred_label
      - true_label
    """
    df, pipeline, _, feature_cols = _lazy_load()
    row = _get_row_by_patient_id(patient_id)
    # Keep feature names by using a DataFrame
    X_row = pd.DataFrame([row[feature_cols].values], columns=feature_cols)
    prob_1 = float(pipeline.predict_proba(X_row)[0, 1])
    prob_0 = 1.0 - prob_1
    pred_label = int(prob_1 >= 0.5)

    true_label = int(row[TARGET_COL]) if TARGET_COL in row.index else None
    # نحول true_label إلى 1/0 داخليًا لو حاب:
    # group: 1=CDMS, 2=Non-CDMS -> 1/0
    if true_label is not None and true_label in (1, 2):
        true_label_bin = 1 if true_label == 1 else 0
    else:
        true_label_bin = None

    return {
        "patient_id": int(row[PATIENT_ID_COL]),
        "true_label": true_label,          # 1 أو 2 كما في الداتا
        "true_label_bin": true_label_bin,  # 1 أو 0
        "pred_label": pred_label,          # 1 أو 0
        "predicted_class": LABEL_TO_NAME[pred_label],
        "proba_cdms": prob_1,
        "prob_CDMS": prob_1,               # alias
        "prob_NonCDMS": prob_0,
        "raw_features": {f: row[f] for f in feature_cols},
    }


# ===============================
# 3) explain_patient (SHAP)
# ===============================
def explain_patient(patient_id, top_n=10):
    """
    Compute SHAP values for a single patient and return:
      (info_dict, shap_df)
    info_dict متوافق مع predict_patient()
    shap_df يحوي:
      feature, value, shap_value, abs_shap, direction
    """
    df, pipeline, explainer, feature_cols = _lazy_load()

    row = _get_row_by_patient_id(patient_id)
    # Use DataFrame with column names
    X_row = pd.DataFrame([row[feature_cols].values], columns=feature_cols)

    # scaler لو موجود داخل البايبلاين
    X_input = X_row
    if hasattr(pipeline, "named_steps") and "scaler" in pipeline.named_steps:
      scaler = pipeline.named_steps["scaler"]
      X_input = scaler.transform(X_row)


    shap_vals = explainer.shap_values(X_input)

    # LinearExplainer غالبًا يرجع مصفوفة (n_samples, n_features)
    if isinstance(shap_vals, list):
        # لو كان list (نادر مع LinearExplainer) نأخذ class 1 و أول sample
        sv = np.array(shap_vals[1][0])
    else:
        sv = np.array(shap_vals[0])

    abs_sv = np.abs(sv)

    data = []
    for feat, val, s, a in zip(feature_cols, row[feature_cols], sv, abs_sv):
        data.append({
            "feature": feat,
            "value": val,
            "shap_value": s,
            "abs_shap": a,
            "direction": "↑ risk" if s > 0 else "↓ risk"
        })

    df_shap = pd.DataFrame(data).sort_values("abs_shap", ascending=False)
    if top_n is not None:
        df_shap = df_shap.head(top_n)
    df_shap = df_shap.reset_index(drop=True)

    info = predict_patient(patient_id)
    return info, df_shap


# ===============================
# Helper: apply filters
# ===============================
def _apply_filters(df, filters=None):
    if not filters:
        return df

    subset = df.copy()
    for col, cond in filters.items():
        if col not in subset.columns:
            continue

        if isinstance(cond, (tuple, list)) and len(cond) == 2:
            low, high = cond
            subset = subset[(subset[col] >= low) & (subset[col] <= high)]
        elif isinstance(cond, (list, tuple, set)):
            subset = subset[subset[col].isin(cond)]
        else:
            subset = subset[subset[col] == cond]

    return subset


# ===============================
# 4) cohort_stats
# ===============================
def cohort_stats(filters=None):
    """
    Returns dict مع المفاتيح التالية (ما يتوقعه ms_app.py):
      - n_patients
      - n_cdms
      - n_non_cdms
      - cdms_prevalence
      - proba_mean
      - proba_std
    """
    df, pipeline, _, feature_cols = _lazy_load()
    subset = _apply_filters(df, filters)

    n_patients = subset.shape[0]
    if n_patients == 0:
        return {
            "n_patients": 0,
            "n_cdms": 0,
            "n_non_cdms": 0,
            "cdms_prevalence": None,
            "proba_mean": None,
            "proba_std": None,
        }

    # تحويل group إلى 1/0
    y = subset[TARGET_COL].map({1: 1, 2: 0})
    n_cdms = int((y == 1).sum())
    n_non_cdms = int((y == 0).sum())
    cdms_prev = n_cdms / n_patients

    if hasattr(pipeline, "predict_proba"):
       X_sub = subset[feature_cols]          # DataFrame, keeps feature names
       probs = pipeline.predict_proba(X_sub)[:, 1]
       proba_mean = float(np.mean(probs))
       proba_std = float(np.std(probs))
    else:
        proba_mean = None
        proba_std = None

    return {
        "n_patients": n_patients,
        "n_cdms": n_cdms,
        "n_non_cdms": n_non_cdms,
        "cdms_prevalence": cdms_prev,
        "proba_mean": proba_mean,
        "proba_std": proba_std,
    }


# ===============================
# 5) rank_risk
# ===============================
def rank_risk(k=10, filters=None):
    """
    Rank top-k highest CDMS risk patients (by predicted probability).
    Returns DataFrame with columns:
      patient_id, proba_cdms, pred_label, pred_class, true_label
    """
    df, pipeline, _, feature_cols = _lazy_load()
    subset = _apply_filters(df, filters)

    if subset.empty:
        return pd.DataFrame(
            columns=[PATIENT_ID_COL, "proba_cdms", "pred_label", "pred_class", "true_label"]
        )

    X_sub = subset[feature_cols]            # DataFrame
    probs = pipeline.predict_proba(X_sub)[:, 1]

    preds = (probs >= 0.5).astype(int)

    true_labels = subset[TARGET_COL].values if TARGET_COL in subset.columns else [None] * len(preds)

    out = pd.DataFrame({
        "patient_id": subset[PATIENT_ID_COL].values,
        "proba_cdms": probs,
        "pred_label": preds,
        "pred_class": [LABEL_TO_NAME[int(p)] for p in preds],
        "true_label": true_labels,
    })

    out = out.sort_values("proba_cdms", ascending=False).head(k)
    return out.reset_index(drop=True)


# ===============================
# 6) what_if
# ===============================
def what_if(patient_id, feature, new_value):
    """
    What-if scenario: change one feature for a patient and recompute risk.
    Returns keys:
      - proba_orig
      - proba_new
      - delta
    متوافقة مع ms_app.py
    """
    df, pipeline, _, feature_cols = _lazy_load()

    row = _get_row_by_patient_id(patient_id)
    X_orig = pd.DataFrame([row[feature_cols].values], columns=feature_cols)
    prob_orig = float(pipeline.predict_proba(X_orig)[0, 1])
    row_mod = row.copy()
    row_mod[feature] = new_value
    X_new = pd.DataFrame([row_mod[feature_cols].values], columns=feature_cols)
    prob_new = float(pipeline.predict_proba(X_new)[0, 1])

    return {
        "patient_id": int(row[PATIENT_ID_COL]),
        "feature": feature,
        "old_value": row[feature],
        "new_value": new_value,
        "proba_orig": prob_orig,
        "proba_new": prob_new,
        "delta": prob_new - prob_orig,
    }


# ===============================
# 7) Agent Router (placeholder)
# ===============================
def route_intent(intent, **kwargs):
    if intent == "get_patient_list":
        return get_patient_list(**kwargs)
    elif intent == "predict_patient":
        return predict_patient(**kwargs)
    elif intent == "explain_patient":
        return explain_patient(**kwargs)
    elif intent == "cohort_stats":
        return cohort_stats(**kwargs)
    elif intent == "rank_risk":
        return rank_risk(**kwargs)
    elif intent == "what_if":
        return what_if(**kwargs)
    else:
        raise ValueError(f"Unknown intent: {intent}")
