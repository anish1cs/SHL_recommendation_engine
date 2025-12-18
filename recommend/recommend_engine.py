import joblib
import numpy as np
import pandas as pd
import os
from features.build_features import build_features, competency_overlap

# Load model and feature columns
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "rf_model.joblib")
COLS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "feature_cols.joblib")
META_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", "shl_public_metadata.csv")

model = joblib.load(MODEL_PATH)
feature_cols = joblib.load(COLS_PATH)
meta = pd.read_csv(META_PATH)

def recommend_assessments(job_title, job_level, hiring_stage, required_competencies, industry):
    # For demo, use all assessments in metadata
    meta["job_level_x"] = job_level
    meta["assessment_type"] = meta["category"].fillna("")
    meta["hired"] = 1  # Dummy for feature pipeline
    meta["performance_score"] = 80  # Dummy
    # Build features for each assessment
    df = build_features(meta, meta, required_competencies)
    X = df[feature_cols]
    # Predict probabilities
    probs = model.predict_proba(X)[:, 1]
    df["confidence"] = probs
    # SHAP explanations (optional, not per-request for speed)
    # Rank and build output
    df = df.sort_values("confidence", ascending=False)
    recommendations = []
    for _, row in df.head(5).iterrows():
        reason = []
        if row["success_rate"] > 0.6:
            reason.append("Strong historical success for " + job_level.lower() + " " + hiring_stage.lower())
        if row["competency_overlap"] > 0.5:
            reason.append("High competency overlap")
        if row["dropoff_prob"] < 0.15:
            reason.append("Low candidate drop-off rate")
        recommendations.append({
            "assessment_name": row["assessment_name"],
            "confidence": round(row["confidence"], 2),
            "reason": reason or ["Relevant assessment"]
        })
    return {"recommendations": recommendations}
