import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

def load_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    meta_path = os.path.join(base_dir, "data", "raw", "shl_public_metadata.csv")
    # Try both possible locations for synthetic data
    synth_path = os.path.join(base_dir, "data", "synthetic", "synthetic_hiring_events.csv")
    if not os.path.exists(synth_path):
        synth_path = os.path.join(base_dir, "data", "data", "synthetic", "synthetic_hiring_events.csv")
    meta = pd.read_csv(meta_path)
    synth = pd.read_csv(synth_path)
    return meta, synth

def competency_overlap(assessment_name, required_competencies):
    # Simple heuristic: overlap if competency keyword in assessment name
    return sum(1 for c in required_competencies if c.lower() in assessment_name.lower()) / max(1, len(required_competencies))

def build_features(meta, synth, required_competencies=None):
    # Merge synthetic and metadata on assessment type/category
    meta["assessment_type"] = meta["category"].fillna("")
    df = synth.merge(meta, how="left", left_on="assessment_type", right_on="assessment_type")
    # Feature: competency overlap
    if required_competencies:
        df["competency_overlap"] = df["assessment_name"].apply(lambda x: competency_overlap(str(x), required_competencies))
    else:
        df["competency_overlap"] = 0.0
    # Feature: suitability (job level match)
    df["suitability"] = (df["job_level_x"] == df["job_level_y"]).astype(float)
    # Feature: duration bucket (not available, so random for demo)
    df["duration_bucket"] = np.random.choice([0, 1, 2], size=len(df))
    # Feature: historical success rate (by assessment type/job level)
    grp = df.groupby(["assessment_type", "job_level_x"])["hired"].mean().reset_index().rename({"hired": "success_rate"}, axis=1)
    df = df.merge(grp, on=["assessment_type", "job_level_x"], how="left")
    # Feature: drop-off probability (random for demo)
    df["dropoff_prob"] = np.random.uniform(0.05, 0.25, size=len(df))
    # Encode categorical features
    for col in ["assessment_type", "job_level_x"]:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
    return df

def main():
    meta, synth = load_data()
    # Example required competencies
    required_competencies = ["Numerical Reasoning", "Problem Solving"]
    df = build_features(meta, synth, required_competencies)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features.csv")
    df.to_csv(out_path, index=False)
    print(f"Feature set saved to {out_path}")

if __name__ == "__main__":
    main()
