import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


def write_churn_scores(
    features_path: str = "outputs/subscriber_features.csv",
    threshold_path: str = "outputs/chosen_threshold.json",
    out_csv: str = "outputs/churn_scores.csv",
    out_summary: str = "outputs/churn_scores_summary.json",
) -> None:
    df = pd.read_csv(features_path, dtype={"subscriber_id": str})

    candidates = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
        "line",
        "contract",
    ]
    num_cols = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]
    cat_cols = ["line", "contract"]

    work = df.copy()
    work["tickets_90d"] = work["tickets_90d"].fillna(0)
    work["high_priority_tickets"] = work["high_priority_tickets"].fillna(0)

    y = work["churned"].astype(int).to_numpy()
    X = work[candidates]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                cat_cols,
            ),
        ]
    )
    clf = make_pipeline(
        preprocessor,
        LogisticRegression(max_iter=1000, random_state=42),
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs_rounded = np.round(oof_probs, 4)

    threshold = 0.30
    try:
        with open(threshold_path, encoding="utf-8") as f:
            threshold = float(json.load(f)["threshold"])
    except Exception:
        pass

    risk_bands = [
        "High" if p >= threshold else ("Medium" if p >= threshold / 2.0 else "Low")
        for p in oof_probs_rounded
    ]

    scores_df = pd.DataFrame({
        "subscriber_id": work["subscriber_id"],
        "churn_probability": oof_probs_rounded,
        "risk_band": risk_bands,
    })
    scores_df.to_csv(out_csv, index=False)

    oof_auc = round(float(roc_auc_score(y, oof_probs)), 4)
    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ("High", "Medium", "Low"):
        mask = scores_df["risk_band"] == band
        rows_per_band[band] = int(mask.sum())
        churn_rate_per_band[band] = round(float(y[mask].mean()), 4) if int(mask.sum()) else 0.0

    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(
            {
                "oof_roc_auc": oof_auc,
                "threshold": threshold,
                "rows_per_band": rows_per_band,
                "churn_rate_per_band": churn_rate_per_band,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    write_churn_scores()