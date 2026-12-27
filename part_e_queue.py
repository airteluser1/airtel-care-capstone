import csv
import json
import os
import pandas as pd

from app import handle_message, load_kb


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    scores_df = pd.read_csv("outputs/churn_scores.csv", dtype={"subscriber_id": str})
    tickets_df = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    subs_df = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    extraction_df = pd.read_csv("outputs/extraction_results.csv", dtype=str, keep_default_na=False)

    sub_city = dict(zip(subs_df["subscriber_id"], subs_df["city"]))
    ext_map = {
        r["ticket_id"]: (r["status"], r["issue_type"], r["urgency"])
        for _, r in extraction_df.iterrows()
    }

    score_map = dict(zip(scores_df["subscriber_id"], scores_df["churn_probability"].astype(float)))
    band_map = dict(zip(scores_df["subscriber_id"], scores_df["risk_band"]))

    # Match tickets to subscribers in outputs/churn_scores.csv
    eligible = tickets_df[tickets_df["subscriber_id"].isin(score_map)].copy()
    eligible["churn_probability"] = eligible["subscriber_id"].map(score_map)
    eligible["risk_band"] = eligible["subscriber_id"].map(band_map)

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    eligible["_band_rank"] = eligible["risk_band"].map(priority_rank).fillna(3)
    eligible = eligible.sort_values(
        by=["_band_rank", "churn_probability", "ticket_id"],
        ascending=[True, False, True],
    )

    top_queue = eligible.head(25)
    chunks, vecs = load_kb()

    queue_rows = []
    for rank, (_, r) in enumerate(top_queue.iterrows(), start=1):
        tid = r["ticket_id"]
        sid = r["subscriber_id"]
        text = r["text"]
        app_res = handle_message(text, chunks, vecs)
        ext_status, ext_issue, ext_urgency = ext_map.get(tid, ("", "", ""))
        queue_rows.append({
            "rank": rank,
            "ticket_id": tid,
            "subscriber_id": sid,
            "city": sub_city.get(sid, r.get("city", "")),
            "risk_band": r["risk_band"],
            "churn_probability": f"{float(r['churn_probability']):.4f}",
            "extraction_status": ext_status,
            "issue_type": ext_issue or r.get("category", ""),
            "urgency": ext_urgency,
            "guard_allowed": app_res["allowed"],
            "guard_reason": app_res["reason"],
            "top_article_id": app_res["top_article_id"],
            "reply": app_res["answer"],
        })

    with open("outputs/priority_queue.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "ticket_id",
                "subscriber_id",
                "city",
                "risk_band",
                "churn_probability",
                "extraction_status",
                "issue_type",
                "urgency",
                "guard_allowed",
                "guard_reason",
                "top_article_id",
                "reply",
            ],
        )
        writer.writeheader()
        writer.writerows(queue_rows)

    with open("outputs/priority_queue_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "queue_size": len(queue_rows),
                "high_risk_count": sum(1 for x in queue_rows if x["risk_band"] == "High"),
                "guard_blocked_count": sum(1 for x in queue_rows if not x["guard_allowed"]),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()