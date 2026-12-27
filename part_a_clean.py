import csv
import hashlib
import json
import os
import random
import re
import pandas as pd

from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
from schema_check import SCHEMA, audit_records, is_missing, safe_float, safe_int, write_validation_report

AUDIT_CHECKS = [
    "rows",
    "exact_duplicate_rows",
    "key_duplicate_rows_after_exact",
    "missing_tenure_months",
    "missing_monthly_charges_inr",
    "missing_support_calls_30d",
    "missing_plan_id",
    "contract_distinct_raw",
    "city_distinct_raw",
    "tenure_out_of_range",
    "monthly_charges_not_positive",
    "billing_total_mismatch",
    "unparseable_signup_date",
    "unknown_plan_id",
]

CLEAN_SUB_COLS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def collapse_spaces(val):
    return re.sub(r"\s+", " ", str(val)).strip()


def normalize_contract(val):
    s = collapse_spaces(val).lower().replace(" ", "-")
    if s == "mnth-to-month":
        s = "month-to-month"
    return s


def normalize_phone(val):
    digits = re.sub(r"\D+", "", str(val))
    return digits[-10:] if len(digits) >= 10 else digits


def audit_subscribers(raw_df, plans_df):
    valid_plans = set(plans_df["plan_id"].astype(str).str.strip())
    rows = len(raw_df)
    exact_dups = int(raw_df.duplicated(keep="first").sum())
    after_exact = raw_df.drop_duplicates(keep="first")
    key_dups_after_exact = int(after_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    tenure_num = raw_df["tenure_months"].apply(safe_int)
    charges_num = raw_df["monthly_charges_inr"].apply(safe_float)
    calls_num = raw_df["support_calls_30d"].apply(safe_int)
    billed_num = raw_df["total_billed_inr"].apply(safe_float)

    missing_tenure = int(raw_df["tenure_months"].apply(is_missing).sum())
    missing_charges = int(raw_df["monthly_charges_inr"].apply(is_missing).sum())
    missing_calls = int(raw_df["support_calls_30d"].apply(is_missing).sum())
    missing_plan = int(raw_df["plan_id"].apply(is_missing).sum())

    contract_distinct_raw = int(raw_df["contract"].nunique(dropna=False))
    city_distinct_raw = int(raw_df["city"].nunique(dropna=False))

    tenure_in_range = tenure_num.notna() & (tenure_num >= 1) & (tenure_num <= 72)
    tenure_out_of_range = int((tenure_num.notna() & ~tenure_in_range).sum())

    charges_positive = charges_num.notna() & (charges_num > 0)
    monthly_charges_not_positive = int((charges_num.notna() & ~charges_positive).sum())

    mask_billing = tenure_in_range & charges_positive & billed_num.notna()
    billing_mismatch = int(
        (billed_num[mask_billing] != (tenure_num[mask_billing] * charges_num[mask_billing])).sum()
    )

    parsed_dates = pd.to_datetime(raw_df["signup_date"], errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    plan_trimmed = raw_df["plan_id"].apply(collapse_spaces)
    unknown_plan = int(((plan_trimmed != "") & (~plan_trimmed.isin(valid_plans))).sum())

    values = {
        "rows": rows,
        "exact_duplicate_rows": exact_dups,
        "key_duplicate_rows_after_exact": key_dups_after_exact,
        "missing_tenure_months": missing_tenure,
        "missing_monthly_charges_inr": missing_charges,
        "missing_support_calls_30d": missing_calls,
        "missing_plan_id": missing_plan,
        "contract_distinct_raw": contract_distinct_raw,
        "city_distinct_raw": city_distinct_raw,
        "tenure_out_of_range": tenure_out_of_range,
        "monthly_charges_not_positive": monthly_charges_not_positive,
        "billing_total_mismatch": billing_mismatch,
        "unparseable_signup_date": unparseable_dates,
        "unknown_plan_id": unknown_plan,
    }

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/audit_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["check", "value"])
        for k in AUDIT_CHECKS:
            writer.writerow([k, values[k]])
    return values


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_once(raw_df, plans_df, tickets_raw, usage_df):
    df = raw_df.copy()
    valid_plans = set(plans_df["plan_id"].astype(str).str.strip())

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].apply(collapse_spaces)

    # 2. Turn "", NA, null, None into missing except cancellation_reason
    for col in df.columns:
        if col == "cancellation_reason":
            continue
        df[col] = df[col].apply(lambda v: "" if is_missing(v) else v)

    # 3. Formatting normalizations
    df["name"] = df["name"].apply(lambda v: v.title() if v else "")
    df["phone"] = df["phone"].apply(normalize_phone)
    df["contract"] = df["contract"].apply(normalize_contract)
    df["city"] = df["city"].apply(lambda v: v.title() if v else "")

    # 4. Drop exact duplicates (keep first), then stale duplicates by latest last_updated (tie: later in file)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dups_dropped = before_exact - len(df)

    df["_orig_idx"] = range(len(df))
    df["_upd_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = df.sort_values(["subscriber_id", "_upd_dt", "_orig_idx"], ascending=[True, True, True])
    before_stale = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_dups_dropped = before_stale - len(df)
    df = df.drop(columns=["_orig_idx", "_upd_dt"])

    # 5. Reject missing or unknown plan_id
    rejected = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pid == "":
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[keep_mask].copy()
    rejected_subscribers = len(rejected)

    # 6. Numeric conversions & invalid-to-missing
    tenure_raw_num = df["tenure_months"].apply(safe_int)
    charges_raw_num = df["monthly_charges_inr"].apply(safe_float)
    calls_raw_num = df["support_calls_30d"].apply(safe_int)
    billed_raw_num = df["total_billed_inr"].apply(safe_float)

    tenure_valid = tenure_raw_num.where((tenure_raw_num >= 1) & (tenure_raw_num <= 72), other=float("nan"))
    charges_valid = charges_raw_num.where(charges_raw_num > 0, other=float("nan"))
    calls_valid = calls_raw_num.where(calls_raw_num.notna(), other=float("nan"))

    tenure_imputed_flag = tenure_valid.isna()
    charges_imputed_flag = charges_valid.isna()
    calls_imputed_flag = calls_valid.isna()

    # 7. Impute
    tenure_med = tenure_valid.median()
    calls_med = calls_valid.median()
    plan_med = charges_valid.groupby(df["plan_id"]).transform("median")

    tenure_clean = tenure_valid.fillna(tenure_med).round().astype(int)
    calls_clean = calls_valid.fillna(calls_med).round().astype(int)
    charges_clean = charges_valid.fillna(plan_med)

    # 8. signup_date
    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    signup_invalid = parsed_signup.isna()
    signup_clean = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch (only where neither tenure nor charges were imputed)
    neither_imputed = (~tenure_imputed_flag) & (~charges_imputed_flag)
    billing_mismatch = (
        neither_imputed
        & billed_raw_num.notna()
        & (billed_raw_num != (tenure_clean * charges_clean))
    )

    df["tenure_months"] = tenure_clean
    df["monthly_charges_inr"] = charges_clean.round(2)
    df["support_calls_30d"] = calls_clean
    df["signup_date"] = signup_clean
    df["retention_offer_declined"] = df["retention_offer_declined"].apply(safe_int).astype(int)
    df["churned"] = df["churned"].apply(safe_int).astype(int)
    df["tenure_months_imputed"] = tenure_imputed_flag.astype(bool)
    df["monthly_charges_inr_imputed"] = charges_imputed_flag.astype(bool)
    df["support_calls_30d_imputed"] = calls_imputed_flag.astype(bool)
    df["billing_mismatch"] = billing_mismatch.astype(bool)
    df["signup_date_invalid"] = signup_invalid.astype(bool)

    # 10. Sort and write clean subscribers
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    os.makedirs("data/clean", exist_ok=True)
    sub_out_path = "data/clean/subscribers.csv"
    df[CLEAN_SUB_COLS].to_csv(sub_out_path, index=False)

    valid_sids = set(df["subscriber_id"])

    # Clean tickets
    tickets_df = pd.DataFrame(tickets_raw)
    tickets_df["created_at"] = pd.to_datetime(tickets_df["created_at"], errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%S")
    keep_t = tickets_df["subscriber_id"].isin(valid_sids)
    for _, r in tickets_df[~keep_t].iterrows():
        rejected.append({"entity": "ticket", "record_id": r["ticket_id"], "reason": "orphan_subscriber"})
    tickets_clean = tickets_df[keep_t].sort_values("ticket_id").reset_index(drop=True)
    tickets_clean[TICKET_COLS].to_csv("data/clean/tickets.csv", index=False)

    # Clean monthly_usage
    u_df = usage_df.copy()
    keep_u = u_df["subscriber_id"].isin(valid_sids)
    for _, r in u_df[~keep_u].iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": f"{r['subscriber_id']}|{r['month']}",
            "reason": "orphan_subscriber",
        })
    usage_clean = u_df[keep_u].reset_index(drop=True)
    usage_clean.to_csv("data/clean/monthly_usage.csv", index=False)

    # Write rejected_rows.csv
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/rejected_rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["entity", "record_id", "reason"])
        writer.writeheader()
        writer.writerows(rejected)

    rejected_tickets = int((~keep_t).sum())
    rejected_usage = int((~keep_u).sum())

    stats = {
        "exact_duplicates_dropped": exact_dups_dropped,
        "stale_key_duplicates_dropped": stale_dups_dropped,
        "rejected_subscribers": rejected_subscribers,
        "imputed_tenure_months": int(tenure_imputed_flag.sum()),
        "imputed_monthly_charges_inr": int(charges_imputed_flag.sum()),
        "imputed_support_calls_30d": int(calls_imputed_flag.sum()),
        "billing_mismatch_flagged": int(billing_mismatch.sum()),
        "signup_date_invalid_flagged": int(signup_invalid.sum()),
        "subscribers_out": int(len(df)),
        "tickets_out": int(len(tickets_clean)),
        "usage_rows_out": int(len(usage_clean)),
        "rejected_tickets": rejected_tickets,
        "rejected_usage_rows": rejected_usage,
        "sha256": sha256_file(sub_out_path),
    }
    return df, stats


def run_imputation_experiment(raw_df, clean_df):
    raw_dedup = raw_df.drop_duplicates(subset=["subscriber_id"], keep="last").set_index("subscriber_id")
    valid_ids = []
    for sid in clean_df["subscriber_id"]:
        if sid in raw_dedup.index:
            raw_charge = raw_dedup.loc[sid, "monthly_charges_inr"]
            val = safe_float(raw_charge)
            if not is_missing(raw_charge) and val is not None and val > 0:
                valid_ids.append(sid)

    sub_indexed = clean_df.set_index("subscriber_id").loc[valid_ids].copy()
    rng = random.Random(7)
    n = len(sub_indexed)
    sample_idx = rng.sample(range(n), 200)
    held_out_ids = [valid_ids[i] for i in sample_idx]
    held_out_set = set(held_out_ids)

    true_vals = sub_indexed.loc[held_out_ids, "monthly_charges_inr"].astype(float)
    train_df = sub_indexed.loc[~sub_indexed.index.isin(held_out_set)]

    global_mean = float(train_df["monthly_charges_inr"].mean())
    global_median = float(train_df["monthly_charges_inr"].median())
    plan_medians = train_df.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    mae_mean = float(abs(true_vals - global_mean).mean())
    mae_median = float(abs(true_vals - global_median).mean())
    plan_preds = sub_indexed.loc[held_out_ids, "plan_id"].map(plan_medians).fillna(global_median)
    mae_plan = float((true_vals - plan_preds).abs().mean())

    rows = [
        {"strategy": "global_mean", "mae_inr": round(mae_mean, 2)},
        {"strategy": "global_median", "mae_inr": round(mae_median, 2)},
        {"strategy": "plan_median", "mae_inr": round(mae_plan, 2)},
    ]
    with open("outputs/imputation_experiment.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["strategy", "mae_inr"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    usage_df = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)

    audit_subscribers(raw_df, plans_df)

    api = MockTicketAPI()
    tickets_raw, _ = fetch_all(api, per_page=50, sleep=lambda s: None)

    clean_df_1, stats_1 = clean_once(raw_df, plans_df, tickets_raw, usage_df)
    clean_df_2, stats_2 = clean_once(raw_df, plans_df, tickets_raw, usage_df)

    clean_log = {k: v for k, v in stats_1.items() if k != "sha256"}
    clean_log["sha256_run1"] = stats_1["sha256"]
    clean_log["sha256_run2"] = stats_2["sha256"]

    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    run_imputation_experiment(raw_df, clean_df_2)

    # Refresh validation_report.csv with both raw and clean records
    write_validation_report(
        raw_df.to_dict(orient="records"),
        clean_df_2.astype(str).to_dict(orient="records"),
    )

    print(json.dumps(clean_log, indent=2))


if __name__ == "__main__":
    main()