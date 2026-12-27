import csv
import os
from collections import Counter
import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "na", "null", "none"}

def is_missing(val):
    if val is None:
        return True
    return str(val).strip().lower() in MISSING_TOKENS

def safe_int(val):
    try:
        f = float(str(val).strip())
        return int(f) if f == int(f) else None
    except (ValueError, TypeError):
        return None

def safe_float(val):
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return None

def validate_record(record, schema=SCHEMA):
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field, "")
        if rules.get("required") and is_missing(raw_val):
            violations.append((field, "required"))
            continue
        t = rules.get("type", "str")
        if t in ("int", "float"):
            num = safe_int(raw_val) if t == "int" else safe_float(raw_val)
            if num is None:
                violations.append((field, "type"))
                continue
            if "min" in rules and num < rules["min"]:
                violations.append((field, "min"))
            if "max" in rules and num > rules["max"]:
                violations.append((field, "max"))
            if "allowed" in rules and num not in rules["allowed"]:
                violations.append((field, "allowed"))
        else:
            if "allowed" in rules and str(raw_val) not in rules["allowed"]:
                violations.append((field, "allowed"))
    return violations

def audit_records(records, stage):
    counts = Counter()
    rows_with_violation = 0
    for rec in records:
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_violation += 1
        for field, rule in v:
            counts[(field, rule)] += 1
    return counts, rows_with_violation

def write_validation_report(raw_records, clean_records, out_path="outputs/validation_report.csv"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    raw_counts, raw_any = audit_records(raw_records, "raw")
    clean_counts, clean_any = audit_records(clean_records, "clean")
    rows = [{"stage": "raw", "field": f, "rule": r, "violations": c} for (f, r), c in sorted(raw_counts.items())]
    rows.append({"stage": "raw", "field": "ALL", "rule": "rows_with_any_violation", "violations": raw_any})
    rows.extend({"stage": "clean", "field": f, "rule": r, "violations": c} for (f, r), c in sorted(clean_counts.items()))
    rows.append({"stage": "clean", "field": "ALL", "rule": "rows_with_any_violation", "violations": clean_any})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        w.writeheader()
        w.writerows(rows)

def main():
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    clean_path = "data/clean/subscribers.csv"
    clean_df = pd.read_csv(clean_path, dtype=str, keep_default_na=False) if os.path.exists(clean_path) else None
    write_validation_report(raw_df.to_dict(orient="records"), clean_df.to_dict(orient="records") if clean_df is not None else [])
    print("Wrote outputs/validation_report.csv")

if __name__ == "__main__":
    main()
