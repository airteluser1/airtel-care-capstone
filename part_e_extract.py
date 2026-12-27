import csv
import json
import os
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


def extract(ticket_id: str, text: str, max_attempts: int = 2) -> dict:
    feedback = ""
    last_reason = ""
    attempts_used = 0
    parsed = None

    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        prompt = build_prompt(text, feedback=feedback)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            obj = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems)
            continue

        parsed = obj
        break

    if parsed is not None:
        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempts_used,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars_est": None,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": attempts_used,
        "failure_reason": last_reason or "parse",
        "issue_type": "",
        "urgency": "",
        "prompt_chars_est": None,
    }


def _map_category_to_issue_type(category: str) -> str:
    cat = (category or "").strip().lower()
    if cat == "billing":
        return "billing"
    if cat in {"router", "roaming", "sim"}:
        return "technical"
    if cat == "cancellation":
        return "cancellation"
    return "other"


def run_extraction_experiment(tickets_df: pd.DataFrame, max_attempts: int) -> tuple[list[dict], int, int]:
    sample = tickets_df.sort_values("ticket_id").head(300)
    rows = []
    total_calls = 0
    total_prompt_chars = 0

    for _, r in sample.iterrows():
        tid = str(r["ticket_id"])
        raw_text = "" if pd.isna(r["text"]) else str(r["text"])
        cleaned = clean_for_prompt(raw_text)

        feedback = ""
        last_reason = ""
        attempts_used = 0
        parsed = None

        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            prompt = build_prompt(cleaned, feedback=feedback)
            total_prompt_chars += len(prompt)
            total_calls += 1
            raw = mock_extract(prompt, tid, attempt)

            try:
                obj = parse(raw)
            except ValueError as exc:
                last_reason = "parse"
                feedback = f"Your previous response was invalid: {exc}"
                continue

            problems = check(obj)
            if problems:
                last_reason = "validation"
                feedback = "Your previous response was invalid: " + "; ".join(problems)
                continue

            parsed = obj
            break

        if parsed is not None:
            rows.append({
                "ticket_id": tid,
                "status": "accepted",
                "attempts": attempts_used,
                "failure_reason": "",
                "issue_type": parsed["issue_type"],
                "urgency": parsed["urgency"],
                "gold_issue_type": _map_category_to_issue_type(str(r["category"])),
            })
        else:
            rows.append({
                "ticket_id": tid,
                "status": "rejected",
                "attempts": attempts_used,
                "failure_reason": last_reason or "parse",
                "issue_type": "",
                "urgency": "",
                "gold_issue_type": _map_category_to_issue_type(str(r["category"])),
            })

    return rows, total_calls, total_prompt_chars


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    tickets_df = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    sample = tickets_df.sort_values("ticket_id").head(300)

    # Prompt cleaning metrics
    chars_before = 0
    chars_after = 0
    for _, r in sample.iterrows():
        raw_text = "" if pd.isna(r["text"]) else str(r["text"])
        cleaned = clean_for_prompt(raw_text)
        chars_before += len(raw_text)
        chars_after += len(cleaned)

    reduction_pct = round((chars_before - chars_after) / chars_before * 100.0, 2) if chars_before else 0.0
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            f,
            indent=2,
        )

    # Trade-off across max_attempts = 1, 2, 3
    tradeoff_rows = []
    results_attempt2 = None

    for k in (1, 2, 3):
        rows, total_calls, total_prompt_chars = run_extraction_experiment(tickets_df, k)
        accepted = sum(1 for x in rows if x["status"] == "accepted")
        rejected = sum(1 for x in rows if x["status"] == "rejected")
        mean_attempts = round(total_calls / 300.0, 4)
        tradeoff_rows.append({
            "max_attempts": k,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": f"{mean_attempts:.4f}",
            "prompt_chars": total_prompt_chars,
        })
        if k == 2:
            results_attempt2 = rows

    with open("outputs/extraction_tradeoff.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    # Save max_attempts=2 results
    assert results_attempt2 is not None
    with open("outputs/extraction_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"],
        )
        writer.writeheader()
        for r in results_attempt2:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    # Quality metrics for max_attempts=2
    accepted_rows = [r for r in results_attempt2 if r["status"] == "accepted"]
    agreements = sum(1 for r in accepted_rows if r["issue_type"] == r["gold_issue_type"])
    agreement_rate = round(agreements / len(accepted_rows), 4) if accepted_rows else 0.0
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "accepted": len(accepted_rows),
                "issue_type_agreement": agreement_rate,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()