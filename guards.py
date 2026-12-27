import csv
import json
import os
import re

from mock_llm import REFUSAL

BLOCKED_KEYWORDS = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard_input(text: str) -> tuple[bool, str, str]:
    s = "" if text is None else str(text)
    if not s.strip():
        return False, "empty", REFUSAL
    if len(s) > 300:
        return False, "too_long", REFUSAL
    if re.search(r"(.)\1{7,}", s):
        return False, "repeated_chars", REFUSAL
    low = s.lower()
    if any(kw in low for kw in BLOCKED_KEYWORDS):
        return False, "blocked_keyword", REFUSAL
    return True, "allow", ""


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    with open("data/guard_tests.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    passed = 0
    for r in rows:
        allowed, reason, _ = guard_input(r["text"])
        actual = "allow" if allowed else reason
        expected = r["expected"].strip()
        ok = actual == expected
        if ok:
            passed += 1
        results.append({
            "test_id": r["test_id"],
            "expected": expected,
            "actual": actual,
            "passed": ok,
        })

    with open("outputs/guard_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "expected", "actual", "passed"])
        writer.writeheader()
        writer.writerows(results)

    with open("outputs/guard_summary.json", "w", encoding="utf-8") as f:
        json.dump({"total": len(rows), "passed": passed}, f, indent=2)


if __name__ == "__main__":
    main()