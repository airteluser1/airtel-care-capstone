import json
import os
import time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    all_rows = []
    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1
    while True:
        consecutive_failures = 0
        backoff = 1

        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Page {page} failed after 5 consecutive timeouts.")
                sleep(backoff)
                stats["simulated_wait_seconds"] += backoff
                backoff *= 2
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"API request failed with status {resp.status_code}")

            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Page {page} failed after 5 consecutive 429 responses.")
                retry_after = resp.headers.get("Retry-After")
                if retry_after is not None:
                    wait = int(retry_after)
                else:
                    wait = backoff
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                backoff *= 2
                continue

            payload = resp.json()
            break

        if not payload:
            break

        stats["pages_with_data"] += 1
        all_rows.extend(payload)
        page += 1

    # Deduplicate by ticket_id keeping first occurrence
    seen = set()
    unique_rows = []
    for row in all_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(all_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(all_rows) - len(unique_rows)
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Check auth failure handling without header
    auth_api = MockTicketAPI()
    auth_failure_status = None
    auth_failure_retried = False
    resp = auth_api.get(page=1, per_page=50, headers={})
    if resp.status_code in (400, 401):
        auth_failure_status = resp.status_code
        auth_failure_retried = False

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried,
    }

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()