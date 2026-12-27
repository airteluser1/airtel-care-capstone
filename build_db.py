import csv
import os
import sqlite3
import pandas as pd

DB_PATH = "data/care.db"


def connect_db(path=DB_PATH):
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_database():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = connect_db(DB_PATH)
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    # 1. plans
    plans = load_csv_rows("data/plans.csv")
    con.executemany(
        "INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb) VALUES (?, ?, ?, ?, ?)",
        [(r["plan_id"], r["plan_name"], r["line"], float(r["monthly_price_inr"]), float(r["data_cap_gb"])) for r in plans],
    )

    # 2. subscribers (no *_imputed columns)
    subs = load_csv_rows("data/clean/subscribers.csv")
    con.executemany(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d, autopay,
            signup_date, cancellation_reason, retention_offer_declined, churned, country
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'India')
        """,
        [
            (
                r["subscriber_id"],
                r["name"],
                r["phone"],
                r["city"],
                r["plan_id"],
                r["contract"],
                int(r["tenure_months"]),
                float(r["monthly_charges_inr"]),
                int(r["support_calls_30d"]),
                1 if r["autopay"] == "Yes" else 0,
                r["signup_date"] if r["signup_date"] != "" else None,
                r["cancellation_reason"] if r["cancellation_reason"] != "" else None,
                int(r["retention_offer_declined"]),
                int(r["churned"]),
            )
            for r in subs
        ],
    )

    # 3. agents
    agents = load_csv_rows("data/agents.csv")
    con.executemany(
        "INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after) VALUES (?, ?, ?, ?, ?)",
        [(r["agent_id"], r["agent_name"], r["city"], float(r["hours_before"]), float(r["hours_after"])) for r in agents],
    )

    # 4. tickets
    tickets = load_csv_rows("data/clean/tickets.csv")
    con.executemany(
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["ticket_id"],
                r["subscriber_id"],
                r["created_at"],
                r["category"],
                r["channel"],
                r["priority"],
                r["city"],
                r["agent_id"],
                float(r["resolution_hours"]) if r["resolution_hours"] != "" else None,
                r["text"],
            )
            for r in tickets
        ],
    )

    # 5. monthly_usage
    usage = load_csv_rows("data/clean/monthly_usage.csv")
    con.executemany(
        "INSERT INTO monthly_usage (subscriber_id, month, data_gb) VALUES (?, ?, ?)",
        [(r["subscriber_id"], r["month"], float(r["data_gb"])) for r in usage],
    )
    con.commit()

    # Write outputs/db_counts.csv
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    count_rows = []
    for t in tables:
        cnt = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        count_rows.append({"table": t, "rows": cnt})
    pd.DataFrame(count_rows).to_csv("outputs/db_counts.csv", index=False)

    # Constraint tests (rolled back)
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    test_results = []

    def run_fail_test(name, sql, params):
        try:
            con.execute("SAVEPOINT sp_test")
            con.execute(sql, params)
            con.execute("ROLLBACK TO SAVEPOINT sp_test")
            con.execute("RELEASE SAVEPOINT sp_test")
            test_results.append({"test": name, "raised": False, "message": "did not raise"})
        except sqlite3.IntegrityError as e:
            con.execute("ROLLBACK TO SAVEPOINT sp_test")
            con.execute("RELEASE SAVEPOINT sp_test")
            test_results.append({"test": name, "raised": True, "message": str(e)})

    run_fail_test(
        "fk_unknown_plan",
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("S9990", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 500.0, 0, 0, 0, 0),
    )
    run_fail_test(
        "pk_duplicate",
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 12, 500.0, 0, 0, 0, 0),
    )
    run_fail_test(
        "unique_phone",
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("S9991", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 12, 500.0, 0, 0, 0, 0),
    )
    run_fail_test(
        "not_null_name",
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("S9992", None, "9000000003", "Delhi", "P01", "month-to-month", 12, 500.0, 0, 0, 0, 0),
    )
    run_fail_test(
        "fk_unknown_subscriber",
        "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text) VALUES (?,?,?,?,?,?,?,?,?,?)",
        ("T9999", "S9999", "2026-09-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 5.0, "test"),
    )

    # Defaults test (rolled back)
    con.execute("SAVEPOINT sp_defaults")
    con.execute(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("S9993", "Default User", "9000000004", "Delhi", "P01", "month-to-month", 12, 500.0, 0, 0, 0),
    )
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9993'"
    ).fetchone()
    con.execute("ROLLBACK TO SAVEPOINT sp_defaults")
    con.execute("RELEASE SAVEPOINT sp_defaults")
    test_results.append({
        "test": "defaults",
        "raised": False,
        "message": f"country={country};support_calls_30d={calls}",
    })

    pd.DataFrame(test_results).to_csv("outputs/constraint_tests.csv", index=False)
    con.close()

    print(pd.DataFrame(count_rows).to_string(index=False))
    print(pd.DataFrame(test_results).to_string(index=False))


if __name__ == "__main__":
    build_database()