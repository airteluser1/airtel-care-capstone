# SQLite ROUND rounds half away from zero, whereas pandas/Python round half to even
# (banker's rounding), so exact half-way values can differ by up to 0.01 across engines.
import os
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/care.db"
TOL = 0.01 + 1e-9


def connect_sqlite():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def compare_frames(df_sql, df_other, key_cols, num_cols):
    if len(df_sql) != len(df_other):
        return False
    a = df_sql.sort_values(key_cols).reset_index(drop=True)
    b = df_other.sort_values(key_cols).reset_index(drop=True)
    for col in key_cols:
        if list(a[col].astype(str)) != list(b[col].astype(str)):
            return False
    for col in num_cols:
        va = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
        vb = pd.to_numeric(b[col], errors="coerce").to_numpy(dtype=float)
        both_nan = np.isnan(va) & np.isnan(vb)
        close = np.isclose(va, vb, atol=TOL, rtol=0.0) | both_nan
        if not np.all(close):
            return False
    return True


def main():
    os.makedirs("outputs", exist_ok=True)
    con = connect_sqlite()

    subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    agents = pd.read_sql_query("SELECT * FROM agents", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    # Unpaged q01 count (31)
    q01_unpaged = pd.read_sql_query(
        """
        SELECT subscriber_id
        FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
        """,
        con,
    )
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(q01_unpaged)}\n")

    reconcile_rows = []
    timing_rows = []

    # q02
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    m = subscribers.merge(plans, on="plan_id", how="inner")
    pd_q02 = (
        m.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
    )
    pd_q02["churn_rate_pct"] = 100.0 * pd_q02["churn_sum"] / pd_q02["subscribers"]
    pd_q02 = pd_q02[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]
    reconcile_rows.append({
        "query": "q02",
        "engine": "pandas",
        "rows_sql": len(sql_q02),
        "rows_other": len(pd_q02),
        "match": compare_frames(sql_q02, pd_q02, ["plan_id"], ["subscribers", "avg_charges_inr", "churn_rate_pct"]),
    })

    # q03
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    m3 = plans.merge(subscribers, on="plan_id", how="left")
    pd_q03 = (
        m3.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
    )
    reconcile_rows.append({
        "query": "q03",
        "engine": "pandas",
        "rows_sql": len(sql_q03),
        "rows_other": len(pd_q03),
        "match": compare_frames(sql_q03, pd_q03, ["plan_id"], ["subscribers"]),
    })

    # q05
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    billing_list = tickets.loc[tickets["category"] == "billing", "subscriber_id"].unique().tolist()
    router_list = tickets.loc[tickets["category"] == "router", "subscriber_id"].unique().tolist()
    b_set, r_set = set(billing_list), set(router_list)
    pd_q05 = pd.DataFrame([{
        "n_union_all": len(billing_list) + len(router_list),
        "n_union": len(b_set | r_set),
        "n_intersect": len(b_set & r_set),
        "n_billing_only": len(b_set - r_set),
    }])
    reconcile_rows.append({
        "query": "q05",
        "engine": "pandas",
        "rows_sql": len(sql_q05),
        "rows_other": len(pd_q05),
        "match": compare_frames(sql_q05, pd_q05, [], ["n_union_all", "n_union", "n_intersect", "n_billing_only"]),
    })

    # q07 (SQLite, pandas, DuckDB + timings)
    t0 = time.perf_counter()
    sql_q07 = pd.read_sql_query(
        """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
            FROM subscribers
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
        """,
        con,
    )
    timing_rows.append({"engine": "sqlite", "query": "q07", "seconds": time.perf_counter() - t0})

    t0 = time.perf_counter()
    s_sorted = subscribers.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    s_sorted["row_num"] = s_sorted.groupby("city").cumcount() + 1
    s_sorted["rnk"] = s_sorted.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s_sorted["dense_rnk"] = s_sorted.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s_sorted["city_avg_charges_inr"] = s_sorted.groupby("city")["monthly_charges_inr"].transform("mean")
    pd_q07 = s_sorted[s_sorted["row_num"] <= 3][
        ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]
    ].reset_index(drop=True)
    timing_rows.append({"engine": "pandas", "query": "q07", "seconds": time.perf_counter() - t0})

    t0 = time.perf_counter()
    ddb_q07 = duckdb.sql(
        """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
            FROM subscribers
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
        """
    ).df()
    timing_rows.append({"engine": "duckdb", "query": "q07", "seconds": time.perf_counter() - t0})

    reconcile_rows.append({
        "query": "q07",
        "engine": "pandas",
        "rows_sql": len(sql_q07),
        "rows_other": len(pd_q07),
        "match": compare_frames(sql_q07, pd_q07, ["city", "subscriber_id"], ["monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]),
    })
    reconcile_rows.append({
        "query": "q07",
        "engine": "duckdb",
        "rows_sql": len(sql_q07),
        "rows_other": len(ddb_q07),
        "match": compare_frames(sql_q07, ddb_q07, ["city", "subscriber_id"], ["monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]),
    })

    # q08 (SQLite, pandas, DuckDB + timings)
    t0 = time.perf_counter()
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")
    timing_rows.append({"engine": "sqlite", "query": "q08", "seconds": time.perf_counter() - t0})

    t0 = time.perf_counter()
    u_sorted = usage.sort_values(["subscriber_id", "month"]).copy()
    u_sorted["prev_gb"] = u_sorted.groupby("subscriber_id")["data_gb"].shift(1)
    u_sorted["roll_3m"] = u_sorted.groupby("subscriber_id")["data_gb"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    oct_df = u_sorted[u_sorted["month"] == "2026-10"].copy()
    oct_df["usage_change_pct"] = (100.0 * (oct_df["data_gb"] - oct_df["prev_gb"]) / oct_df["prev_gb"]).round(2)
    oct_df["usage_3m_avg_gb"] = oct_df["roll_3m"].round(2)
    pd_q08 = oct_df[["subscriber_id", "data_gb", "prev_gb", "usage_change_pct", "usage_3m_avg_gb"]].rename(
        columns={"data_gb": "usage_oct_gb", "prev_gb": "usage_sep_gb"}
    )
    timing_rows.append({"engine": "pandas", "query": "q08", "seconds": time.perf_counter() - t0})

    t0 = time.perf_counter()
    _ = duckdb.sql(
        """
        WITH ordered_usage AS (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_data_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS rolling_3m_avg
            FROM usage
        )
        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            prev_data_gb AS usage_sep_gb,
            ROUND(100.0 * (data_gb - prev_data_gb) / NULLIF(prev_data_gb, 0), 2) AS usage_change_pct,
            ROUND(rolling_3m_avg, 2) AS usage_3m_avg_gb
        FROM ordered_usage
        WHERE month = '2026-10'
        ORDER BY subscriber_id ASC
        """
    ).df()
    timing_rows.append({"engine": "duckdb", "query": "q08", "seconds": time.perf_counter() - t0})

    reconcile_rows.append({
        "query": "q08",
        "engine": "pandas",
        "rows_sql": len(sql_q08),
        "rows_other": len(pd_q08),
        "match": compare_frames(sql_q08, pd_q08, ["subscriber_id"], ["usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]),
    })

    rec_df = pd.DataFrame(reconcile_rows)
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    eng_df = pd.DataFrame(timing_rows)
    eng_df.to_csv("outputs/engine_comparison.csv", index=False)

    con.close()
    print(rec_df.to_string(index=False))
    print(eng_df.to_string(index=False))


if __name__ == "__main__":
    main()