import csv
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def main():
    os.makedirs("outputs", exist_ok=True)

    tickets = pd.read_csv("data/clean/tickets.csv")
    agents = pd.read_csv("data/agents.csv")

    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    vals = closed["resolution_hours"].to_numpy(dtype=float)
    n = len(vals)

    # 1. Descriptives & outliers
    mean_v = float(np.mean(vals))
    median_v = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_pop = float(np.std(vals, ddof=0))
    skew_v = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    desc_rows = [
        {"metric": "n", "value": n},
        {"metric": "mean", "value": round(mean_v, 2)},
        {"metric": "median", "value": round(median_v, 2)},
        {"metric": "std_sample", "value": round(std_sample, 2)},
        {"metric": "std_population", "value": round(std_pop, 2)},
        {"metric": "skew", "value": round(skew_v, 2)},
        {"metric": "q1", "value": round(q1, 2)},
        {"metric": "q3", "value": round(q3, 2)},
    ]
    pd.DataFrame(desc_rows).to_csv("outputs/descriptives.csv", index=False)

    z_scores = np.abs((vals - mean_v) / std_pop)
    outlier_rows = [
        {"method": "iqr", "parameter": 1.0, "count": int((vals > q3 + 1.0 * iqr).sum())},
        {"method": "iqr", "parameter": 1.5, "count": int((vals > q3 + 1.5 * iqr).sum())},
        {"method": "iqr", "parameter": 3.0, "count": int((vals > q3 + 3.0 * iqr).sum())},
        {"method": "z_score", "parameter": 3, "count": int((z_scores > 3.0).sum())},
    ]
    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)

    # 2. Sampling & CLT
    pop_shares = closed["city"].value_counts(normalize=True)

    def tvd(sample_df):
        s_shares = sample_df["city"].value_counts(normalize=True)
        all_cities = set(pop_shares.index) | set(s_shares.index)
        return 0.5 * sum(abs(float(s_shares.get(c, 0.0)) - float(pop_shares.get(c, 0.0))) for c in all_cities)

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = [
        {
            "method": "srs",
            "n": len(srs),
            "mean_error": round(abs(float(srs["resolution_hours"].mean()) - mean_v), 4),
            "city_tvd": round(tvd(srs), 4),
        },
        {
            "method": "stratified",
            "n": len(stratified),
            "mean_error": round(abs(float(stratified["resolution_hours"].mean()) - mean_v), 4),
            "city_tvd": round(tvd(stratified), 4),
        },
        {
            "method": "convenience",
            "n": len(convenience),
            "mean_error": round(abs(float(convenience["resolution_hours"].mean()) - mean_v), 4),
            "city_tvd": round(tvd(convenience), 4),
        },
    ]
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    rng_clt = np.random.default_rng(42)
    sample_means = np.array([rng_clt.choice(vals, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_pop / np.sqrt(50))
    clt_obj = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_v, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_obj, f, indent=2)

    # 3. Hypothesis tests (alpha = 0.05)
    hyp_rows = []

    # T1: one-sample vs 24
    t1_stat = (mean_v - 24.0) / (std_sample / np.sqrt(n))
    t1_df = n - 1
    t1_p = float(2 * stats.t.sf(abs(t1_stat), df=t1_df))
    hyp_rows.append({
        "test_id": "T1",
        "description": "One-sample t-test of closed ticket resolution_hours vs 24h",
        "statistic": round(float(t1_stat), 4),
        "df": t1_df,
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < 0.05 else "fail_to_reject_H0",
    })

    # T2: weekday vs weekend
    dt = pd.to_datetime(closed["created_at"])
    wk = closed.loc[dt.dt.dayofweek < 5, "resolution_hours"].to_numpy(dtype=float)
    we = closed.loc[dt.dt.dayofweek >= 5, "resolution_hours"].to_numpy(dtype=float)
    n1, n2 = len(wk), len(we)
    s1, s2 = float(np.std(wk, ddof=1)), float(np.std(we, ddof=1))
    t2_stat = (float(np.mean(wk)) - float(np.mean(we))) / np.sqrt(s1**2 / n1 + s2**2 / n2)
    t2_df = n1 + n2 - 2
    t2_p = float(2 * stats.t.sf(abs(t2_stat), df=t2_df))
    hyp_rows.append({
        "test_id": "T2",
        "description": "Weekday vs weekend resolution_hours (Welch SE, n1+n2-2 df)",
        "statistic": round(float(t2_stat), 4),
        "df": t2_df,
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < 0.05 else "fail_to_reject_H0",
    })

    # T3: paired agents
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(diff)
    t3_stat = float(np.mean(diff)) / (float(np.std(diff, ddof=1)) / np.sqrt(n3))
    t3_df = n3 - 1
    t3_p = float(2 * stats.t.sf(abs(t3_stat), df=t3_df))
    hyp_rows.append({
        "test_id": "T3",
        "description": "Paired t-test of agent hours_before - hours_after",
        "statistic": round(float(t3_stat), 4),
        "df": t3_df,
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < 0.05 else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across 4 metro cities
    metro_closed = closed[closed["city"].isin(METRO_CITIES)]
    groups = [metro_closed.loc[metro_closed["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METRO_CITIES]
    f_stat, f_p = stats.f_oneway(*groups)
    hyp_rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA of resolution_hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(METRO_CITIES) - 1,
        "p_value": float(f_p),
        "decision": "reject_H0" if f_p < 0.05 else "fail_to_reject_H0",
    })

    # T5: chi-square city vs channel
    ct = pd.crosstab(metro_closed["city"], metro_closed["channel"])
    chi2_stat, chi2_p, chi2_dof, _ = stats.chi2_contingency(ct)
    hyp_rows.append({
        "test_id": "T5",
        "description": "Chi-square test of independence between metro city and channel",
        "statistic": round(float(chi2_stat), 4),
        "df": int(chi2_dof),
        "p_value": float(chi2_p),
        "decision": "reject_H0" if chi2_p < 0.05 else "fail_to_reject_H0",
    })

    pd.DataFrame(hyp_rows).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. Confidence intervals
    ci_rows = []
    for c in METRO_CITIES:
        g = metro_closed.loc[metro_closed["city"] == c, "resolution_hours"].to_numpy(dtype=float)
        nc = len(g)
        mc = float(np.mean(g))
        sc = float(np.std(g, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=nc - 1))
        margin = t_crit * sc / np.sqrt(nc)
        ci_rows.append({
            "city": c,
            "n": nc,
            "mean": round(mc, 2),
            "ci_low": round(mc - margin, 2),
            "ci_high": round(mc + margin, 2),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    # 5. Error rates simulation
    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = vals - mean_v + true_mean
        rng_sim = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(2000):
            draw = rng_sim.choice(shifted, size=sample_size, replace=True)
            s_mean = float(np.mean(draw))
            s_sd = float(np.std(draw, ddof=1))
            if s_sd > 0:
                t_val = abs((s_mean - 24.0) / (s_sd / np.sqrt(sample_size)))
                if t_val > t_crit:
                    rejections += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejections / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)

    print("Wrote Part C outputs.")


if __name__ == "__main__":
    main()