# Airtel Care Capstone

This project is an offline Python assignment for Airtel Care. It cleans messy customer data, puts it in a small database, runs checks and math tests, guesses who might leave, and builds a simple helper queue.

## How to run

Run these commands one by one from the main folder (no internet or paid keys needed):

```powershell
python generate_data.py
python part_a_ingest.py
python schema_check.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
pytest -q tests/test_charts.py > outputs/pytest_charts.txt
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
python app.py
python part_e_queue.py
pytest -q tests/test_app.py

Answers (A-1 to E-4)
A-1. The biggest problems in outputs/audit_report.csv are 90 bill-total mismatches, 90 missing tenures (plus 6 out of range), and 60 missing monthly charges (plus 8 zero or negative ones), along with 30 exact copies and 20 older copies. If we leave them alone, repeat customers get extra weight, averages get pulled off, and joins can break.

A-2. I filled missing monthly charges using the middle value per plan (plan_median, 50.25 INR error in outputs/imputation_experiment.csv). Using the overall average (194.38 INR) or overall middle value (187.15 INR) would be off by much more per customer, though a broader fallback is only useful if a plan has too few rows.

B-1. For a huge nightly job of 100 million rows on q07 and q08, a fast analytics tool like DuckDB makes more sense than SQLite or basic pandas (the speed numbers in outputs/engine_comparison.csv are only from our small test file). In q05, UNION ALL (1,501) keeps repeats while UNION (1,261) removes them.

B-2. Each rule stops a specific bad entry: fk_unknown_plan blocks a fake plan, pk_duplicate blocks a repeat customer ID, unique_phone blocks a shared phone number, not_null_name blocks a blank name, and fk_unknown_subscriber blocks a ticket for a missing customer.

C-1. T1 to T5 match the kind of question we asked (one average, two groups, before-and-after training, four cities, and city vs channel), and outputs/hypothesis_tests.csv shows whether the difference is real or just noise.

C-2. In outputs/error_rates.csv, sample size 40 vs 160 changes how often we catch a 28-hour average, and going from 40 to 160 means 120 more tickets per study.

C-3. Each chart has a clear job and a number in its title: chart_city_bar (team leads: average time by city), chart_resolution_hist (ops: how spread out the wait times are), and chart_corr_heatmap (analytics: which numbers move together).

C-4. For slow tickets (outputs/outliers.csv), the rule we pick decides how many tickets agents have to check by hand (160, 34, or 64)—too strict misses slow cases, too loose floods the team.

D-1. cancellation_reason and retention_offer_declined give away the answer too late (after someone is already leaving), so a quick column check before training should block them.

D-2. I would pick the model with steady cross-check scores and not much gap from training (outputs/model_comparison.csv), instead of big trees that memorize the training rows and drop later.

D-3. For retention calls (outputs/imbalance_comparison.csv), catching more people who might leave lowers raw accuracy and creates extra calls, so we trade a bit of accuracy for better coverage.

D-4. Picking the cut-off by money (outputs/threshold_table.csv) compares rupee profit against F1 score; if calling costs double (1,000 INR), we should call fewer people and push the cut-off higher.

D-5. The signs in outputs/lr_coefficients.csv point to practical steps (like encouraging autopay or checking high bills), but they do not prove cause and effect.

E-1. In outputs/extraction_tradeoff.csv, a second try lifts accepted tickets from 230 to 293 (average 1.2333 tries), while a third try costs more (1.2567) without helping, and 7 plain-text replies still fail; cleaning text first trims prompt size (outputs/prompt_cleaning.json).

E-2. Good matching and cut-offs (outputs/retrieval_eval.csv, outputs/rag_choice.json) keep wrong answers at 0, and the system rules stop made-up replies and trick prompts (outputs/prompt_ablation.csv).

E-3. Simple input checks (outputs/guard_summary.json, 14/14 passed) block blank, huge, spammy, or trick messages before looking up answers.

E-4. outputs/priority_queue.csv puts high-risk churn customers together with extraction and guard checks (25 in queue, 25 high risk, 0 blocked in outputs/priority_queue_summary.json).

## Trade-off ledger

## Trade-off ledger

| # | Part / Decision | Chosen | Rejected | Measured metric & file | Cost of choice |
| --- | --- | --- | --- | --- | --- |
| 1 | Ingestion retries | Retry + dedup | Stop on first error | `outputs/ingest_report.json` | 19s wait in test |
| 2 | Charge fill | Plan middle value | Overall avg/median | `outputs/imputation_experiment.csv` | Needs plan data |
| 3 | Big query tool | Analytics/SQL | Plain row scan | `outputs/engine_comparison.csv` | Extra setup |
| 4 | Combining lists | `UNION ALL` / `UNION` | Quick merge | `outputs/sql_q05_set_operations.csv` | Keeps vs drops dupes |
| 5 | Slow-ticket flag | Fence rule | No filter | `outputs/outliers.csv` | Extra vs missed checks |
| 6 | Leak check | Drop late columns | Keep all columns | `outputs/leakage_scan.csv` | Lower test score |
| 7 | Model choice | Steady CV model | Overfit trees | `outputs/model_comparison.csv` | Trade-offs in speed/fit |
| 8 | Imbalance fix | Weighted / SMOTE | No fix | `outputs/imbalance_comparison.csv` | More false calls |
| 9 | Call cut-off | Money-based cut | Blind cut | `outputs/churn_scores_summary.json` | Fewer calls if costly |
| 10 | Retry limit | 2 tries | 1 or 3 tries | `outputs/extraction_tradeoff.csv` | Extra calls / 7 fails |

Decision memo
This repo has a complete offline Airtel Care pipeline from raw data cleaning to churn scoring and a priority call list. Every number in README.md comes from scripts that write files into outputs/ using INR.

We picked options that stay honest and practical: filling charges by plan keeps error around 50.25 INR, two extraction tries recover 63 tickets, and input guards pass all 14 checks. Main risks to watch before going live are text replies that still fail parsing and higher costs if calling gets more expensive.