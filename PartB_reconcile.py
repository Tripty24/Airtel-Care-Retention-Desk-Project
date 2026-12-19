# SQL rounds a half away from zero, while pandas rounds it to the even digit,
# so the two engines can differ by 0.01 on an exact half.
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")

plans = pd.read_sql_query("SELECT * FROM plans", con)
subs = pd.read_sql_query("SELECT * FROM subscribers", con)
tickets = pd.read_sql_query("SELECT * FROM tickets", con)
usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

parts = re.split(r"^-- name: (\w+)\s*$", open("queries.sql", encoding="utf-8").read(), flags=re.M)
queries = {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def pandas_q02():
    df = subs.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", "mean"))
    df["churn_rate_pct"] *= 100
    return df


def pandas_q03():
    counts = subs.groupby("plan_id").size().rename("subscribers").reset_index()
    df = plans[["plan_id", "plan_name"]].merge(counts, on="plan_id", how="left")
    df["subscribers"] = df["subscribers"].fillna(0).astype(int)
    return df.sort_values("plan_id")


def pandas_q05():
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router),
                          "n_union": len(billing | router),
                          "n_intersect": len(billing & router),
                          "n_billing_only": len(billing - router)}])


def pandas_q07():
    df = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                          ascending=[True, False, True]).copy()
    charges = df.groupby("city")["monthly_charges_inr"]
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = charges.rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = charges.rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = charges.transform("mean")
    columns = ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
               "dense_rnk", "city_avg_charges_inr"]
    return df.loc[df["row_num"] <= 3, columns]


def pandas_q08():
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    data = df.groupby("subscriber_id")["data_gb"]
    df["usage_sep_gb"] = data.shift(1)
    df["usage_3m_avg_gb"] = data.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df["usage_change_pct"] = 100 * (df["data_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]
    df = df[df["month"] == df["month"].max()].rename(columns={"data_gb": "usage_oct_gb"})
    columns = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
    return df[columns].round({"usage_change_pct": 2, "usage_3m_avg_gb": 2})


def same(a, b):
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if pd.api.types.is_numeric_dtype(a[col]):
            if not np.isclose(x, y, atol=0.01 + 1e-9, rtol=0).all():
                return False
        elif not (x == y).all():
            return False
    return True


# 1. compare the answers
checks = [("q02_plan_summary", "pandas", pandas_q02),
          ("q03_plan_leftjoin", "pandas", pandas_q03),
          ("q05_set_operations", "pandas", pandas_q05),
          ("q07_top_per_city", "pandas", pandas_q07),
          ("q08_usage_trend", "pandas", pandas_q08),
          ("q07_top_per_city", "duckdb",
           lambda: duckdb.sql(queries["q07_top_per_city"].replace("subscribers", "subs")).df())]

rows = []
for name, engine, run in checks:
    sql_result = pd.read_sql_query(queries[name], con)
    other = run()
    rows.append((name.split("_")[0], engine, len(sql_result), len(other),
                 str(same(sql_result, other)).lower()))
report = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
report.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
print(report.to_string(index=False))

# 2. q01 without LIMIT / OFFSET
unpaged = queries["q01_filter"].split("LIMIT")[0]
count = len(pd.read_sql_query(unpaged, con))
with open("outputs/q01_unpaged_rows.txt", "w") as f:
    f.write(f"{count}\n")
print("q01 unpaged rows:", count)

# 3. time each engine
q07, q08 = queries["q07_top_per_city"], queries["q08_usage_trend"]
runs = [("sqlite", "q07", lambda: pd.read_sql_query(q07, con)),
        ("sqlite", "q08", lambda: pd.read_sql_query(q08, con)),
        ("pandas", "q07", pandas_q07),
        ("pandas", "q08", pandas_q08),
        ("duckdb", "q07", lambda: duckdb.sql(q07.replace("subscribers", "subs")).df()),
        ("duckdb", "q08", lambda: duckdb.sql(q08.replace("monthly_usage", "usage")).df())]

timings = []
for engine, name, run in runs:
    start = time.perf_counter()
    run()
    timings.append((engine, name, round(time.perf_counter() - start, 4)))
pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv(
    "outputs/engine_comparison.csv", index=False)

# 4. the feature table for Part D
shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
con.close()