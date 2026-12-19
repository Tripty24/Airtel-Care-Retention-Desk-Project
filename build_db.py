import os
import sqlite3

import pandas as pd

DB = "data/care.db"
TABLES = ["plans", "agents", "subscribers", "tickets", "monthly_usage"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")  # foreign keys are off by default
    return con


def load_data(con):
    subscribers = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    # leave out the bookkeeping columns
    subscribers = subscribers.loc[:, :"churned"]
    subscribers["autopay"] = subscribers["autopay"].map({"Yes": 1, "No": 0})

    data = {
        "plans": pd.read_csv("data/plans.csv"),
        "agents": pd.read_csv("data/agents.csv"),
        "subscribers": subscribers,
        "tickets": pd.read_csv("data/clean/tickets.csv"),
        "monthly_usage": pd.read_csv("data/clean/monthly_usage.csv"),
    }
    for table in TABLES:  # parents first, then children
        data[table].to_sql(table, con, if_exists="append", index=False)
    con.commit()


def insert(con, table, row):
    columns = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    con.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(row.values()))


def test_constraints(con):
    # a correct new customer; each test breaks one thing
    good = {"subscriber_id": "T0001", "name": "Test User", "phone": "0000000000",
            "city": "Delhi", "plan_id": "P01", "contract": "one-year",
            "tenure_months": 1, "monthly_charges_inr": 299, "autopay": 1,
            "retention_offer_declined": 0, "churned": 0}
    used_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    ticket = {"ticket_id": "TEST1", "subscriber_id": "S9999", "created_at": "2026-01-01",
              "category": "billing", "channel": "app", "priority": "Low",
              "city": "Delhi", "agent_id": "A01", "text": "test"}

    tests = [
        ("fk_unknown_plan", "subscribers", {**good, "plan_id": "P99"}),
        ("pk_duplicate", "subscribers", {**good, "subscriber_id": "S0001"}),
        ("unique_phone", "subscribers", {**good, "phone": used_phone}),
        ("not_null_name", "subscribers", {**good, "name": None}),
        ("fk_unknown_subscriber", "tickets", ticket),
    ]
    results = []
    for name, table, row in tests:
        try:
            insert(con, table, row)
            results.append((name, "false", "no error"))
        except sqlite3.IntegrityError as error:
            results.append((name, "true", str(error)))
        con.rollback()  # undo the test

    insert(con, "subscribers", good)
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'T0001'"
    ).fetchone()
    results.append(("defaults", "false", f"country={country};support_calls_30d={calls}"))
    con.rollback()
    return pd.DataFrame(results, columns=["test", "raised", "message"])


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)  # start fresh on every run

    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    load_data(con)

    tests = test_constraints(con)
    tests.to_csv("outputs/constraint_tests.csv", index=False)

    counts = [(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in TABLES]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    con.close()

    print(counts)
    print(tests.to_string(index=False))