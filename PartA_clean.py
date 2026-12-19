import os

import pandas as pd
from schema_check import summarise
import hashlib
import json
import random

from mock_api import MockTicketAPI
from PartA_Ingest import fetch_all

MISSING = ["", "NA", "null", "None"]


def is_missing(column):
    return column.str.strip().isin(MISSING)


def audit(raw, plans):
    # turn text into numbers; anything unreadable becomes empty
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")

    good = tenure.between(1, 72) & (charges > 0)
    no_exact = raw.drop_duplicates()
    dates = pd.to_datetime(raw["signup_date"], errors="coerce")
    plan = raw["plan_id"].str.strip()

    checks = {
        "rows": len(raw),
        "exact_duplicate_rows": raw.duplicated().sum(),
        "key_duplicate_rows_after_exact": no_exact["subscriber_id"].duplicated().sum(),
        "missing_tenure_months": is_missing(raw["tenure_months"]).sum(),
        "missing_monthly_charges_inr": is_missing(raw["monthly_charges_inr"]).sum(),
        "missing_support_calls_30d": is_missing(raw["support_calls_30d"]).sum(),
        "missing_plan_id": is_missing(raw["plan_id"]).sum(),
        "contract_distinct_raw": raw["contract"].nunique(),
        "city_distinct_raw": raw["city"].nunique(),
        "tenure_out_of_range": (tenure.notna() & ~tenure.between(1, 72)).sum(),
        "monthly_charges_not_positive": (charges <= 0).sum(),
        "billing_total_mismatch": (good & (total != tenure * charges)).sum(),
        "unparseable_signup_date": dates.isna().sum(),
        "unknown_plan_id": (~is_missing(plan) & ~plan.isin(plans["plan_id"])).sum(),
    }
    return pd.DataFrame(checks.items(), columns=["check", "value"])

def standardise(raw):
    df = raw.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
        if col != "cancellation_reason":
            df.loc[df[col].isin(MISSING), col] = None

    df["name"] = df["name"].str.title()
    df["city"] = df["city"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-")
                      .replace("mnth-to-month", "month-to-month"))
    return df


def clean_subscribers(raw, plans):
    log = {}
    df = standardise(raw)

    # 1. remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_dropped"] = before - len(df)

    before = len(df)
    df = df.sort_values("last_updated", kind="stable")
    df = df.drop_duplicates("subscriber_id", keep="last")
    log["stale_key_duplicates_dropped"] = before - len(df)

    # 2. reject rows without a valid plan
    valid = df["plan_id"].isin(plans["plan_id"])
    rejected = [("subscriber", row.subscriber_id,
                 "missing_plan_id" if pd.isna(row.plan_id) else "unknown_plan_id")
                for row in df[~valid].itertuples()]
    log["rejected_subscribers"] = len(rejected)
    df = df[valid].copy()

    # 3. text to numbers; impossible values become missing
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d",
                "total_billed_inr", "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = float("nan")
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = float("nan")

    # 4. remember what was missing, then fill it
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()
        log["imputed_" + col] = int(df[col].isna().sum())
    for col in ["tenure_months", "support_calls_30d"]:
        df[col] = df[col].fillna(df[col].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)

    # 5. dates
    dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")

    # 6. flag wrong totals, but do not change them
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    real = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = real & (df["total_billed_inr"] != expected)
    log["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())
    log["signup_date_invalid_flagged"] = int(df["signup_date_invalid"].sum())

    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)

    columns = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
               "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
               "cancellation_reason", "retention_offer_declined", "churned",
               "tenure_months_imputed", "monthly_charges_inr_imputed",
               "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
    df = df.sort_values("subscriber_id").reset_index(drop=True)[columns]
    log["subscribers_out"] = len(df)
    return df, rejected, log

def clean_tickets_and_usage(ids):
    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(rows)
    usage = pd.read_csv("data/monthly_usage.csv")

    known_t = tickets["subscriber_id"].isin(ids)
    known_u = usage["subscriber_id"].isin(ids)

    rejected = [("ticket", t, "orphan_subscriber") for t in tickets.loc[~known_t, "ticket_id"]]
    rejected += [("monthly_usage", f"{u.subscriber_id}|{u.month}", "orphan_subscriber")
                 for u in usage[~known_u].itertuples()]

    tickets = tickets[known_t].sort_values("ticket_id")
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return tickets, usage[known_u], rejected


def run_cleaning(raw, plans):
    subscribers, rejected, log = clean_subscribers(raw, plans)
    tickets, usage, more_rejected = clean_tickets_and_usage(subscribers["subscriber_id"])

    subscribers.to_csv("data/clean/subscribers.csv", index=False)
    tickets.to_csv("data/clean/tickets.csv", index=False)
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    rejected += more_rejected
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False)

    log["tickets_out"] = len(tickets)
    log["usage_rows_out"] = len(usage)
    log["rejected_tickets"] = sum(r[0] == "ticket" for r in rejected)
    log["rejected_usage_rows"] = sum(r[0] == "monthly_usage" for r in rejected)
    return log


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def imputation_experiment(subscribers):
    known = subscribers[~subscribers["monthly_charges_inr_imputed"]].reset_index(drop=True)
    truth = known["monthly_charges_inr"]

    # hide 200 real charges, then try to guess them
    hidden = random.Random(7).sample(range(len(known)), 200)
    visible = truth.copy()
    visible[hidden] = float("nan")

    guesses = {
        "global_mean": visible.fillna(visible.mean()),
        "global_median": visible.fillna(visible.median()),
        "plan_median": visible.fillna(visible.groupby(known["plan_id"]).transform("median")),
    }
    results = [(name, round((filled[hidden] - truth[hidden]).abs().mean(), 2))
               for name, filled in guesses.items()]
    return pd.DataFrame(results, columns=["strategy", "mae_inr"])


if __name__ == "__main__":
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv")
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    audit(raw, plans).to_csv("outputs/audit_report.csv", index=False)

    # run the cleaning twice to prove it gives the same result
    run_cleaning(raw, plans)
    first = file_hash("data/clean/subscribers.csv")
    log = run_cleaning(raw, plans)
    log["sha256_run1"] = first
    log["sha256_run2"] = file_hash("data/clean/subscribers.csv")

    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    clean = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    report = (summarise(raw.to_dict("records"), "raw")
              + summarise(clean.to_dict("records"), "clean"))
    pd.DataFrame(report, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    print(json.dumps(log, indent=2))

    result = imputation_experiment(pd.read_csv("data/clean/subscribers.csv"))
    result.to_csv("outputs/imputation_experiment.csv", index=False)
    print(result.to_string(index=False))