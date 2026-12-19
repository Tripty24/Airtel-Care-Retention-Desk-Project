from collections import Counter

import pandas as pd

# the rulebook, copied from your brief
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = ["", "NA", "null", "None"]


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    problems = []
    for field, rules in schema.items():
        value = record.get(field)

        if value is None or value in MISSING:
            if rules["required"]:
                problems.append((field, "required"))
            continue

        if rules["type"] == "int":
            value = safe_int(value)
        elif rules["type"] == "float":
            value = safe_float(value)

        if value is None:
            problems.append((field, "type"))
            continue

        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def summarise(records, stage):
    counts = Counter()
    bad_rows = 0
    for record in records:
        problems = validate_record(record, SCHEMA)
        counts.update(problems)
        if problems:
            bad_rows += 1

    rows = [(stage, field, rule, n) for (field, rule), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


if __name__ == "__main__":
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    for row in summarise(raw.to_dict("records"), "raw"):
        print(row)