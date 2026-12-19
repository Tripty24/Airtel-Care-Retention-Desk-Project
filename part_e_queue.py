import json

import pandas as pd

QUEUE_SIZE = 25
URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}

extraction = pd.read_csv("outputs/extraction_results.csv")
accepted = extraction[extraction["status"] == "accepted"]

tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
scores = pd.read_csv("outputs/churn_scores.csv")
features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

df = (accepted.merge(tickets, on="ticket_id")
      .merge(scores, on="subscriber_id")
      .merge(features, on="subscriber_id"))
df["urgency_rank"] = df["urgency"].map(URGENCY_RANK)
df["band_rank"] = df["risk_band"].map(BAND_RANK)

# sort on the whole key, so no ties are left
urgency_only = df.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
risk_aware = df.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)


def churn_rate(queue):
    people = queue.drop_duplicates("subscriber_id")
    return people["churned"].mean(), len(people)


base = features["churned"].mean()
urgency_rate, urgency_people = churn_rate(urgency_only)
risk_rate, risk_people = churn_rate(risk_aware)

evaluation = {
    "base_churn_rate": round(float(base), 4),
    "urgency_only_distinct_subscribers": urgency_people,
    "urgency_only_churn_rate": round(float(urgency_rate), 4),
    "risk_aware_distinct_subscribers": risk_people,
    "risk_aware_churn_rate": round(float(risk_rate), 4),
    "risk_aware_lift": round(float(risk_rate / base), 2),
    "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
}
with open("outputs/queue_evaluation.json", "w") as f:
    json.dump(evaluation, f, indent=2)

columns = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
risk_aware[columns].to_csv("outputs/priority_queue.csv", index=False)

print(evaluation)
print(risk_aware[columns].head(3).to_string(index=False))