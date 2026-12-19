import json

import numpy as np
import pandas as pd

tickets = pd.read_csv("data/clean/tickets.csv")
closed = tickets.dropna(subset=["resolution_hours"])
hours = closed["resolution_hours"]

# 1. describe the resolution hours
q1, q3 = hours.quantile([0.25, 0.75])
stats = {
    "n": len(hours),
    "mean": hours.mean(),
    "median": hours.median(),
    "std_sample": hours.std(ddof=1),
    "std_population": hours.std(ddof=0),
    "skew": hours.skew(),
    "q1": q1,
    "q3": q3,
}
rounded = [(name, round(float(value), 2)) for name, value in stats.items()]
pd.DataFrame(rounded, columns=["metric", "value"]).to_csv(
    "outputs/descriptives.csv", index=False)

# 2. count unusually slow tickets
iqr = q3 - q1
outliers = [("iqr", k, int((hours > q3 + k * iqr).sum())) for k in [1.0, 1.5, 3.0]]
z = (hours - hours.mean()) / hours.std(ddof=0)
outliers.append(("zscore", 3.0, int((z.abs() > 3).sum())))
pd.DataFrame(outliers, columns=["method", "parameter", "count"]).to_csv(
    "outputs/outliers.csv", index=False)

# 3. three ways of sampling
samples = {
    "srs": closed.sample(400, random_state=7),
    "stratified": closed.groupby("city", group_keys=False).sample(
        frac=400 / len(closed), random_state=7),
    "convenience": closed.sort_values(["city", "ticket_id"]).head(400),
}
city_share = closed["city"].value_counts(normalize=True)
rows = []
for method, sample in samples.items():
    mean_error = abs(sample["resolution_hours"].mean() - hours.mean())
    share = sample["city"].value_counts(normalize=True)
    tvd = share.sub(city_share, fill_value=0).abs().sum() / 2
    rows.append((method, len(sample), round(mean_error, 4), round(tvd, 4)))
sampling = pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])
sampling.to_csv("outputs/sampling.csv", index=False)

# 4. central limit theorem
values = hours.to_numpy()
rng = np.random.default_rng(42)
means = pd.Series([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
theoretical = values.std() / np.sqrt(50)
clt = {
    "empirical_sd_of_means": float(means.std()),
    "theoretical_se": float(theoretical),
    "ratio": float(means.std() / theoretical),
    "skew_of_means": float(means.skew()),
    "skew_of_population": float(hours.skew()),
}
with open("outputs/clt.json", "w") as f:
    json.dump(clt, f, indent=2)

print(pd.DataFrame(rounded).to_string(index=False, header=False))
print(outliers)
print(sampling.to_string(index=False))
print(clt)


# 5. five hypothesis tests
from scipy import stats as sps

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
results = []


def add_test(test_id, description, statistic, df, p_value):
    decision = "reject_H0" if p_value < ALPHA else "fail_to_reject_H0"
    results.append((test_id, description, float(statistic), int(df), float(p_value), decision))


def one_sample_t(data, claim):
    se = data.std(ddof=1) / np.sqrt(len(data))
    t = (data.mean() - claim) / se
    return t, len(data) - 1, 2 * sps.t.sf(abs(t), len(data) - 1)


# T1: is the average 24 hours?
add_test("T1", "mean resolution time is 24 hours", *one_sample_t(values, 24))

# T2: weekday against weekend
weekend = pd.to_datetime(closed["created_at"]).dt.day_of_week >= 5
a, b = hours[~weekend], hours[weekend]
t = (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
df = len(a) + len(b) - 2
add_test("T2", "weekday and weekend means are equal", t, df, 2 * sps.t.sf(abs(t), df))

# T3: same agents before and after (paired)
agents = pd.read_csv("data/agents.csv")
difference = (agents["hours_before"] - agents["hours_after"]).to_numpy()
add_test("T3", "agent hours before and after are equal", *one_sample_t(difference, 0))

# T4: four cities (ANOVA)
metro = closed[closed["city"].isin(METROS)]
groups = [metro.loc[metro["city"] == city, "resolution_hours"] for city in METROS]
f_stat, p = sps.f_oneway(*groups)
add_test("T4", "four metro cities have equal means", f_stat, len(METROS) - 1, p)

# T5: city against channel (chi-square)
chi2, p, df, _ = sps.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
add_test("T5", "channel mix does not depend on city", chi2, df, p)

tests = pd.DataFrame(results, columns=["test_id", "description", "statistic", "df",
                                       "p_value", "decision"])
tests.to_csv("outputs/hypothesis_tests.csv", index=False)
print(tests.to_string(index=False))

# 6. 95% confidence interval for each city
rows = []
for city, data in zip(METROS, groups):
    margin = sps.t.ppf(0.975, len(data) - 1) * data.std() / np.sqrt(len(data))
    rows.append((city, len(data), data.mean(), data.mean() - margin, data.mean() + margin))
intervals = pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])
intervals.to_csv("outputs/confidence_intervals.csv", index=False)
print(intervals.to_string(index=False))

# 7. error rates from 2000 pretend studies
rows = []
for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    population = values - values.mean() + true_mean
    rng = np.random.default_rng(11)
    critical = sps.t.ppf(0.975, n - 1)
    rejected = 0
    for _ in range(2000):
        sample = rng.choice(population, size=n, replace=True)
        t = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(n))
        rejected += abs(t) > critical
    rows.append((true_mean, n, rejected / 2000))
errors = pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])
errors.to_csv("outputs/error_rates.csv", index=False)
print(errors.to_string(index=False))