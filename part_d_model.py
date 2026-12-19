import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
           "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
           "usage_change_pct", "usage_3m_avg_gb"]

df = pd.read_csv("outputs/subscriber_features.csv")
df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)

X = pd.get_dummies(df[NUMERIC + ["line", "contract"]],
                   columns=["line", "contract"], drop_first=True).astype(float)
y = df["churned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


def make_model(model=None):
    if model is None:
        model = LogisticRegression(max_iter=1000, random_state=42)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


# 1. split and a "lazy" baseline that says nobody leaves
lazy = np.zeros(len(y_test))
baseline = {
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": round(float(accuracy_score(y_test, lazy)), 4),
    "lazy_recall": float(recall_score(y_test, lazy)),
}
with open("outputs/split_and_baseline.json", "w") as f:
    json.dump(baseline, f, indent=2)
print(baseline)

# 2. hunt for leakage
leaks = pd.DataFrame({
    "retention_offer_declined": df["retention_offer_declined"],
    "cancellation_reason": df["cancellation_reason"].notna().astype(int),
})
candidates = pd.concat([df[NUMERIC], leaks], axis=1)
candidates["avg_resolution_hours"] = candidates["avg_resolution_hours"].fillna(
    candidates["avg_resolution_hours"].median())

rows = []
for col in candidates:
    auc = roc_auc_score(y, candidates[col])
    auc = max(auc, 1 - auc)
    rows.append((col, round(float(auc), 3), "true" if auc >= 0.90 else "false"))
scan = pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])
scan.to_csv("outputs/leakage_scan.csv", index=False)
print(scan.to_string(index=False))

rows = []
for variant, data in [("clean", X), ("with_leaks", pd.concat([X, leaks], axis=1))]:
    model = make_model().fit(data.loc[X_train.index], y_train)
    probability = model.predict_proba(data.loc[X_test.index])[:, 1]
    coef = np.sort(np.abs(model[-1].coef_[0]))
    rows.append((variant, roc_auc_score(y_test, probability), coef[-1], np.median(coef[:-1])))
comparison = pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                         "median_abs_other_coefficients"])
comparison.to_csv("outputs/leakage_model_comparison.csv", index=False)
print(comparison.to_string(index=False))

# 3. compare 16 models with cross-validation
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

folds = StratifiedKFold(5, shuffle=True, random_state=42)

models = {"lr": LogisticRegression(max_iter=1000, random_state=42)}
for k in [3, 5, 7, 9, 11]:
    models[f"knn_k{k}"] = KNeighborsClassifier(n_neighbors=k)
models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=42)
models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=42)
models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
for n in [10, 20, 50, 100]:
    models[f"rf_{n}"] = RandomForestClassifier(n_estimators=n, random_state=42)
for rate in [0.1, 0.5]:
    models[f"gb_lr{rate}"] = GradientBoostingClassifier(
        learning_rate=rate, max_depth=3, n_estimators=100, random_state=42)

rows = []
for name, model in models.items():
    scores = cross_validate(make_model(model), X_train, y_train, cv=folds,
                            scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
    auc_mean = scores["test_roc_auc"].mean()
    auc_std = scores["test_roc_auc"].std(ddof=1)
    rows.append({
        "model": name,
        "cv_f1_mean": scores["test_f1"].mean(),
        "cv_f1_std": scores["test_f1"].std(ddof=1),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "train_accuracy_mean": scores["train_accuracy"].mean(),
        "fit_seconds_mean": scores["fit_time"].mean(),
    })
results = pd.DataFrame(rows)
results.to_csv("outputs/model_comparison.csv", index=False)
print(results[["model", "cv_f1_mean", "cv_auc_mean", "train_accuracy_mean"]]
      .round(3).to_string(index=False))


# 4. only 14% leave, so try three ways to handle the imbalance
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score, precision_score
from sklearn.model_selection import cross_val_predict

prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
train_scaled = prep.fit_transform(X_train)
test_scaled = prep.transform(X_test)
smote_X, smote_y = SMOTE(random_state=42).fit_resample(train_scaled, y_train)

setups = [("none", None, train_scaled, y_train),
          ("class_weight_balanced", "balanced", train_scaled, y_train),
          ("smote", None, smote_X, smote_y)]
rows = []
for name, weight, data, target in setups:
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight=weight)
    model.fit(data, target)
    probability = model.predict_proba(test_scaled)[:, 1]
    predicted = (probability >= 0.5).astype(int)
    rows.append((name, accuracy_score(y_test, predicted), precision_score(y_test, predicted),
                 recall_score(y_test, predicted), f1_score(y_test, predicted),
                 roc_auc_score(y_test, probability)))
imbalance = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall",
                                        "f1", "roc_auc"])
imbalance.to_csv("outputs/imbalance_comparison.csv", index=False)
print(imbalance.round(3).to_string(index=False))

baseline["smote_train_rows"] = len(smote_y)
baseline["smote_train_churners"] = int(smote_y.sum())
with open("outputs/split_and_baseline.json", "w") as f:
    json.dump(baseline, f, indent=2)

# 5. choose the threshold by money
final = make_model().fit(X_train, y_train)
probability = final.predict_proba(X_test)[:, 1]
rows = []
for step in range(10, 75, 5):
    threshold = step / 100
    called = probability >= threshold
    tp = int((called & (y_test == 1)).sum())
    fp = int((called & (y_test == 0)).sum())
    fn = int((~called & (y_test == 1)).sum())
    net = tp * 0.35 * 4800 - (tp + fp) * 500
    rows.append((threshold, tp, fp, fn, precision_score(y_test, called),
                 recall_score(y_test, called), f1_score(y_test, called), round(net)))
table = pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall",
                                    "f1", "net_value_inr"])
table.to_csv("outputs/threshold_table.csv", index=False)

best = table.loc[table["net_value_inr"].idxmax()]
best_f1 = table.loc[table["f1"].idxmax()]
T = float(best["threshold"])
chosen = {"threshold": T,
          "net_value_inr": int(best["net_value_inr"]),
          "f1_optimal_threshold": float(best_f1["threshold"]),
          "net_value_at_f1_optimal_inr": int(best_f1["net_value_inr"])}
with open("outputs/chosen_threshold.json", "w") as f:
    json.dump(chosen, f, indent=2)
print(chosen)

# 6. explain the model and score everyone
coefficients = pd.DataFrame({"feature": X.columns, "coefficient": final[-1].coef_[0]})
coefficients.to_csv("outputs/lr_coefficients.csv", index=False)

oof = cross_val_predict(make_model(), X, y, cv=folds, method="predict_proba")[:, 1].round(4)
band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
scores = pd.DataFrame({"subscriber_id": df["subscriber_id"],
                       "churn_probability": oof, "risk_band": band})
scores.to_csv("outputs/churn_scores.csv", index=False)

by_band = y.groupby(scores["risk_band"])
summary = {"oof_roc_auc": float(roc_auc_score(y, oof)),
           "threshold": T,
           "rows_per_band": by_band.size().to_dict(),
           "churn_rate_per_band": by_band.mean().round(4).to_dict()}
with open("outputs/churn_scores_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(summary)