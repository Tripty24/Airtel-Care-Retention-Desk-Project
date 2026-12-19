import matplotlib

matplotlib.use("Agg")  # draw in memory, no window
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    metro = tickets[tickets["city"].isin(METROS)]
    means = metro.groupby("city")["resolution_hours"].mean()
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values)
    ax.set_ylim(bottom=0)
    ax.set_title(f"{means.idxmax()} is slowest at {means.max():.1f} hours on average")
    ax.set_ylabel("Mean resolution hours")
    return fig


def chart_resolution_hist(tickets):
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots()
    ax.hist(hours, bins=30)
    ax.set_title(f"Half of closed tickets are resolved within {hours.median():.1f} hours")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")
    return fig


def chart_corr_heatmap(features):
    corr = features.corr(numeric_only=True)
    with_churn = corr["churned"].drop("churned")
    top = with_churn.abs().idxmax()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"{top} has the strongest link with churn: {with_churn[top]:.2f}")
    fig.tight_layout()
    return fig