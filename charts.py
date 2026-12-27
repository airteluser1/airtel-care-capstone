import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    metro = closed[closed["city"].isin(METRO_CITIES)]
    means = metro.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#2563eb")
    ax.set_ylim(0, max(means.values) * 1.2)
    ax.set_ylabel("Mean resolution hours")
    overall_mean = metro["resolution_hours"].mean()
    ax.set_title(f"Metro mean resolution time: {overall_mean:.1f}h across 4 cities")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    vals = closed["resolution_hours"].astype(float)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#0f766e")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Resolution hours skews right (n={len(vals)}, median={vals.median():.1f}h)")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    num_df = features.select_dtypes(include="number")
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.set_title(f"Feature correlation matrix ({len(corr.columns)} numeric features)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig
