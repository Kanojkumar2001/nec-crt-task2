import pandas as pd


def generate_cluster_profile(df):

    profile = df.groupby(
        "Cluster"
    ).agg({
        "Age": "mean",
        "Annual Income (k$)": "mean",
        "Spending Score (1-100)": "mean"
    })

    profile = profile.round(2)

    return profile