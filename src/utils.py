def save_reports(df, profile):

    df.to_csv(
        "outputs/segmented_customers.csv",
        index=False
    )

    profile.to_csv(
        "outputs/cluster_summary.csv"
    )