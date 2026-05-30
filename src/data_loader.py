import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(filepath):

    df = pd.read_csv(filepath)

    features = df[
        [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ]

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(features)

    return df, scaled_features