import os

from src.data_loader import load_data
from src.clustering import find_optimal_clusters
from src.clustering import train_clusters
from src.pca_visualization import visualize_clusters
from src.profiling import generate_cluster_profile
from src.utils import save_reports


def main():

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    dataset_path = (
        "dataset/Mall_Customers.csv"
    )

    df, scaled_data = load_data(
        dataset_path
    )

    print(
        "\nDataset Loaded Successfully"
    )

    print(
        "\nFinding Optimal Clusters..."
    )

    find_optimal_clusters(
        scaled_data
    )

    print(
        "Elbow Plot Saved"
    )

    labels = train_clusters(
        scaled_data,
        n_clusters=5
    )

    df["Cluster"] = labels

    print(
        "Customer Segmentation Completed"
    )

    visualize_clusters(
        scaled_data,
        labels
    )

    print(
        "Cluster Visualization Saved"
    )

    profile = generate_cluster_profile(
        df
    )

    save_reports(
        df,
        profile
    )

    print(
        "\nCluster Profile"
    )

    print(profile)

    print(
        "\nProject Completed Successfully"
    )


if __name__ == "__main__":
    main()