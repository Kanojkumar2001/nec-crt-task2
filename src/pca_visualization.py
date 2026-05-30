from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def visualize_clusters(data, labels):

    pca = PCA(n_components=2)

    reduced = pca.fit_transform(data)

    plt.figure(figsize=(10, 6))

    plt.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=labels
    )

    plt.title("Customer Segmentation")

    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")

    plt.savefig(
        "outputs/customer_segments.png"
    )

    plt.close()