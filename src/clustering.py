from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


def find_optimal_clusters(data):

    inertia = []

    for k in range(1, 11):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(data)

        inertia.append(model.inertia_)

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, 11),
        inertia,
        marker='o'
    )

    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")

    plt.savefig("outputs/elbow_plot.png")
    plt.close()


def train_clusters(data, n_clusters=5):

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(data)

    return labels