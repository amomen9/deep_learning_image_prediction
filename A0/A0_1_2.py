import A0_1_1
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

if __name__ == "__main__":
    input_in, averages, results = A0_1_1.classify_cloud_vectors(plot=False, test_on_test_data=True, print_stats=False)
    # Column 0 of results is the predicted label and column 1 is (true label - predicted label),
    # so their sum is the true label (class) of each test image
    labels = results[:, 0] + results[:, 1]

    ## Between-class distance matrix dist_ij of the centers, to compare with the visualizations
    dist = np.linalg.norm(averages[:, None, :] - averages[None, :, :], axis=2)
    upper_i, upper_j = np.triu_indices(10, k=1)
    print('Five closest pairs of centers:')
    for idx in np.argsort(dist[upper_i, upper_j])[:5]:
        print(f'    dist[{upper_i[idx]}, {upper_j[idx]}] = {dist[upper_i[idx], upper_j[idx]]:.2f}')

    ## PCA
    pca = PCA(n_components= 2)
    pca_result = pca.fit_transform(input_in)
    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        pca_result[:, 0],
        pca_result[:, 1],
        c=labels,
        cmap="tab10",
        s=10
    )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA visualization")
    plt.colorbar(scatter, label="Digit")
    plt.savefig(os.path.join(DATA_DIR, 'pca_visualization.png'), dpi=150)
    plt.show()

    ## U-MAP
    reducer =umap.UMAP(n_components=2)
    
    umap_result = reducer.fit_transform(input_in)
    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        umap_result[:, 0],
        umap_result[:, 1],
        c=labels,
        cmap="tab10",
        s=10
    )

    plt.title("U-MAP visualization")
    plt.colorbar(scatter, label="Digit")
    plt.savefig(os.path.join(DATA_DIR, 'umap_visualization.png'), dpi=150)
    plt.show()

    ## t-SNE
    tsne = TSNE(n_components=2)
    tsne_result = tsne.fit_transform(input_in)
    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        tsne_result[:, 0],
        tsne_result[:, 1],
        c=labels,
        cmap="tab10",
        s=10
    )

    plt.title("t-SNE visualization")
    plt.colorbar(scatter, label="Digit")
    plt.savefig(os.path.join(DATA_DIR, 'tsne_visualization.png'), dpi=150)
    plt.show()
    
    