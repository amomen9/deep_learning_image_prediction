import A0_1_1
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import umap
from sklearn.manifold import TSNE
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

if __name__ == "__main__":
    input_in, averages, results = A0_1_1.classify_cloud_vectors(plot=False, test_on_test_data=True, print_stats=False)
    
    ## PCA
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(input_in)
    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        pca_result[:, 0],
        pca_result[:, 1],
        c=results[:, 0],
        cmap="tab10",
        s=10
    )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA visualization")
    plt.colorbar(scatter, label="Digit")
    plt.savefig(os.path.join(DATA_DIR, 'pca_visualization.png'), dpi=150)
    plt.show()
    
    