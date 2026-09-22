import numpy as np
import csv
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import umap
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Open train_in data and save it in an array
with open("train_in.csv", "r") as file:
    reader_in = csv.reader(file)
    rows = []
    for row in reader_in:
        vectors = []
        for i in range(len(row)):
            vectors.append(float(row[i]))
        rows.append(vectors)
    train_images = np.array(rows)


# Open train_out data and save it in an array
with open("train_out.csv", "r") as file:
    reader_out = csv.reader(file)
    rows = []
    for row in reader_out:
        rows.append(float(row[0]))
    train_labels = np.array(rows)


# Calculate the centers of each class of cloud
centers = np.zeros((10, 256))
for d in range(10):
    mask = train_labels == d
    cloud = train_images[mask]
    centers[d] = np.mean(cloud, axis=0)


# Calculate the distance of each cloud to each center
dist = np.zeros((10,10))
for i in range(10):
    for j in range(10):
        dist[i, j] = np.sqrt(np.sum((centers[i] - centers[j]) ** 2))


# Find the minimum distances of clouds to each center
dist_copy = dist.copy()
np.fill_diagonal(dist_copy, np.inf) # because for i=j dist=0 and we want the minimum
flat = dist_copy.flatten()
sorted_indices = np.argsort(flat)
for k in range(len(flat)):
    i, j = np.unravel_index(sorted_indices[k], dist_copy.shape)
    print(f"Distance: [{i}, {j}] = {flat[sorted_indices[k]]}") 


# Open test_in data and save it in an array
with open("test_in.csv", "r") as file:
    reader_test_in = csv.reader(file)
    rows = []
    for row in reader_test_in:
        vectors = []
        for i in range(len(row)):
            vectors.append(float(row[i]))
        rows.append(vectors)
    test_images = np.array(rows)


# Calculate the distance of the input image to each center
def classifier(img):
    distances = np.zeros(10)
    for d in range(10):
        distances[d] = np.sqrt(np.sum((img - centers[d]) ** 2))
    return np.argmin(distances)  # Return the index of the closest center


# Classify the test images
test_classification = np.zeros(test_images.shape[0])
for row in range(len(test_images)):
    test_classification[row] = classifier(test_images[row])


# Open test_out data and save it in an array
with open("test_out.csv", "r") as file:
    reader_test_out = csv.reader(file)
    rows = []
    for row in reader_test_out:
        rows.append(float(row[0]))
    test_labels = np.array(rows)


# Compare the classification results with the labels from test_out
mask = test_classification == test_labels
accuracy = np.mean(mask) * 100
print(f"Accuracy of test images: {accuracy:.2f}%")


# Part 2

# Visualize the test data using PCA
reducer = PCA(n_components=2)
pca_result = reducer.fit_transform(test_images)
plt.figure()
scatter = plt.scatter(pca_result[:, 0], pca_result[:, 1], c=test_labels, cmap="tab10")
plt.legend(*scatter.legend_elements(), title="Class")
plt.title("PCA")
plt.show()


# Visualize the test data using U-MAP
reducer = umap.UMAP(n_components=2)
umap_result = reducer.fit_transform(test_images)
plt.figure()
scatter = plt.scatter(umap_result[:, 0], umap_result[:, 1], c=test_labels, cmap="tab10")
plt.legend(*scatter.legend_elements(), title="Class")
plt.title("U-MAP")
plt.show()


# Visualize the test data using t-SNE
reducer = TSNE(n_components=2)
tsne_result = reducer.fit_transform(test_images)
plt.figure()
scatter = plt.scatter(tsne_result[:, 0], tsne_result[:, 1], c=test_labels, cmap="tab10")
plt.legend(*scatter.legend_elements(), title="Class")
plt.title("t-SNE")
plt.show()

# Part 3

# Classify the training images
train_classification = np.zeros(train_images.shape[0])
for row in range(len(train_images)):
    train_classification[row] = classifier(train_images[row])

# Compare the classification results with the labels from train_out
mask = train_classification == train_labels
accuracy = np.mean(mask) * 100
print(f"Accuracy of training images: {accuracy:.2f}%")


# Part 4

# Use KNN classifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(train_images, train_labels)
knn_train_pred = knn.predict(train_images)
knn_test_pred = knn.predict(test_images)

# Calculate accuracy for KNN classifier of training images
mask_knn_train = knn_train_pred == train_labels
accuracy_knn_train = np.mean(mask_knn_train) * 100
print(f"Accuracy of KNN on training images: {accuracy_knn_train:.2f}%")

# Calculate accuracy for KNN classifier of test images
mask_knn_test = knn_test_pred == test_labels
accuracy_knn_test = np.mean(mask_knn_test) * 100
print(f"Accuracy of KNN on test images: {accuracy_knn_test:.2f}%")

# Confusion matrix for Nearest Mean Classifier and KNN Classifier
cm_nearest_train = confusion_matrix(train_labels, train_classification)
cm_nearest_test = confusion_matrix(test_labels, test_classification)

cm_knn_train = confusion_matrix(train_labels, knn_train_pred)
cm_knn_test = confusion_matrix(test_labels, knn_test_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_nearest_train)
disp.plot() 
plt.title("Confusion Matrix - Nearest Mean Classifier - Train")
plt.show()

disp = ConfusionMatrixDisplay(confusion_matrix=cm_nearest_test)
disp.plot() 
plt.title("Confusion Matrix - Nearest Mean Classifier - Test")
plt.show()

disp = ConfusionMatrixDisplay(confusion_matrix=cm_knn_train)
disp.plot() 
plt.title("Confusion Matrix - KNN Classifier - Train")
plt.show()

disp = ConfusionMatrixDisplay(confusion_matrix=cm_knn_test)
disp.plot() 
plt.title("Confusion Matrix - KNN Classifier - Test")
plt.show()