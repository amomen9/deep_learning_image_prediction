import numpy as np
import csv
import os

# the directory where the data files are located
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# Train data set
train_in_file = os.path.join(DATA_DIR, 'train_in - Copy.csv')
train_out_file = os.path.join(DATA_DIR, 'train_out - Copy.csv')
# Test data set
test_in_file = os.path.join(DATA_DIR, 'test_in - Copy.csv')
test_out_file = os.path.join(DATA_DIR, 'test_out - Copy.csv')


# Open an images file (train_in or test_in) and save it in an array
def read_images(file_name):
    with open(file_name, "r") as file:
        reader_in = csv.reader(file)
        rows = []
        for row in reader_in:
            vectors = []
            for i in range(len(row)):
                vectors.append(float(row[i]))
            rows.append(vectors)
    return np.array(rows)


# Open a labels file (train_out or test_out) and save it in an array
def read_labels(file_name):
    with open(file_name, "r") as file:
        reader_out = csv.reader(file)
        rows = []
        for row in reader_out:
            rows.append(float(row[0]))
    return np.array(rows)


# Calculate the centers of each class of cloud
def calculate_centers(train_images, train_labels):
    centers = np.zeros((10, 256))
    for d in range(10):
        mask = train_labels == d
        cloud = train_images[mask]
        centers[d] = np.mean(cloud, axis=0)
    return centers


# Calculate the distance of the input image to each center
def classifier(img, centers):
    distances = np.zeros(10)
    for d in range(10):
        distances[d] = np.sqrt(np.sum((img - centers[d]) ** 2))
    return np.argmin(distances)  # Return the index of the closest center


# Classify every image with the nearest mean classifier
def classify_images(images, centers):
    classification = np.zeros(images.shape[0])
    for row in range(len(images)):
        classification[row] = classifier(images[row], centers)
    return classification


def nearest_mean_classify(print_accuracy = True):
    train_images = read_images(train_in_file)
    train_labels = read_labels(train_out_file)
    test_images = read_images(test_in_file)
    test_labels = read_labels(test_out_file)

    # The centers are calculated from the training set only, and used for both sets
    centers = calculate_centers(train_images, train_labels)

    # Classify the training images
    train_classification = classify_images(train_images, centers)
    # Classify the test images
    test_classification = classify_images(test_images, centers)

    if print_accuracy:
        # Compare the classification results with the labels from train_out
        mask = train_classification == train_labels
        accuracy = np.mean(mask) * 100
        print(f"Accuracy of training images: {accuracy:.2f}%")

        # Compare the classification results with the labels from test_out
        mask = test_classification == test_labels
        accuracy = np.mean(mask) * 100
        print(f"Accuracy of test images: {accuracy:.2f}%")

    return train_images, train_labels, test_images, test_labels, train_classification, test_classification


if __name__ == "__main__":
    nearest_mean_classify(print_accuracy=True)
