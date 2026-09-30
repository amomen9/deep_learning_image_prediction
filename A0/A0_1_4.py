import A0_1_3
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

if __name__ == "__main__":
    # Nearest mean classifier of part 3, to compare with KNN
    print('Nearest Mean Classifier:')
    (train_images, train_labels, test_images, test_labels,
     train_classification, test_classification) = A0_1_3.nearest_mean_classify(print_accuracy=True)

    ## Use KNN classifier
    knn = KNeighborsClassifier(n_neighbors = 3)
    knn.fit(train_images, train_labels)
    knn_train_pred = knn.predict(train_images)
    knn_test_pred = knn.predict(test_images)

    # Calculate accuracy for KNN classifier of training images
    print('KNN Classifier:')
    mask_knn_train = knn_train_pred == train_labels
    accuracy_knn_train = np.mean(mask_knn_train) * 100
    print(f"Accuracy of KNN on training images: {accuracy_knn_train:.2f}%")

    # Calculate accuracy for KNN classifier of test images
    mask_knn_test = knn_test_pred == test_labels
    accuracy_knn_test = np.mean(mask_knn_test) * 100
    print(f"Accuracy of KNN on test images: {accuracy_knn_test:.2f}%")

    ## Confusion matrix for Nearest Mean Classifier and KNN Classifier
    cm_nearest_train = confusion_matrix(train_labels, train_classification)
    cm_nearest_test = confusion_matrix(test_labels, test_classification)

    cm_knn_train = confusion_matrix(train_labels, knn_train_pred)
    cm_knn_test = confusion_matrix(test_labels, knn_test_pred)

    confusion_matrices = [
        (cm_nearest_train, "Confusion Matrix - Nearest Mean Classifier - Train", 'cm_nearest_mean_train.png'),
        (cm_nearest_test, "Confusion Matrix - Nearest Mean Classifier - Test", 'cm_nearest_mean_test.png'),
        (cm_knn_train, "Confusion Matrix - KNN Classifier - Train", 'cm_knn_train.png'),
        (cm_knn_test, "Confusion Matrix - KNN Classifier - Test", 'cm_knn_test.png'),
    ]
    for cm, title, figure_out_file in confusion_matrices:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.title(title)
        plt.savefig(os.path.join(DATA_DIR, figure_out_file), dpi=150)
        plt.show()
