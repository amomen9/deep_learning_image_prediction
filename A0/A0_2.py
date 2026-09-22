import numpy as np
import matplotlib.pyplot as plt
import os
import csv


def mlp_classify_cloud_vectors(plot=True, test_on_test_data=True, print_stats=True):    
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    test_in_file = 'test_in - Copy.csv'; test_out_file = 'test_out - Copy.csv'; result_out_file = 'result_out_test - Copy.csv'; figure_out_file = 'test_diff_closest_second_stats.png'
    if not test_on_test_data:
        test_in_file = 'train_in - Copy.csv'; test_out_file = 'train_out - Copy.csv'; result_out_file = 'result_out_train - Copy.csv'; figure_out_file = 'train_diff_closest_second_stats.png'

    with open(os.path.join(DATA_DIR, 'train_in - Copy.csv'), 'r') as file:
        reader_in = csv.reader(file)
        input = np.array(list(reader_in), dtype=float)

    with open(os.path.join(DATA_DIR, 'train_out - Copy.csv'), 'r') as file:
        reader_out = csv.reader(file)
        out = np.array(list(reader_out), dtype=int)

    with open(os.path.join(DATA_DIR, test_in_file), 'r') as file:
        reader_in = csv.reader(file)
        input_in = np.array(list(reader_in), dtype=float)

    with open(os.path.join(DATA_DIR, test_out_file), 'r') as file:
        reader_out = csv.reader(file)
        input_out = np.array(list(reader_out), dtype=int)

    weights = np.zeros((257,10))
    input_with_class = np.hstack((input, out))
    
    print("input_with_class shape:", input_with_class[:2,256])  # Print the class(es) of the first 2 row(s) for verification
    
    y=np.zeros(10)
    print(input_with_class.shape[0])
    for i in range(input_with_class.shape[0]):
        x = np.hstack((input_with_class[i, :256], 1))  # Add bias term
        y[input_with_class[i, 256]] = 1  # One-hot encoding for the class label
        weights += np.outer(x, y)  # Update weights using outer product
        y[input_with_class[i, 256]] = 0  # Reset y for the next iteration
    
    
    
    with open(os.path.join(DATA_DIR, result_out_file), 'w', newline='') as file:
        writer = csv.writer(file)
        # Write the header
        writer.writerow(['Label','Diff-test_out','closest_value','second_closest_value','diff_closest_second_closest'])
        #### Classify the test data    
#        for i in range(input_in.shape[0]):
#            # Classify the test image
#            distances = np.linalg.norm(averages - input_in[i], axis=1)
#            predicted_label = np.argmin(distances)
#            second_closest_label = np.argsort(distances)[1]
#            # Write the classified results
#            writer.writerow([predicted_label,input_out[i, 0]-predicted_label, math.floor(distances[predicted_label] * 1000) / 1000, math.floor(distances[second_closest_label] * 1000) / 1000, math.floor((distances[second_closest_label] - distances[predicted_label]) * 1000) / 1000])
        
        
if __name__ == "__main__":
    mlp_classify_cloud_vectors(plot=False, test_on_test_data=True, print_stats=False)