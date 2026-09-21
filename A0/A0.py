import numpy as np
import csv


#### Reading training data and averaging to create the 10 base cloud vectors
with open('data/train_in - Copy.csv', 'r') as file:
    reader_in = csv.reader(file)
    input = np.array(list(reader_in), dtype=float)

with open('data/train_out - Copy.csv', 'r') as file:
    reader_out = csv.reader(file)
    out = np.array(list(reader_out), dtype=int)

averages = np.zeros((10, 256))
counts = np.zeros(10, dtype=int)

# get number of rows of train_out - Copy.csv
num_rows = out.shape[0]


# loop to sum up all image vectors element-wise
for row_ord in range(num_rows):
    label = out[row_ord, 0]      # label 0..9

    averages[label] += input[row_ord]   # accumulate pixel values
    counts[label] += 1                  # count samples for this label

# Convert sums to averages
for label in range(10):
    if counts[label] > 0:
        averages[label] /= counts[label]


### Use the learned cloud vectors to classify the test data

with open('data/test_in - Copy.csv', 'r') as file:
    reader_in = csv.reader(file)
    input = np.array(list(reader_in), dtype=float)

with open('data/train_out - Copy.csv', 'r') as file:
    reader_out = csv.reader(file)
    out = np.array(list(reader_out), dtype=int)

