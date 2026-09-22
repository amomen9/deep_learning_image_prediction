import math

import numpy as np
import csv
import matplotlib.pyplot as plt
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def classify_cloud_vectors(plot = True,test_on_test_data = True, print_stats = True):
    
    test_in_file = 'test_in - Copy.csv'; test_out_file = 'test_out - Copy.csv'; result_out_file = 'result_out_test - Copy.csv'; figure_out_file = 'test_diff_closest_second_stats.png'
    if not test_on_test_data:
        test_in_file = 'train_in - Copy.csv'; test_out_file = 'train_out - Copy.csv'; result_out_file = 'result_out_train - Copy.csv'; figure_out_file = 'train_diff_closest_second_stats.png'
        
    ### Acquiring the trained vectors from the training data
    #### Reading training data and averaging to create the 10 base cloud vectors
    with open(os.path.join(DATA_DIR, 'train_in - Copy.csv'), 'r') as file:
        reader_in = csv.reader(file)
        input_train = np.array(list(reader_in), dtype=float)

    with open(os.path.join(DATA_DIR, 'train_out - Copy.csv'), 'r') as file:
        reader_out = csv.reader(file)
        output_train = np.array(list(reader_out), dtype=int)

    #### Averaging the training data

    averages = np.zeros((10, 256))
    counts = np.zeros(10, dtype=int)

    # get number of rows of train_out - Copy.csv
    num_rows = output_train.shape[0]


    # loop to sum up all image vectors element-wise
    for row_ord in range(num_rows):
        label = output_train[row_ord, 0]      # label 0..9

        averages[label] += input_train[row_ord]   # accumulate pixel values
        counts[label] += 1                  # count samples for this label

    # Convert sums to averages
    for label in range(10):
        if counts[label] > 0:
            averages[label] /= counts[label]


    ### Use the learned cloud vectors to classify the test data
    #### read the test data
    with open(os.path.join(DATA_DIR, test_in_file), 'r') as file:
        reader_in = csv.reader(file)
        input_in = np.array(list(reader_in), dtype=float)

    with open(os.path.join(DATA_DIR, test_out_file), 'r') as file:
        reader_out = csv.reader(file)
        input_out = np.array(list(reader_out), dtype=int)

        
    with open(os.path.join(DATA_DIR, result_out_file), 'w', newline='') as file:
        writer = csv.writer(file)
        # Write the header
        writer.writerow(['Label','Diff-test_out','closest_value','second_closest_value','diff_closest_second_closest'])
        #### Classify the test data    
        for i in range(input_in.shape[0]):
            # Classify the test image
            distances = np.linalg.norm(averages - input_in[i], axis=1)
            predicted_label = np.argmin(distances)
            second_closest_label = np.argsort(distances)[1]
            # Write the classified results
            writer.writerow([predicted_label,input_out[i, 0]-predicted_label, math.floor(distances[predicted_label] * 1000) / 1000, math.floor(distances[second_closest_label] * 1000) / 1000, math.floor((distances[second_closest_label] - distances[predicted_label]) * 1000) / 1000])


    #### Mean of diff_closest_second_closest for correct and wrong classifications
    #### also Compute statistics for diff_closest_second_closest for correct and wrong classifications
    with open(os.path.join(DATA_DIR, result_out_file), 'r') as file:
        reader = csv.reader(file)
        next(reader)  # skip the header
        results = np.array(list(reader), dtype=float)

    correct = results[:, 1] == 0
    groups = {
        'Diff-test_out = 0': results[correct, 4],
        'Diff-test_out <> 0': results[~correct, 4],
    }
    stats = {}
    for name, values in groups.items():
        stats[name] = {
            'min': values.min(),
            'mean': values.mean(),
            'median': np.median(values),
            'max': values.max(),
        }
        if print_stats:
            print(f'diff_closest_second_closest when {name} ({len(values)} samples):')
            for stat_name, stat_value in stats[name].items():
                print(f'    {stat_name:<6}: {stat_value:.3f}')

    #### Plot the values and their statistics
    colors = ['#2a78d6', '#eb6834']   # one color per group
    stat_styles = {'min': ':', 'mean': '-', 'median': '--', 'max': '-.'}
    # label above or below its line, so that close lines (e.g. mean and median) do not overlap
    stat_label_va = {'min': 'top', 'mean': 'bottom', 'median': 'top', 'max': 'bottom'}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True, gridspec_kw={'width_ratios': [1.3, 2, 2]})
    ax_box = axes[0]

    # Box plot: whiskers at min and max, line at median, diamond at mean
    box = ax_box.boxplot(list(groups.values()), whis=(0, 100), showmeans=True, patch_artist=True,
                        medianprops={'color': 'black', 'linewidth': 2},
                        meanprops={'marker': 'D', 'markerfacecolor': 'white', 'markeredgecolor': 'black', 'markersize': 8})
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    ax_box.set_xticks([1, 2], [name.replace(' ', '\n', 1) for name in groups.keys()])
    ax_box.set_title(f'{"Test Data:" if test_on_test_data else "Train Data:"}\n\nBox plot\n(whiskers = min/max, line = median,\ndiamond = mean)\naccuracy = {100 * np.mean(correct):.2f}% ({np.sum(correct)}/{len(correct)})')
    ax_box.set_ylabel('diff_closest_second_closest')

    # One plot of the values per group, with min, mean, median and max as horizontal lines
    for ax, (name, values), color in zip(axes[1:], groups.items(), colors):
        ax.scatter(np.arange(len(values)), values, s=10, color=color, alpha=0.7)
        for stat_name, style in stat_styles.items():
            ax.axhline(stats[name][stat_name], color='black', linestyle=style, linewidth=1.2)
            ax.annotate(f'{stat_name} = {stats[name][stat_name]:.3f}', xy=(1, stats[name][stat_name]),
                        xycoords=('axes fraction', 'data'), xytext=(4, 0), textcoords='offset points',
                        va=stat_label_va[stat_name], fontsize=8)
        ax.set_title(f'{"Test Data" if test_on_test_data else "Train Data"}\n\nValues when {name} ({len(values)} samples)')
        ax.set_xlabel(f'sample index within the group')

    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e0e0e0', linewidth=0.8)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, figure_out_file), dpi=150)
    if plot:
        plt.show(block=True)
    else:
        plt.close(fig)
    
    return input_in, averages, results


if __name__ == "__main__":
    input_in, averages, results = classify_cloud_vectors(plot=True,test_on_test_data=True)
    input_in, averages, results = classify_cloud_vectors(plot=True,test_on_test_data=False)