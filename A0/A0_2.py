import numpy as np
import matplotlib.pyplot as plt
import csv
import os

# ============================================================================
# Task 2: multi-class perceptron (one layer, 257 x 10 weight matrix)
# ============================================================================
# The network is a single layer of 10 linear units: unit k scores how much the
# image looks like digit k. There is no hidden layer and no activation
# function, so the whole network is the linear map Y = X W, and the prediction
# is argmax(Y).
#
#   X : (N, 257)  images, one per row, with a column of ones appended (bias)
#   W : (257, 10) weights, column k classifies digit k, row 257 is the bias
#   Y : (N, 10)   outputs, Y = X W
#   T : (N, 10)   one-hot targets
#   t : (N,)      integer labels 0..9

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

N_PIXELS = 256
N_CLASSES = 10


def load_data():
    # Read the four data files. A column of ones is appended to every image so
    # that the bias is just one more weight, and the labels are kept both as
    # integers (t, for the accuracy) and as one-hot rows (T, for the loss).
    def read(file_name, dtype=float):
        with open(os.path.join(DATA_DIR, file_name), 'r') as file:
            return np.array(list(csv.reader(file)), dtype=dtype)

    def augment(images):
        return np.hstack((images, np.ones((images.shape[0], 1))))

    t_train = read('train_out - Copy.csv', int).ravel()
    t_test = read('test_out - Copy.csv', int).ravel()
    return (augment(read('train_in - Copy.csv')), t_train, np.eye(N_CLASSES)[t_train],
            augment(read('test_in - Copy.csv')), t_test, np.eye(N_CLASSES)[t_test])


def init_weights(strategy, rng):
    # Four initialisation strategies, all returning a (257, 10) weight matrix
    shape = (N_PIXELS + 1, N_CLASSES)
    if strategy == 'zeros':
        return np.zeros(shape)
    if strategy == 'small_normal':
        return rng.normal(0.0, 0.01, shape)
    if strategy == 'uniform':
        return rng.uniform(-0.5, 0.5, shape)
    if strategy == 'xavier':
        return rng.normal(0.0, np.sqrt(2.0 / sum(shape)), shape)
    raise ValueError(f'unknown initialisation: {strategy}')


def train(data, init='small_normal', lr=0.01, epochs=500, seed=0):
    # Gradient descent on the mean squared error (Understanding Deep Learning,
    # equations 6.3 and 6.7): the gradient of L = ||X W - T||^2 / N is
    # (2 / N) X^T (X W - T), and W <- W - lr * gradient. Nothing loops over
    # images or over classes, so one epoch is a few matrix products.
    X_train, t_train, T_train, X_test, t_test, T_test = data
    W = init_weights(init, np.random.default_rng(seed))
    history = {key: [] for key in ('train_loss', 'train_acc', 'test_loss', 'test_acc')}

    for _ in range(epochs):
        W -= lr * (2.0 / X_train.shape[0]) * (X_train.T @ (X_train @ W - T_train))

        # Loss and accuracy after this epoch, on both data sets
        for name, X, t, T in (('train', X_train, t_train, T_train),
                              ('test', X_test, t_test, T_test)):
            Y = X @ W
            history[f'{name}_loss'].append(np.mean((Y - T) ** 2))
            history[f'{name}_acc'].append(np.mean(np.argmax(Y, axis=1) == t))

    return W, {key: np.array(values) for key, values in history.items()}


def plot_curves(history, title, file_name):
    # Loss and accuracy against the epoch, training and test set on both plots
    epochs = np.arange(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, ylabel in zip(axes, ('loss', 'acc'), ('mean squared error', 'accuracy (%)')):
        scale = 100 if key == 'acc' else 1
        ax.plot(epochs, scale * history[f'train_{key}'], color='#2a78d6', label='train')
        ax.plot(epochs, scale * history[f'test_{key}'], color='#eb6834', label='test')
        ax.set_xlabel('epoch')
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(color='#e0e0e0', linewidth=0.8)
        ax.set_axisbelow(True)
    axes[1].set_title(f"final: train {100 * history['train_acc'][-1]:.2f}%, "
                      f"test {100 * history['test_acc'][-1]:.2f}%")
    plt.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, file_name), dpi=150)
    plt.show()


def reliability(data, n_runs=5, file_name='a0_2_repeated_runs.png', **settings):
    # The weights start at random values, so the same experiment is repeated
    # with different seeds. The runs are summarised by their mean with a shaded
    # band of one standard deviation, rather than drawn one on top of the other.
    # The spread is thinner than the curve itself, so the second plot zooms in.
    histories = [train(data, seed=seed, **settings)[1] for seed in range(n_runs)]
    curves = {name: 100 * np.array([history[f'{name}_acc'] for history in histories])
              for name in ('train', 'test')}
    epochs = np.arange(1, curves['train'].shape[1] + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, color in (('train', '#2a78d6'), ('test', '#eb6834')):
        mean, std = curves[name].mean(axis=0), curves[name].std(axis=0)
        print(f'    {name}: mean {mean[-1]:.2f}%, std {std[-1]:.2f}%, '
              f'min {curves[name][:, -1].min():.2f}%, max {curves[name][:, -1].max():.2f}%')
        for ax, window in zip(axes, (slice(None), slice(-100, None))):
            ax.fill_between(epochs[window], (mean - std)[window], (mean + std)[window],
                            color=color, alpha=0.3, linewidth=0, label=f'{name}, one std')
            ax.plot(epochs[window], mean[window], color=color, label=f'{name}, mean')

    axes[0].set_title('whole run')
    axes[1].set_title('last 100 epochs')
    for ax in axes:
        ax.set_xlabel('epoch')
        ax.set_ylabel('accuracy (%)')
        ax.legend(fontsize=8)
        ax.grid(color='#e0e0e0', linewidth=0.8)
        ax.set_axisbelow(True)

    plt.suptitle(f'Mean accuracy over {n_runs} runs with different random initialisations')
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, file_name), dpi=150)
    plt.show()
    return curves


def sweep(data, values, varied, file_name, **settings):
    # One run per value of the varied hyperparameter ('lr' or 'init'), with all
    # the test accuracy curves in one figure
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for value in values:
        # A learning rate above the stability limit makes the weights overflow,
        # which is one of the results worth showing
        with np.errstate(over='ignore', invalid='ignore'):
            _, history = train(data, **{**settings, varied: value})
        ax.plot(np.arange(1, len(history['test_acc']) + 1), 100 * history['test_acc'],
                label=f'{varied} = {value}')
        print(f'    {varied} = {str(value):<14} train {100 * history["train_acc"][-1]:6.2f}%   '
              f'test {100 * history["test_acc"][-1]:6.2f}%')

    ax.set_xlabel('epoch')
    ax.set_ylabel('test accuracy (%)')
    ax.set_title(f'Influence of the {"learning rate" if varied == "lr" else "initialisation"}')
    ax.legend(fontsize=8)
    ax.grid(color='#e0e0e0', linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, file_name), dpi=150)
    plt.show()


def compare_with_task1(data):
    # The two distance based classifiers of task 1, recomputed here so that all
    # three methods are measured on exactly the same arrays
    from sklearn.neighbors import KNeighborsClassifier
    X_train, t_train, T_train, X_test, t_test, _ = data
    images_train, images_test = X_train[:, :N_PIXELS], X_test[:, :N_PIXELS]

    centers = (images_train.T @ T_train) / np.sum(T_train, axis=0)          # (256, 10)
    nearest_mean = lambda images: np.argmin(
        np.linalg.norm(images[:, :, None] - centers[None, :, :], axis=1), axis=1)
    knn = KNeighborsClassifier(n_neighbors=3).fit(images_train, t_train)
    _, history = train(data)

    results = {
        'nearest mean (task 1)': (np.mean(nearest_mean(images_train) == t_train),
                                  np.mean(nearest_mean(images_test) == t_test)),
        'KNN, k = 3 (task 1)': (np.mean(knn.predict(images_train) == t_train),
                                np.mean(knn.predict(images_test) == t_test)),
        'perceptron (task 2)': (history['train_acc'][-1], history['test_acc'][-1]),
    }
    print(f'{"classifier":<26}{"train":>10}{"test":>10}')
    for name, (train_acc, test_acc) in results.items():
        print(f'{name:<26}{100 * train_acc:9.2f}%{100 * test_acc:9.2f}%')
    return results


if __name__ == "__main__":
    data = load_data()

    # 1. One run, with its learning curves
    W, history = train(data)
    plot_curves(history, 'Multi-class perceptron, gradient descent on the MSE '
                         '(lr = 0.01, small random initialisation)', 'a0_2_learning_curves.png')

    # 2. The same experiment repeated with different random initialisations
    print('\n5 runs with different seeds:')
    reliability(data)

    # 3. Learning rates and initialisation strategies
    print('\nlearning rates:')
    sweep(data, [0.0001, 0.001, 0.005, 0.01, 0.02], 'lr', 'a0_2_learning_rates.png')
    print('\ninitialisation strategies:')
    sweep(data, ['zeros', 'small_normal', 'uniform', 'xavier'], 'init', 'a0_2_initialisations.png')

    # 4. Comparison with the distance based classifiers of task 1
    print('\ncomparison with task 1:')
    compare_with_task1(data)
