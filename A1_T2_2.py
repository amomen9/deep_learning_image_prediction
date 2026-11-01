import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split, BatchSampler, RandomSampler, SequentialSampler
from torch.utils.tensorboard import SummaryWriter
from Library_progress_bar import _create_step_progress_bar
from Library_plotting import plot_learning_curves
from Library_plotting import build_hp_legend_labels, plot_validation_comparison

"""
A1_T2_2.py - Tell-the-time CNN, subtask 2, Regression: the time as one continuous value (regression)
The time is a number of hours, Ex: 3:00 is 3.0 and 5:30 is 5.5, so 11:59 is 11.98 sits next to 0:00 on the
clock but 12 hours away as a number. The cyclic loss looks at the difference the shorter way round instead.
The parameters values are hard-coded here with their tuned values (the middle values of Experiment_Task2.py HP lists).
The whole code can be run by Experiment_Task2.py, which sweeps through all hyperparameters and
runs every loss function with and without the cyclic loss.
"""


# configuration of ONE run; Experiment_Task2.py passes its own values per trial
loss_name = 'smooth_l1'         # 'mse', 'l1' or 'smooth_l1'
cyclic_loss = True              # True: the loss sees the shortest difference on the dial, no jump at 12:00
activation = 'gelu'             # 'relu', 'leaky_relu' or 'gelu'
init_name = 'kaiming'           # 'default', 'xavier' or 'kaiming'
optimizer_name = 'AdamW'        # 'SGD', 'Adam' or 'AdamW'
learning_rate = 0.001
momentum = 0.9                  # SGD only
weight_decay = 0.0001
dropout = 0.2
channels = (32, 64, 128, 256)   # kernels per conv block, every block halves the image with a 2x2 max pooling
kernel_size = 3
hidden_size = 256               # width of the hidden layer of the regression head
scheduler_name = 'cosine'       # 'none', 'step' or 'cosine'
image_size = 75                 # 75 to prototype, 150 for the final results
run_name = 'clock75_reg'

# GPU when there is one, models and tensors go there with .to(device)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# reproducibility
torch.manual_seed(30)

# default training settings
num_epochs = 20
batch_size = 64

# the dial: 12 hours, 720 minutes
HOURS_PER_DIAL = 12
MINUTES_PER_DIAL = 720

# images.npy and labels.npy go in data/Clock/75 and data/Clock/150 (or straight in data/Clock)
DATA_DIR = './data/Clock'

# per-epoch numbers of a trial, the ones a checkpoint keeps (no accuracy, a regression has no classes)
history_keys = ('train_loss', 'train_cse', 'val_loss', 'val_cse')


# Clock data, the same files and the same split as A1_T2_1.py -----------------------------------

def _read_clock_arrays(image_size):
    """images as uint8 of shape (N, 1, size, size) and labels (hour, minute) of shape (N, 2)."""
    for folder in (os.path.join(DATA_DIR, str(image_size)), os.path.join(DATA_DIR, f'{image_size}x{image_size}'),
                   DATA_DIR):
        image_path = os.path.join(folder, 'images.npy')
        # mmap only reads the header, so checking the size of the 150x150 file costs nothing
        if not os.path.isfile(image_path) or np.load(image_path, mmap_mode='r').shape[-1] != image_size:
            continue
        images = torch.from_numpy(np.load(image_path)).reshape(-1, 1, image_size, image_size)
        labels = torch.from_numpy(np.load(os.path.join(folder, 'labels.npy'))).long()
        if images.dtype != torch.uint8:
            # a float copy is scaled to bytes once
            images = images.float()
            images = (images / images.max() * 255).round().to(torch.uint8)
        return images, labels
    if image_size == 75:
        # only the 150x150 copy is there: 2x2 average pooling makes the 75x75 one
        images, labels = _read_clock_arrays(150)
        images = torch.cat([F.avg_pool2d(chunk.float(), 2).round().to(torch.uint8) for chunk in images.split(1000)])
        return images, labels
    raise FileNotFoundError(f'No {image_size}x{image_size} images.npy found in {DATA_DIR}, '
                            f'{DATA_DIR}/{image_size} or {DATA_DIR}/{image_size}x{image_size}')


# 80/10/10 split per image size, loaded only once
_splits = {}

def load_clock_splits(image_size=image_size):
    """Shuffled 80% training, 10% validation and 10% test split; seed 30 like A1_T2_1.py, so the
    classification and regression models see exactly the same test images."""
    if image_size not in _splits:
        dataset = TensorDataset(*_read_clock_arrays(image_size))
        n_train = int(0.8 * len(dataset))
        n_val = int(0.1 * len(dataset))
        subsets = random_split(dataset, [n_train, n_val, len(dataset) - n_train - n_val],
                               generator=torch.Generator().manual_seed(30))
        # every split copied to the device once, so no batch crosses from the CPU to the GPU during training
        _splits[image_size] = [TensorDataset(*(tensor[subset.indices].to(device) for tensor in dataset.tensors))
                               for subset in subsets]
    return _splits[image_size]


def batch_loader(dataset, shuffle):
    """DataLoader that takes a whole batch out of the dataset with one indexing, the same as A1_T2_1.py."""
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset=dataset, sampler=BatchSampler(sampler, batch_size=batch_size, drop_last=False),
                      batch_size=None)


# Time, losses and the common sense error -------------------------------------------------------

def time_in_minutes(labels):
    # (hour, minute) rows -> minutes after 12:00, 0..719; an hour of 12 is the same as 0
    return (labels[:, 0] % 12) * 60 + labels[:, 1]


def common_sense_error(predicted_minutes, true_minutes):
    # minutes between two times the shorter way round the dial, e.g. 11:55 and 0:05 -> 10, not 710
    difference = torch.remainder(predicted_minutes - true_minutes, MINUTES_PER_DIAL)
    return torch.minimum(difference, MINUTES_PER_DIAL - difference)


# loss functions by name
losses = {'mse': nn.MSELoss, 'l1': nn.L1Loss, 'smooth_l1': nn.SmoothL1Loss}


def regression_loss(criterion, predicted_hours, true_hours, cyclic=cyclic_loss):
    if cyclic:
        # the difference brought into [-6, 6) hours: 11.9 against 0.1 is -0.2 hours, not 11.8.
        # remainder has a slope of 1 almost everywhere, so the gradient goes through unchanged
        half = HOURS_PER_DIAL / 2
        difference = torch.remainder(predicted_hours - true_hours + half, HOURS_PER_DIAL) - half
        return criterion(difference, torch.zeros_like(difference))
    # plain loss on the numbers, with its jump from 11.98 to 0 at 12:00
    return criterion(predicted_hours, true_hours)


# activation layers by name
activations = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'gelu': nn.GELU}


# the same conv blocks as A1_T2_1.py, the head ends in one linear output (the hours)
class ClockCNN(nn.Module):
    def __init__(self, num_outputs, activation='gelu', dropout=0.0, channels=(32, 64, 128, 256), kernel_size=3,
                 hidden_size=256):
        super(ClockCNN, self).__init__()
        # this padding keeps the size for an odd kernel size, the pooling halves it
        padding = kernel_size // 2
        blocks = []
        in_channels = 1
        for out_channels in channels:
            blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding),
                nn.BatchNorm2d(out_channels),
                activations[activation](),
                nn.MaxPool2d(kernel_size=2, stride=2)))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        # 4x4 grid whatever the image size, it keeps where the hands are
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.dropout = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(channels[-1] * 4 * 4, hidden_size)
        self.af = activations[activation]()
        # no activation on the output, the hours are not squashed into a range
        self.fc2 = nn.Linear(hidden_size, num_outputs)

    def forward(self, x):
        out = self.features(x)
        out = self.pool(out)
        out = out.reshape(out.size(0), -1)
        out = self.dropout(out)
        out = self.af(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out


#initializations

def xavier_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)

def kaiming_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)


# the selected optimizer
def build_optimizer(model, optimizer_name, learning_rate, momentum, weight_decay):
    if optimizer_name == 'AdamW':
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if optimizer_name == 'SGD':
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


# learning rate schedulers, stepped once per epoch; None for 'none'
def build_scheduler(optimizer, scheduler_name='none', num_epochs=num_epochs):
    if scheduler_name == 'step':
        # lr divided by 10 after half of the epochs
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, num_epochs // 2), gamma=0.1)
    if scheduler_name == 'cosine':
        # lr goes down after half a cosine wave instead, it is close to 0 in the last epoch
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    return None


def run_epoch(model, loader, criterion, cyclic, optimizer=None, description=None):
    """One pass over loader, training when an optimizer is given and only evaluating otherwise.
    Returns the mean loss, and the common sense error and true time (minutes) of every image."""
    training = optimizer is not None
    model.train(training)
    loss_sum, samples = 0.0, 0
    errors, true_minutes = [], []
    progress_bar = None if description is None else _create_step_progress_bar(len(loader), description)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            # bytes 0..255 to floats 0..1
            images = images.to(device).float().div(255)
            minutes = time_in_minutes(labels.to(device))
            # the target in hours, 0 <= hours < 12
            hours = minutes.float() / 60
            outputs = model(images).squeeze(1)
            loss = regression_loss(criterion, outputs, hours, cyclic)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # any output is a time on the dial: 12.5 h is 0:30 and -0.5 h is 11:30
            predicted_minutes = torch.remainder(outputs.detach() * 60, MINUTES_PER_DIAL)
            samples += minutes.size(0)
            loss_sum += loss.item() * minutes.size(0)
            errors.append(common_sense_error(predicted_minutes, minutes).cpu())
            true_minutes.append(minutes.cpu())
            if progress_bar is not None:
                progress_bar.update(1)
    if progress_bar is not None:
        progress_bar.close()
    return loss_sum / samples, torch.cat(errors), torch.cat(true_minutes)


# one trial with the values above; Experiment_Task2.py calls it once per trial with its own values
def run_trial(loss_name=loss_name, cyclic_loss=cyclic_loss, activation=activation, init_name=init_name,
              optimizer_name=optimizer_name, learning_rate=learning_rate, momentum=momentum,
              weight_decay=weight_decay, dropout=dropout, channels=channels, kernel_size=kernel_size,
              hidden_size=hidden_size, scheduler_name=scheduler_name,
              image_size=image_size, run_name=run_name, num_epochs=num_epochs, state_dict=None, history=None):
    # same seed at the start of every trial, so the trials compare fairly
    torch.manual_seed(30)
    model = ClockCNN(1, activation, dropout, channels, kernel_size, hidden_size)

    # selected initialization, 'default' keeps the PyTorch one
    if init_name == 'kaiming':
        model.apply(kaiming_init)
    elif init_name == 'xavier':
        model.apply(xavier_init)
    # weights of a saved trial on the disk (checkpoint), reused instead of training again
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model = model.to(device)

    # batches for training, validation and test
    train_dataset, validation_dataset, test_dataset = load_clock_splits(image_size)
    train_loader = batch_loader(train_dataset, shuffle=True)
    validation_loader = batch_loader(validation_dataset, shuffle=False)
    test_loader = batch_loader(test_dataset, shuffle=False)

    # loss, the selected optimizer and the lr scheduler (None keeps the lr fixed)
    criterion = losses[loss_name]()
    optimizer = build_optimizer(model, optimizer_name, learning_rate, momentum, weight_decay)
    scheduler = build_scheduler(optimizer, scheduler_name, num_epochs)

    # one TensorBoard folder per run
    writer = SummaryWriter(log_dir=f'runs/task2plots/{run_name}')

    # learning curves of this trial
    curves = {key: [] for key in history_keys}

    for epoch in range(num_epochs):
        # trained here unless a saved checkpoint is loaded
        if history is None:
            training_loss, training_errors, _ = run_epoch(
                model, train_loader, criterion, cyclic_loss, optimizer,
                description=f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            # next epoch's lr, after all the optimizer steps of this one
            if scheduler is not None:
                scheduler.step()
            # validation pass without gradients
            validation_loss, validation_errors, _ = run_epoch(model, validation_loader, criterion, cyclic_loss)
            training_cse = training_errors.mean().item()
            validation_cse = validation_errors.mean().item()
        else:
            # saved trial: this epoch's numbers come from the saved checkpoint, nothing is trained
            training_loss, training_cse, validation_loss, validation_cse = (history[key][epoch] for key in history_keys)

        print(f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]: '
              f'Training Loss: {training_loss:.4f}, Training Error: {training_cse:.2f} min, '
              f'Validation Loss: {validation_loss:.4f}, Validation Error: {validation_cse:.2f} min')
        for key, value in zip(history_keys, (training_loss, training_cse, validation_loss, validation_cse)):
            curves[key].append(value)

        # same tags in every run, so TensorBoard can overlay the curves
        writer.add_scalar('Loss/train', training_loss, epoch + 1)
        writer.add_scalar('Loss/validation', validation_loss, epoch + 1)
        writer.add_scalar('CommonSenseError/train', training_cse, epoch + 1)
        writer.add_scalar('CommonSenseError/validation', validation_cse, epoch + 1)

    writer.close()

    # Test the model
    test_loss, test_errors, test_minutes = run_epoch(model, test_loader, criterion, cyclic_loss)
    # the images within half an hour of 12:00, where the plain loss has its jump
    near_twelve = common_sense_error(test_minutes, 0) <= 30
    test_cse = test_errors.mean().item()
    test_cse_median = test_errors.median().item()
    test_cse_near_twelve = test_errors[near_twelve].mean().item() if near_twelve.any() else float('nan')
    test_cse_elsewhere = test_errors[~near_twelve].mean().item() if (~near_twelve).any() else float('nan')
    print(f'Test ({len(test_dataset)} images): common sense error {test_cse:.2f} min '
          f'(median {test_cse_median:.1f} min, {test_cse_near_twelve:.2f} min within 30 min of 12:00, '
          f'{test_cse_elsewhere:.2f} min elsewhere)')

    # curves and test numbers for the plots, model for the checkpoint
    return {'model': model, **curves, 'test_loss': test_loss, 'test_cse': test_cse,
            'test_cse_median': test_cse_median, 'test_cse_near_twelve': test_cse_near_twelve,
            'test_cse_elsewhere': test_cse_elsewhere}


# which loss suits the hours, and how much does the jump at 12:00 cost?
def summarize_losses(run_names, configs, results, legend_parameters=None,
                     name='clock_regression_losses.pdf', out_dir='plots/Task2'):
    """Print, per loss function with and without the cyclic loss, the last-epoch validation error and the
    test error overall, near 12:00 and elsewhere, then draw the validation common sense error curves.
    The three lists are in the same order. Returns the table rows."""
    loss_order = list(losses)
    order = sorted(range(len(run_names)),
                   key=lambda i: (configs[i]['cyclic_loss'], loss_order.index(configs[i]['loss_name'])))
    rows = []
    for i in order:
        result = results[i]
        rows.append({
            'run_name': run_names[i], 'loss_name': configs[i]['loss_name'], 'cyclic_loss': configs[i]['cyclic_loss'],
            'val_cse': result['val_cse'][-1], 'test_cse': result['test_cse'],
            'test_cse_median': result['test_cse_median'], 'test_cse_near_twelve': result['test_cse_near_twelve'],
            'test_cse_elsewhere': result['test_cse_elsewhere'],
        })

    print("\n===============================================")
    print("Regression losses, last epoch (errors in minutes, near 12 = true time within 30 min of 12:00):")
    print(f"{'loss':10s} {'cyclic':>6s} | {'val err':>7s} | {'test err':>8s} {'median':>6s} "
          f"{'near 12':>7s} {'elsewhere':>9s}")
    for row in rows:
        print(f"{row['loss_name']:10s} {'yes' if row['cyclic_loss'] else 'no':>6s} | {row['val_cse']:7.2f} | "
              f"{row['test_cse']:8.2f} {row['test_cse_median']:6.1f} "
              f"{row['test_cse_near_twelve']:7.2f} {row['test_cse_elsewhere']:9.2f}")
    best = min(rows, key=lambda row: row['val_cse'])
    print(f"Lowest validation error: {best['loss_name']}, cyclic {'yes' if best['cyclic_loss'] else 'no'}, "
          f"{best['val_cse']:.2f} min")
    print("===============================================")

    # one curve per loss, the cyclic flag in the legend
    display_names = [{'mse': 'MSE', 'l1': 'L1', 'smooth_l1': 'SmoothL1'}[row['loss_name']] for row in rows]
    labels = build_hp_legend_labels(display_names, [configs[i] for i in order],
                                    legend_parameters or {'cyclic_loss': ['cyclic:', True]})
    plot_validation_comparison(
        [('Validation common sense error (min)', [results[i]['val_cse'] for i in order])],
        labels, name=name, ylabel='', out_dir=out_dir)
    return rows


# standalone run: one trial with the values at the top
if __name__ == '__main__':
    result = run_trial()
    # learning curves, the same plot Experiment_Task2.py draws per trial
    plot_learning_curves(run_name, result['train_loss'], result['train_cse'], result['val_loss'],
                         result['val_cse'], test_acc=result['test_cse'], block=True,
                         out_dir='plots/Task2', metric_name='Common sense error', metric_unit='min')
