import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split, BatchSampler, RandomSampler, SequentialSampler
from torch.utils.tensorboard import SummaryWriter
from Library_progress_bar import _create_step_progress_bar
from Library_plotting import plot_learning_curves
from Library_plotting import format_legend_value, plot_curve_grid, plot_validation_comparison
from Library_paths import project_path

"""
A1_T2_3.py - Tell-the-time CNN, subtask 3, Multi-head: one shared convolutional backbone with two output heads,
out_hour, out_minute = model(x), trained together on the joint objective L = L_hour + alpha * L_minute.
The hour head always has 12 classes. The minute head has 60 classes or gives one number (regression), and the
number has the same kind of jump at minute 60 as the hours have at 12:00, so its loss goes the shorter way round.
The time is read back as hour * 60 + minute, so a wrong hour costs a full 60 minutes: the new weak spot of this
model is the top of every hour, where the hour label changes.
The parameters values are hard-coded here with their tuned values (the middle values of Experiment_Task2.py HP lists).
The whole code can be run by Experiment_Task2.py, which sweeps through all hyperparameters and
runs every alpha with both minute heads.
"""


# configuration of 1 run; Experiment_Task2.py passes its own values for every trial
alpha = 1.0                     # weight of the minute loss in L = L_hour + alpha * L_minute
minute_head = 'classification'  # 'classification' (60 classes) or 'regression' (one number)
activation = 'leaky_relu'       # 'relu', 'leaky_relu' or 'gelu'
init_name = 'default'           # 'default', 'xavier' or 'kaiming'
optimizer_name = 'Adam'         # 'SGD', 'Adam' or 'AdamW'
learning_rate = 0.003
momentum = 0.9                  # SGD only
weight_decay = 0.001
dropout = 0.2
channels = (64, 128, 256, 512)  # kernels per conv block of the backbone, every block halves the image
kernel_size = 3
hidden_size = 256               # width of the hidden layer of each head
scheduler_name = 'cosine'       # 'none', 'step' or 'cosine'
image_size = 75                 # 75 to prototype, 150 for the final results
run_name = 'clock75_mh'

# GPU when there is one, models and tensors go there with .to(device)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# reproducibility
torch.manual_seed(30)

# default training settings
num_epochs = 20
batch_size = 64

# the dial: 12 hours, 60 minutes each
HOURS_PER_DIAL = 12
MINUTES_PER_HOUR = 60
MINUTES_PER_DIAL = 720

# images.npy and labels.npy go in data/Clock/75 and data/Clock/150 (or straight in data/Clock)
DATA_DIR = './data/Clock'

# per-epoch numbers of a trial, the ones a checkpoint keeps
history_keys = ('train_loss', 'train_hour_acc', 'train_minute_cse', 'train_cse',
                'val_loss', 'val_hour_acc', 'val_minute_cse', 'val_cse')


# Clock data, the same files and the same split as A1_T2_1.py and A1_T2_2.py --------------------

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
    """Shuffled 80% training, 10% validation and 10% test split; seed 30 like the other two subtasks, so all
    three compare on exactly the same test images."""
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


# Time, the joint loss and the common sense error -----------------------------------------------

def time_in_minutes(labels):
    # (hour, minute) rows -> minutes after 12:00, 0..719; an hour of 12 is the same as 0
    return (labels[:, 0] % 12) * 60 + labels[:, 1]


def common_sense_error(predicted_minutes, true_minutes, dial=MINUTES_PER_DIAL):
    # minutes between two times the shorter way round the dial, e.g. 11:55 and 0:05 -> 10, not 710.
    # with dial=60 it is the error of the minute hand alone, e.g. minute 59 and minute 1 -> 2
    difference = torch.remainder(predicted_minutes - true_minutes, dial)
    return torch.minimum(difference, dial - difference)


# outputs of the minute head
minute_outputs = {'classification': MINUTES_PER_HOUR, 'regression': 1}


def minute_loss(criterion, out_minute, true_minute, minute_head):
    if minute_head == 'classification':
        return criterion(out_minute, true_minute)
    # the number is in minutes and the difference goes the shorter way round: 59 against 1 is -2 minutes, not 58.
    # plain minutes on purpose, with a 0..1 target (a fraction of the hour) this head stayed at chance at every alpha
    half = MINUTES_PER_HOUR / 2
    difference = torch.remainder(out_minute.squeeze(1) - true_minute + half, MINUTES_PER_HOUR) - half
    return criterion(difference, torch.zeros_like(difference))


def read_minute(out_minute, minute_head):
    # what the minute head says as a minute on the 60 minute dial
    if minute_head == 'classification':
        return out_minute.argmax(1).float()
    # any output is a minute on the dial: 75 is minute 15 and -15 is minute 45
    return torch.remainder(out_minute.detach().squeeze(1), MINUTES_PER_HOUR)


def error_by_minute(errors, true_minutes, bin_minutes=5):
    # mean common sense error of the images in every bin_minutes slice of the hour, by their true minute
    bins = (true_minutes % MINUTES_PER_HOUR) // bin_minutes
    return [errors[bins == b].mean().item() if (bins == b).any() else float('nan')
            for b in range(MINUTES_PER_HOUR // bin_minutes)]


# activation layers by name
activations = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'gelu': nn.GELU}


# the conv blocks of the other two subtasks are the shared backbone here, and each head is their small head again
class MultiHeadClockCNN(nn.Module):
    def __init__(self, num_minute_outputs, activation='gelu', dropout=0.0, channels=(32, 64, 128, 256), kernel_size=3,
                 hidden_size=256):
        super(MultiHeadClockCNN, self).__init__()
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

        def head(num_outputs):
            return nn.Sequential(nn.Dropout(p=dropout),
                                 nn.Linear(channels[-1] * 4 * 4, hidden_size),
                                 activations[activation](),
                                 nn.Dropout(p=dropout),
                                 nn.Linear(hidden_size, num_outputs))

        # no activation on the outputs: the cross entropy takes raw scores and the minute number is not squashed
        self.hour_head = head(HOURS_PER_DIAL)
        self.minute_head = head(num_minute_outputs)

    def forward(self, x):
        out = self.features(x)
        out = self.pool(out)
        out = out.reshape(out.size(0), -1)
        return self.hour_head(out), self.minute_head(out)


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


def run_epoch(model, loader, hour_criterion, minute_criterion, alpha, minute_head, optimizer=None, description=None):
    """One pass over loader, training when an optimizer is given and only evaluating otherwise.
    Returns the mean joint loss, the hour accuracy in %, and per image the common sense error, the error of
    the minute head alone and the true time (all in minutes)."""
    training = optimizer is not None
    model.train(training)
    loss_sum, correct_hours, samples = 0.0, 0, 0
    errors, minute_errors, true_minutes = [], [], []
    progress_bar = None if description is None else _create_step_progress_bar(len(loader), description)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            # bytes 0..255 to floats 0..1
            images = images.to(device).float().div(255)
            minutes = time_in_minutes(labels.to(device))
            # the two targets, 0 <= hour < 12 and 0 <= minute < 60
            true_hour = minutes // MINUTES_PER_HOUR
            true_minute = minutes % MINUTES_PER_HOUR
            out_hour, out_minute = model(images)
            # the joint objective
            loss = hour_criterion(out_hour, true_hour) + alpha * minute_loss(minute_criterion, out_minute, true_minute,
                                                                             minute_head)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # the two heads read back as one time for the common sense error
            predicted_hour = out_hour.argmax(1)
            predicted_minute = read_minute(out_minute, minute_head)
            samples += minutes.size(0)
            correct_hours += (predicted_hour == true_hour).sum().item()
            loss_sum += loss.item() * minutes.size(0)
            errors.append(common_sense_error(predicted_hour * MINUTES_PER_HOUR + predicted_minute, minutes).cpu())
            minute_errors.append(common_sense_error(predicted_minute, true_minute, MINUTES_PER_HOUR).cpu())
            true_minutes.append(minutes.cpu())
            if progress_bar is not None:
                progress_bar.update(1)
    if progress_bar is not None:
        progress_bar.close()
    return (loss_sum / samples, 100.0 * correct_hours / samples, torch.cat(errors), torch.cat(minute_errors),
            torch.cat(true_minutes))


# one trial with the values above; Experiment_Task2.py calls it once per trial with its own values
def run_trial(alpha=alpha, minute_head=minute_head, activation=activation, init_name=init_name,
              optimizer_name=optimizer_name, learning_rate=learning_rate, momentum=momentum,
              weight_decay=weight_decay, dropout=dropout, channels=channels, kernel_size=kernel_size,
              hidden_size=hidden_size, scheduler_name=scheduler_name,
              image_size=image_size, run_name=run_name, num_epochs=num_epochs, state_dict=None, history=None):
    # same seed at the start of every trial, so the trials compare fairly
    torch.manual_seed(30)
    model = MultiHeadClockCNN(minute_outputs[minute_head], activation, dropout, channels, kernel_size, hidden_size)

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

    # one loss per head, the selected optimizer and the lr scheduler (None keeps the lr fixed)
    hour_criterion = nn.CrossEntropyLoss()
    minute_criterion = nn.CrossEntropyLoss() if minute_head == 'classification' else nn.L1Loss()
    optimizer = build_optimizer(model, optimizer_name, learning_rate, momentum, weight_decay)
    scheduler = build_scheduler(optimizer, scheduler_name, num_epochs)

    # one TensorBoard folder per run
    writer = SummaryWriter(log_dir=project_path(f'runs/task2plots/{run_name}'))

    # learning curves of this trial
    curves = {key: [] for key in history_keys}

    for epoch in range(num_epochs):
        # trained here unless a saved checkpoint is loaded
        if history is None:
            training_loss, training_hour_acc, training_errors, training_minute_errors, _ = run_epoch(
                model, train_loader, hour_criterion, minute_criterion, alpha, minute_head, optimizer,
                description=f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            # next epoch's lr, after all the optimizer steps of this one
            if scheduler is not None:
                scheduler.step()
            # validation pass without gradients
            validation_loss, validation_hour_acc, validation_errors, validation_minute_errors, _ = run_epoch(
                model, validation_loader, hour_criterion, minute_criterion, alpha, minute_head)
            training_minute_cse = training_minute_errors.mean().item()
            training_cse = training_errors.mean().item()
            validation_minute_cse = validation_minute_errors.mean().item()
            validation_cse = validation_errors.mean().item()
        else:
            # saved trial: this epoch's numbers come from the saved checkpoint, nothing is trained
            training_loss, training_hour_acc, training_minute_cse, training_cse = (history[key][epoch]
                                                                                  for key in history_keys[:4])
            validation_loss, validation_hour_acc, validation_minute_cse, validation_cse = (history[key][epoch]
                                                                                          for key in history_keys[4:])

        print(f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]: '
              f'Training Loss: {training_loss:.4f}, Training Hour Accuracy: {training_hour_acc:.2f}%, '
              f'Training Minute Error: {training_minute_cse:.2f} min, Training Error: {training_cse:.2f} min, '
              f'Validation Loss: {validation_loss:.4f}, Validation Hour Accuracy: {validation_hour_acc:.2f}%, '
              f'Validation Minute Error: {validation_minute_cse:.2f} min, Validation Error: {validation_cse:.2f} min')
        for key, value in zip(history_keys, (training_loss, training_hour_acc, training_minute_cse, training_cse,
                                             validation_loss, validation_hour_acc, validation_minute_cse,
                                             validation_cse)):
            curves[key].append(value)

        # same tags in every run, so TensorBoard can overlay the curves
        writer.add_scalar('Loss/train', training_loss, epoch + 1)
        writer.add_scalar('Loss/validation', validation_loss, epoch + 1)
        writer.add_scalar('HourAccuracy/train', training_hour_acc, epoch + 1)
        writer.add_scalar('HourAccuracy/validation', validation_hour_acc, epoch + 1)
        writer.add_scalar('MinuteError/train', training_minute_cse, epoch + 1)
        writer.add_scalar('MinuteError/validation', validation_minute_cse, epoch + 1)
        writer.add_scalar('CommonSenseError/train', training_cse, epoch + 1)
        writer.add_scalar('CommonSenseError/validation', validation_cse, epoch + 1)

    writer.close()

    # Test the model
    test_loss, test_hour_acc, test_errors, test_minute_errors, test_minutes = run_epoch(
        model, test_loader, hour_criterion, minute_criterion, alpha, minute_head)
    # the images within half an hour of 12:00, the wrap-around the other two subtasks look at
    near_twelve = common_sense_error(test_minutes, 0) <= 30
    # the images within 5 minutes of any full hour, where the hour label changes
    near_hour = common_sense_error(test_minutes, 0, MINUTES_PER_HOUR) <= 5
    test_cse = test_errors.mean().item()
    test_cse_median = test_errors.median().item()
    test_minute_cse = test_minute_errors.mean().item()
    test_cse_near_twelve = test_errors[near_twelve].mean().item() if near_twelve.any() else float('nan')
    test_cse_near_hour = test_errors[near_hour].mean().item() if near_hour.any() else float('nan')
    test_cse_mid_hour = test_errors[~near_hour].mean().item() if (~near_hour).any() else float('nan')
    print(f'Test ({len(test_dataset)} images): common sense error {test_cse:.2f} min '
          f'(median {test_cse_median:.1f} min, {test_cse_near_twelve:.2f} min within 30 min of 12:00, '
          f'{test_cse_near_hour:.2f} min within 5 min of a full hour, {test_cse_mid_hour:.2f} min elsewhere), '
          f'hour accuracy {test_hour_acc:.2f}%, minute error {test_minute_cse:.2f} min')

    # curves and test numbers for the plots (the error and true time of every test image for the
    # error over the hour), model for the checkpoint
    return {'model': model, **curves, 'test_loss': test_loss, 'test_hour_acc': test_hour_acc,
            'test_minute_cse': test_minute_cse, 'test_cse': test_cse, 'test_cse_median': test_cse_median,
            'test_cse_near_twelve': test_cse_near_twelve, 'test_cse_near_hour': test_cse_near_hour,
            'test_cse_mid_hour': test_cse_mid_hour, 'test_errors': test_errors, 'test_minutes': test_minutes}


# how much weight does the minute loss need, and what does reading the time from two heads cost?
def summarize_alpha(run_names, configs, results, name='A1_T2_3_multi_head_HPO_Best-of-alpha.pdf',
                    out_dir='plots/Task2/HPO/All_sweeps', tradeoff_name='A1_T2_3_multi_head_HPO_alpha_tradeoff',
                    hour_boundary_name='A1_T2_3_multi_head_HPO_error_over_the_hour.pdf'):
    """Print, per minute head and alpha, the last-epoch validation error and the test error overall, near a
    full hour and elsewhere, with the hour accuracy and the minute error. Then draw 1 the validation error curves
    (one subplot per minute head), 2 one figure per minute head with what alpha trades, the hour accuracy against
    the minute error and 3 the test error over the minutes of the hour.
    The three lists are in the same order and make a full grid (every alpha with both minute heads).
    Returns the table rows."""
    heads = [head for head in minute_outputs if any(config['minute_head'] == head for config in configs)]
    alphas = sorted({config['alpha'] for config in configs})
    # trial of every (minute_head, alpha), in table order
    index = {(config['minute_head'], config['alpha']): i for i, config in enumerate(configs)}
    trial = lambda head, alpha: results[index[(head, alpha)]]
    rows = []
    for head in heads:
        for alpha in alphas:
            result = trial(head, alpha)
            rows.append({
                'run_name': run_names[index[(head, alpha)]], 'minute_head': head, 'alpha': alpha,
                'val_cse': result['val_cse'][-1], 'test_cse': result['test_cse'],
                'test_cse_median': result['test_cse_median'], 'test_cse_near_twelve': result['test_cse_near_twelve'],
                'test_cse_near_hour': result['test_cse_near_hour'], 'test_cse_mid_hour': result['test_cse_mid_hour'],
                'test_hour_acc': result['test_hour_acc'], 'test_minute_cse': result['test_minute_cse'],
            })

    print("\n===============================================")
    print("Multi-head alpha study, last epoch (errors in minutes, near hour = true time within 5 min of a full hour):")
    print(f"{'minute head':14s} {'alpha':>5s} | {'val err':>7s} | {'test err':>8s} {'median':>6s} {'near 12':>7s} "
          f"{'near hour':>9s} {'elsewhere':>9s} | {'hour acc':>8s} {'min err':>7s}")
    for row in rows:
        print(f"{row['minute_head']:14s} {row['alpha']:5.1f} | {row['val_cse']:7.2f} | {row['test_cse']:8.2f} "
              f"{row['test_cse_median']:6.1f} {row['test_cse_near_twelve']:7.2f} {row['test_cse_near_hour']:9.2f} "
              f"{row['test_cse_mid_hour']:9.2f} | {row['test_hour_acc']:8.2f} {row['test_minute_cse']:7.2f}")
    best = min(rows, key=lambda row: row['val_cse'])
    print(f"Lowest validation error: minute head {best['minute_head']}, alpha {best['alpha']}, "
          f"{best['val_cse']:.2f} min")
    print("===============================================")

    labels = [f'alpha:{format_legend_value(alpha)}' for alpha in alphas]
    titles = [f'm_head:{head}' for head in heads]
    # 1: one curve per alpha, one subplot per minute head. log axis, the errors go from about 1 to 180 min
    plot_validation_comparison(
        [(title, [trial(head, alpha)['val_cse'] for alpha in alphas]) for title, head in zip(titles, heads)],
        labels, name=name, ylabel='Validation common sense error (min)', out_dir=out_dir, yscale='log')
    # 2: what alpha trades, the hour head on the left and the minute head on the right
    for head in heads:
        plot_validation_comparison(
            [('Validation hour accuracy (%)', [trial(head, alpha)['val_hour_acc'] for alpha in alphas]),
             ('Validation minute error (min)', [trial(head, alpha)['val_minute_cse'] for alpha in alphas])],
            labels, name=f'{tradeoff_name}_{head}.pdf', ylabel='', out_dir=out_dir)
    # 3: the error over the minutes of the hour, in 5 minute slices of the true time; near a full hour shaded.
    # log axis too, on a linear one a trial that stays at chance flattens the rise near the full hour
    bin_minutes = 5
    x = [(b + 0.5) * bin_minutes for b in range(MINUTES_PER_HOUR // bin_minutes)]
    plot_curve_grid([[[error_by_minute(trial(head, alpha)['test_errors'], trial(head, alpha)['test_minutes'], bin_minutes)
                       for alpha in alphas] for head in heads]],
                    x, labels, [titles], name=hour_boundary_name, xlabel='True minutes past the full hour',
                    ylabel='Test common sense error (min)', xticks=([0, 15, 30, 45, 60], ['0', '15', '30', '45', '60']),
                    xlim=(0, MINUTES_PER_HOUR), shade=('near a full hour', [(0, 5), (55, 60)]), out_dir=out_dir,
                    yscale='log')
    return rows


# standalone run: one trial with the values at the top
if __name__ == '__main__':
    result = run_trial()
    # learning curves, the same plot Experiment_Task2.py draws per trial
    plot_learning_curves('A1_T2_3_multi_head_reference', result['train_loss'], result['train_cse'], result['val_loss'],
                         result['val_cse'], test_acc=result['test_cse'], block=True,
                         out_dir='plots/Task2/multi_head', metric_name='Common sense error', metric_unit='min',
                         hyperparams={'alpha': alpha, 'minute_head': minute_head, 'activation': activation,
                                      'init_name': init_name, 'optimizer_name': optimizer_name,
                                      'learning_rate': learning_rate, 'weight_decay': weight_decay,
                                      'dropout': dropout, 'channels': channels, 'kernel_size': kernel_size,
                                      'hidden_size': hidden_size, 'scheduler_name': scheduler_name})
