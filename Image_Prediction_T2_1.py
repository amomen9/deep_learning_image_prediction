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
from Library_paths import project_path

"""
Image_Prediction_T2_1.py - Tell-the-time CNN, subtask 1, Classification: the time as an n-class classification problem
The parameters values are hard-coded here with their tuned values (the middle values of Experiment_Task2.py).
The whole code can be run by Experiment_Task2.py, which sweeps through all hyperparameters and through
the number of classes, by 30-minute bins (12*2=24 classes) up to one class per minute (12*60=720 classes).
"""


# configuration of 1 run; Experiment_Task2.py passes its own values for every trial
n_classes = 48                  # 720/n_classes is minutes per class. 24 is 30 min bins, 720 is 1 min
activation = 'leaky_relu'       # 'relu', 'leaky_relu' or 'gelu'
init_name ='default'           # 'default', 'xavier' or 'kaiming'
optimizer_name = 'Adam'         # 'SGD', 'Adam' or 'AdamW'
learning_rate= 0.003
momentum =0.9                  # SGD only, Adam and AdamW ignore it
weight_decay= 0.001
dropout =0.1
channels = (64, 128, 256 , 512)  # kernels per convolution block, every block halves the image with a 2x2 max pooling
kernel_size= 3
hidden_size = 256               # width of the hidden layer of the classifier head
scheduler_name = 'cosine'       # 'none', 'step' or 'cosine'
image_size= 75                 # 75 to prototype, 150 for the final results
run_name = 'clock75_cls'

#GPU when there is one + GPU supporting torch is installed
device = torch.device( 'cuda' if torch.cuda.is_available() else 'cpu')

# reproducibility
torch.manual_seed(30)

# default training settings
num_epochs= 20
batch_size= 64

# minutes on the 12-hour dial
MINUTES_PER_DIAL= 720

# images.npy and labels.npy are in data/Clock/75 and data/Clock/150
DATA_DIR = './data/Clock'

# per-epoch numbers of a trial, the ones a checkpoint keeps
history_keys = ('train_loss', 'train_acc', 'train_cse', 'val_loss', 'val_acc', 'val_cse')


#Clock data ------------------------------------------------------------------------------------

def _read_clock_arrays(image_size) :
    """images as uint8 of shape (N, 1, size, size) and labels (hour, minute) of shape (N, 2)."""
    for folder in (os.path.join(DATA_DIR, str(image_size)), os.path.join(DATA_DIR, f'{image_size}x{image_size}'),
                   DATA_DIR) :
        image_path = os.path.join(folder,'images.npy')

        if not os.path.isfile(image_path) or np.load(image_path, mmap_mode='r').shape[-1] != image_size:
            continue
        images= torch.from_numpy(np.load(image_path)).reshape(-1, 1, image_size, image_size)
        labels = torch.from_numpy(np.load(os.path.join(folder, 'labels.npy'))).long()
        if images.dtype != torch.uint8:

            images= images.float()
            images= (images / images.max() * 255).round().to(torch.uint8)
        return images, labels
    if image_size == 75:

        images, labels= _read_clock_arrays(150)
        images= torch.cat([F.avg_pool2d(chunk.float(), 2).round().to(torch.uint8) for chunk in images.split(1000)])
        return images, labels
    raise FileNotFoundError( f'No {image_size}x{image_size} images.npy found in {DATA_DIR}, '
                            f'{DATA_DIR}/{image_size} or {DATA_DIR}/{image_size}x{image_size}')


# 80/10/10 : training/validation/test
_splits= {}

def load_clock_splits(image_size=image_size):
    """Shuffled 80% training, 10% validation and 10% test split of the clock images."""
    if image_size not in _splits:
        dataset= TensorDataset(*_read_clock_arrays( image_size))
        n_train= int(0.8 * len(dataset))
        n_val= int(0.1 * len(dataset))
        # shuffling
        subsets= random_split(dataset, [n_train, n_val, len(dataset) - n_train - n_val],
                               generator=torch.Generator().manual_seed(30))
        # every split copied to the device once (still bytes, ~100 MB for 75x75), so no batch crosses
        # from the CPU to the GPU during training
        _splits[image_size]= [TensorDataset(*(tensor[subset.indices].to(device) for tensor in dataset.tensors))
                               for subset in subsets]
    return _splits[image_size]


def batch_loader( dataset, shuffle):
    """DataLoader that takes a whole batch out of the dataset with one indexing: the sampler hands over
    batch_size indices at once, and batch_size=None turns off the image-by-image collating."""
    sampler= RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset=dataset, sampler=BatchSampler(sampler, batch_size=batch_size, drop_last=False),
                      batch_size=None)



# Time, classes and the common sense error ------------------------------------------------------

def time_in_minutes(labels):

    return (labels[:, 0] % 12) * 60 + labels[:, 1]


def common_sense_error(predicted_minutes, true_minutes):

    difference = torch.remainder(predicted_minutes - true_minutes, MINUTES_PER_DIAL)
    return torch.minimum(difference, MINUTES_PER_DIAL - difference)


def class_of(minutes, n_classes):

    return minutes // (MINUTES_PER_DIAL // n_classes)


def minutes_of(classes, n_classes):

    bin_width = MINUTES_PER_DIAL // n_classes
    return classes * bin_width + (bin_width -1) / 2


# activation functions by name
activations = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'gelu': nn.GELU}


# convolution blocks, then a small classifier head
class ClockCNN(nn.Module):
    def __init__(self, num_outputs, activation='gelu', dropout=0.0, channels=( 32, 64, 128, 256), kernel_size=3,
                 hidden_size= 256):
        super( ClockCNN, self).__init__()
        # padding for the convolutional layers, so the spatial dimensions are preserved
        padding= kernel_size // 2
        blocks= []
        in_channels= 1
        for out_channels in channels:

            blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding),
                nn.BatchNorm2d(out_channels),
                activations[activation](),
                nn.MaxPool2d(kernel_size= 2, stride=2)))
            in_channels= out_channels
        self.features = nn.Sequential(*blocks)   # 1x75x75 gets 256x4x4 with 4 blocks (1x150x150 gets 256x9x9)
        #a 4x4 grid for 75x75 and for 150x150 too, so the head does not depend on the image size.
        # the grid keeps where the hands are, which a global average would throw away
        self.pool= nn.AdaptiveAvgPool2d(4 )
        self.dropout = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(channels[-1] * 4 * 4, hidden_size)
        self.af = activations[activation]( )
        self.fc2 = nn.Linear(hidden_size, num_outputs)

    def forward(self,x):
        out= self.features(x)
        out= self.pool(out)
        out= out.reshape(out.size(0),-1)
        out = self.dropout(out)
        out = self.af( self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out


#initializations

def xavier_init(layer) :
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)

def kaiming_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)


# the selected optimizer
def build_optimizer(model, optimizer_name, learning_rate , momentum, weight_decay):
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
        # lr goes down after half a cosine wave, close to 0 in the last epoch
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    return None


def run_epoch(model, loader, criterion, n_classes, optimizer=None, description=None):
    """One pass over loader, training when an optimizer is given and only evaluating otherwise.
    Returns the mean loss, the accuracy in %, and the common sense error and true time (minutes) of every image."""
    training= optimizer is not None
    model.train(training)
    loss_sum, correct, samples = 0.0, 0, 0
    errors, true_minutes = [],[]
    progress_bar= None if description is None else _create_step_progress_bar(len(loader), description)
    with torch.set_grad_enabled(training) :
        for images, labels in loader:
            # bytes 0..255 to floats 0..1
            images= images.to(device).float().div(255)
            minutes= time_in_minutes(labels.to(device))
            targets = class_of(minutes, n_classes)
            outputs =model(images)
            loss = criterion(outputs, targets)

            if training:
                optimizer.zero_grad( )
                loss.backward()
                optimizer.step()

            # the most likely class, read back as a time for the common sense error
            predicted = outputs.argmax(1)
            samples += targets.size(0)
            correct += (predicted == targets).sum().item()
            loss_sum += loss.item() * targets.size(0)
            errors.append(common_sense_error(minutes_of(predicted, n_classes), minutes).cpu())
            true_minutes.append(minutes.cpu())
            if progress_bar is not None :
                progress_bar.update(1)
    if progress_bar is not None :
        progress_bar.close()
    return loss_sum / samples, 100.0 * correct / samples, torch.cat(errors),torch.cat(true_minutes)


# one trial with the values above; Experiment_Task2.py calls it once per trial with its own values
def run_trial(n_classes=n_classes, activation=activation, init_name=init_name, optimizer_name=optimizer_name,
              learning_rate=learning_rate, momentum=momentum, weight_decay=weight_decay, dropout=dropout,
              channels=channels, kernel_size=kernel_size, hidden_size=hidden_size,
              scheduler_name=scheduler_name, image_size=image_size, run_name=run_name, num_epochs=num_epochs,
              state_dict=None, history=None):
    if MINUTES_PER_DIAL % n_classes != 0 :
        raise ValueError(f'n_classes must divide 720 into whole-minute bins, got {n_classes}')

    #same seed at the start of every trial, so the trials compare fairly
    torch.manual_seed(30)
    model = ClockCNN(n_classes, activation, dropout , channels, kernel_size, hidden_size)

    #selected initialization, 'default' keeps the PyTorch one
    if init_name == 'kaiming':
        model.apply(kaiming_init)
    elif init_name == 'xavier' :
        model.apply(xavier_init)
    #weights of a saved trial on the disk (checkpoint), reused instead of training again
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model= model.to(device)

    # batches for training, validation and test
    train_dataset, validation_dataset, test_dataset= load_clock_splits(image_size )
    train_loader= batch_loader(train_dataset, shuffle=True)
    validation_loader= batch_loader(validation_dataset, shuffle=False)
    test_loader= batch_loader(test_dataset, shuffle=False)

    #loss, the selected optimizer and the lr scheduler (None keeps the lr fixed)
    criterion = nn.CrossEntropyLoss()
    optimizer= build_optimizer(model, optimizer_name, learning_rate, momentum, weight_decay)
    scheduler= build_scheduler(optimizer, scheduler_name , num_epochs)

    # one TensorBoard folder per run
    writer = SummaryWriter(log_dir=project_path(f'runs/task2plots/{run_name}'))

    #learning curves of this trial
    curves= {key: [] for key in history_keys}

    for epoch in range(num_epochs):
        # trained here unless a saved checkpoint is loaded
        if history is None:
            training_loss, training_acc, training_errors, _ = run_epoch(
                model, train_loader,criterion, n_classes, optimizer,
                description=f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            # next epoch's lr, after all the optimizer steps of this one
            if scheduler is not None :
                scheduler.step()
            # validation pass without gradients
            validation_loss, validation_acc, validation_errors, _ = run_epoch(
                model, validation_loader, criterion, n_classes)
            training_cse= training_errors.mean().item()
            validation_cse= validation_errors.mean().item()
        else:
            # saved trial: this epoch's numbers come from the saved checkpoint, nothing is trained
            training_loss, training_acc, training_cse = (history[key][epoch] for key in history_keys[:3])
            validation_loss, validation_acc, validation_cse = (history[key][epoch] for key in history_keys[3:])

        print(f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]: '
              f'Training Loss: {training_loss:.4f}, Training Accuracy: {training_acc:.2f}%, '
              f'Training Error: {training_cse:.2f} min, '
              f'Validation Loss: {validation_loss:.4f}, Validation Accuracy: {validation_acc:.2f}%, '
              f'Validation Error: {validation_cse:.2f} min' )
        for key, value in zip(history_keys, (training_loss, training_acc, training_cse,
                                             validation_loss, validation_acc, validation_cse)):
            curves[key].append(value)

        #same tags in every run, so TensorBoard can overlay the curves
        writer.add_scalar('Loss/train', training_loss, epoch + 1)
        writer.add_scalar('Loss/validation', validation_loss, epoch + 1)
        writer.add_scalar('Accuracy/train', training_acc, epoch+ 1)
        writer.add_scalar('Accuracy/validation', validation_acc, epoch + 1)
        writer.add_scalar('CommonSenseError/train', training_cse, epoch + 1)
        writer.add_scalar('CommonSenseError/validation', validation_cse, epoch +1)

    writer.close()

    # Test the model
    test_loss, test_acc, test_errors, test_minutes = run_epoch(model, test_loader, criterion, n_classes)
    # the images within half an hour of 12:00, where the dial wraps around
    near_twelve= common_sense_error(test_minutes, 0) <= 30
    test_cse= test_errors.mean().item()
    test_cse_median= test_errors.median().item()
    test_cse_near_twelve = test_errors[near_twelve].mean().item() if near_twelve.any() else float('nan')
    print(f'Test ({len(test_dataset)} images): accuracy {test_acc:.2f}%, common sense error {test_cse:.2f} min '
          f'(median {test_cse_median:.1f} min, {test_cse_near_twelve:.2f} min within 30 min of 12:00)' )

    # curves and test numbers for the plots, model for the checkpoint
    return {'model': model, **curves, 'test_loss': test_loss, 'test_acc' : test_acc, 'test_cse': test_cse,
            'test_cse_median': test_cse_median, 'test_cse_near_twelve': test_cse_near_twelve,
            'n_train': len( train_dataset)}


# coarse to fine: what does a higher number of classes buy, and what does it cost?
def summarize_resolution( run_names, configs, results, legend_parameters=None,
                         name='Image_Prediction_T2_1_classification_HPO_Best-of-n_classes.pdf', out_dir='plots/Task2/HPO/All_sweeps'):
    """Print, per number of classes, the bin width, the training images per class, the error a model
    would still make if it always picked the right bin (bin floor), and the last-epoch validation and test
    numbers. Then draw the validation accuracy and common sense error curves side by side.
    The three lists are in the same order; the table is sorted by n_classes. Returns the table rows."""
    order = sorted(range(len(run_names)), key=lambda i: configs[i]['n_classes'] )
    rows= []
    for i in order:
        n = configs[i]['n_classes']
        bin_width = MINUTES_PER_DIAL // n
        result = results[i]
        rows.append({
            'run_name': run_names[i], 'n_classes': n, 'bin_width': bin_width,
            'images_per_class': result['n_train'] / n,
            # mean distance of the whole minutes of a bin to its middle
            'bin_floor': sum(abs(k - (bin_width - 1) / 2) for k in range(bin_width)) / bin_width,
            'val_acc': result['val_acc'][-1], 'val_cse': result['val_cse'][-1],
            'test_acc': result['test_acc'], 'test_cse': result['test_cse'],
            'test_cse_median': result['test_cse_median'],
        } )

    print("\n===============================================")
    print("Classification resolution, last epoch (errors in minutes):")
    print( f"{'classes':>7s} {'bin':>4s} {'img/cls':>7s} {'floor':>5s} | {'val acc':>7s} {'val err':>7s} | "
          f"{'test acc':>8s} {'test err':>8s} {'median':>6s}")
    for row in rows :
        print(f"{row['n_classes']:7d} {row['bin_width']:4d} {row['images_per_class']:7.1f} {row['bin_floor']:5.2f} | "
              f"{row['val_acc']:7.2f} {row['val_cse']:7.2f} | "
              f"{row['test_acc']:8.2f} {row['test_cse']:8.2f} {row['test_cse_median']:6.1f}" )
    best = min(rows, key=lambda row: row['val_cse'])
    print(f"Lowest validation error: {best['n_classes']} classes ({best['bin_width']} min bins), "
          f"{best['val_cse']:.2f} min" )
    print("===============================================")

    #one curve per number of classes, accuracy left and common sense error right
    display_names = [f"{row['bin_width']} min bins" for row in rows]
    labels = build_hp_legend_labels(display_names, [configs[i] for i in order],
                                    legend_parameters or {'n_classes': ['classes:', True]})
    plot_validation_comparison(
        [('Validation accuracy (%)', [results[i]['val_acc'] for i in order]),
         ('Validation common sense error (min)', [results[i]['val_cse'] for i in order])],
        labels, name=name, ylabel='', out_dir=out_dir)
    return rows


#standalone run: one trial with the values at the top
if __name__ == '__main__' :
    result= run_trial()
    # learning curves, the same plot Experiment_Task2.py draws per trial
    plot_learning_curves('Image_Prediction_T2_1_classification_reference', result['train_loss'], result['train_cse'], result['val_loss'],
                         result['val_cse'],test_acc=result['test_cse'], block=True,
                         out_dir='plots/Task2/classification', metric_name='Common sense error', metric_unit='min',
                         hyperparams={'n_classes': n_classes, 'activation': activation, 'init_name': init_name,
                                      'optimizer_name': optimizer_name, 'learning_rate': learning_rate,
                                      'weight_decay': weight_decay, 'dropout': dropout, 'channels': channels,
                                      'kernel_size': kernel_size, 'hidden_size': hidden_size,
                                      'scheduler_name': scheduler_name})
