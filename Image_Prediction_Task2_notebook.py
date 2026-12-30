#!/usr/bin/env python
# coding: utf-8

# # Image Prediction, Task 2: Tell-the-time network
# 
# This notebook holds the code of Task 2, a CNN (Convolutional Neural Network) that reads the time from the image of
# a clock. The time is learned in three ways: as one of $C$ classes, as one number (regression) and with two heads,
# one for the hour and one for the minute. Each network is trained on the 75x75 images, validated, tested and plotted.

# ## Source files
# 
# The code cells are the code of the three Task 2 files, merged in this order:
# 
# | File | Subtask | Section |
# | --- | --- | --- |
# | **Image_Prediction_T2_1.py** | 1: the time as $C$ classes | Task 2.1 |
# | **Image_Prediction_T2_2.py** | 2: the time in hours, with and without boundary continuity | Task 2.2 |
# | **Image_Prediction_T2_3.py** | 3: two heads with a joint loss | Task 2.3 |
# 
# Only imported, not copied: **Library_paths.py**, **Library_progress_bar.py** and **Library_plotting.py**. The three
# files repeat the same data, network and training helpers, so these are written once in Task 2.1 and used again
# later. **Experiment_Task2.py** runs the sweeps and is not part of the notebook; only its **Task2** is
# imported, for the report appendix at the end. The notebook runs from the
# repository root and needs **images.npy** and **labels.npy** in **data/Clock/150** (the 75x75 copy is made from them).

# ## Notation
# 
# | Symbol | Meaning |
# | --- | --- |
# | $x$ | one clock image |
# | $H$, $M$ | hour and minute of the label; $\hat H$, $\hat M$ predicted |
# | $m$, $\hat m$ | true and predicted time in minutes after 12:00, $0\le m<720$ |
# | $t$, $\hat t$ | true and predicted time in hours (regression) |
# | $d$ | common sense error: minutes between $\hat m$ and $m$, the short way round the dial |
# | $C$, $c$, $w$ | number of classes, class index and bin width in minutes, $w=720/C$ |
# | $z_j$ | score (logit) of class $j$ |
# | $\Delta$ | the difference the regression loss sees, in hours |
# | $L$, $\alpha$ | loss and weight of the minute loss in the joint loss |
# | $\eta$, $\lambda$, $p$ | learning rate, weight decay, dropout probability |
# | $e$, $E$, $B$ | epoch index, number of epochs, batch size |
# | $W$, $n_{in}$, $n_{out}$ | weights, inputs and outputs of a layer |
# | $\mu_B$, $\sigma_B^2$, $\gamma$, $\beta$, $\epsilon$ | batch mean and variance, learned scale and shift, small constant (batch normalization) |

# ### Imports
# 
# All imports of the three files in one place, so the cells below only define and run code. NumPy reads the image
# files, PyTorch gives the layers, losses and optimizers and the Library files give plots, save paths and progress bars.

# In[ ]:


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
from Library_plotting import format_legend_value, plot_bar_grid, plot_curve_grid
from Library_paths import project_path
from Experiment_only_sweeps_Task2 import Task2


# ## Task 2.1: classification (**Image_Prediction_T2_1.py**)

# ### Configuration of one run
# 
# $\mathrm{LeakyReLU}(u)=\max(0.01u,u)$ is the tuned activation; ReLU (Rectified Linear Unit) and GELU (Gaussian Error
# Linear Unit) are the other choices.
# 
# These are the tuned values, i.e. the middle values of the sweeps in **Experiment_Task2.py**. The cell sets $C=48$
# (15 minute bins), Adam with $\eta=0.003$ and $\lambda=10^{-3}$, $p=0.1$, four blocks of 64 to 512 kernels and 75x75 images.

# In[ ]:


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


# ### Settings and constants
# 
# The 12 hour dial has 720 minutes, so $m$ runs from 0 to 719.
# 
# All three subtasks use these settings. The cell picks the GPU (Graphics Processing Unit) when there is one, fixes
# seed 30, $E=20$, $B=64$ and the data folder and names the six numbers per epoch that a checkpoint keeps.

# In[ ]:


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


# ### Reading the clock images
# 
# In a 2x2 average pooling every 75x75 pixel is the mean of a 2x2 block of the 150x150 image.
# 
# Sometimes only the 150x150 files are on disk, but the prototypes need 75x75. **_read_clock_arrays** loads the
# images as bytes and the labels as (hour, minute) pairs and makes the 75x75 copy itself when it is missing.

# In[ ]:


def _read_clock_arrays(image_size) :
    """images as uint8 of shape (N, 1, size, size) and labels (hour, minute) of shape (N, 2)."""
    for folder in (os.path.join(DATA_DIR, str(image_size)), os.path.join(DATA_DIR, f'{image_size}x{image_size}'),
                   DATA_DIR) :
        image_path = os.path.join(folder,'images.npy')
        # mmap only reads the header, so checking the size of the 150x150 file costs nothing
        if not os.path.isfile(image_path) or np.load(image_path, mmap_mode='r').shape[-1] != image_size:
            continue
        images= torch.from_numpy(np.load(image_path)).reshape(-1, 1, image_size, image_size)
        labels = torch.from_numpy(np.load(os.path.join(folder, 'labels.npy'))).long()
        if images.dtype != torch.uint8:
            # a float copy is scaled to bytes once
            images= images.float()
            images= (images / images.max() * 255).round().to(torch.uint8)
        return images, labels
    if image_size == 75:
        # only the 150x150 copy is there: 2x2 average pooling makes the 75x75 one
        images, labels= _read_clock_arrays(150)
        images= torch.cat([F.avg_pool2d(chunk.float(), 2).round().to(torch.uint8) for chunk in images.split(1000)])
        return images, labels
    raise FileNotFoundError( f'No {image_size}x{image_size} images.npy found in {DATA_DIR}, '
                            f'{DATA_DIR}/{image_size} or {DATA_DIR}/{image_size}x{image_size}')


# ### Splits and loaders
# 
# Every subtask and every trial should see the same images. **load_clock_splits** splits 80/10/10 with seed 30 once
# per image size and copies the splits to device. And **batch_loader** takes a whole batch out with one indexing.

# In[ ]:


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


# ### Time, classes and the common sense error
# 
# $m=60\,(H \bmod 12)+M$ and $d=\min(\delta,\,720-\delta)$ with $\delta=(\hat m-m)\bmod 720$; class $c=\lfloor m/w\rfloor$
# reads back as the middle of its bin, $cw+(w-1)/2$.
# 
# The error has to go the short way round, otherwise 11:55 against 0:05 counts as 710 minutes and not 10. These four
# functions turn labels into minutes, minutes into classes and back and measure $d$.

# In[ ]:


# Time, classes and the common sense error ------------------------------------------------------

def time_in_minutes(labels):
    # (hour, minute) rows -> minutes after 12:00, 0..719; an hour of 12 is the same as 0
    return (labels[:, 0] % 12) * 60 + labels[:, 1]


def common_sense_error(predicted_minutes, true_minutes):
    # minutes between two times the shorter way round the dial, e.g. 11:55 and 0:05 -> 10, not 710
    difference = torch.remainder(predicted_minutes - true_minutes, MINUTES_PER_DIAL)
    return torch.minimum(difference, MINUTES_PER_DIAL - difference)

def class_of(minutes, n_classes):
    return minutes // (MINUTES_PER_DIAL // n_classes)


def minutes_of(classes, n_classes):
    bin_width = MINUTES_PER_DIAL // n_classes
    return classes * bin_width + (bin_width -1) / 2


# ### The network
# 
# Batch normalization gives $\gamma\,(u-\mu_B)/\sqrt{\sigma_B^2+\epsilon}+\beta$ per channel; adaptive average pooling
# then cuts any feature map into a 4x4 grid.
# 
# All three subtasks share this backbone. **ClockCNN** runs four blocks of convolution, batch normalization, activation
# and 2x2 max pooling, then the 4x4 grid, dropout, a hidden layer of 256 units and **num_outputs** outputs.

# In[ ]:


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


# ### Initializations, optimizer and scheduler
# 
# $W\sim U(-a,a)$ with $a=\sqrt{6/(n_{in}+n_{out})}$ for Xavier and $a=\sqrt{6/n_{in}}$ for Kaiming; the cosine
# schedule is $\eta_e=\frac{\eta}{2}\big(1+\cos\frac{\pi e}{E}\big)$, the step schedule divides $\eta$ by 10 after $E/2$.
# 
# These are the swept options of the training itself. The cell defines the two initializations, **build_optimizer**
# for SGD (Stochastic Gradient Descent), Adam and AdamW (Adam with decoupled Weight decay) and **build_scheduler**.

# In[ ]:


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


# ### One epoch
# 
# Cross entropy on the class of the true time, $L=-\log\big(e^{z_c}/\sum_j e^{z_j}\big)$ with $c=\lfloor m/w\rfloor$.
# 
# Training and evaluation share one loop, so one function does both. **run_epoch** trains when it gets an optimizer
# and only evaluates otherwise. It returns the mean loss, the accuracy and $d$ and $m$ of every image.

# In[ ]:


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


# ### One trial
# 
# **Experiment_Task2.py** calls this once per trial with its own values. **run_trial** builds the model with its
# optimizer and scheduler, trains and validates for $E$ epochs (or replays a saved history) and tests, also within
# 30 minutes of 12:00; it returns the curves, the test numbers and the model.

# In[ ]:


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


# ### Number of classes
# 
# The bin floor is the error left when the right bin is always picked, $\frac{1}{w}\sum_{k=0}^{w-1}\big|k-\frac{w-1}{2}\big|$
# minutes, with $k$ the whole minutes of a bin.
# 
# Finer bins lower that floor but leave fewer training images per class. **summarize_resolution** prints both next to
# the validation and test numbers for every $C$ and plots the validation curves.

# In[ ]:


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


# ### Classification run
# 
# One run with the tuned values checks the classification on its own, without the sweeps. The cell trains and tests
# it and saves the learning curves of the loss and $d$ in **plots/Task2/classification**.

# In[ ]:


#standalone run: one trial with the values at the top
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


# ## Task 2.2: regression (**Image_Prediction_T2_2.py**)

# ### Configuration of one run
# 
# The regression has its own tuned values. The cell sets the L1 loss with boundary continuity, GELU, Xavier, AdamW
# with $\eta=10^{-3}$ and $\lambda=10^{-4}$, $p=0$ and four blocks of 32 to 256 kernels.

# In[ ]:


#configuration of ONE run; Experiment_Task2.py passes its own values per trial
loss_name = 'l1'                # 'mse', 'l1' or 'smooth_l1'
boundary_continuity = True      # True: the loss sees the shortest difference on the dial, no jump at 12:00
activation = 'gelu'             # 'relu', 'leaky_relu' or 'gelu'
init_name = 'xavier'            # 'default', 'xavier' or 'kaiming'
optimizer_name = 'AdamW'        # 'SGD', 'Adam' or 'AdamW'
learning_rate = 0.001
momentum = 0.9                  # SGD only
weight_decay =0.0001
dropout =0.0
channels = (32, 64, 128, 256)   # kernels per conv block, every block halves the image with a 2x2 max pooling
kernel_size= 3
hidden_size = 256               # width of the hidden layer of the regression head
scheduler_name = 'cosine'       # 'none', 'step' or 'cosine'
image_size= 75                 # 75 to prototype, 150 for the final results
run_name ='clock75_reg'


# ### Constants of the regression
# 
# A regression has no classes, so a checkpoint keeps four numbers per epoch and not six. The cell adds the 12 hours of
# the dial and the four history keys. Data, splits and time functions of Task 2.1 stay as they are.

# In[ ]:


# reproducibility
torch.manual_seed(30)

# the dial: 12 hours, 720 minutes
HOURS_PER_DIAL= 12
MINUTES_PER_DIAL= 720

# per-epoch numbers of a trial, the ones a checkpoint keeps (no accuracy, a regression has no classes)
history_keys = ('train_loss', 'train_cse', 'val_loss', 'val_cse')


# ### Losses and boundary continuity
# 
# With continuity the loss sees $\Delta=\big((\hat t-t+6)\bmod 12\big)-6$, without it $\Delta=\hat t-t$; MSE (Mean Squared
# Error) is $\Delta^2$, L1 is $|\Delta|$ and Smooth L1 is $\Delta^2/2$ for $|\Delta|<1$ and $|\Delta|-1/2$ otherwise.
# 
# As a plain number 11:59 is almost 12 hours away from 0:00, the boundary discontinuity at 12:00. **regression_loss**
# puts one of the three losses on the wrapped difference or on the plain one.

# In[ ]:


#loss functions by name
losses = {'mse': nn.MSELoss, 'l1': nn.L1Loss, 'smooth_l1': nn.SmoothL1Loss}


def regression_loss(criterion, predicted_hours, true_hours, boundary_continuity=boundary_continuity):
    if boundary_continuity:
        # the difference brought into [-6, 6) hours: 11.9 against 0.1 is -0.2 hours, not 11.8.
        # remainder has a slope of 1 almost everywhere, so the gradient goes through unchanged
        half = HOURS_PER_DIAL / 2
        difference = torch.remainder(predicted_hours - true_hours + half, HOURS_PER_DIAL) - half
        return criterion(difference, torch.zeros_like(difference))
    # plain loss on the numbers, with the boundary discontinuity: the jump from 11.98 to 0 at 12:00
    return criterion(predicted_hours, true_hours)


# ### Error over the time of day
# 
# We want to see where on the dial the errors are, e.g. near 12:00. **error_by_time** averages $d$ of the images in
# every 30 minute slice of their true time.

# In[ ]:


def error_by_time(errors, true_minutes, bin_minutes=30):
    #mean common sense error of the images in every bin_minutes slice of the dial, by their true time
    bins = true_minutes // bin_minutes
    return [errors[bins == b].mean().item() if (bins == b).any() else float('nan')
            for b in range(MINUTES_PER_DIAL // bin_minutes )]


# ### One epoch
# 
# The target is $t=m/60$, and any output reads back as a time on the dial, $\hat m=60\,\hat t \bmod 720$; e.g. $-0.5$ h
# is 11:30.
# 
# The loop of Task 2.1 works on classes, not on one number. So this **run_epoch** trains or evaluates on hours and
# returns the mean loss and $d$ and $m$ of every image.

# In[ ]:


def run_epoch(model, loader, criterion, boundary_continuity, optimizer=None, description=None):
    """One pass over loader, training when an optimizer is given and only evaluating otherwise.
    Returns the mean loss, and the common sense error and true time (minutes) of every image."""
    training= optimizer is not None
    model.train(training)
    loss_sum, samples = 0.0, 0
    errors, true_minutes = [],[]
    progress_bar= None if description is None else _create_step_progress_bar(len(loader), description)
    with torch.set_grad_enabled(training) :
        for images, labels in loader:
            # bytes 0..255 to floats 0..1
            images= images.to(device).float().div(255)
            minutes= time_in_minutes(labels.to(device))
            # the target in hours, 0 <= hours < 12
            hours = minutes.float() / 60
            outputs = model(images).squeeze(1)
            loss = regression_loss(criterion, outputs, hours, boundary_continuity)

            if training:
                optimizer.zero_grad( )
                loss.backward()
                optimizer.step()

            # any output is a time on the dial: 12.5 h is 0:30 and -0.5 h is 11:30
            predicted_minutes = torch.remainder(outputs.detach() * 60, MINUTES_PER_DIAL)
            samples += minutes.size( 0)
            loss_sum += loss.item() * minutes.size(0)
            errors.append(common_sense_error(predicted_minutes, minutes).cpu())
            true_minutes.append(minutes.cpu())
            if progress_bar is not None :
                progress_bar.update(1)
    if progress_bar is not None :
        progress_bar.close()
    return loss_sum / samples, torch.cat(errors), torch.cat(true_minutes)


# ### One trial
# 
# The regression needs its own loss and its own test numbers. **run_trial** works like the one of Task 2.1 with a
# **ClockCNN** of one output, tests $d$ near 12:00 and elsewhere and returns $d$ and $m$ of every test image.

# In[ ]:


# one trial with the values above; Experiment_Task2.py calls it once per trial with its own values
def run_trial(loss_name=loss_name, boundary_continuity=boundary_continuity, activation=activation, init_name=init_name,
              optimizer_name=optimizer_name, learning_rate=learning_rate, momentum=momentum,
              weight_decay=weight_decay, dropout=dropout, channels=channels, kernel_size=kernel_size,
              hidden_size=hidden_size, scheduler_name= scheduler_name,
              image_size=image_size, run_name=run_name, num_epochs=num_epochs, state_dict=None, history=None):
    #same seed at the start of every trial, so the trials compare fairly
    torch.manual_seed(30)
    model = ClockCNN(1, activation,dropout, channels, kernel_size, hidden_size)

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
    criterion = losses[loss_name]( )
    optimizer= build_optimizer(model, optimizer_name, learning_rate, momentum, weight_decay)
    scheduler= build_scheduler(optimizer, scheduler_name , num_epochs)

    # one TensorBoard folder per run
    writer = SummaryWriter(log_dir=project_path(f'runs/task2plots/{run_name}'))

    #learning curves of this trial
    curves= {key: [] for key in history_keys}

    for epoch in range(num_epochs):
        # trained here unless a saved checkpoint is loaded
        if history is None:
            training_loss, training_errors, _ = run_epoch(
                model, train_loader, criterion, boundary_continuity, optimizer,
                description=f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            # next epoch's lr, after all the optimizer steps of this one
            if scheduler is not None :
                scheduler.step()
            # validation pass without gradients
            validation_loss, validation_errors, _ = run_epoch(model, validation_loader, criterion,
                                                              boundary_continuity)
            training_cse= training_errors.mean().item()
            validation_cse= validation_errors.mean().item()
        else:
            # saved trial: this epoch's numbers come from the saved checkpoint, nothing is trained
            training_loss, training_cse, validation_loss, validation_cse = (history[key][epoch] for key in history_keys )

        print(f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]: '
              f'Training Loss: {training_loss:.4f}, Training Error: {training_cse:.2f} min, '
              f'Validation Loss: {validation_loss:.4f}, Validation Error: {validation_cse:.2f} min')
        for key, value in zip(history_keys, (training_loss, training_cse, validation_loss, validation_cse)):
            curves[key].append(value)

        #same tags in every run, so TensorBoard can overlay the curves
        writer.add_scalar('Loss/train', training_loss, epoch + 1)
        writer.add_scalar('Loss/validation', validation_loss, epoch + 1)
        writer.add_scalar('CommonSenseError/train', training_cse, epoch + 1)
        writer.add_scalar('CommonSenseError/validation', validation_cse, epoch +1)

    writer.close()

    # Test the model
    test_loss, test_errors, test_minutes = run_epoch(model, test_loader, criterion, boundary_continuity)
    # the images within half an hour of 12:00, where the plain loss has its boundary discontinuity
    near_twelve= common_sense_error(test_minutes, 0) <= 30
    test_cse= test_errors.mean().item()
    test_cse_median= test_errors.median().item()
    test_cse_near_twelve = test_errors[near_twelve].mean().item() if near_twelve.any() else float('nan')
    test_cse_elsewhere = test_errors[~near_twelve].mean().item() if (~near_twelve).any() else float('nan')
    print(f'Test ({len(test_dataset)} images): common sense error {test_cse:.2f} min '
          f'(median {test_cse_median:.1f} min, {test_cse_near_twelve:.2f} min within 30 min of 12:00, '
          f'{test_cse_elsewhere:.2f} min elsewhere)')

    # curves and test numbers for the plots (the error and true time of every test image for the
    # error over the time of day), model for the checkpoint
    return {'model': model, **curves, 'test_loss': test_loss, 'test_cse': test_cse,
            'test_cse_median': test_cse_median, 'test_cse_near_twelve': test_cse_near_twelve,
            'test_cse_elsewhere': test_cse_elsewhere, 'test_errors': test_errors, 'test_minutes': test_minutes}


# ### Loss functions and continuity
# 
# This shows which loss suits the hours and what the discontinuity costs near 12:00. **summarize_losses** prints every
# loss with and without continuity per dropout, then draws the validation curves, the error near 12:00 against
# elsewhere and the error over the day.

# In[ ]:


# which loss suits the hours, and how much does the boundary discontinuity at 12:00 cost?
def summarize_losses(run_names, configs, results, legend_parameters= None,
                     name='Image_Prediction_T2_2_regression_HPO_Best-of-loss_name.pdf', out_dir='plots/Task2/HPO/All_sweeps',
                     continuity_names=('Image_Prediction_T2_2_regression_HPO_continuity_vs_discontinuity1.pdf',
                                       'Image_Prediction_T2_2_regression_HPO_continuity_vs_discontinuity2.pdf') ):
    """Print, per dropout, loss function and boundary continuity, the last-epoch validation error and the
    test error overall, near 12:00 and elsewhere. Then draw the validation error curves (one subplot per
    dropout) and the two continuity_vs_discontinuity figures, b_continuity:✗ on the left, ✓ on the right:
    1 the test error near 12:00 and elsewhere as bars, 2 the test error over the time of day.
    The three lists are in the same order and make a full grid (every loss both ways at every dropout).
    Returns the table rows."""
    loss_order= list(losses)
    display = {'mse': 'MSE', 'l1' : 'L1', 'smooth_l1': 'SmoothL1'}
    dropouts = sorted({config['dropout'] for config in configs})
    flags = sorted({config['boundary_continuity'] for config in configs})     # False first, on the left
    loss_names = [loss for loss in loss_order if any(config['loss_name'] == loss for config in configs)]
    # trial of every (dropout, boundary_continuity, loss_name), in table order: plain losses first
    index = {(config['dropout'], config['boundary_continuity'], config['loss_name']): i
             for i, config in enumerate(configs)}
    order = [index[( dropout, flag, loss)] for dropout in dropouts for flag in flags for loss in loss_names]
    rows= []
    for i in order:
        result = results[i]
        rows.append({
            'run_name': run_names[i], 'dropout': configs[i]['dropout'], 'loss_name': configs[i]['loss_name'],
            'boundary_continuity': configs[i]['boundary_continuity'],
            'val_cse': result['val_cse'][-1], 'test_cse': result['test_cse'],
            'test_cse_median': result['test_cse_median'], 'test_cse_near_twelve' : result['test_cse_near_twelve'],
            'test_cse_elsewhere': result['test_cse_elsewhere'],
        } )

    print("\n===============================================")
    print("Regression losses, last epoch (errors in minutes, near 12 = true time within 30 min of 12:00):")
    print(f"{'dropout':>7s} {'loss':10s} {'b_continuity':>12s} | {'val err':>7s} | {'test err':>8s} {'median':>6s} "
          f"{'near 12':>7s} {'elsewhere':>9s}")
    for row in rows :
        print( f"{row['dropout']:7.1f} {row['loss_name']:10s} {'yes' if row['boundary_continuity'] else 'no':>12s} | "
              f"{row['val_cse']:7.2f} | {row['test_cse']:8.2f} {row['test_cse_median']:6.1f} "
              f"{row['test_cse_near_twelve']:7.2f} {row['test_cse_elsewhere']:9.2f}")
    best = min(rows, key=lambda row: row['val_cse'])
    print( f"Lowest validation error: {best['loss_name']}, boundary continuity "
          f"{'yes' if best['boundary_continuity'] else 'no'}, dropout {best['dropout']}, {best['val_cse']:.2f} min")
    print("===============================================")

    # validation curves, one subplot per dropout: one curve per loss, the boundary_continuity flag in the legend
    combos = [(flag, loss) for flag in flags for loss in loss_names]
    labels = build_hp_legend_labels([display[loss] for _, loss in combos],
                                    [{'boundary_continuity': flag} for flag, _ in combos],
                                    legend_parameters or {'boundary_continuity' : ['b_continuity:', True]})
    plot_validation_comparison(
        [(f'drop:{format_legend_value(dropout)}', [results[index[(dropout, *combo)]]['val_cse'] for combo in combos])
         for dropout in dropouts],
        labels, name=name, ylabel='Validation common sense error (min)', out_dir=out_dir)

    # boundary discontinuity left, boundary continuity right, one row per dropout, the same y-axis everywhere;
    # the dotted line is the error of a random guess, a quarter of the dial (180 min)
    titles= [[f'b_continuity:{format_legend_value(flag)}, drop:{format_legend_value(dropout)}' for flag in flags]
              for dropout in dropouts]
    random_guess = (MINUTES_PER_DIAL / 4, 'random guess')
    trial = lambda dropout, flag, loss: results[index[(dropout, flag, loss)]]
    # 1: the error near 12:00 against the error elsewhere, per loss
    plot_bar_grid([[[[trial(dropout, flag, loss)['test_cse_near_twelve'], trial(dropout, flag, loss)['test_cse_elsewhere']]
                     for loss in loss_names] for flag in flags] for dropout in dropouts],
                  [display[loss] for loss in loss_names], ['near 12:00', 'elsewhere'], titles,
                  name=continuity_names[0], ylabel='Test common sense error (min)', reference=random_guess,
                  out_dir=out_dir)
    # 2: the error over the time of day, in half-hour slices of the true time; near 12:00 shaded
    bin_minutes = 30
    hours = [(b + 0.5) * bin_minutes / 60 for b in range(MINUTES_PER_DIAL // bin_minutes)]
    plot_curve_grid([[[error_by_time(trial(dropout, flag, loss)['test_errors'],
                                     trial(dropout, flag, loss)['test_minutes'], bin_minutes)
                       for loss in loss_names] for flag in flags] for dropout in dropouts],
                    hours, [display[loss] for loss in loss_names], titles, name=continuity_names[1],
                    xlabel='True time', ylabel='Test common sense error (min)',
                    xticks=([0, 3, 6, 9, 12], ['12:00', '3:00', '6:00','9:00', '12:00']), xlim=(0, 12),
                    reference=random_guess, shade=('near 12:00', [( 0, 0.5), (11.5, 12)]), out_dir=out_dir)
    return rows


# ### Regression run
# 
# The tuned regression is run once on its own to check it. The cell trains, tests and plots it in
# **plots/Task2/regression**.

# In[ ]:


#standalone run: one trial with the values at the top
result= run_trial()
# learning curves, the same plot Experiment_Task2.py draws per trial
plot_learning_curves( 'Image_Prediction_T2_2_regression_reference', result['train_loss'], result['train_cse'], result['val_loss'],
                     result['val_cse'],test_acc=result['test_cse'], block=True,
                     out_dir='plots/Task2/regression', metric_name='Common sense error', metric_unit='min',
                     hyperparams={'loss_name': loss_name, 'boundary_continuity': boundary_continuity,
                                  'activation': activation, 'init_name': init_name,
                                  'optimizer_name': optimizer_name, 'learning_rate': learning_rate,
                                  'weight_decay': weight_decay, 'dropout': dropout, 'channels': channels,
                                  'kernel_size': kernel_size, 'hidden_size': hidden_size,
                                  'scheduler_name': scheduler_name})


# ## Task 2.3: multi-head (**Image_Prediction_T2_3.py**)

# ### Configuration of one run
# 
# The two heads have their own tuned values. The cell sets $\alpha=1$, a minute head of 60 classes, Leaky ReLU, Adam
# with $\eta=0.003$, $p=0.2$ and four blocks of 64 to 512 kernels.

# In[ ]:


# configuration of 1 run; Experiment_Task2.py passes its own values for every trial
alpha= 1.0                     # weight of the minute loss in L= L_hour + alpha* L_minute
minute_head= 'classification'  #'classification' (60 classes) or 'regression' (one number)
activation = 'leaky_relu'       # 'relu', 'leaky_relu' or 'gelu'
init_name= 'default'           # 'default', 'xavier' or 'kaiming'
optimizer_name= 'Adam'         # 'SGD', 'Adam' or 'AdamW'
learning_rate= 0.003
momentum= 0.9                  # SGD only, ignored for Adam and AdamW
weight_decay= 0.001
dropout= 0.2
channels= (64,128, 256, 512)  # kernels per convolution block of the backbone, every block halves the image
kernel_size= 3
hidden_size= 256               # width of the hidden layer of each head
scheduler_name= 'cosine'       # 'none', 'step' or 'cosine'
image_size= 75                 # 75 to prototype, 150 for the final results
run_name= 'clock75_mh'


# ### Constants of the two heads
# 
# The heads need the 60 minutes of an hour, and a checkpoint keeps eight numbers per epoch. The cell adds both. Data,
# splits and **time_in_minutes** of Task 2.1 are used again.

# In[ ]:


# reproducibility != robustness
torch.manual_seed(30)

# the dial: 12 hours, 60 minutes each
HOURS_PER_DIAL= 12
MINUTES_PER_HOUR= 60
MINUTES_PER_DIAL= 720

# per-epoch numbers of a trial, the ones a checkpoint keeps
history_keys= ('train_loss', 'train_hour_acc', 'train_minute_cse', 'train_cse',
                'val_loss', 'val_hour_acc', 'val_minute_cse', 'val_cse')


# ### Joint loss and reading the minute
# 
# $L=L_{hour}+\alpha\,L_{minute}$; a regression minute head sees $\big((\hat M-M+30)\bmod 60\big)-30$, the short way round
# the hour.
# 
# The minute wraps at 60 like the time wraps at 12:00. **common_sense_error** now takes the length of the dial,
# **minute_loss** gives the minute loss of either head and **read_minute** turns the head output into a minute.

# In[ ]:


def common_sense_error( predicted_minutes, true_minutes, dial=MINUTES_PER_DIAL):
    # the absolute time difference between predicted time and true time taking into account
    #  modulo 12-hour wrap-around (e.g., the difference between predicted 11:55 and target 0:05
    #  is 10 minutes, not 11 hours and 50 minutes)
    difference= torch.remainder(predicted_minutes - true_minutes, dial)
    return torch.minimum(difference, dial - difference)


# outputs of the minute head
minute_outputs= {'classification': MINUTES_PER_HOUR, 'regression': 1}


def minute_loss(criterion, out_minute, true_minute, minute_head):
    if minute_head== 'classification':
        return criterion(out_minute, true_minute )
    # the number is in minutes and the difference goes the shorter way round the dial
    half= MINUTES_PER_HOUR / 2
    difference= torch.remainder(out_minute.squeeze(1) - true_minute + half, MINUTES_PER_HOUR) - half
    return criterion(difference, torch.zeros_like(difference))


# what the minute head says as a minute on the 60 minute dial
def read_minute(out_minute, minute_head):
    if minute_head== 'classification':
        return out_minute.argmax(1).float()
    # Regression: any output is a minute on the dial
    return torch.remainder(out_minute.detach().squeeze(1), MINUTES_PER_HOUR)


# ### Error over the hour
# 
# The weak spot of two heads is the full hour, where the hour label changes. **error_by_minute** averages $d$ in every
# 5 minute slice of the hour.

# In[ ]:


def error_by_minute(errors, true_minutes, bin_minutes= 5):
    # mean common sense error of the images in every bin_minutes slice of the hour, by their true minute
    bins= (true_minutes % MINUTES_PER_HOUR) // bin_minutes
    return [errors[bins== b].mean().item() if (bins== b).any() else float('nan')
            for b in range(MINUTES_PER_HOUR // bin_minutes)]


# ### The multi-head network
# 
# **out_hour, out_minute = model(x)**: one shared backbone, an hour head with 12 scores and a minute head with 60
# scores or one number.
# 
# The task description asks for one network with two outputs that are trained together. **MultiHeadClockCNN** has the blocks
# and 4x4 grid of **ClockCNN** and gives each head dropout, a hidden layer and its own output layer.

# In[ ]:


# the convolution blocks of the other two subtasks are the shared layer here
class MultiHeadClockCNN(nn.Module):
    def __init__(self, num_minute_outputs, activation='gelu', dropout=0.0, channels=(32, 64, 128, 256), kernel_size=3,
                 hidden_size= 256):
        super(MultiHeadClockCNN, self).__init__()
        # this padding keeps the size for an odd kernel size, the pooling halves it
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
        self.features= nn.Sequential( *blocks)

        self.pool= nn.AdaptiveAvgPool2d(4 )

        def head(num_outputs):
            return nn.Sequential(nn.Dropout( p=dropout),
                                 nn.Linear(channels[-1] * 4 * 4, hidden_size),
                                 activations[activation](),
                                 nn.Dropout(p=dropout),
                                 nn.Linear(hidden_size,num_outputs))

        #no activation on the outputs: the cross entropy takes raw scores and the minute number is not squashed
        self.hour_head= head(HOURS_PER_DIAL)
        self.minute_head= head(num_minute_outputs)

    def forward(self,x):
        out= self.features(x)
        out= self.pool(out)
        out= out.reshape(out.size(0),-1)
        return self.hour_head(out), self.minute_head(out)


# ### One epoch
# 
# The heads give one time $\hat m=60\hat H+\hat M$, and $d$ is measured on it.
# 
# The joint loss needs both targets in the same loop. **run_epoch** splits the true time into hour and minute, takes
# the joint loss and returns it with the hour accuracy, $d$ and the error of the minute head alone.

# In[ ]:


def run_epoch(model, loader, hour_criterion, minute_criterion, alpha, minute_head, optimizer=None, description=None):
    """One pass over loader, training when an optimizer is given and only evaluating otherwise.
    Returns the mean joint loss, the hour accuracy in %, and per image the common sense error, the error of
    the minute head alone and the true time (all in minutes)."""
    training= optimizer is not None
    model.train(training)
    loss_sum, correct_hours, samples= 0.0, 0, 0
    errors, minute_errors, true_minutes= [], [], []
    progress_bar= None if description is None else _create_step_progress_bar(len(loader), description)
    with torch.set_grad_enabled(training) :
        for images, labels in loader:
            # bytes 0..255 to floats 0..1
            images= images.to(device).float().div(255)
            minutes= time_in_minutes(labels.to(device))
            # the two targets, 0 <= hour < 12 and 0 <= minute < 60
            true_hour= minutes // MINUTES_PER_HOUR
            true_minute= minutes % MINUTES_PER_HOUR
            out_hour, out_minute= model(images)
            #the joint objective
            loss= hour_criterion(out_hour, true_hour) +alpha * minute_loss(minute_criterion, out_minute, true_minute,
                                                                             minute_head)

            if training:
                optimizer.zero_grad( )
                loss.backward()
                optimizer.step()

            # the two heads read back as one time for the common sense error
            predicted_hour= out_hour.argmax(1)
            predicted_minute= read_minute(out_minute, minute_head)
            samples += minutes.size( 0)
            correct_hours += (predicted_hour== true_hour).sum().item()
            loss_sum += loss.item() * minutes.size(0)
            errors.append(common_sense_error(predicted_hour * MINUTES_PER_HOUR + predicted_minute, minutes).cpu())
            minute_errors.append(common_sense_error(predicted_minute, true_minute, MINUTES_PER_HOUR).cpu())
            true_minutes.append(minutes.cpu())
            if progress_bar is not None :
                progress_bar.update(1)
    if progress_bar is not None :
        progress_bar.close()
    return (loss_sum / samples, 100.0 * correct_hours / samples, torch.cat(errors ), torch.cat(minute_errors),
            torch.cat(true_minutes) )


# ### One trial
# 
# The multi-head sweeps need one call per trial, like the other two subtasks. **run_trial** works like the other two
# with one loss per head and also tests $d$ within 5 minutes of a full hour and elsewhere.

# In[ ]:


# one trial with the values above; Experiment_Task2.py calls it once per trial with its own values
def run_trial(alpha=alpha, minute_head=minute_head, activation=activation, init_name=init_name,
              optimizer_name=optimizer_name, learning_rate=learning_rate, momentum=momentum,
              weight_decay=weight_decay, dropout=dropout, channels=channels, kernel_size=kernel_size,
              hidden_size=hidden_size, scheduler_name= scheduler_name,
              image_size=image_size, run_name=run_name, num_epochs=num_epochs, state_dict=None, history=None):
    #same seed at the start of every trial, so the trials compare fairly
    torch.manual_seed(30)
    model= MultiHeadClockCNN(minute_outputs[minute_head], activation, dropout, channels, kernel_size, hidden_size)

    #selected initialization, 'default' keeps the PyTorch one
    if init_name== 'kaiming':
        model.apply(kaiming_init)
    elif init_name== 'xavier' :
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

    # one loss per head, the selected optimizer and the lr scheduler (None keeps the lr fixed)
    hour_criterion= nn.CrossEntropyLoss( )
    minute_criterion= nn.CrossEntropyLoss() if minute_head== 'classification' else nn.L1Loss()
    optimizer= build_optimizer(model, optimizer_name, learning_rate, momentum, weight_decay)
    scheduler= build_scheduler(optimizer, scheduler_name , num_epochs)

    # one TensorBoard folder per run
    writer= SummaryWriter(log_dir=project_path(f'runs/task2plots/{run_name}'))

    #learning curves of this trial
    curves= {key: [] for key in history_keys}

    for epoch in range(num_epochs):
        # trained here unless a saved checkpoint is loaded
        if history is None:
            training_loss, training_hour_acc, training_errors, training_minute_errors, _= run_epoch(
                model, train_loader, hour_criterion, minute_criterion, alpha, minute_head, optimizer,
                description=f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            # next epoch's lr, after all the optimizer steps of this one
            if scheduler is not None :
                scheduler.step()
            # validation pass without gradients
            validation_loss, validation_hour_acc, validation_errors, validation_minute_errors, _= run_epoch(
                model, validation_loader, hour_criterion,minute_criterion, alpha, minute_head)
            training_minute_cse= training_minute_errors.mean().item()
            training_cse= training_errors.mean().item()
            validation_minute_cse= validation_minute_errors.mean().item( )
            validation_cse= validation_errors.mean().item()
        else:
            # saved trial: this epoch's numbers come from the saved checkpoint, nothing is trained
            training_loss, training_hour_acc, training_minute_cse,training_cse= (history[key][epoch]
                                                                                  for key in history_keys[:4])
            validation_loss, validation_hour_acc, validation_minute_cse, validation_cse= (history[key][epoch]
                                                                                          for key in history_keys[4:])

        print(f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]: '
              f'Training Loss: {training_loss:.4f}, Training Hour Accuracy: {training_hour_acc:.2f}%, '
              f'Training Minute Error: {training_minute_cse:.2f} min, Training Error: {training_cse:.2f} min, '
              f'Validation Loss: {validation_loss:.4f}, Validation Hour Accuracy: {validation_hour_acc:.2f}%, '
              f'Validation Minute Error: {validation_minute_cse:.2f} min, Validation Error: {validation_cse:.2f} min' )
        for key, value in zip(history_keys, (training_loss, training_hour_acc, training_minute_cse, training_cse,
                                             validation_loss , validation_hour_acc, validation_minute_cse,
                                             validation_cse )):
            curves[key].append(value)

        #same tags in every run, so TensorBoard can overlay the curves
        writer.add_scalar('Loss/train', training_loss, epoch + 1)
        writer.add_scalar('Loss/validation', validation_loss, epoch + 1)
        writer.add_scalar('HourAccuracy/train', training_hour_acc, epoch + 1)
        writer.add_scalar('HourAccuracy/validation', validation_hour_acc, epoch + 1)
        writer.add_scalar('MinuteError/train', training_minute_cse, epoch + 1)
        writer.add_scalar('MinuteError/validation', validation_minute_cse, epoch + 1)
        writer.add_scalar('CommonSenseError/train', training_cse, epoch + 1)
        writer.add_scalar('CommonSenseError/validation', validation_cse, epoch +1)

    writer.close()

    # Test the model
    test_loss, test_hour_acc, test_errors, test_minute_errors, test_minutes= run_epoch(
        model, test_loader, hour_criterion, minute_criterion, alpha, minute_head)
    # the images within half an hour of 12:00, the wrap-around the other two subtasks look at
    near_twelve= common_sense_error(test_minutes, 0) <= 30
    # the images within 5 minutes of any full hour, where the hour label changes
    near_hour= common_sense_error(test_minutes, 0, MINUTES_PER_HOUR) <= 5
    test_cse= test_errors.mean().item()
    test_cse_median= test_errors.median().item()
    test_minute_cse= test_minute_errors.mean().item()
    test_cse_near_twelve= test_errors[near_twelve].mean().item() if near_twelve.any() else float('nan')
    test_cse_near_hour= test_errors[near_hour].mean().item() if near_hour.any() else float('nan')
    test_cse_mid_hour= test_errors[~near_hour].mean().item() if (~near_hour).any() else float('nan')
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


# ### Weight of the minute loss
# 
# A larger $\alpha$ helps the minute head and can cost the hour head. **summarize_alpha** prints every $\alpha$ for both
# minute heads and draws the validation error, the hour accuracy against the minute error and the error over the hour.

# In[ ]:


# how much weight does the minute loss need, and what does reading the time from two heads cost?
def summarize_alpha(run_names, configs, results, name='Image_Prediction_T2_3_multi_head_HPO_Best-of-alpha.pdf',
                    out_dir='plots/Task2/HPO/All_sweeps', tradeoff_name= 'Image_Prediction_T2_3_multi_head_HPO_alpha_tradeoff',
                    hour_boundary_name='Image_Prediction_T2_3_multi_head_HPO_error_over_the_hour.pdf'):
    """Print, per minute head and alpha, the last-epoch validation error and the test error overall, near a
    full hour and elsewhere, with the hour accuracy and the minute error. Then draw 1 the validation error curves
    (one subplot per minute head), 2 one figure per minute head with what alpha trades, the hour accuracy against
    the minute error and 3 the test error over the minutes of the hour.
    The three lists are in the same order and make a full grid (every alpha with both minute heads).
    Returns the table rows."""
    heads= [head for head in minute_outputs if any(config['minute_head']== head for config in configs)]
    alphas= sorted({config['alpha'] for config in configs})
    #trial of every (minute_head, alpha), in table order
    index= {(config['minute_head'], config['alpha']): i for i, config in enumerate(configs)}
    trial= lambda head, alpha: results[index[(head, alpha)]]
    rows= []
    for head in heads:
        for alpha in alphas :
            result= trial(head, alpha)
            rows.append({
                'run_name': run_names[index[(head, alpha)]], 'minute_head': head, 'alpha': alpha,
                'val_cse': result['val_cse'][-1], 'test_cse': result['test_cse'],
                'test_cse_median': result['test_cse_median'], 'test_cse_near_twelve' : result['test_cse_near_twelve'],
                'test_cse_near_hour': result['test_cse_near_hour'], 'test_cse_mid_hour': result['test_cse_mid_hour'],
                'test_hour_acc': result['test_hour_acc'], 'test_minute_cse': result['test_minute_cse'],
            } )

    print("\n===============================================")
    print("Multi-head alpha study, last epoch (errors in minutes, near hour= true time within 5 min of a full hour):")
    print(f"{'minute head':14s} {'alpha':>5s} | {'val err':>7s} | {'test err':>8s} {'median':>6s} {'near 12':>7s} "
          f"{'near hour':>9s} {'elsewhere':>9s} | {'hour acc':>8s} {'min err':>7s}")
    for row in rows :
        print(f"{row['minute_head']:14s} {row['alpha']:5.1f} | {row['val_cse']:7.2f} | {row['test_cse']:8.2f} "
              f"{row['test_cse_median']:6.1f} {row['test_cse_near_twelve']:7.2f} {row['test_cse_near_hour']:9.2f} "
              f"{row['test_cse_mid_hour']:9.2f} | {row['test_hour_acc']:8.2f} {row['test_minute_cse']:7.2f}")
    best= min(rows, key=lambda row: row['val_cse'])
    print(f"Lowest validation error: minute head {best['minute_head']}, alpha {best['alpha']}, "
          f"{best['val_cse']:.2f} min" )
    print("===============================================")

    labels= [f'alpha:{format_legend_value(alpha)}' for alpha in alphas]
    titles= [f'm_head:{head}' for head in heads]
    #1: one curve per alpha, one subplot per minute head. log axis, the errors go from about 1 to 180 min
    plot_validation_comparison(
        [(title, [trial(head, alpha)['val_cse'] for alpha in alphas]) for title, head in zip(titles, heads)],
        labels, name=name, ylabel='Validation common sense error (min)', out_dir=out_dir, yscale='log')
    # 2: what alpha trades, the hour head on the left and the minute head on the right
    for head in heads:
        plot_validation_comparison(
            [( 'Validation hour accuracy (%)', [trial(head, alpha)['val_hour_acc'] for alpha in alphas]),
             ('Validation minute error (min)', [trial(head, alpha)['val_minute_cse'] for alpha in alphas])],
            labels, name=f'{tradeoff_name}_{head}.pdf', ylabel='', out_dir=out_dir)
    # 3: the error over the minutes of the hour, in 5 minute slices of the true time; near a full hour shaded.
    # log axis too, on a linear one a trial that stays at chance flattens the rise near the full hour
    bin_minutes= 5
    x= [(b + 0.5) * bin_minutes for b in range(MINUTES_PER_HOUR // bin_minutes)]
    plot_curve_grid([[[error_by_minute(trial(head, alpha)['test_errors'], trial(head, alpha)['test_minutes'], bin_minutes)
                       for alpha in alphas] for head in heads]],
                    x, labels, [titles], name=hour_boundary_name, xlabel='True minutes past the full hour',
                    ylabel='Test common sense error (min)', xticks=([0, 15, 30, 45, 60], ['0', '15', '30', '45', '60']),
                    xlim=(0, MINUTES_PER_HOUR), shade=('near a full hour', [(0, 5), (55, 60)]), out_dir=out_dir,
                    yscale='log')
    return rows


# ### Multi-head run
# 
# And last, the tuned two-head network is run once on its own. The cell trains, tests and plots it in
# **plots/Task2/multi_head**.

# In[ ]:


#standalone run: one trial with the values at the top
result= run_trial()
# learning curves, the same plot Experiment_Task2.py draws per trial
plot_learning_curves('Image_Prediction_T2_3_multi_head_reference', result['train_loss'], result['train_cse'], result['val_loss'],
                     result['val_cse'],test_acc=result['test_cse'], block=True,
                     out_dir='plots/Task2/multi_head', metric_name= 'Common sense error', metric_unit='min',
                     hyperparams={'alpha': alpha, 'minute_head': minute_head, 'activation': activation,
                                  'init_name': init_name , 'optimizer_name': optimizer_name,
                                  'learning_rate': learning_rate, 'weight_decay': weight_decay,
                                  'dropout': dropout, 'channels': channels, 'kernel_size': kernel_size,
                                  'hidden_size': hidden_size, 'scheduler_name': scheduler_name})


# ### Report appendix: Task 2 tables and plots
# 
# The report has a limit of 10 pages, so its appendix is reproduced here. **Task2** replays the whole experiment
# of **Experiment_Task2.py** from the saved checkpoints, one line per trial and no training. It prints the sweep
# table and the nine finals at 150x150, and draws the resolution curves, the errors near 12:00 per loss and the
# best finals below the cell.

# In[ ]:


Task2(report_appendix=True)

