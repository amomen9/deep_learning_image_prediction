#!/usr/bin/env python
# coding: utf-8

# # Image Prediction, Task 1: MLP and CNN classifiers
# 
# This notebook holds the code of Task 1. An MLP (Multilayer Perceptron) is trained on MNIST (Modified National
# Institute of Standards and Technology digits); then an MLP and a CNN (Convolutional Neural Network) are trained
# on Fashion-MNIST, and the best Fashion-MNIST settings are moved to CIFAR-10 (Canadian Institute For Advanced
# Research, 10 classes) to see whether their gains transfer. Every network is trained, validated, tested and
# plotted - the hyperparameter sweeps themselves are run elsewhere.

# ## Source files
# 
# The code cells are the code of the three Task 1 files, merged in this order:
# 
# | File | Part of Task 1 | Section |
# | --- | --- | --- |
# | **Image_Prediction_T1_1.py** | item 1: MLP on MNIST | Task 1.1 |
# | **Image_Prediction_T1_2_1.py** | item 2: reference and configurable MLP and CNN on Fashion-MNIST | Task 1.2 |
# | **Image_Prediction_T1_2_2.py** | item 2: the CNN on CIFAR-10, transfer and early stopping | Task 1.2, CIFAR-10 |
# 
# Only imported, not copied: **Library_paths.py** (**project_path**), **Library_progress_bar.py**
# (**_create_step_progress_bar**) and **Library_plotting.py** (**plot_learning_curves**, **build_hp_legend_labels**,
# **plot_validation_comparison**). A definition that a later file repeats unchanged is written only once; the
# sweeps call these files from **Experiment_Task1.py**, which is not part of the notebook; only its **Task1** is imported,
# for the report appendix at the end. The notebook is run from
# the repository root.

# ## Notation
# 
# | Symbol | Meaning |
# | --- | --- |
# | $x$, $y$ | one input image (784 values for the MLP) and its true class |
# | $i$, $j$ | index of an image and index of a class, $K=10$ classes |
# | $z_j$ | score (logit) of class $j$ |
# | $W$, $b$, $\theta$ | weights and biases of a layer, all weights of the network |
# | $h$, $\phi$, $\Phi$ | output of a hidden layer, activation function, standard normal CDF (Cumulative Distribution Function) |
# | $N$, $B$, $E$ | images in a split, batch size, number of epochs |
# | $\eta$, $\lambda$, $p$ | learning rate, weight decay, dropout probability |
# | $n_{in}$, $n_{out}$ | inputs and outputs of a layer (fan-in and fan-out) |
# | $S$, $k$, $s$, $P$ | side of a square image or map, kernel size, stride and padding of a convolution |
# | $t$, $e^*$, $\tau$ | epoch index, best epoch so far and patience of early stopping |
# | $\mathbb{1}[\cdot]$ | 1 when the condition holds and 0 otherwise |

# ### Imports
# 
# The imports of the three files are gathered here, so that the cells below only define and run code. PyTorch and
# torchvision give the datasets, layers and optimizers; TensorBoard keeps the curves of every run and the Library
# files give the plots, the save paths and the progress bars.

# In[ ]:


import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
import torchvision
import torchvision.transforms as transforms
from torch.utils.tensorboard import SummaryWriter
from Library_progress_bar import _create_step_progress_bar
from Library_plotting import plot_learning_curves
from Library_plotting import build_hp_legend_labels, plot_validation_comparison
from Library_paths import project_path
from Experiment_only_sweeps_Task1 import Task1

# print(torch.cuda.is_available())

# ## Task 1.1: MLP on MNIST (**Image_Prediction_T1_1.py**)

# ### Seed, device and data
# 
# MNIST has 60 000 training and 10 000 test images of 28x28 gray pixels; **ToTensor** scales every pixel to $[0,1]$.
# 
# A fixed seed gives the same weights and the same batch order on every run. The cell picks the GPU (Graphics
# Processing Unit) when there is one and loads MNIST into **data/MNIST**, downloading it on the first run.

# In[ ]:

torch.manual_seed(0)

#GPU when there is one, the model and every batch go there with .to(device)
device = torch.device( 'cuda' if torch.cuda.is_available() else 'cpu')

train_dataset = torchvision.datasets.MNIST(root=project_path('data/MNIST'), train=True, download= True, 
                                                transform=transforms.ToTensor())
test_dataset = torchvision.datasets.MNIST(root=project_path('data/MNIST'), train=False, download=True, 
                                               transform=transforms.ToTensor())


# ### Hyperparameters and loaders
# 
# One epoch is $\lceil N/B\rceil$ optimizer steps, i.e. 600 steps for $N=60\,000$ and $B=100$.
# 
# The values are the best ones we found, so they are fixed here rather than swept. The cell sets the layer sizes,
# $E=30$, $\eta=10^{-3}$ and $\lambda=10^{-2}$ and wraps both sets in loaders; only the training batches are shuffled.

# In[ ]:


input_size =784
hidden_size = 500
num_classes = 10
num_epochs = 30
batch_size = 100
learning_rate = 0.001
weight_decay = 0.01

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)


# ### The MLP
# 
# $h_1=\phi(W_1x+b_1)$, $h_2=\phi(W_2h_1+b_2)$ and $z=W_3h_2+b_3$, with GELU (Gaussian Error Linear Unit)
# $\phi(u)=u\,\Phi(u)$ as the activation.
# 
# Item 1 asks for this network of the PyTorch example. **Model** has two hidden layers of 500 units with GELU and a
# linear output layer with one score per digit.

# In[ ]:


class Model(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes ):
        super(Model, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.af1 = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.af2 = nn.GELU()
        self.fc3 = nn.Linear(hidden_size , num_classes)
    def forward(self,x):
        out = self.fc1(x)
        out= self.af1(out)
        out = self.fc2(out)
        out = self.af2(out)
        out = self.fc3(out)
        return out


# ### Loss and optimizer
# 
# Cross entropy $L=-\log\big(e^{z_y}/\sum_j e^{z_j}\big)$; AdamW (Adam with decoupled Weight decay) takes the Adam
# step and also shrinks every weight by $\eta\lambda\theta$.
# 
# The training loop needs a model on the device, a loss and an optimizer. The cell creates the three of them.

# In[ ]:


model= Model(input_size, hidden_size, num_classes)
model= model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


# ### Training
# 
# For every batch: forward pass, loss $L$, backward pass for $\partial L/\partial\theta$ and one update of the optimizer.
# 
# The loss and accuracy of every epoch are kept for the learning curves. Each batch is flattened to 784 values and
# used for one update; the loss and the correct predictions are summed over the epoch and the mean loss is printed.

# In[ ]:


# per-epoch curves for the plot
train_loss =[]
train_acc = []

for epoch in range(num_epochs):
    train_loss_sum = 0.0
    train_samples = 0
    train_correct =0
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        images = images.reshape(-1, 28*28)
        outputs =model(images)

        loss = criterion( outputs, labels)

        train_loss_sum += loss.item() * labels.size(0)
        train_samples += labels.size( 0)
        #correct guesses, for the accuracy curve
        _, predicted = torch.max(outputs.data, 1)
        train_correct += (predicted == labels).sum().item( )

        optimizer.zero_grad( )
        loss.backward()
        optimizer.step()

    training_loss = train_loss_sum / train_samples
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {training_loss:.4f}')
    train_loss.append( training_loss)
    train_acc.append(100.0 * train_correct / train_samples)


# ### Testing
# 
# Accuracy $=\frac{100}{N}\sum_{i=1}^{N}\mathbb{1}\big[\arg\max_j z_{ij}=y_i\big]$, in %.
# 
# The test set is used only once, after training, so that it stays an unbiased estimate. The cell switches to
# evaluation mode, turns the gradients off and prints the test accuracy.

# In[ ]:


# Test the model
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples =0
    for images, labels in test_loader :
        images, labels = images.to(device), labels.to(device)
        images = images.reshape(-1, 28*28)
        outputs =model(images)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item( )

    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the model on the test images: {acc} %')


# ### Learning curves
# 
# The same figure is drawn for every trial of the sweeps; thus this one compares directly with them. The cell plots
# the training loss and accuracy per epoch, with the test accuracy in the title, and saves
# **plots/Task1/mnist_mlp/Image_Prediction_T1_1_mnist_mlp.pdf**.

# In[ ]:


# learning curves: The plot is the same one that Experiment_Task1.py draws for every trial.
# But only for optimal hyperparameters here (no comparison). The comparison plots are in Experiment_Task1.py,
#  which runs the sweeps and studies.
plot_learning_curves('Image_Prediction_T1_1_mnist_mlp', train_loss, train_acc, test_acc=acc, block=True, out_dir= 'plots/Task1/mnist_mlp',
                     hyperparams={'activation': 'gelu', 'optimizer_name': 'AdamW', 'learning_rate': learning_rate,
                                  'weight_decay': weight_decay, 'hidden_size': hidden_size})


# ## Task 1.2: MLP and CNN on Fashion-MNIST (**Image_Prediction_T1_2_1.py**)

# ### Data and validation split
# 
# Fashion-MNIST has the format of MNIST with 10 classes of clothing; 6 000 of its 60 000 training images are held
# out for validation.
# 
# The settings are compared on the validation set rather than on the test set. The cell loads Fashion-MNIST into
# **data/FashionMNIST** and splits it 54 000/6 000 with seed 30, so every trial gets the same split.

# In[ ]:


# GPU when there is one, models and tensors go there with .to(device)
device = torch.device( 'cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(30)

train_dataset = torchvision.datasets.FashionMNIST(root=project_path('data/FashionMNIST'), train=True, download=True,
                                                transform=transforms.ToTensor())
test_dataset = torchvision.datasets.FashionMNIST(root=project_path('data/FashionMNIST'), train=False, download=True,
                                               transform=transforms.ToTensor())
train_dataset, validation_dataset = random_split(train_dataset, [54000, 6000], generator=torch.Generator().manual_seed(30))


# ### Reference hyperparameters and loaders
# 
# These values are also the defaults of **run_trial** further down. The cell sets $E=10$, $B=100$, $\eta=10^{-3}$
# and $\lambda=0$ and builds the training, validation and test loaders.

# In[ ]:


input_size =784
hidden_size = 500
num_classes = 10
num_epochs =10
batch_size = 100
learning_rate = 0.001
weight_decay =0.0

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
validation_loader = DataLoader(dataset=validation_dataset, batch_size=batch_size, shuffle=False)


# ### Data augmentation
# 
# A random crop of the image padded by 2 pixels shifts it by up to 2 pixels; a horizontal flip mirrors it with
# probability 0.5.
# 
# The augmentation sweep needs a second transform for the training images. **build_train_transform** returns the
# crop and flip transform for **'crop_flip'** and plain **ToTensor** otherwise.

# In[ ]:


# vision transforms (torchvision core module) for the training images of a trial,
# 'none' keeps ToTensor only like the datasets above
def build_train_transform(augmentation='none'):
    if augmentation == 'crop_flip' :
        # shifts of up to 2 pixels and left-right mirroring, so the network sees more varied images
        return transforms.Compose([transforms.RandomCrop(28, padding= 2), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor()])
    return transforms.ToTensor( )


# ### The reference CNN
# 
# A convolution gives an output side $S_{out}=\lfloor (S+2P-k)/s\rfloor+1$, which is $S$ for $s=1$ and
# $P=\lfloor k/2\rfloor$; a 2x2 max pooling halves the side, so 28x28 becomes 14x14 and then 7x7.
# 
# Item 2 asks for a CNN next to the MLP, and this is the hand-written one. **CNN** has two blocks of 5x5 convolution
# (32 and 64 kernels), GELU and pooling, then dropout and a linear layer on the $64\cdot7\cdot7$ features.

# In[ ]:


class CNN(nn.Module):
    def __init__(self, num_classes ):
        super(CNN, self).__init__()
        self.layer1= nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2), #1x28x28 -> 32x28x28
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2)) #32x28x28 -> 32x14x14
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2), # 32x14x14 -> 64x14x14
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2,stride=2)) #64x14x14 -> 64x7x7
        self.dropout = nn.Dropout(p=0.2)
        self.fc = nn.Linear(64*7*7, num_classes)

    def forward(self,x):
        out = self.layer1(x)
        out = self.layer2(out)
        out= out.reshape(out.size(0),-1)
        out = self.dropout(out)
        out = self.fc(out )
        return out


# ### Initializations
# 
# Both draw $W\sim U(-a,a)$ - Xavier with $a=\sqrt{6/(n_{in}+n_{out})}$ and Kaiming with $a=\sqrt{6/n_{in}}$, which
# keeps the variance of the activations through ReLU-like (Rectified Linear Unit) layers.
# 
# The initialization is one of the swept hyperparameters, so both schemes are needed as functions. The cell creates
# the reference CNN with seed 30 and defines **xavier_init** and **kaiming_init**, which also set every bias to zero.

# In[ ]:


torch.manual_seed(30)
model = CNN(num_classes)


#initializations

def xavier_init(layer) :
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)

def kaiming_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)


# ### Reference run: setup
# 
# The reference CNN is trained once by hand, before it is made configurable. The cell applies the Kaiming
# initialization, moves the model to the device and creates the loss, AdamW and the four lists of the curves.

# In[ ]:


#model.apply(xavier_init)
model.apply(kaiming_init)
model= model.to(device)


criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


train_loss =[]
train_acc = []
val_loss = []
val_acc = []


# ### Reference run: training and validation
# 
# **model.train()** turns dropout on and **model.eval()** turns it off, so the validation numbers come from the
# whole network.
# 
# A validation pass after every epoch shows whether the network still generalizes. Each epoch trains on the 54 000
# images, then measures the loss and accuracy on the 6 000 validation images and prints both.

# In[ ]:


for epoch in range(num_epochs):
    model.train()
    training_correct = 0
    training_samples =0
    training_loss_sum = 0.0
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        # images = images.reshape(-1, 28*28)
        outputs =model(images)

        loss = criterion( outputs, labels)

        _, predicted = torch.max(outputs.data, 1)
        training_samples += labels.size(0)
        training_correct += (predicted == labels).sum().item()
        training_loss_sum += loss.item()*labels.size(0)

        optimizer.zero_grad( )
        loss.backward()
        optimizer.step()

    training_acc = 100.0 * training_correct / training_samples
    training_loss = training_loss_sum / training_samples    

    model.eval()
    with torch.no_grad():
        validation_correct = 0
        validation_samples = 0
        validation_loss_sum = 0.0
        for images, labels in validation_loader:
            images, labels = images.to(device), labels.to(device)
            # images = images.reshape(-1, 28*28)
            outputs =model(images)

            loss = criterion( outputs, labels)

            _, predicted = torch.max(outputs.data, 1)
            validation_samples += labels.size( 0)
            validation_correct += (predicted == labels).sum().item()
            validation_loss_sum += loss.item()*labels.size( 0)

        validation_acc =100.0 * validation_correct / validation_samples
        validation_loss = validation_loss_sum / validation_samples

    print(f'Epoch [{epoch+1}/{num_epochs}]: Training Loss: {training_loss:.4f}, Training Accuracy: {training_acc:.2f}%, Validation Loss: {validation_loss:.4f}, Validation Accuracy: {validation_acc:.2f}%')
    train_loss.append( training_loss)
    train_acc.append(training_acc)
    val_loss.append(validation_loss)
    val_acc.append( validation_acc)


# ### Reference run: learning curves
# 
# The curves show at a glance whether the reference run underfits or overfits. The cell draws the training and
# validation loss and accuracy and saves the figure in **plots/Task1/fashion_mnist_cnn**.

# In[ ]:


# learning curves, the same plot Experiment_Task1.py draws per trial
plot_learning_curves( 'Image_Prediction_T1_2_1_cnn_reference', train_loss, train_acc, val_loss, val_acc, block=True,
                     out_dir='plots/Task1/fashion_mnist_cnn',
                     hyperparams={'activation': 'gelu', 'init_name': 'kaiming', 'optimizer_name': 'AdamW',
                                  'learning_rate': learning_rate, 'weight_decay': weight_decay, 'dropout': 0.2,
                                  'channels': (32, 64), 'kernel_size': 5})


# ### Configuration of one trial
# 
# $\mathrm{ReLU}(u)=\max(0,u)$ and $\mathrm{LeakyReLU}(u)=\max(0.01u,u)$ are the two other activations of the sweeps.
# 
# The sweeps change one hyperparameter at a time around these tuned values. The cell lists the defaults of a trial
# (model type, optimizer, activation, initialization, dropout, depth, kernels, scheduler and augmentation) and maps
# every activation name to its layer.

# In[ ]:


# Systematic experiments: the reference networks above made configurable, one trial per call.
# Experiment_Task1.py sweeps the values; hidden_size, learning_rate, weight_decay and num_epochs come from above

# configuration of ONE trial
model_type = 'CNN'              # 'CNN' or 'MLP'
optimizer_name = 'AdamW'        # 'SGD', 'Adam' or 'AdamW'
activation = 'gelu'             # 'relu', 'leaky_relu' or 'gelu'
init_name = 'kaiming'           # 'default', 'xavier' or 'kaiming'
momentum = 0.9                  # SGD only
dropout= 0.2
n_hidden_layers= 2             # MLP depth
channels = (32, 64)             # CNN kernels per conv layer
n_conv_layers = 2               # CNN depth
kernel_size = 5                 # CNN kernel size
scheduler_name = 'none'         # 'none', 'step' or 'cosine'
augmentation = 'none'           # 'none' or 'crop_flip'
run_name ='fmnist_cnn_gelu'

# activation layers by name
activations = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'gelu': nn.GELU}


# ### Configurable MLP
# 
# Dropout sets each unit to 0 with probability $p$ during training and scales the others by $1/(1-p)$.
# 
# The MLP sweeps change its depth, width, activation and dropout. **ConfigurableMLP** stacks **n_hidden_layers**
# blocks of linear layer, activation and dropout, followed by the output layer.

# In[ ]:


# the reference MLP with its depth, width, activation and dropout as arguments
class ConfigurableMLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, activation='gelu', dropout=0.0, n_hidden_layers=2):
        super(ConfigurableMLP, self).__init__()
        #n_hidden_layers times linear + activation + dropout, then the output layer
        layers= []
        in_features = input_size
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(in_features, hidden_size), activations[activation](), nn.Dropout(dropout)]
            in_features= hidden_size
        layers.append(nn.Linear(in_features, num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self,x):
        out = self.layers(x)
        return out


# ### Configurable CNN
# 
# The CNN sweeps change its activation, dropout, kernels, kernel size and depth. **ConfigurableCNN** builds 1 to 3
# convolution blocks; an unused block stays a weightless **Identity**, so the two-block checkpoints still load, and
# a third block doubles the kernels and leaves a 3x3 map.

# In[ ]:


# the reference CNN with its activation, dropout, number and size of kernels as arguments
class ConfigurableCNN(nn.Module):
    def __init__(self, num_classes, activation='gelu' , dropout=0.0, channels=(32, 64), kernel_size=5, n_conv_layers=2):
        super(ConfigurableCNN, self).__init__()
        # this padding keeps 28x28 for an odd kernel size
        padding= kernel_size // 2
        self.layer1= nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size=kernel_size, stride=1, padding=padding),
            activations[activation](),
            nn.MaxPool2d(kernel_size=2, stride=2))
        # the depth sweep: a layer that is not used stays an Identity, it has no weights, so the two-layer
        # network keeps its saved checkpoints. The third layer doubles the kernels of the second
        self.layer2, self.layer3 = nn.Identity(), nn.Identity()
        out_channels, out_size = channels[0], 14
        if n_conv_layers >= 2:
            self.layer2 = nn.Sequential(
                nn.Conv2d(channels[0], channels[1], kernel_size= kernel_size, stride=1, padding=padding),
                activations[activation](),
                nn.MaxPool2d(kernel_size=2, stride=2))
            out_channels, out_size =channels[1], 7
        if n_conv_layers >= 3:
            self.layer3 = nn.Sequential(
                nn.Conv2d(channels[1], channels[1] * 2, kernel_size=kernel_size, stride=1, padding=padding),
                activations[activation](),
                nn.MaxPool2d(kernel_size=2, stride=2))
            out_channels, out_size = channels[1] * 2, 3
        # dropout right before the classifier head
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(out_channels * out_size * out_size, num_classes)

    def forward(self,x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out= out.reshape(out.size(0),-1)
        out = self.dropout(out)
        out = self.fc(out )
        return out


# ### Learning rate schedulers
# 
# In epoch $t$: step $\eta_t=\eta\cdot0.1^{\lfloor t/\lfloor E/2\rfloor\rfloor}$ and cosine
# $\eta_t=\frac{\eta}{2}\big(1+\cos\frac{\pi t}{E}\big)$.
# 
# The scheduler is one more option of the CNN sweeps. **build_scheduler** returns the step or the cosine scheduler,
# stepped once per epoch, or **None**, which keeps $\eta$ fixed.

# In[ ]:


# learning rate schedulers (torch.optim core module), stepped once per epoch; None for 'none'
def build_scheduler(optimizer, scheduler_name='none', num_epochs=num_epochs):
    if scheduler_name == 'step':
        # lr divided by 10 halfway through the epochs
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, num_epochs // 2), gamma=0.1)
    if scheduler_name == 'cosine':
        # lr goes down along half a cosine wave, close to 0 in the last epoch
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    return None


# ### One trial: **run_trial**
# 
# **Experiment_Task1.py** calls it once per trial, so that all trials are trained and measured alike. It builds the
# model, initialization, optimizer, scheduler and loader from its arguments, then trains, validates, tests and logs
# to TensorBoard; with a saved **state_dict** and **history** it only replays them.

# In[ ]:


# one trial with the values above; Experiment_Task1.py calls it once per trial with its own values
def run_trial(model_type=model_type, optimizer_name=optimizer_name, learning_rate= learning_rate,
              weight_decay=weight_decay, run_name=run_name, activation=activation, init_name=init_name,
              momentum=momentum, dropout=dropout, hidden_size=hidden_size, n_hidden_layers=n_hidden_layers,
              channels=channels, kernel_size=kernel_size, num_epochs=num_epochs, scheduler_name=scheduler_name,
              augmentation=augmentation, n_conv_layers=n_conv_layers, state_dict=None, history=None):
    #same seed at the start of every trial, so the trials compare fairly
    torch.manual_seed(30)

    # Create the selected model and optimizer
    if model_type == 'CNN' :
        model = ConfigurableCNN(num_classes, activation, dropout, channels, kernel_size, n_conv_layers)
    else:
        model = ConfigurableMLP(input_size, hidden_size, num_classes, activation, dropout, n_hidden_layers)
    # 'default' keeps the PyTorch initialization
    if init_name == 'kaiming':
        model.apply(kaiming_init)
    elif init_name == 'xavier' :
        model.apply(xavier_init)
    # weights of a saved trial (Experiment_Task1.py checkpoint), reused instead of trained again
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model= model.to(device)

    criterion = nn.CrossEntropyLoss()
    if optimizer_name == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # None keeps the lr fixed
    scheduler= build_scheduler(optimizer, scheduler_name , num_epochs)

    # augmented copies of the same 54000 training images, validation and test images stay as they are
    trial_train_loader = train_loader
    if augmentation != 'none':
        augmented_dataset = torchvision.datasets.FashionMNIST(root= project_path('data/FashionMNIST'), train=True, download=True,
                                                              transform= build_train_transform(augmentation))
        trial_train_loader = DataLoader(dataset=Subset(augmented_dataset, train_dataset.indices),
                                        batch_size=batch_size, shuffle=True)

    # TensorBoard writes each run to a separate folder.
    writer = SummaryWriter(log_dir=project_path(f'runs/task1plots/{run_name}'))

    train_loss =[]
    train_acc = []
    val_loss = []
    val_acc = []

    for epoch in range(num_epochs):
        # trained here unless a saved trial was handed over
        if history is None:
            model.train()
            training_correct = 0
            training_samples =0
            training_loss_sum = 0.0

            # progress bar over the batches of this epoch
            progress_bar =_create_step_progress_bar(
                len(trial_train_loader), f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            for i, (images, labels) in enumerate(trial_train_loader):
                images, labels = images.to(device), labels.to(device)
                if model_type == 'MLP' :
                    images = images.reshape(-1, 28*28)
                outputs =model(images)
                loss = criterion( outputs, labels)

                _, predicted = torch.max(outputs.data, 1)
                training_samples += labels.size(0)
                training_correct += (predicted == labels).sum().item()
                training_loss_sum += loss.item()*labels.size(0)

                optimizer.zero_grad( )
                loss.backward()
                optimizer.step()
                progress_bar.update(1)
            progress_bar.close()
            # next epoch's lr, after all the optimizer steps of this one
            if scheduler is not None :
                scheduler.step()

            training_acc = 100.0 * training_correct / training_samples
            training_loss = training_loss_sum / training_samples

            model.eval()
            with torch.no_grad():
                validation_correct = 0
                validation_samples = 0
                validation_loss_sum = 0.0

                for images, labels in validation_loader:
                    images, labels = images.to(device), labels.to(device)
                    if model_type == 'MLP' :
                        images = images.reshape(-1, 28*28)
                    outputs =model(images)
                    loss = criterion( outputs, labels)

                    _, predicted = torch.max(outputs.data, 1)
                    validation_samples += labels.size( 0)
                    validation_correct += (predicted == labels).sum().item()
                    validation_loss_sum += loss.item()*labels.size( 0)

                validation_acc =100.0 * validation_correct / validation_samples
                validation_loss = validation_loss_sum / validation_samples
        else:
            # saved trial: this epoch's numbers come from its history, nothing is trained
            training_loss, training_acc = history['train_loss'][epoch], history['train_acc'][epoch]
            validation_loss, validation_acc =history['val_loss'][epoch], history['val_acc'][epoch]

        print(
            f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]: '
            f'Training Loss: {training_loss:.4f}, '
            f'Training Accuracy: {training_acc:.2f}%, '
            f'Validation Loss: {validation_loss:.4f}, '
            f'Validation Accuracy: {validation_acc:.2f}%'
        )

        train_loss.append( training_loss)
        train_acc.append(training_acc)
        val_loss.append(validation_loss)
        val_acc.append( validation_acc)

        # Same tags in every run allow TensorBoard to overlay the curves.
        writer.add_scalar('Accuracy/train', training_acc, epoch+ 1)
        writer.add_scalar('Accuracy/validation', validation_acc, epoch + 1)
        writer.add_scalar('Loss/train', training_loss, epoch + 1)
        writer.add_scalar('Loss/validation', validation_loss, epoch + 1)

    writer.close()

    # Test the model
    model.eval()
    with torch.no_grad():
        test_correct = 0
        test_samples = 0
        for images, labels in test_loader :
            images, labels = images.to(device), labels.to(device)
            if model_type == 'MLP' :
                images = images.reshape(-1, 28*28)
            outputs =model(images)

            _, predicted = torch.max(outputs.data, 1)
            test_samples += labels.size(0)
            test_correct += (predicted == labels).sum().item()

        test_acc = 100.0 * test_correct / test_samples
        print(f'Accuracy of the network on the 10000 test images: {test_acc} %')

    # curves and test accuracy for the plots, model for the checkpoint
    return {'model': model, 'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc, 'test_acc' : test_acc}


# ## Task 1.2: transfer to CIFAR-10 (**Image_Prediction_T1_2_2.py**)

# ### Configuration of one run
# 
# **Experiment_Task1.py** passes the three best Fashion-MNIST settings here one by one; the defaults are the best one.
# The cell fixes GELU, Kaiming, AdamW, $\lambda=0$, $p=0.2$ and two blocks of 32 and 64 kernels of 5x5, without a
# scheduler or augmentation.

# In[ ]:


# configuration of ONE run; Experiment_Task1.py passes the 3 best Fashion-MNIST configs one by one
activation = 'gelu'             # 'relu', 'leaky_relu' or 'gelu'
init_name = 'kaiming'           # 'default', 'xavier' or 'kaiming'
optimizer_name = 'AdamW'        # 'SGD', 'Adam' or 'AdamW'
momentum = 0.9                  # SGD only
weight_decay =0.0
dropout= 0.2
channels = (32, 64)             # kernels per conv layer
n_conv_layers = 2               # depth
kernel_size = 5
scheduler_name = 'none'         # 'none', 'step' or 'cosine'
augmentation = 'none'           # 'none' or 'crop_flip'
run_name = 'cifar_cnn_gelu'


# ### CIFAR-10 data
# 
# CIFAR-10 has 50 000 training and 10 000 test color images of 32x32 pixels in 10 classes; 5 000 of the training
# images go to validation.
# 
# The transfer question needs a harder dataset with the same number of classes. The cell loads CIFAR-10 into
# **data/CIFAR10** and splits it 45 000/5 000 with seed 30; the device of Task 1.2 is kept.

# In[ ]:


# reproducibility
torch.manual_seed(30)

# CIFAR-10, 10% of the training images kept for validation
train_dataset = torchvision.datasets.CIFAR10(root=project_path('data/CIFAR10'), train=True, download=True,
                                                transform=transforms.ToTensor())
test_dataset = torchvision.datasets.CIFAR10(root=project_path('data/CIFAR10'), train=False, download=True,
                                               transform=transforms.ToTensor())
train_dataset, validation_dataset = random_split(train_dataset, [45000, 5000], generator=torch.Generator().manual_seed(30))


# ### Training settings and loaders
# 
# The Fashion-MNIST budget is kept, so that the two datasets compare fairly. The cell sets $E=10$, $B=100$ and
# $\eta=10^{-3}$ and builds the three loaders; the activation names of Task 1.2 are reused.

# In[ ]:


# sizes and default training settings
num_classes = 10
num_epochs =10
batch_size = 100
learning_rate = 0.001

# batches for training, test and validation
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
validation_loader = DataLoader(dataset=validation_dataset, batch_size=batch_size, shuffle=False)


# ### The CIFAR-10 CNN
# 
# The Fashion-MNIST CNN does not take 3 color channels of 32x32 pixels. This **CNN** has the same blocks with 3 input
# channels, so the maps are 16x16, 8x8 and 4x4 after one, two and three blocks; the two initializations of
# Task 1.2 are reused.

# In[ ]:


# two conv blocks and a linear classifier head
class CNN(nn.Module):
    def __init__(self, num_classes, activation='gelu' , dropout=0.0, channels=(32, 64), kernel_size=5, n_conv_layers=2):
        super(CNN, self).__init__()
        # this padding keeps 32x32 for an odd kernel size
        padding= kernel_size // 2
        self.layer1= nn.Sequential(
            nn.Conv2d(3, channels[0], kernel_size=kernel_size, stride=1, padding=padding), #3x32x32 -> 32x32x32
            activations[activation](),
            nn.MaxPool2d(kernel_size=2, stride=2)) #32x32x32 -> 32x16x16
        #the depth sweep can send one of its configs here too: a layer that is not used stays an Identity,
        # it has no weights, so the two-layer network keeps its saved checkpoints
        self.layer2, self.layer3 = nn.Identity(), nn.Identity()
        out_channels, out_size = channels[0], 16
        if n_conv_layers >= 2:
            self.layer2 = nn.Sequential(
                nn.Conv2d(channels[0], channels[1], kernel_size=kernel_size, stride=1, padding=padding), #32x16x16 -> 64x16x16
                activations[activation](),
                nn.MaxPool2d(kernel_size=2, stride=2)) #64x16x16 -> 64x8x8
            out_channels,out_size = channels[1], 8
        if n_conv_layers >= 3:
            self.layer3 = nn.Sequential(
                nn.Conv2d(channels[1], channels[1]*2, kernel_size=kernel_size, stride=1, padding=padding), #64x8x8 -> 128x8x8
                activations[activation](),
                nn.MaxPool2d(kernel_size=2, stride=2)) #128x8x8 -> 128x4x4
            out_channels, out_size = channels[1]*2, 4
        # dropout right before the classifier head
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(out_channels * out_size * out_size, num_classes)

    # conv blocks, flatten, dropout, classifier
    def forward(self,x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out= out.reshape(out.size(0),-1)
        out = self.dropout(out)
        out = self.fc(out )
        return out


# ### Augmentation for 32x32 images
# 
# One of the best Fashion-MNIST settings may use the augmentation, so it has to work on 32x32 images as well. This
# **build_train_transform** replaces the one above with a 32-pixel crop; **build_scheduler** of Task 1.2 stays as it is.

# In[ ]:


#same options as Image_Prediction_T1_2_1.py, since one of the 3 best Fashion-MNIST configs can use them
def build_train_transform(augmentation='none'):
    if augmentation == 'crop_flip' :
        # shifts of up to 2 pixels and left-right mirroring
        return transforms.Compose([transforms.RandomCrop(32, padding=2), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor()])
    return transforms.ToTensor( )


# ### One trial with early stopping
# 
# With patience $\tau$, a watch keeps the weights of its best validation epoch $e^*$ and stops at the first epoch
# $t$ with $t-e^*\ge\tau$.
# 
# This tells whether stopping early would have given a better test accuracy. **run_trial** trains like the
# Fashion-MNIST one with two optional watches, on the validation accuracy and on the validation loss; training still
# runs to epoch $E$, and every kept network is tested too.

# In[ ]:


# one trial with the values above; Experiment_Task1.py calls it once per config with its own values
def run_trial(activation=activation,init_name=init_name, optimizer_name=optimizer_name,
              learning_rate=learning_rate, momentum=momentum, weight_decay=weight_decay, dropout=dropout,
              channels=channels, kernel_size=kernel_size, run_name=run_name, num_epochs=num_epochs,
              scheduler_name=scheduler_name, augmentation=augmentation, n_conv_layers=n_conv_layers,state_dict=None,
              history=None, early_stopping_patience=None):
    # same seed at the start of every trial
    torch.manual_seed(30)
    model = CNN(num_classes, activation, dropout, channels, kernel_size, n_conv_layers)

    #selected initialization, 'default' keeps the PyTorch one
    if init_name == 'kaiming':
        model.apply(kaiming_init)
    elif init_name == 'xavier' :
        model.apply(xavier_init)
    #weights of a saved trial on the disk (checkpoint), reused instead of training again
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model= model.to(device)

    # loss and the selected optimizer
    criterion = nn.CrossEntropyLoss()
    if optimizer_name == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler= build_scheduler(optimizer, scheduler_name , num_epochs)

    # augmented copies of the same 45000 training images, validation and test images stay as they are
    trial_train_loader = train_loader
    if augmentation != 'none':
        augmented_dataset = torchvision.datasets.CIFAR10(root=project_path('data/CIFAR10'), train=True, download=True,
                                                         transform= build_train_transform(augmentation))
        trial_train_loader = DataLoader(dataset=Subset(augmented_dataset, train_dataset.indices),
                                        batch_size=batch_size, shuffle=True)

    # one TensorBoard folder per run
    writer = SummaryWriter(log_dir=project_path(f"runs/task1plots/{run_name}"))

    #learning curves of this trial
    train_loss =[]
    train_acc = []
    val_loss = []
    val_acc = []

    # early stopping, off when early_stopping_patience is None. Two watches, one on the validation accuracy
    # and one on the validation loss: each keeps the weights of its best epoch so far and stops after
    # early_stopping_patience epochs without a better one. The training itself still goes on to the last
    # epoch, so the last-epoch network of the same run is there to compare with on the test set
    watches = {}
    if early_stopping_patience is not None:
        watches = {key: {'best_epoch': 0, 'best_score': None, 'stop_epoch': None, 'state_dict': None}
                   for key in ('val_acc', 'val_loss')}
        # a saved trial has its watches in the history, with the weights they kept
        if history is not None:
            watches = history['early_stopping']


    for epoch in range(num_epochs):
        # trained here unless a saved checkpoint is loaded
        if history is None:
            model.train()
            training_correct = 0
            training_samples =0
            training_loss_sum = 0.0

            # progress bar over the batches of this epoch
            progress_bar =_create_step_progress_bar(
                len(trial_train_loader), f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            # one optimizer step per batch
            for i, (images, labels) in enumerate(trial_train_loader):
                images, labels = images.to(device), labels.to(device)
                outputs =model(images)

                loss = criterion( outputs, labels)

                _, predicted = torch.max(outputs.data, 1)
                training_samples += labels.size(0)
                training_correct += (predicted == labels).sum().item()
                training_loss_sum += loss.item()*labels.size(0)

                optimizer.zero_grad( )
                loss.backward()
                optimizer.step()
                progress_bar.update(1)
            progress_bar.close()
            # next epoch's lr, after all the optimizer steps of this one
            if scheduler is not None :
                scheduler.step()

            training_acc = 100.0 * training_correct / training_samples
            training_loss = training_loss_sum / training_samples

            # validation pass without gradients
            model.eval()
            with torch.no_grad():
                validation_correct = 0
                validation_samples = 0
                validation_loss_sum = 0.0
                for images, labels in validation_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs =model(images)

                    loss = criterion( outputs, labels)

                    _, predicted = torch.max(outputs.data, 1)
                    validation_samples += labels.size( 0)
                    validation_correct += (predicted == labels).sum().item()
                    validation_loss_sum += loss.item()*labels.size( 0)

                validation_acc =100.0 * validation_correct / validation_samples
                validation_loss = validation_loss_sum / validation_samples

            #a higher accuracy or a lower loss is better, so the loss goes in with a minus
            for key, score in (('val_acc', validation_acc), ('val_loss', -validation_loss)):
                watch = watches.get(key)
                if watch is None or watch['stop_epoch'] is not None:
                    continue
                if watch['best_score'] is None or score > watch['best_score']:
                    watch.update(best_epoch=epoch + 1, best_score=score,
                                 state_dict={name: t.detach().cpu().clone() for name, t in model.state_dict().items()})
                elif epoch + 1 - watch['best_epoch'] >= early_stopping_patience:
                    watch['stop_epoch'] = epoch + 1
        else:
            # saved trial: this epoch's numbers come from the saved checkpoint, nothing is trained
            training_loss, training_acc = history['train_loss'][epoch], history['train_acc'][epoch]
            validation_loss, validation_acc =history['val_loss'][epoch], history['val_acc'][epoch]

        # epoch summary and the curves
        print(f'Epoch [{epoch+1}/{num_epochs}]: Training Loss: {training_loss:.4f}, Training Accuracy: {training_acc:.2f}%, Validation Loss: {validation_loss:.4f}, Validation Accuracy: {validation_acc:.2f}%')
        train_loss.append( training_loss)
        train_acc.append(training_acc)
        val_loss.append(validation_loss)
        val_acc.append( validation_acc)

        #same tags in every run, so TensorBoard can overlay the curves
        writer.add_scalar( "Accuracy/train", training_acc, epoch + 1)
        writer.add_scalar("Accuracy/validation", validation_acc, epoch + 1)
        writer.add_scalar("Loss/train", training_loss, epoch + 1)
        writer.add_scalar("Loss/validation", validation_loss, epoch + 1)

    #sys.exit()
    # Test the model
    model.eval()
    with torch.no_grad():
        test_correct = 0
        test_samples = 0
        for images, labels in test_loader :
            images, labels = images.to(device), labels.to(device)
            outputs =model(images)

            _, predicted = torch.max(outputs.data, 1)
            test_samples += labels.size(0)
            test_correct += (predicted == labels).sum().item()

        test_acc = 100.0 * test_correct / test_samples
        print(f'Accuracy of the network on the 10000 test images: {test_acc} %')

        writer.close()

    # the weights every early stopping watch kept, on the same test images. A watch that never stopped ends
    # with the last epoch, but it still keeps the weights of its best one
    early_stopping = {}
    for key, watch in watches.items():
        kept_model = CNN(num_classes, activation, dropout, channels, kernel_size, n_conv_layers)
        kept_model.load_state_dict(watch['state_dict'])
        kept_model = kept_model.to(device).eval()
        kept_correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                kept_correct += (kept_model(images).argmax(1) == labels).sum().item()
        early_stopping[key] = {**watch, 'stop_epoch': watch['stop_epoch'] or num_epochs,
                               'test_acc': 100.0 * kept_correct / len(test_dataset)}
        print(f"Early stopping on {key}: stops after epoch {early_stopping[key]['stop_epoch']}, keeps epoch "
              f"{watch['best_epoch']}, test accuracy {early_stopping[key]['test_acc']} %")

    # curves and test accuracy for the plots, model for the checkpoint
    return {'model': model, 'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc, 'test_acc' : test_acc, 'early_stopping': early_stopping}


# ### Transfer table and figure
# 
# Gain = last-epoch validation accuracy of a setting minus that of the baseline, in percentage points.
# 
# This answers whether the Fashion-MNIST ranking of the best settings holds on CIFAR-10. **compare_transfer** prints
# both datasets side by side with ranks and gains and draws the validation curves of both in one figure.

# In[ ]:


# Do the gains transfer? the same configs on Fashion-MNIST and CIFAR-10 side by side
def compare_transfer(config_names, configs, fashion_results, cifar10_results, metric= 'val_acc',
                     out_dir='plots/Task1/cifar10_cnn'):
    """Print the Fashion-MNIST and CIFAR-10 numbers of the same configs next to each other and draw
    their validation curves in one figure, one subplot per dataset.

    The four lists are in the same order. The config named 'baseline' is the untuned reference the
    gains are measured against; ranks are among the other (best) configs, by last-epoch validation
    accuracy. metric: 'val_acc' or 'val_loss' for the figure. Returns the table rows."""
    best = [i for i, name in enumerate(config_names) if name != 'baseline']
    baseline = config_names.index('baseline') if 'baseline' in config_names else None

    # rank 1 = highest last-epoch validation accuracy
    def ranks(results):
        order = sorted(best, key=lambda i: results[i]['val_acc'][-1], reverse=True)
        return {i: rank for rank, i in enumerate(order , start=1)}

    fashion_ranks, cifar10_ranks = ranks(fashion_results), ranks(cifar10_results)
    rows= []
    for i, name in enumerate(config_names):
        row = {'config': name}
        for key, results, dataset_ranks in (('fashion', fashion_results, fashion_ranks),
                                            ('cifar10', cifar10_results, cifar10_ranks)):
            row[f'{key}_val'] = results[i]['val_acc'][-1]
            row[f'{key}_test']= results[i]['test_acc']
            row[f'{key}_rank']= dataset_ranks.get(i)
            # gain over the baseline, in validation accuracy points
            row[f'{key}_gain'] = None if baseline is None else row[f'{key}_val'] - results[baseline]['val_acc'][-1]
        rows.append( row)

    # '-' where a value does not apply, e.g. the rank of the baseline
    def cell(value, spec):
        return '-' if value is None else format(value, spec)

    print("\n===============================================")
    print( "Transfer from Fashion-MNIST to CIFAR-10, last-epoch accuracy in %, gain = validation minus baseline:")
    print(f"{'config':10s} | {'FM val':>7s} {'FM test':>7s} {'rank':>4s} {'gain':>6s} | "
          f"{'C10 val':>7s} {'C10 test':>8s} {'rank':>4s} {'gain':>6s}" )
    for row in rows :
        print(f"{row['config']:10s} | {row['fashion_val']:7.2f} {row['fashion_test']:7.2f} "
              f"{cell(row['fashion_rank'], 'd'):>4s} {cell(row['fashion_gain'], '+.2f'):>6s} | "
              f"{row['cifar10_val']:7.2f} {row['cifar10_test']:8.2f} "
              f"{cell(row['cifar10_rank'], 'd'):>4s} {cell(row['cifar10_gain'], '+.2f'):>6s}")
    same_ranking = all(fashion_ranks[i] == cifar10_ranks[i] for i in best)
    print(f"Same ranking of the best configs on both datasets: {'yes' if same_ranking else 'no'}")
    print("===============================================")

    #one figure, Fashion-MNIST left and CIFAR-10 right, the HPs that differ in the legend
    display_names = ['Baseline' if name == 'baseline' else name.replace('best', 'Best ') for name in config_names]
    labels = build_hp_legend_labels(display_names, configs)
    ylabel = 'Validation accuracy (%)' if metric == 'val_acc' else 'Validation loss'
    plot_validation_comparison(
        [('Fashion-MNIST', [result[metric] for result in fashion_results]),
         ( 'CIFAR-10', [result[metric] for result in cifar10_results])],
        labels, name='Image_Prediction_T1_2_cifar10_cnn_transfer_validation_curves.pdf', reference_index=baseline, ylabel=ylabel,
        # 4/5 of the report width and 2/3 of the height it had, to save space; 8 points still fits the legend
        out_dir=out_dir, fontsize=8, figsize=(5.4, 2.47))
    return rows


# ### Early stopping table
# 
# The kept networks have to be seen next to the last-epoch one. **compare_early_stopping** prints, per setting and
# watch, the stop epoch, the kept epoch, their validation and test accuracy and the test gain.

# In[ ]:


# Would stopping early have helped? the last-epoch network against the ones the early stopping watches kept
def compare_early_stopping(config_names, results, patience):
    """Print one row per config and watch: the last-epoch validation and test accuracy, the epoch the watch
    stops after, the epoch whose weights it keeps, their validation and test accuracy and the test gain.
    results come from run_trial with early_stopping_patience set, in the order of config_names."""
    print("\n===============================================")
    print(f"Early stopping on CIFAR-10 with a patience of {patience} epochs, accuracy in %, gain = test minus last-epoch test:")
    print(f"{'config':10s} | {'last val':>8s} {'test':>6s} | {'watch':8s} {'stop':>4s} {'kept':>4s} "
          f"{'val':>6s} {'test':>6s} {'gain':>6s}")
    for name, result in zip(config_names, results):
        for key, watch in result['early_stopping'].items():
            kept = watch['best_epoch']
            print(f"{name:10s} | {result['val_acc'][-1]:8.2f} {result['test_acc']:6.2f} | {key:8s} "
                  f"{watch['stop_epoch']:4d} {kept:4d} {result['val_acc'][kept - 1]:6.2f} {watch['test_acc']:6.2f} "
                  f"{watch['test_acc'] - result['test_acc']:+6.2f}")
    print("===============================================")


# ### Standalone CIFAR-10 run
# 
# The default setting is run once, to check the CIFAR-10 code without the sweeps. The cell trains and tests it and
# saves its learning curves in **plots/Task1/cifar10_cnn**.

# In[ ]:


#standalone run: one trial with the values at the top
result= run_trial()
# learning curves, the same plot Experiment_Task1.py draws per trial
plot_learning_curves('Image_Prediction_T1_2_cifar10_cnn_reference', result['train_loss'], result['train_acc'], result['val_loss'],
                     result['val_acc'], test_acc=result['test_acc'], block=True, out_dir='plots/Task1/cifar10_cnn',
                     hyperparams={'activation' : activation, 'init_name': init_name, 'optimizer_name': optimizer_name,
                                  'learning_rate': learning_rate, 'weight_decay': weight_decay, 'dropout': dropout,
                                  'channels': channels, 'kernel_size': kernel_size})


# ### Report appendix: tuned networks against their baselines
# 
# The report has a limit of 10 pages, so its appendix is kept here. **Task1** replays the whole experiment of
# **Experiment_Task1.py** from the saved checkpoints - one line per trial, no training - and draws only the two
# plots of the appendix below: the training (top) and validation (bottom) curves of the tuned MLP and CNN
# against their baselines.

# In[ ]:


Task1(report_appendix=True)

