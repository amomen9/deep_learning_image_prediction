import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import sys
from Library_plotting import plot_learning_curves
from torch.utils.data import Subset
from torch.utils.tensorboard import SummaryWriter
from Library_progress_bar import _create_step_progress_bar

"""
A1_T1_2_1.py - The two reference networks for Fashion-MNIST, an MLP and a CNN (on its own it trains the CNN)
The parameters are hard-coded here with their optimal values found.
The whole code can be run by Experiment_Task1.py, which sweeps through all hyperparameters of both networks.
"""


# GPU when there is one, models and tensors go there with .to(device)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(30)

train_dataset = torchvision.datasets.FashionMNIST(root='./data/FashionMNIST', train=True, download=True,
                                                transform=transforms.ToTensor())
test_dataset = torchvision.datasets.FashionMNIST(root='./data/FashionMNIST', train=False, download=True,
                                               transform=transforms.ToTensor())
train_dataset, validation_dataset = random_split(train_dataset, [54000, 6000], generator=torch.Generator().manual_seed(30))

input_size = 784
hidden_size = 500
num_classes = 10
num_epochs = 10
batch_size = 100
learning_rate = 0.001
weight_decay = 0.01

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
validation_loader = DataLoader(dataset=validation_dataset, batch_size=batch_size, shuffle=False)


# vision transforms (torchvision core module) for the training images of a trial,
# 'none' keeps ToTensor only like the datasets above
def build_train_transform(augmentation='none'):
    if augmentation == 'crop_flip':
        # shifts of up to 2 pixels and left-right mirroring, so the network sees more varied images
        return transforms.Compose([transforms.RandomCrop(28, padding=2), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor()])
    return transforms.ToTensor()


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.af1 = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.af2 = nn.GELU()
        self.fc3 = nn.Linear(hidden_size, num_classes)
    def forward(self, x):
        out = self.fc1(x)
        out = self.af1(out)
        out = self.fc2(out)
        out = self.af2(out)
        out = self.fc3(out)
        return out


class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2), #1x28x28 -> 32x28x28
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2)) #32x28x28 -> 32x14x14
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2), #32x14x14 -> 64x14x14
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2)) #64x14x14 -> 64x7x7
        self.dropout = nn.Dropout(p=0.2)
        self.fc = nn.Linear(64*7*7, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

torch.manual_seed(30)
model = CNN(num_classes)


#initializations

def xavier_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        
def kaiming_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)


# reference CNN run, only when this file runs on its own (or as a notebook); importing it for run_trial skips it
if __name__ == '__main__':
    #model.apply(xavier_init)
    model.apply(kaiming_init)
    model = model.to(device)


    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


    train_loss = []
    train_acc = []
    val_loss = []
    val_acc = []


    for epoch in range(num_epochs):
        model.train()
        training_correct = 0
        training_samples = 0
        training_loss_sum = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            #images = images.reshape(-1, 28*28)
            outputs = model(images)

            loss = criterion(outputs, labels)

            _, predicted = torch.max(outputs.data, 1)
            training_samples += labels.size(0)
            training_correct += (predicted == labels).sum().item()
            training_loss_sum += loss.item()*labels.size(0)

            optimizer.zero_grad()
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
                #images = images.reshape(-1, 28*28)
                outputs = model(images)

                loss = criterion(outputs, labels)

                _, predicted = torch.max(outputs.data, 1)
                validation_samples += labels.size(0)
                validation_correct += (predicted == labels).sum().item()
                validation_loss_sum += loss.item()*labels.size(0)

            validation_acc = 100.0 * validation_correct / validation_samples
            validation_loss = validation_loss_sum / validation_samples
    
        print(f'Epoch [{epoch+1}/{num_epochs}]: Training Loss: {training_loss:.4f}, Training Accuracy: {training_acc:.2f}%, Validation Loss: {validation_loss:.4f}, Validation Accuracy: {validation_acc:.2f}%')
        train_loss.append(training_loss)
        train_acc.append(training_acc)
        val_loss.append(validation_loss)
        val_acc.append(validation_acc)

    # learning curves, the same plot Experiment_Task1.py draws per trial
    plot_learning_curves('A1_2_1', train_loss, train_acc, val_loss, val_acc, block=True, out_dir='plots/Task1')

    sys.exit()
    # Test the model
    model.eval()
    with torch.no_grad():
        test_correct = 0
        test_samples = 0
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            #images = images.reshape(-1, 28*28)
            outputs = model(images)

            _, predicted = torch.max(outputs.data, 1)
            test_samples += labels.size(0)
            test_correct += (predicted == labels).sum().item()

        test_acc = 100.0 * test_correct / test_samples
        print(f'Accuracy of the network on the 10000 test images: {test_acc} %')


# Systematic experiments: the reference networks above made configurable, one trial per call.
# Experiment_Task1.py sweeps the values; hidden_size, learning_rate, weight_decay and num_epochs come from above

# configuration of ONE trial
model_type = 'CNN'              # 'CNN' or 'MLP'
optimizer_name = 'AdamW'        # 'SGD', 'Adam' or 'AdamW'
activation = 'gelu'             # 'relu', 'leaky_relu' or 'gelu'
init_name = 'kaiming'           # 'default', 'xavier' or 'kaiming'
momentum = 0.9                  # SGD only
dropout = 0.2
n_hidden_layers = 2             # MLP depth
channels = (32, 64)             # CNN kernels per conv layer
kernel_size = 5                 # CNN kernel size
scheduler_name = 'none'         # 'none', 'step' or 'cosine'
augmentation = 'none'           # 'none' or 'crop_flip'
run_name = 'fmnist_cnn_gelu'

# activation layers by name
activations = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'gelu': nn.GELU}


# the reference MLP with its depth, width, activation and dropout as arguments
class ConfigurableMLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, activation='gelu', dropout=0.0, n_hidden_layers=2):
        super(ConfigurableMLP, self).__init__()
        # n_hidden_layers times linear + activation + dropout, then the output layer
        layers = []
        in_features = input_size
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(in_features, hidden_size), activations[activation](), nn.Dropout(dropout)]
            in_features = hidden_size
        layers.append(nn.Linear(in_features, num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        out = self.layers(x)
        return out


# the reference CNN with its activation, dropout, number and size of kernels as arguments
class ConfigurableCNN(nn.Module):
    def __init__(self, num_classes, activation='gelu', dropout=0.0, channels=(32, 64), kernel_size=5):
        super(ConfigurableCNN, self).__init__()
        # this padding keeps 28x28 for an odd kernel size
        padding = kernel_size // 2
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size=kernel_size, stride=1, padding=padding),
            activations[activation](),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(channels[0], channels[1], kernel_size=kernel_size, stride=1, padding=padding),
            activations[activation](),
            nn.MaxPool2d(kernel_size=2, stride=2))
        # dropout right before the classifier head
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(channels[1] * 7 * 7, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.dropout(out)
        out = self.fc(out)
        return out


# learning rate schedulers (torch.optim core module), stepped once per epoch; None for 'none'
def build_scheduler(optimizer, scheduler_name='none', num_epochs=num_epochs):
    if scheduler_name == 'step':
        # lr divided by 10 halfway through the epochs
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, num_epochs // 2), gamma=0.1)
    if scheduler_name == 'cosine':
        # lr goes down along half a cosine wave, close to 0 in the last epoch
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    return None


# one trial with the values above; Experiment_Task1.py calls it once per trial with its own values
def run_trial(model_type=model_type, optimizer_name=optimizer_name, learning_rate=learning_rate,
              weight_decay=weight_decay, run_name=run_name, activation=activation, init_name=init_name,
              momentum=momentum, dropout=dropout, hidden_size=hidden_size, n_hidden_layers=n_hidden_layers,
              channels=channels, kernel_size=kernel_size, num_epochs=num_epochs, scheduler_name=scheduler_name,
              augmentation=augmentation, state_dict=None, history=None):
    # same seed at the start of every trial, so the trials compare fairly
    torch.manual_seed(30)

    # Create the selected model and optimizer
    if model_type == 'CNN':
        model = ConfigurableCNN(num_classes, activation, dropout, channels, kernel_size)
    else:
        model = ConfigurableMLP(input_size, hidden_size, num_classes, activation, dropout, n_hidden_layers)
    # 'default' keeps the PyTorch initialization
    if init_name == 'kaiming':
        model.apply(kaiming_init)
    elif init_name == 'xavier':
        model.apply(xavier_init)
    # weights of a saved trial (Experiment_Task1.py checkpoint), reused instead of trained again
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    if optimizer_name == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # None keeps the lr fixed
    scheduler = build_scheduler(optimizer, scheduler_name, num_epochs)

    # augmented copies of the same 54000 training images, validation and test images stay as they are
    trial_train_loader = train_loader
    if augmentation != 'none':
        augmented_dataset = torchvision.datasets.FashionMNIST(root='./data/FashionMNIST', train=True, download=True,
                                                              transform=build_train_transform(augmentation))
        trial_train_loader = DataLoader(dataset=Subset(augmented_dataset, train_dataset.indices),
                                        batch_size=batch_size, shuffle=True)

    # TensorBoard writes each run to a separate folder.
    writer = SummaryWriter(log_dir=f'runs/task1plots/{run_name}')

    train_loss = []
    train_acc = []
    val_loss = []
    val_acc = []

    for epoch in range(num_epochs):
        # trained here unless a saved trial was handed over
        if history is None:
            model.train()
            training_correct = 0
            training_samples = 0
            training_loss_sum = 0.0

            # progress bar over the batches of this epoch
            progress_bar = _create_step_progress_bar(
                len(trial_train_loader), f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            for i, (images, labels) in enumerate(trial_train_loader):
                images, labels = images.to(device), labels.to(device)
                if model_type == 'MLP':
                    images = images.reshape(-1, 28 * 28)
                outputs = model(images)
                loss = criterion(outputs, labels)

                _, predicted = torch.max(outputs.data, 1)
                training_samples += labels.size(0)
                training_correct += (predicted == labels).sum().item()
                training_loss_sum += loss.item() * labels.size(0)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                progress_bar.update(1)
            progress_bar.close()
            # next epoch's lr, after all the optimizer steps of this one
            if scheduler is not None:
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
                    if model_type == 'MLP':
                        images = images.reshape(-1, 28 * 28)
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    _, predicted = torch.max(outputs.data, 1)
                    validation_samples += labels.size(0)
                    validation_correct += (predicted == labels).sum().item()
                    validation_loss_sum += loss.item() * labels.size(0)

                validation_acc = 100.0 * validation_correct / validation_samples
                validation_loss = validation_loss_sum / validation_samples
        else:
            # saved trial: this epoch's numbers come from its history, nothing is trained
            training_loss, training_acc = history['train_loss'][epoch], history['train_acc'][epoch]
            validation_loss, validation_acc = history['val_loss'][epoch], history['val_acc'][epoch]

        print(
            f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]: '
            f'Training Loss: {training_loss:.4f}, '
            f'Training Accuracy: {training_acc:.2f}%, '
            f'Validation Loss: {validation_loss:.4f}, '
            f'Validation Accuracy: {validation_acc:.2f}%'
        )

        train_loss.append(training_loss)
        train_acc.append(training_acc)
        val_loss.append(validation_loss)
        val_acc.append(validation_acc)

        # Same tags in every run allow TensorBoard to overlay the curves.
        writer.add_scalar('Accuracy/train', training_acc, epoch + 1)
        writer.add_scalar('Accuracy/validation', validation_acc, epoch + 1)
        writer.add_scalar('Loss/train', training_loss, epoch + 1)
        writer.add_scalar('Loss/validation', validation_loss, epoch + 1)

    writer.close()

    # Test the model
    model.eval()
    with torch.no_grad():
        test_correct = 0
        test_samples = 0
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            if model_type == 'MLP':
                images = images.reshape(-1, 28 * 28)
            outputs = model(images)

            _, predicted = torch.max(outputs.data, 1)
            test_samples += labels.size(0)
            test_correct += (predicted == labels).sum().item()

        test_acc = 100.0 * test_correct / test_samples
        print(f'Accuracy of the network on the 10000 test images: {test_acc} %')

    # curves and test accuracy for the plots, model for the checkpoint
    return {'model': model, 'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc, 'test_acc': test_acc}


# schedulers and transforms next to the config they were added to (its scheduler is 'none' and its augmentation too)
def summarize_variants(reference_name, reference_result, variant_results):
    """Print the last-epoch validation and test accuracy of each variant, with the change against
    the reference trial when there is one. ``variant_results`` holds (run_name, result) pairs."""
    reference_val = None if reference_result is None else reference_result['val_acc'][-1]
    rows = [] if reference_result is None else [(reference_name, reference_result)]
    print("\n===============================================")
    print("Learning rate schedulers and vision transforms on Fashion-MNIST (last epoch):")
    for name, result in rows + list(variant_results):
        val = result['val_acc'][-1]
        change = '' if reference_val is None or name == reference_name else f'   ({val - reference_val:+.2f} vs reference)'
        print(f"{name:48s} validation accuracy {val:6.2f}%   test accuracy {result['test_acc']:6.2f}%{change}")
    print("===============================================")
