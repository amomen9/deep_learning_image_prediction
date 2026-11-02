import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import torchvision
import torchvision.transforms as transforms
import sys
from Library_progress_bar import _create_step_progress_bar
from Library_plotting import plot_learning_curves
from Library_paths import project_path

# Set the configuration for ONE run here.
# For the learning-rate sweep, keep CNN + Adam + Kaiming and run three times:
#   lr=0.0001, run_name='cnn_lr_0.0001'
#   lr=0.001,  run_name='cnn_lr_0.001'
#   lr=0.01,   run_name='cnn_lr_0.01'
# For the MLP comparison:
#   model_type='MLP', init_name='default', optimizer_name='AdamW', lr = 0.001, weight_decay=0.0001
#   run_name='mlp_gelu_adamw'
model_type = 'CNN'              # 'CNN' or 'MLP'
optimizer_name = 'AdamW'        # 'SGD', 'Adam' or 'AdamW'
learning_rate = 0.001
weight_decay = 0.01
run_name = 'cnn_lr_0.01'
# rest of the knobs the Task 1 sweeps change, Experiment.py sets them per trial
activation = 'gelu'             # 'relu', 'leaky_relu' or 'gelu'
init_name = 'kaiming'           # 'default', 'xavier' or 'kaiming'
momentum = 0.9                  # SGD only
dropout = 0.2
n_hidden_layers = 2             # MLP depth
channels = (32, 64)             # CNN kernels per conv layer
kernel_size = 5                 # CNN kernel size

# GPU when there is one, models and tensors go there with .to(device)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Reproducibility
torch.manual_seed(30)

train_dataset = torchvision.datasets.FashionMNIST(root=project_path('data/FashionMNIST'), train=True, download=True,
    transform=transforms.ToTensor())

test_dataset = torchvision.datasets.FashionMNIST(root=project_path('data/FashionMNIST'), train=False, download=True,
    transform=transforms.ToTensor())

train_dataset, validation_dataset = random_split(train_dataset, [54000, 6000], generator=torch.Generator().manual_seed(30))

input_size = 784
hidden_size = 500
num_classes = 10
num_epochs = 10
batch_size = 100

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
validation_loader = DataLoader(dataset=validation_dataset, batch_size=batch_size, shuffle=False)

# activation layers by name
activations = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'gelu': nn.GELU}


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, activation='gelu', dropout=0.0, n_hidden_layers=2):
        super(MLP, self).__init__()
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


class CNN(nn.Module):
    def __init__(self, num_classes, activation='gelu', dropout=0.0, channels=(32, 64), kernel_size=5):
        super(CNN, self).__init__()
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


# Initializations


def xavier_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)


def kaiming_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)


# one trial with the values above; Experiment.py calls it once per trial with its own values
def run_trial(model_type=model_type, optimizer_name=optimizer_name, learning_rate=learning_rate,
              weight_decay=weight_decay, run_name=run_name, activation=activation, init_name=init_name,
              momentum=momentum, dropout=dropout, hidden_size=hidden_size, n_hidden_layers=n_hidden_layers,
              channels=channels, kernel_size=kernel_size, num_epochs=num_epochs, state_dict=None, history=None):
    # same seed at the start of every trial, so the trials compare fairly
    torch.manual_seed(30)

    # Create the selected model and optimizer
    if model_type == 'CNN':
        model = CNN(num_classes, activation, dropout, channels, kernel_size)
    else:
        model = MLP(input_size, hidden_size, num_classes, activation, dropout, n_hidden_layers)
    # 'default' keeps the PyTorch initialization
    if init_name == 'kaiming':
        model.apply(kaiming_init)
    elif init_name == 'xavier':
        model.apply(xavier_init)
    # weights of a saved trial (Experiment.py checkpoint), reused instead of trained again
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

    # TensorBoard writes each run to a separate folder.
    writer = SummaryWriter(log_dir=project_path(f'runs/task1plots/{run_name}'))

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
                len(train_loader), f'{run_name} - Epoch [{epoch + 1}/{num_epochs}]')
            for i, (images, labels) in enumerate(train_loader):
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
            # images = images.reshape(-1, 28*28)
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


# standalone run: one trial with the values at the top
if __name__ == '__main__':
    result = run_trial()
    # learning curves, the same plot Experiment.py draws per trial
    plot_learning_curves(f'A1_T1_2_{run_name}', result['train_loss'], result['train_acc'], result['val_loss'],
                         result['val_acc'], test_acc=result['test_acc'], block=True)

# http://localhost:6006/#timeseries
