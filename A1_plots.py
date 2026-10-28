import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import torchvision
import torchvision.transforms as transforms
import sys

# Set the configuration for ONE run here.
# For the learning-rate sweep, keep CNN + Adam + Kaiming and run three times:
#   lr=0.0001, run_name='cnn_lr_0.0001'
#   lr=0.001,  run_name='cnn_lr_0.001'
#   lr=0.01,   run_name='cnn_lr_0.01'
# For the MLP comparison:
#   model_type='MLP', optimizer_name='AdamW', lr = 0.001, weight_decay=0.0001
#   run_name='mlp_gelu_adamw'
model_type = 'CNN'              # 'CNN' or 'MLP'
optimizer_name = 'Adam'         # 'Adam' or 'AdamW'
learning_rate = 0.01
weight_decay = 0.0
run_name = 'cnn_lr_0.01'

# Reproducibility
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

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
validation_loader = DataLoader(dataset=validation_dataset, batch_size=batch_size, shuffle=False)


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
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.fc = nn.Linear(64 * 7 * 7, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        return out


# Initializations


def kaiming_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)


# Create the selected model and optimizer
if model_type == 'CNN':
    model = CNN(num_classes)
    model.apply(kaiming_init)
else:
    model = MLP(input_size, hidden_size, num_classes)

criterion = nn.CrossEntropyLoss()
if optimizer_name == 'AdamW':
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
else:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

# TensorBoard writes each run to a separate folder.
writer = SummaryWriter(log_dir=f'runs/task1plots/{run_name}')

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

    training_acc = 100.0 * training_correct / training_samples
    training_loss = training_loss_sum / training_samples

    model.eval()
    with torch.no_grad():
        validation_correct = 0
        validation_samples = 0
        validation_loss_sum = 0.0

        for images, labels in validation_loader:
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

sys.exit()
# Test the model
model.eval()
with torch.no_grad():
    test_correct = 0
    test_samples = 0
    for images, labels in test_loader:
        # images = images.reshape(-1, 28*28)
        if model_type == 'MLP':
            images = images.reshape(-1, 28 * 28)
        outputs = model(images)

        _, predicted = torch.max(outputs.data, 1)
        test_samples += labels.size(0)
        test_correct += (predicted == labels).sum().item()

    test_acc = 100.0 * test_correct / test_samples
    print(f'Accuracy of the network on the 10000 test images: {test_acc} %')

# http://localhost:6006/#timeseries