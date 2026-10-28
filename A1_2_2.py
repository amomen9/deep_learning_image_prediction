import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import sys
from torch.utils.tensorboard import SummaryWriter

torch.manual_seed(30)

train_dataset = torchvision.datasets.CIFAR10(root='./data/CIFAR10', train=True, download=True,
                                                transform=transforms.ToTensor())
test_dataset = torchvision.datasets.CIFAR10(root='./data/CIFAR10', train=False, download=True,
                                               transform=transforms.ToTensor())
train_dataset, validation_dataset = random_split(train_dataset, [45000, 5000], generator=torch.Generator().manual_seed(30))


num_classes = 10
num_epochs = 10
batch_size = 100
learning_rate = 0.001

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
validation_loader = DataLoader(dataset=validation_dataset, batch_size=batch_size, shuffle=False)


class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=1, padding=2), #3x32x32 -> 32x32x32
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2)) #32x32x32 -> 32x16x16
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2), #32x16x16 -> 64x16x16
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2)) #64x16x16 -> 64x8x8
        self.fc = nn.Linear(64*8*8, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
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


#model.apply(xavier_init)
model.apply(kaiming_init)


criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

writer = SummaryWriter(log_dir="runs/task1plots/cifar_cnn_gelu")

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

    writer.add_scalar("Accuracy/train", training_acc, epoch + 1)
    writer.add_scalar("Accuracy/validation", validation_acc, epoch + 1)
    writer.add_scalar("Loss/train", training_loss, epoch + 1)
    writer.add_scalar("Loss/validation", validation_loss, epoch + 1)

#sys.exit()
# Test the model
model.eval()
with torch.no_grad():
    test_correct = 0
    test_samples = 0
    for images, labels in test_loader:
        outputs = model(images)

        _, predicted = torch.max(outputs.data, 1)
        test_samples += labels.size(0)
        test_correct += (predicted == labels).sum().item()

    test_acc = 100.0 * test_correct / test_samples
    print(f'Accuracy of the network on the 10000 test images: {test_acc} %')

    writer.close()

