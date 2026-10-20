import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

torch.manual_seed(0)

train_dataset = torchvision.datasets.MNIST(root='./data/MNIST', train=True, download=True, 
                                                transform=transforms.ToTensor())
test_dataset = torchvision.datasets.MNIST(root='./data/MNIST', train=False, download=True, 
                                               transform=transforms.ToTensor())

input_size = 784
hidden_size = 500
num_classes = 10
num_epochs = 30
batch_size = 100
learning_rate = 0.001

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

class Model(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(Model, self).__init__()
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


model = Model(input_size, hidden_size, num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


for epoch in range(num_epochs):
    train_loss_sum = 0.0
    train_samples = 0
    for i, (images, labels) in enumerate(train_loader):
        images = images.reshape(-1, 28*28)
        outputs = model(images)

        loss = criterion(outputs, labels)

        train_loss_sum += loss.item() * labels.size(0)
        train_samples += labels.size(0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    training_loss = train_loss_sum / train_samples
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {training_loss:.4f}')

# Test the model
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples = 0
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item()

    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the model on the test images: {acc} %')