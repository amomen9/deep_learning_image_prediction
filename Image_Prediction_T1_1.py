import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from Library_plotting import plot_learning_curves
from Library_paths import project_path

"""
Image_Prediction_T1_1.py - A simple MLP for MNIST, the standard PyTorch example of Task 1 - item 1
The parameters are hard-coded here with their optimal values found.
It runs as a standalone code, and Experiment_Task1.py does not use it (the Task 1 HP sweeps start in Image_Prediction_T1_2_1.py).
"""


torch.manual_seed(0)

#GPU when there is one, the model and every batch go there with .to(device)
device = torch.device( 'cuda' if torch.cuda.is_available() else 'cpu')

train_dataset = torchvision.datasets.MNIST(root=project_path('data/MNIST'), train=True, download= True, 
                                                transform=transforms.ToTensor())
test_dataset = torchvision.datasets.MNIST(root=project_path('data/MNIST'), train=False, download=True, 
                                               transform=transforms.ToTensor())

input_size =784
hidden_size = 500
num_classes = 10
num_epochs = 30
batch_size = 100
learning_rate = 0.001
weight_decay = 0.01

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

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


model= Model(input_size, hidden_size, num_classes)
model= model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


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

# learning curves: The plot is the same one that Experiment_Task1.py draws for every trial.
# But only for optimal hyperparameters here (no comparison). The comparison plots are in Experiment_Task1.py,
#  which runs the sweeps and studies.
plot_learning_curves('Image_Prediction_T1_1_mnist_mlp', train_loss, train_acc, test_acc=acc, block=True, out_dir= 'plots/Task1/mnist_mlp',
                     hyperparams={'activation': 'gelu', 'optimizer_name': 'AdamW', 'learning_rate': learning_rate,
                                  'weight_decay': weight_decay, 'hidden_size': hidden_size})