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

"""
Image_Prediction_T1_2_2.py - A simple CNN for CIFAR-10
The parameters are hard-coded here with their optimal values found.
The whole code can be run by Experiment_Task1.py, which sweeps through all hyperparameters.
"""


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

# GPU when there is one, models and tensors go there with .to(device)
device = torch.device( 'cuda' if torch.cuda.is_available() else 'cpu')

# reproducibility
torch.manual_seed(30)

# CIFAR-10, 10% of the training images kept for validation
train_dataset = torchvision.datasets.CIFAR10(root=project_path('data/CIFAR10'), train=True, download=True,
                                                transform=transforms.ToTensor())
test_dataset = torchvision.datasets.CIFAR10(root=project_path('data/CIFAR10'), train=False, download=True,
                                               transform=transforms.ToTensor())
train_dataset, validation_dataset = random_split(train_dataset, [45000, 5000], generator=torch.Generator().manual_seed(30))


# sizes and default training settings
num_classes = 10
num_epochs =10
batch_size = 100
learning_rate = 0.001

# batches for training, test and validation
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
validation_loader = DataLoader(dataset=validation_dataset, batch_size=batch_size, shuffle=False)

# activation layers by name
activations = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'gelu': nn.GELU}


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


#initializations

def xavier_init(layer) :
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)

def kaiming_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)


#same options as Image_Prediction_T1_2_1.py, since one of the 3 best Fashion-MNIST configs can use them
def build_train_transform(augmentation='none'):
    if augmentation == 'crop_flip' :
        # shifts of up to 2 pixels and left-right mirroring
        return transforms.Compose([transforms.RandomCrop(32, padding=2), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor()])
    return transforms.ToTensor( )


# stepped once per epoch; None keeps the lr fixed
def build_scheduler(optimizer, scheduler_name='none', num_epochs=num_epochs):
    if scheduler_name == 'step':
        # lr divided by 10 halfway through the epochs
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, num_epochs // 2), gamma=0.1)
    if scheduler_name == 'cosine':
        # lr goes down along half a cosine wave, close to 0 in the last epoch
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    return None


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


#standalone run: one trial with the values at the top
if __name__ == '__main__' :
    result= run_trial()
    # learning curves, the same plot Experiment_Task1.py draws per trial
    plot_learning_curves('Image_Prediction_T1_2_cifar10_cnn_reference', result['train_loss'], result['train_acc'], result['val_loss'],
                         result['val_acc'], test_acc=result['test_acc'], block=True, out_dir='plots/Task1/cifar10_cnn',
                         hyperparams={'activation' : activation, 'init_name': init_name, 'optimizer_name': optimizer_name,
                                      'learning_rate': learning_rate, 'weight_decay': weight_decay, 'dropout': dropout,
                                      'channels': channels, 'kernel_size': kernel_size})
