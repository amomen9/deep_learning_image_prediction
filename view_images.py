# Clock dataset visualization

import numpy as np
import matplotlib.pyplot as plt

size = 150
images = np.load(f'data/Clock/{size}/images.npy', mmap_mode='r')
labels = np.load(f'data/Clock/{size}/labels.npy')

idx = np.random.choice(len(images),16, replace=False)
fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for ax, i in zip(axes.flat, idx ):
    ax.imshow(images[i], cmap='gray')
    ax.set_title(f'{labels[i][0]:02d}:{labels[i][1]:02d}')
    ax.axis('off')
plt.tight_layout()
plt.show()



# MNIST, FashionMNIST and CIFAR-10

import torchvision
ds = torchvision.datasets.FashionMNIST(root='data/FashionMNIST', train=True)
img, label = ds[ 0]   # img is a PIL image
img.show()

ds = torchvision.datasets.MNIST(root='data/MNIST', train=True)
img, label = ds[0]   # img is a PIL image
img.show()

ds = torchvision.datasets.CIFAR10( root='data/CIFAR10', train= True)
img, label = ds[0]   # img is a PIL image
img.show()