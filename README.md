# deep_learning_assign1
The repository for the Deep Learning Assignment 1

## Setup

We ran everything with Python 3.14 on an NVIDIA GPU. The code falls back to the CPU when there is none, which works but takes much longer.

    pip install -r requirements.txt

MNIST, Fashion-MNIST and CIFAR-10 download themselves into **data/** on the first run. The clock images do not. Put **images.npy** and **labels.npy** into **data/Clock/75** and **data/Clock/150** before running Task 2.

## Running the experiments

One command per experiment, from the repository root:

    python A1_T1_1.py
    python Experiment_Task1.py
    python Experiment_Task2.py

- **A1_T1_1.py** is the MNIST example of Task 1, item 1.
- **Experiment_Task1.py** runs the MLP and CNN sweeps on Fashion-MNIST, then trains the 3 best CNN configurations and a baseline on CIFAR-10.
- **Experiment_Task2.py** runs the classification, regression and multi-head sweeps on the 75x75 clock images, then trains the best trials again on 150x150.

The **A1_T1_2_*.py** and **A1_T2_*.py** files can also run alone, with their tuned values. They hold the networks and the training loops that the two Experiment files call.

## Checkpoints and results

The Experiment files reuse a saved network from **checkpoints/** when its hyperparameters match exactly, so a repeated run only trains what is new. To train everything from scratch, set **use_saved_disk_networks_checkpoints** to False at the top of the Experiment file. Results can differ a little between machines even with the fixed seeds.

Plots go to **plots/** and TensorBoard logs go to **runs/**.
