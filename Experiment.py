"""
Experiment.py - Main entry point for the the whole project experiments
including the hyperparameter sweeps and the trial execution.

Holds the hyperparameter values only. The trials themselves run in the A#
files: A1_plots.py for Fashion-MNIST and A1_2_2.py for CIFAR-10.

What the config dictionaries mean:
They are lists of values for each hyperparameter. The code will sweep through each hyperparameter
 in turn, keeping the others fixed at their tuned value. The tuned values are the middle ones of each list.

    - 3 values per sweep with the tuned one in the middle; all the middle values
        together make the optimized trial
"""

from Library_experiment_orchestrator import run_selected_experiments


def Task1():
    """MLP and CNN sweeps on Fashion-MNIST, then the 3 best configs on CIFAR-10."""

    # settings shared by every trial
    global_config = {
        "num_epochs": 10,                   # epochs per trial
        # Checkpoint reuse.
        #   use_saved_disk_networks_checkpoints -> when True, a trial whose saved
        #       checkpoint (.txt sidecar) matches its hyperparameters and num_epochs
        #       exactly is not trained again: the saved network is loaded, its
        #       per-epoch numbers are printed, logged and plotted as before and only
        #       the test pass runs. Any other trial trains and saves its checkpoint.
        #       When False every trial trains from scratch and overwrites its checkpoint.
        "checkpoints": {
            "use_saved_disk_networks_checkpoints": True,
        },
    }

    # mini-batch size is fixed (100) for all trials, because the assignment has not asked for a sweep over it.
    # Fashion-MNIST MLP, run by A1_plots.py
    mlp_config = {
        "model_type": "MLP",                                # MLP
        "activation": ["relu", "gelu", "leaky_relu"],       # relu, gelu, leaky_relu
        "init_name": ["xavier", "default", "kaiming"],      # xavier, default, kaiming
        "optimizer_name": ["SGD", "AdamW", "Adam"],         # SGD, AdamW, Adam
        "learning_rate": [0.0001, 0.001, 0.01],             # 0.001
        # momentum is for SGD only. The other optimizers ignore it (Adam and AdamW have their own internal momentum mechanisms)
        # Also, changing momentum for SGD will change the effective learning rate lr/(1-momentum), so we keep it fixed at 0.9
        # because 0.9 is the common good choice for momentum for the PyTorch library for all SGD trials.
        "momentum": 0.9,                                    # 0.9
        "weight_decay": [0.0, 0.01, 0.001],                 # 0.0
        "dropout": [0.2, 0.0, 0.5],                         # 0.2, 0.0, 0.5
        # width
        "hidden_size": [256, 500, 1024],                    # 500
        # depth
        "n_hidden_layers": [1, 2, 3],                       # 2
    }

    # Fashion-MNIST CNN, run by A1_plots.py
    cnn_config = {
        "model_type": "CNN",                                # CNN
        "activation": ["relu", "gelu", "leaky_relu"],       # relu, gelu, leaky_relu
        "init_name": ["xavier", "kaiming", "default"],      # xavier, kaiming, default
        "optimizer_name": ["SGD", "AdamW", "Adam"],         # SGD, AdamW, Adam
        "learning_rate": [0.0001, 0.001, 0.01],             # 0.0001, 0.001, 0.01
        # momentum is for SGD only.
        "momentum": 0.9,                                    # 0.9
        "weight_decay": [0.0, 0.01, 0.001],                 # 0.0
        "dropout": [0.0, 0.2, 0.5],                         # 0.0, 0.2, 0.5
        # number of kernels per conv layer
        "channels": [(16, 32), (32, 64), (64, 128)],        # (16, 32), (32, 64)
        "kernel_size": [3, 5, 7],                           # 3, 5
    }

# 3 best Fashion-MNIST configurations by validation accuracy (last epoch):
# 1. fmnist_cnn_weight_decay-0.0: validation accuracy 92.62%
#    model_type=CNN, activation=gelu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.0, dropout=0.2, channels=(32, 64), kernel_size=5
# 2. fmnist_cnn_weight_decay-0.001: validation accuracy 92.50%
#    model_type=CNN, activation=gelu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.001, dropout=0.2, channels=(32, 64), kernel_size=5
# 3. fmnist_cnn_activation-leaky_relu: validation accuracy 92.45%
#    model_type=CNN, activation=leaky_relu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.01, dropout=0.2, channels=(32, 64), kernel_size=5    

    # CIFAR-10 CNN, run by A1_2_2.py: the 3 best Fashion-MNIST configs
    cifar10_config = {
        "shared": {
            "optimizer_name": "AdamW",                      # AdamW
            "learning_rate": 0.001,                         # 0.001
            "momentum": 0.9,                                # 0.9
            "dropout": 0.2,                                 # 0.2
            "channels": (32, 64),                           # (32, 64)
        },
        "best_configs": [
            {"activation": "gelu", "init_name": "kaiming", "kernel_size": 5, "weight_decay": 0.0},          # gelu, kaiming, 5, 0.0
            {"activation": "gelu", "init_name": "kaiming", "kernel_size": 5, "weight_decay": 0.001},        # gelu, kaiming, 5
            {"activation": "leaky_relu", "init_name": "kaiming", "kernel_size": 5, "weight_decay": 0.01},   # leaky_relu, kaiming, 5
        ],
    }

    # comment a line out to skip that part
    run_selected_experiments(
        global_config=global_config,
        mlp_config=mlp_config,
        cnn_config=cnn_config,
        cifar10_config=cifar10_config,
    )


if __name__ == "__main__":
    Task1()
