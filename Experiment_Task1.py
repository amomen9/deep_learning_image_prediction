"""
Experiment_Task1.py - Main execution point for all of the Task 1 experiments
including the hyperparameter sweeps and the trial execution.

Holds the hyperparameter values only. The trials themselves run in the A#
files: A1_T1_2_1.py for Fashion-MNIST and A1_T1_2_2.py for CIFAR-10.

What the config dictionaries mean:
They are lists of values for each hyperparameter. The code will sweep through each hyperparameter
 in turn, keeping the others fixed at their tuned value. The tuned values are the middle ones of each list.

    - 3 values per sweep with the tuned one in the middle; all the middle values
        together make the optimized trial
"""

from Library_experiment_orchestrator import run_selected_experiments


def Task1():
    """MLP and CNN sweeps on Fashion-MNIST, schedulers and transforms on the best config,
    then the 3 best configs and a baseline on CIFAR-10 (transfer table and figure)."""

    # settings shared by every trial
    global_config = {
        "num_epochs": 10,                   # number of epochs per trial
        # Checkpoint reuse:
        #   use_saved_disk_networks_checkpoints -> when True, a trial whose saved
        #       checkpoint matches its hyperparameters and num_epochs
        #       exactly is not trained again and that checkpoint is reused.
        #       the saved network is loaded, its
        #       per-epoch performance values are printed, and plotted as before and only
        #       the validation pass is evaluated. Any trial that doesn't match the saved checkpoints
        #       is trained and saves its checkpoint.
        #       When False every trial trains from scratch and overwrites its previous checkpoint.
        "checkpoints": {
            "use_saved_disk_networks_checkpoints": True,
        },
    }

    # mini-batch size is fixed (100) for all trials, because the assignment has not asked for a sweep over it.
    # Fashion-MNIST MLP, run by A1_T1_2_1.py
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

    # Fashion-MNIST CNN, run by A1_T1_2_1.py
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
# ---------------------------- Best Hyperparameter Configurations --------------------------------
# 3 best Fashion-MNIST configurations by validation accuracy (last epoch):
# 1. fmnist_cnn_weight_decay-0.0: validation accuracy 92.62%
#    model_type=CNN, activation=gelu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.0, dropout=0.2, channels=(32, 64), kernel_size=5
# 2. fmnist_cnn_weight_decay-0.001: validation accuracy 92.50%
#    model_type=CNN, activation=gelu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.001, dropout=0.2, channels=(32, 64), kernel_size=5
# 3. fmnist_cnn_activation-leaky_relu: validation accuracy 92.45%
#    model_type=CNN, activation=leaky_relu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.01, dropout=0.2, channels=(32, 64), kernel_size=5    
# ------------------------------------------------------------------------------------------------


    # CIFAR-10 CNN, run by A1_T1_2_2.py: the 3 best Fashion-MNIST HP configs
    # along with an untuned baseline for comparison. The same configs on Fashion-MNIST come from the best
    #  configs above
    # (or A1_T1_2_1.py trains them), for the transfer table and figure.
    cifar10_config = {
        "shared": {
            "optimizer_name": "AdamW",                      # AdamW
            "learning_rate": 0.001,                         # 0.001
            "momentum": 0.9,                                # 0.9 which is for SGD only, the Adam optimizers ignore it
            "dropout": 0.2,                                 # 0.2
            "channels": (32, 64),                           # (32, 64)
        },
        "best_configs": [
            {"activation": "gelu", "init_name": "kaiming", "kernel_size": 5, "weight_decay": 0.0},          # gelu, kaiming, 5, 0.0
            {"activation": "gelu", "init_name": "kaiming", "kernel_size": 5, "weight_decay": 0.001},        # gelu, kaiming, 5
            {"activation": "leaky_relu", "init_name": "kaiming", "kernel_size": 5, "weight_decay": 0.01},   # leaky_relu, kaiming, 5
        ],
        # untuned reference CNN, the gains of the best configs are measured against it on both datasets
        "baseline": {
            "activation": "relu", "init_name": "default", "optimizer_name": "SGD", "learning_rate": 0.01,
            "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.0, "channels": (32, 64), "kernel_size": 5,
        },
        # legend of the transfer figure, as in DeepRL_TSP: [label, show]; only the HPs that differ are drawn
        "legend_parameters": {
            "activation": ["act:", True],
            "init_name": ["init:", True],
            "optimizer_name": ["opt:", True],
            "learning_rate": ["lr:", True],
            "momentum": ["mom:", False],
            "weight_decay": ["w_decay:", True],
            "dropout": ["drop:", True],
            "channels": ["kernels:", True],
            "kernel_size": ["k_size:", True],
        },
    }

    # learning rate schedulers (torch.optim) and vision transforms (torchvision), the core modules
    # Task 1 names next to the sweeps; each value changes one key on top of the best config (best1), run by A1_T1_2_1.py
    modules_config = {
        "base": {**cifar10_config["shared"], **cifar10_config["best_configs"][0]},
        "base_name": "best1",
        "scheduler_name": ["step", "cosine"],               # step, cosine (none is best1 itself)
        "augmentation": ["crop_flip"],                      # crop_flip (none is best1 itself)
    }

    # comment a line out to skip that part
    run_selected_experiments(
        global_config=global_config,
        mlp_config=mlp_config,
        cnn_config=cnn_config,
        modules_config=modules_config,
        cifar10_config=cifar10_config,
    )

def Task2():
    """Task 2: Develop a 'Tell-the-Time network' (TTT) that can predict the time from an image of a clock."""

if __name__ == "__main__":
    Task1()
