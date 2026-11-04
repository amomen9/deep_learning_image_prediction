"""
Experiment_Task1.py - Main execution point for all of the Task 1 experiments
including the hyperparameter sweeps and the trial execution.

Holds the hyperparameter values for sweeping, and runs all of trials. The trials
 with 1 hyperparameter set can run in the A# individually, as well

files: A1_T1_2_1.py for Fashion-MNIST and A1_T1_2_2.py for CIFAR-10.

What the config dictionaries mean:
They are lists of values for each hyperparameter. The code will sweep through each hyperparameter
 in turn, keeping the others fixed at their tuned value. The tuned values are the middle ones of each list.

    - 3 values per sweep with the tuned one in the middle; all the middle values
        together make the optimized trial
    - the 3 values are sorted, the smaller and the bigger one show that moving away from the
        tuned value in either direction makes the model performance worse
    - a tuned value at the edge of what is possible (e.g. dropout 0.0, nothing is below it) still sits in
        the middle, so only that list is not sorted. With a list of 2 values, the tuned one is the second
"""

from Library_experiment_orchestrator import run_selected_experiments, run_task1_trial
from Library_plotting import plot_learning_curves


def Task1():
    """MLP and CNN sweeps on Fashion-MNIST, the CNN also over schedulers and transforms, then the 3 best
    configs and a baseline on CIFAR-10 (transfer table and figure), then the winner against a baseline."""

    # settings shared by every trial
    global_config = {
        "num_epochs": 10,                   # number of epochs per trial
        # Checkpoint reuse:
        #   use_saved_disk_networks_checkpoints: when True, a trial whose saved
        #       checkpoint matches its hyperparameters and num_epochs
        #       exactly is not trained again and that checkpoint is reused (others are trained)
        #       Then only the validation part is evaluated. 
        #       When False every trial trains from scratch and overwrites its previous checkpoint.
        "checkpoints": {
            "use_saved_disk_networks_checkpoints": True,
        },
    }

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
        "weight_decay": [0.01, 0.1, 1.0],                   # 0.1
        "dropout": [0.1, 0.0, 0.2],                         # 0.1, 0.0, 0.2 (nothing is below 0.0, so the list is not sorted)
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
        "weight_decay": [0.0001, 0.0, 0.001],               # 0.0 (nothing is below 0.0, so the list is not sorted)
        "dropout": [0.1, 0.2, 0.3],                         # 0.1, 0.2, 0.3
        # number of kernels per conv layer
        "channels": [(16, 32), (32, 64), (64, 128)],        # (16, 32), (32, 64), (64, 128)
        "kernel_size": [3, 5, 7],                           # 3, 5, 7
        # learning rate schedulers (torch.optim) and vision transforms (torchvision), the core modules for Task 1 names
        "scheduler_name": ["cosine", "none", "step"],       # cosine, none, step
        "augmentation": ["crop_flip", "none"],              # crop_flip, none
    }
# ---------------------------- Best Hyperparameter Configurations --------------------------------
# 3 best Fashion-MNIST configurations by validation accuracy (last epoch):
# 1. fmnist_cnn_tuned: validation accuracy 92.62%
#    model_type=CNN, activation=gelu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.0, dropout=0.2, channels=(32, 64), kernel_size=5, scheduler_name=none, augmentation=none
# 2. fmnist_cnn_channels-64x128: validation accuracy 92.55%
#    model_type=CNN, activation=gelu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.0, dropout=0.2, channels=(64, 128), kernel_size=5, scheduler_name=none, augmentation=none
# 3. fmnist_cnn_weight_decay-0.001: validation accuracy 92.50%
#    model_type=CNN, activation=gelu, init_name=kaiming, optimizer_name=AdamW, learning_rate=0.001, momentum=0.9, weight_decay=0.001, dropout=0.2, channels=(32, 64), kernel_size=5, scheduler_name=none, augmentation=none    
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
        },
        "best_configs": [
            {"activation": "gelu", "init_name": "kaiming", "kernel_size": 5, "channels": (32, 64), "weight_decay": 0.0},    # gelu, kaiming, 5, (32, 64), 0.0
            {"activation": "gelu", "init_name": "kaiming", "kernel_size": 5, "channels": (64, 128), "weight_decay": 0.0},   # gelu, kaiming, 5, (64, 128), 0.0
            {"activation": "gelu", "init_name": "kaiming", "kernel_size": 5, "channels": (32, 64), "weight_decay": 0.001},  # gelu, kaiming, 5, (32, 64), 0.001
        ],
        # untuned reference CNN, the gains of the best configs are measured against it on both datasets
        "baseline": {
            "activation": "relu", "init_name": "default", "optimizer_name": "SGD", "learning_rate": 0.01,
            "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.0, "channels": (32, 64), "kernel_size": 5,
        },
    }

    # comment a line out to skip that part
    run_selected_experiments(
        global_config=global_config,
        mlp_config=mlp_config,
        cnn_config=cnn_config,
        cifar10_config=cifar10_config,
    )


######################## Draw the optimal HP plots ########################

    # the winner of every experiment (best HPs combined):
    # Its saved tuned trial is reused
    optimal_mlp = run_task1_trial(global_config=global_config, run_name="fmnist_mlp_tuned", hyperparams={
        "model_type": "MLP", "activation": "gelu", "init_name": "default", "optimizer_name": "AdamW",
        "learning_rate": 0.001, "momentum": 0.9, "weight_decay": 0.1, "dropout": 0.0,
        "hidden_size": 500, "n_hidden_layers": 2})
    optimal_cnn = run_task1_trial(global_config=global_config, run_name="fmnist_cnn_tuned", hyperparams={
        "model_type": "CNN", "activation": "gelu", "init_name": "kaiming", "optimizer_name": "AdamW",
        "learning_rate": 0.001, "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.2,
        "channels": (32, 64), "kernel_size": 5, "scheduler_name": "none", "augmentation": "none"})

######################## Draw the baseline HP plots ########################

    # a non-winner (baseline) of every experiment for the comparison to the winner:
    # plain SGD, relu and no regularization on several HPs it differs from the winner in one value of each
    # group the assignment wants:
    # initialization, activation, optimizer and learning rate, regularization, architecture
    #
    # fmnist_cnn_baseline is the reference of the transfer figure, so this one has a different name
    
    baseline_mlp = run_task1_trial(global_config=global_config, run_name="fmnist_mlp_baseline", hyperparams={
        "model_type": "MLP", "activation": "relu", "init_name": "xavier", "optimizer_name": "SGD",
        "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.0,
        "hidden_size": 500, "n_hidden_layers": 1})
    baseline_cnn = run_task1_trial(global_config=global_config, run_name="fmnist_cnn_hpo_baseline", hyperparams={
        "model_type": "CNN", "activation": "relu", "init_name": "default", "optimizer_name": "SGD",
        "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.0,
        "channels": (16, 32), "kernel_size": 5, "scheduler_name": "none", "augmentation": "none"})

    # the two in the same subplots: one plot of the validation curves and one of the training curves
    plot_learning_curves("A1_T1_2_1_mlp_HPO_Optimal-vs-Baseline", optimal=optimal_mlp, baseline=baseline_mlp,
                         show=False, out_dir="plots/Task1/HPO")
    plot_learning_curves("A1_T1_2_1_cnn_HPO_Optimal-vs-Baseline", optimal=optimal_cnn, baseline=baseline_cnn,
                         show=False, out_dir="plots/Task1/HPO")

    


if __name__ == "__main__":
    Task1()
