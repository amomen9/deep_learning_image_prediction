"""
Experiment_Task1.py - Main execution point for all of the Task 1 experiments
including the hyperparameter sweeps and the trial execution.

Holds the hyperparameter values for sweeping, and runs all of trials. The trials
 with 1 hyperparameter set can run in the A# individually, as well

files: Image_Prediction_T1_2_1.py for Fashion-MNIST and Image_Prediction_T1_2_2.py for CIFAR-10.

What the config dictionaries mean:
They are lists of values for each hyperparameter. The code will sweep through each hyperparameter
 in turn, keeping the others fixed at their tuned value. The tuned values are
    mostly (for the stochastic nature of the process sometimes the tuned value of some hyperparameters
    might differ however, but the important decisive ones are always the same ) the middle ones of each list.

    - 3 values per sweep with the tuned one in the middle; all the middle values
        together make the optimized trial
    - the 3 values are sorted, the smaller and the bigger one show that moving away from the
        tuned value in either direction makes the model performance worse
    - a tuned value at the edge of what is possible (e.g. dropout 0.0, nothing is below it) still sits in
        the middle, so only that list is not sorted. With a list of 2 values, the tuned one is the second
"""

import Library_experiment_orchestrator
import Library_plotting
from Library_experiment_orchestrator import run_selected_experiments, run_task1_trial
from Library_plotting import plot_learning_curves, plot_overfitting


def Task1( report_appendix=False):
    """MLP and CNN sweeps on Fashion-MNIST, the CNN also over schedulers and transforms, then the 3 best
    configs and a baseline on CIFAR-10 (transfer table and figure), then the winner against a baseline.
    report_appendix: True at the end of the Task 1 notebook. The saved trials replay one line each, and the two
    plots of the tuned networks against their baselines (the former appendix of the report) show under the cell."""
    if report_appendix:
        Library_experiment_orchestrator.QUIET_REPLAY = True
        Library_plotting.SHOW_INLINE.update({"Image_Prediction_T1_2_1_mlp_HPO_Optimal-vs-Baseline.pdf",
                                             "Image_Prediction_T1_2_1_cnn_HPO_Optimal-vs-Baseline.pdf"})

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

    #Fashion-MNIST MLP, run by Image_Prediction_T1_2_1.py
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
        "weight_decay": [ 0.01, 0.1,1.0],                   # 0.1
        "dropout" : [0.1, 0.0, 0.2],                         # 0.1, 0.0, 0.2 (nothing is below 0.0, so the list is not sorted)
        #width
        "hidden_size": [256, 500, 1024],                    # 500
        # depth
        "n_hidden_layers": [ 1, 2, 3],                       # 2
    }

    # Fashion-MNIST CNN, run by Image_Prediction_T1_2_1.py
    cnn_config = {
        "model_type": "CNN",                                # CNN
        "activation": ["relu", "gelu", "leaky_relu"],       # relu, gelu, leaky_relu
        "init_name" : ["xavier", "kaiming", "default"],      # xavier, kaiming, default
        "optimizer_name": ["SGD", "AdamW", "Adam"],         # SGD, AdamW, Adam
        "learning_rate": [0.0001, 0.001,0.01],             # 0.0001, 0.001, 0.01
        #momentum is for SGD only.
        "momentum": 0.9,                                    # 0.9
        "weight_decay": [0.0001,0.0, 0.001],               # 0.0 (nothing is below 0.0, so the list is not sorted)
        "dropout": [0.1, 0.2, 0.3],                         # 0.1, 0.2, 0.3
        # number of kernels per conv layer
        "channels": [(16,32), (32, 64), (64, 128)],        # (16, 32), (32, 64), (64, 128)
        "kernel_size": [3, 5, 7],                           # 3, 5, 7
        #depth, number of conv layers
        "n_conv_layers": [1, 2, 3],                         # 2
        # learning rate schedulers (torch.optim) and vision transforms (torchvision), the core modules for Task 1 names
        "scheduler_name": ["cosine", "none","step"],       # cosine, none, step
        "augmentation": ["crop_flip", "none"],              # crop_flip, none
    }
    
# ########################### 3-Best Hyperparameter Configurations ############################
#   We obtained various results across various runs on different machines by different people.
#   So the set of best hyperparameter configurations is not deterministic and may differ from 
#   one run to another without reusing the checkpoints (training the networks from scratch - reusing
#   of the checkpoints can very rarely produce different results).
#
#   Also, because of this stochastic nature of the training, we could not hardcode the best hyperparameter 
#   configurations here anymore. Consequently, we had to feed it to the CIFAR run dynamically.
#   As a result, we also decided to make our code robust to these variations.
#   Seeds were kept fixed for to keep the code reproducible as far as possible according to what the
#   task description wants, but the results may still vary slightly due to the non-deterministic nature
#   of some operations in PyTorch and CPU/CUDA.
#
#   However, we could only report one 3-best set of Hyperparameter configurations in the report.
#   But we have included this fact in the report, as well.
# #############################################################################################


    # CIFAR-10 CNN, run by Image_Prediction_T1_2_2.py: the best Fashion-MNIST CNN configs of this execution's sweep
    # along with an untuned baseline for comparison, for the transfer table and figure.
    #So if retraining changes the ranking, the transfer follows it.
    cifar10_config = {
        "n_best": 3,                                        # 3 best configs go to CIFAR-10
        # untuned reference CNN, the gains of the best configs are measured against it on both datasets
        "baseline": {
            "activation": "relu", "init_name": "default", "optimizer_name": "SGD", "learning_rate": 0.01,
            "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.0, "channels": (32, 64), "kernel_size": 5,"n_conv_layers": 2,
        },
        # early stopping: the configs above trained once more, keeping the weights of the best validation epoch and
        # stopping after this many epochs without a better one; both test accuracies are printed. None skips it
        "early_stopping_patience": 2,
    }

    #comment a line out to skip that part (cifar10_config needs cnn_config)
    optimal = run_selected_experiments(
        global_config=global_config,
        mlp_config=mlp_config,
        cnn_config=cnn_config,
        cifar10_config=cifar10_config,
    )


######################## Draw the optimal HP plots ########################

    # the winner of every experiment comes from its sweep above, optimal["MLP"] and optimal["CNN"]

######################## Draw the baseline HP plots ########################

    # a non-winner (baseline) of every experiment for the comparison to the winner:
    # plain SGD, relu and no regularization on several HPs it differs from the winner in one value of each
    # group the task description wants:
    # initialization, activation, optimizer and learning rate, regularization, architecture
    #
    # fmnist_cnn_baseline is the reference of the transfer figure, so this one has a different name
    
    baseline_mlp = run_task1_trial(global_config=global_config, run_name="fmnist_mlp_baseline", hyperparams={
        "model_type": "MLP", "activation": "relu", "init_name": "xavier", "optimizer_name" : "SGD",
        "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.0,
        "hidden_size": 500, "n_hidden_layers": 1})
    baseline_cnn = run_task1_trial(global_config=global_config, run_name="fmnist_cnn_hpo_baseline", hyperparams={
        "model_type": "CNN", "activation": "relu", "init_name": "default", "optimizer_name": "SGD",
        "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.0,
        "channels": (16, 32), "kernel_size": 5,"scheduler_name": "none", "augmentation": "none", "n_conv_layers": 2})

    # the two in the same subplots: one 2x2 plot, the training curves on top and the validation curves below
    if "MLP" in optimal:
        plot_learning_curves("Image_Prediction_T1_2_1_mlp_HPO_Optimal-vs-Baseline", optimal=optimal["MLP"], baseline=baseline_mlp,
                             show=False, out_dir="plots/Task1/HPO", one_figure=True)
    if "CNN" in optimal:
        plot_learning_curves("Image_Prediction_T1_2_1_cnn_HPO_Optimal-vs-Baseline", optimal=optimal["CNN"], baseline=baseline_cnn,
                             show=False, out_dir="plots/Task1/HPO", one_figure=True)

######################## Draw the overfitting plot ########################

    # one config that overfits: the CNN with 3 conv layers and no weight decay on CIFAR-10 (a best Fashion-MNIST
    # config of our run, on a harder dataset with fewer images per class). Its training loss keeps going down to the
    # last epoch, but its validation loss goes back up after about the middle of the run
    # own run name, so a different ranking of the best configs on another run never touches its checkpoint
    overfitting_cnn = run_task1_trial(global_config=global_config, run_name="cifar10_cnn_overfitting", dataset="CIFAR10",
        hyperparams={
        "activation": "gelu", "init_name": "kaiming", "optimizer_name": "AdamW", "learning_rate": 0.001,
        "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.2, "channels": (32, 64), "kernel_size": 5, "n_conv_layers": 3})
    # one report column wide, the report puts it next to the CIFAR-10 discussion
    plot_overfitting("Image_Prediction_T1_2_2_cifar10_cnn_Overfitting", overfitting_cnn, out_dir="plots/Task1/Overfitting",
                     figsize=(3.25, 3.3), fontsize=8)




if __name__ == "__main__":
    Task1()
