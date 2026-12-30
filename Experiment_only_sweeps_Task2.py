"""
Experiment_Task2.py - Main entry point for the Task 2 (tell-the-time) experiments
including the hyperparameter sweeps and the trial execution.

Holds the hyperparameter values. The trials can run in the A# individually, as well
Image_Prediction_T2_1.py for subtask 1 (classification), Image_Prediction_T2_2.py for subtask 2 (regression) and
Image_Prediction_T2_3.py for subtask 3 (multi-head).

What the config dictionaries mean:
They are lists of values for each hyperparameter. The code will sweep through each hyperparameter
 in turn, keeping the others fixed at their tuned value. The tuned values are the middle ones of each list.

    - 3 values per sweep with the tuned one in the middle; all the middle values
        together make the optimized trial
    - the 3 values are sorted, the smaller and the bigger one show that moving away from the
        tuned value in either direction makes the model performance worse
    - a tuned value at the edge of what is possible (e.g. dropout 0.0, nothing is below it) still sits in
        the middle, so only that list is not sorted. With a list of 2 values, the tuned one is the second
    - resolution_config, loss_config and alpha_config are grids, not sweeps: every combination of their values runs on
        top of the tuned trial of their subtask, the subtask questions of the task description
    - a trial that is already in the list with the same values (e.g. the tuned one) runs only once
    - final_config: everything above runs on the 75x75 images (prototyping) for better performance, then only the best
        hyperparameter trials of each subtask are trained again on the 150x150 images for the final results

The data: images.npy and labels.npy of the clock dataset are in data/Clock/75 and data/Clock/150.
"""

import Library_experiment_orchestrator
import Library_plotting
from Library_experiment_orchestrator import run_task2_experiments, run_task2_trial
from Library_plotting import plot_learning_curves, plot_overfitting


def Task2(report_appendix=False):
    """Task 2: Develop a 'Tell-the-Time network' (TTT) that can predict the time from an image of a clock.
    report_appendix: True at the end of the Task 2 notebook. The saved trials replay one line each, the sweep and
    final tables are printed, and the three plots of the report's former appendix show under the cell: the
    resolution curves, the error near 12:00 and elsewhere per loss and the best finals at 150x150."""
    if report_appendix:
        Library_experiment_orchestrator.QUIET_REPLAY = True
        Library_plotting.SHOW_INLINE.update({"Image_Prediction_T2_1_classification_HPO_Best-of-n_classes_24-48-72-144-360-720.pdf",
                                             "Image_Prediction_T2_2_regression_HPO_continuity_vs_discontinuity1.pdf",
                                             "Image_Prediction_T2_formulations_clock150.pdf"})

    # settings shared by every trial
    global_config = {
        "num_epochs" : 20,                   # number of epochs per trial
        # image size of the sweeps and studies: 75 to prototype, the 150x150 runs are in final_config.
        # the run names and the checkpoint folders carry the size, so the two never overwrite each other
        "image_size" : 75,
        #Checkpoint reuse, the same as Task 1:
        #   use_saved_disk_networks_checkpoints -> when True, a trial whose saved checkpoint matches
        #       its hyperparameters, image_size and num_epochs exactly is not trained again; the saved
        #       network is loaded, its per-epoch numbers are printed and plotted as before and only
        #       the test pass is evaluated. Any other trial is trained and saves its checkpoint.
        #       When False every trial trains from scratch and overwrites its previous checkpoint.
        "checkpoints": {
            "use_saved_disk_networks_checkpoints": True,
        },
    }

    # mini-batch size is fixed (64) for all trials, in the Image_Prediction_T2 files.
    # Both subtasks share the CNN backbone, but each one has its own tuned values.
    # Subtask 1: the time as one of n_classes bins of 720 / n_classes minutes, run by Image_Prediction_T2_1.py
    classification_config ={
        "n_classes": 48,                                    # 15-minute bins; all of them in resolution_config
        "activation": ["relu", "leaky_relu", "gelu"],       # relu, leaky_relu, gelu
        "init_name": ["xavier", "default", "kaiming"],      # xavier, default, kaiming
        "optimizer_name": ["SGD", "Adam", "AdamW"],         # SGD, Adam, AdamW
        "learning_rate": [ 0.001, 0.003, 0.01],              # 0.003
        # momentum is for SGD only, fixed at 0.9 as in Task 1
        "momentum": 0.9,                                    # 0.9
        "weight_decay": [0.0001,0.001, 0.01],              # 0.001
        "dropout": [0.0, 0.1 , 0.2],                         # 0.0, 0.1, 0.2
        # number of kernels per conv block, every block halves the image (4 blocks: 75 -> 4)
        "channels": [(32, 64, 128, 256), (64, 128, 256, 512), (128, 256, 512, 1024)],
        "kernel_size": 3,                                   # 3
        # width of the hidden layer of the head
        "hidden_size": 256,                                 # 256
        "scheduler_name": ["none", "cosine","step"],       # none, cosine, step
    }


    resolution_config = {
        "n_classes": [24, 48 , 72, 144, 360, 720],           # 30, 15, 10, 5, 2 and 1 minute(s) per class
    }

    #Subtask 2: the time as a number of hours, ex: 3:00 is 3.0 and 5:30 is 5.5, run by Image_Prediction_T2_2.py
    regression_config = {
        "loss_name": "l1",                                  # all three in loss_config
        "boundary_continuity": True,                        # both in loss_config
        "activation": ["relu", "gelu", "leaky_relu"],       # relu, gelu, leaky_relu
        "init_name": ["kaiming", "xavier", "default"],      # kaiming, xavier, default
        "optimizer_name": ["SGD", "AdamW", "Adam"],         # SGD, AdamW, Adam
        "learning_rate": [0.0003, 0.001, 0.003],            # 0.001
        "momentum": 0.9,                                    # 0.9
        "weight_decay" : [0.00001, 0.0001, 0.001],           # 0.0001
        "dropout": [0.1, 0.0, 0.2],                         # 0.1, 0.0, 0.2 (nothing is below 0.0, so not sorted)
        "channels": [(16, 32, 64,128), (32, 64, 128, 256), (64, 128, 256, 512)],
        "kernel_size": 3,                                   # 3
        "hidden_size": 256,                                 # 256
        "scheduler_name": ["none", "cosine","step"],       # none, cosine, step
    }

    #Subtask 2 question: which loss suits the hours, and what does the boundary discontinuity at 12:00 cost?
    #boundary_continuity False is the plain loss on the numbers, with its jump at 12:00 (boundary discontinuity),
    # True the loss on the shortest difference on the dial, so no jump.
    # dropout 0.0 is the tuned regression setting, and every loss runs both ways at 0.2 as well,
    # so one lucky dropout does not decide the comparison
    loss_config = {
        "loss_name": ["mse", "l1", "smooth_l1"],            # mse, l1, smooth_l1
        "boundary_continuity": [False, True],               # False, True
        "dropout": [0.0, 0.2],                              # 0.0, 0.2
    }

    # Subtask 3: a shared backbone with an hour head and a minute head, L = L_hour + alpha * L_minute, run by Image_Prediction_T2_3.py.
    #The hour head always has 12 classes, the minute head has 60 classes or gives one number (regression)
    multi_head_config = {
        "alpha": 1.0,                                       # all of them in alpha_config
        "minute_head": "classification",                    # both in alpha_config
        "activation": ["relu", "leaky_relu", "gelu"],       # relu, leaky_relu, gelu
        "init_name": ["xavier", "default", "kaiming"],      # xavier, default, kaiming
        "optimizer_name": ["SGD", "Adam", "AdamW"],         # SGD, Adam, AdamW
        "learning_rate": [0.001, 0.003, 0.01],              # 0.003
        "momentum": 0.9,                                    # 0.9
        "weight_decay": [0.0001,0.001, 0.01],              # 0.001
        "dropout": [0.1, 0.2, 0.3],                         # 0.1, 0.2, 0.3
        "channels": [(32, 64, 128, 256), (64, 128, 256, 512), (128, 256, 512, 1024)],
        "kernel_size": 3,                                   # 3
        "hidden_size": 256,                                 # 256
        "scheduler_name": ["none", "cosine","step"],       # none, cosine, step
    }

    # Subtask 3 question: how much weight does the minute loss need, and which minute head suits it?
    #alpha 1.0 weighs the two heads the same, the other values lean to the hour head (below 1) or the minute head.
    # the minute number has its loss in minutes (15 at chance, the hour cross entropy about 2.5), so it suits a smaller alpha
    alpha_config = {
        "alpha": [0.1 , 0.3, 1.0, 3.0, 10.0],                # 0.1, 0.3, 1.0, 3.0, 10.0
        "minute_head": ["classification", "regression"],    # classification, regression
    }

    # Final results on the 150x150 images, as the task description suggests: the n_best trials of each subtask
    # (lowest validation error on 75x75 - prototypes) are trained again on 150x150 with the same hyperparameters.
    # A 150x150 trial takes much longer time than a 75x75 one, so 2 x 3 = 6 triwals instead of all 49.
    # Subtask 3 sends its own n_best trials too, so 3 x 3 = 9 with it.
    final_config= {
        "image_size": 150,                  # 150
        "n_best": 3 ,                        # trials per subtask
        "num_epochs": 20,                   # epochs per final trial
        # one more conv block on 150x150, with as many kernels as the last one, so the backbone ends in the same
        # 4x4 grid as on 75x75 (150 -> 75 -> 37 -> 18 -> 9 -> 4) and every kernel sees the same part of the dial.
        # with the 4 blocks of 75x75 most of the 150x150 finals stayed at chance level (about 180 min)
        "extra_conv_blocks": 1,             # 1
    }

    # comment a line out to skip that part
    run_task2_experiments(
        global_config=global_config,
        classification_config=classification_config,
        resolution_config=resolution_config,
        regression_config=regression_config,
        loss_config=loss_config,
        multi_head_config= multi_head_config,
        alpha_config=alpha_config,
        final_config=final_config,
    )


######################## Draw the optimal HP plots ########################

    # the winner of every subtask: the middle values of its config above, so its saved tuned trial is reused
    optimal_classification = run_task2_trial(global_config= global_config, subtask="classification",
        run_name="clock75_cls_tuned", hyperparams={
        "n_classes": 48, "activation": "leaky_relu", "init_name": "default","optimizer_name": "Adam",
        "learning_rate": 0.003, "momentum": 0.9, "weight_decay": 0.001, "dropout": 0.1,
        "channels": (64, 128, 256, 512), "kernel_size": 3, "hidden_size": 256, "scheduler_name" : "cosine"})
    optimal_regression = run_task2_trial(global_config=global_config, subtask="regression",
        run_name="clock75_reg_tuned", hyperparams={
        "loss_name": "l1", "boundary_continuity": True, "activation": "gelu", "init_name": "xavier",
        "optimizer_name": "AdamW", "learning_rate": 0.001, "momentum": 0.9,"weight_decay": 0.0001, "dropout": 0.0,
        "channels": (32, 64, 128, 256), "kernel_size": 3, "hidden_size": 256, "scheduler_name": "cosine"})
    optimal_multi_head = run_task2_trial(global_config=global_config, subtask="multi_head",
        run_name="clock75_mh_tuned", hyperparams={
        "alpha": 1.0, "minute_head": "classification", "activation": "leaky_relu", "init_name": "default",
        "optimizer_name": "Adam", "learning_rate": 0.003, "momentum": 0.9, "weight_decay": 0.001, "dropout": 0.2,
        "channels": (64, 128, 256, 512), "kernel_size": 3, "hidden_size": 256, "scheduler_name" : "cosine"})

######################## Draw the baseline HP plots ########################

    # a non-winner (baseline) of every subtask for the comparison to the winner:
    #  far from the winner on several HPs but well above the trials
    # that stay at chance level (about 180 min). The number of classes and the loss are those of the winner,
    # because their loss curves would not be on the same scale on the plot.
    # It differs from the winner in one value of each group the task description lists:
    # initialization, activation, optimizer and learning rate, regularization, architecture

    baseline_classification = run_task2_trial(global_config=global_config, subtask="classification",
        run_name= "clock75_cls_baseline", hyperparams={
        "n_classes": 48, "activation": "gelu", "init_name": "kaiming", "optimizer_name": "SGD",
        "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.001, "dropout": 0.0,
        "channels": (32, 64,128, 256), "kernel_size": 3, "hidden_size": 256, "scheduler_name": "cosine"})
    baseline_regression = run_task2_trial(global_config=global_config, subtask="regression",
        run_name= "clock75_reg_baseline", hyperparams={
        "loss_name": "l1", "boundary_continuity" : True, "activation": "leaky_relu", "init_name": "kaiming",
        "optimizer_name": "SGD", "learning_rate": 0.003, "momentum": 0.9, "weight_decay" : 0.00001, "dropout": 0.0,
        "channels": (16, 32, 64, 128) , "kernel_size": 3, "hidden_size": 256, "scheduler_name": "cosine"})
    # alpha and the minute head are those of the winner here, for the same reason as the classes and the loss above
    baseline_multi_head = run_task2_trial(global_config=global_config, subtask="multi_head",
        run_name="clock75_mh_baseline", hyperparams= {
        "alpha": 1.0, "minute_head": "classification", "activation": "gelu", "init_name": "kaiming",
        "optimizer_name": "SGD", "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.001, "dropout": 0.1,
        "channels": (32, 64, 128,256), "kernel_size": 3, "hidden_size": 256, "scheduler_name": "cosine"})

    # Two in the same subplots: one plot of the validation curves and one of the training curves
    plot_learning_curves("Image_Prediction_T2_1_classification_HPO_Optimal-vs-Baseline", optimal=optimal_classification,
                         baseline=baseline_classification, metric_key="cse", metric_name="Common sense error",
                         metric_unit="min", show=False, out_dir="plots/Task2/HPO")
    plot_learning_curves("Image_Prediction_T2_2_regression_HPO_Optimal-vs-Baseline", optimal=optimal_regression,
                         baseline=baseline_regression, metric_key="cse", metric_name="Common sense error",
                         metric_unit="min", show=False, out_dir="plots/Task2/HPO")
    plot_learning_curves("Image_Prediction_T2_3_multi_head_HPO_Optimal-vs-Baseline", optimal=optimal_multi_head,
                         baseline=baseline_multi_head, metric_key="cse", metric_name="Common sense error",
                         metric_unit="min", show=False, out_dir="plots/Task2/HPO")

######################## Draw the overfitting plot ########################

    # The trials above do not overfit within their 20 epochs, the validation loss still goes down at the end.
    # So a classification config made to overfit: no dropout and no weight decay, 2-minute classes (360 of them,
    # only about 40 training images each, easy to learn by heart) and 40 epochs.
    # The step schedule divides the learning rate by 10 after epoch 20; before that the validation loss
    # jumps up and down (batch norm with a big learning rate), after it the curves are smooth.
    # In the second half the training loss goes on down to almost 0 (every training image right)
    # while the validation loss goes back up
    overfitting_classification = run_task2_trial(global_config={**global_config, "num_epochs": 40},
        subtask="classification", run_name="clock75_cls_overfitting", hyperparams={
        "n_classes": 360, "activation": "leaky_relu", "init_name": "default", "optimizer_name": "Adam",
        "learning_rate": 0.001, "momentum": 0.9, "weight_decay": 0.0, "dropout": 0.0,
        "channels": (64, 128, 256, 512), "kernel_size": 3, "hidden_size": 256, "scheduler_name": "step"})
    # log scale, otherwise the jumps of the first half squeeze the second half flat
    plot_overfitting("Image_Prediction_T2_1_classification_Overfitting", overfitting_classification,
                     out_dir="plots/Task2/Overfitting", yscale="log")


if __name__ == "__main__":
    Task2()
