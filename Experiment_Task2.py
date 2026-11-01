"""
Experiment_Task2.py - Main entry point for the Task 2 (tell-the-time) experiments
including the hyperparameter sweeps and the trial execution.

Holds the hyperparameter values only. The trials themselves run in the A# files:
A1_T2_1.py for subtask 1 (classification) and A1_T2_2.py for subtask 2 (regression).

What the config dictionaries mean:
They are lists of values for each hyperparameter. The code will sweep through each hyperparameter
 in turn, keeping the others fixed at their tuned value. The tuned values are the middle ones of each list.

    - 3 values per sweep with the tuned one in the middle (the second one); all the middle values
        together make the optimized trial
    - resolution_config and loss_config are grids, not sweeps: every combination of their values runs on
        top of the tuned trial of their subtask, the subtask questions of the assignment
    - a trial that is already in the list with the same values (e.g. the tuned one) runs only once
    - final_config: everything above runs on the 75x75 images (prototyping), then only the best
        trials of each subtask are trained again on the 150x150 images for the final results

The data: images.npy and labels.npy of the clock dataset go in data/Clock/75 and data/Clock/150.
"""

from Library_experiment_orchestrator import run_task2_experiments


def Task2():
    """Task 2: Develop a 'Tell-the-Time network' (TTT) that can predict the time from an image of a clock."""

    # settings shared by every trial
    global_config = {
        "num_epochs": 20,                   # number of epochs per trial
        # image size of the sweeps and studies: 75 to prototype, the 150x150 runs are in final_config.
        # the run names and the checkpoint folders carry the size, so the two never overwrite each other
        "image_size": 75,
        # Checkpoint reuse, the same as Task 1:
        #   use_saved_disk_networks_checkpoints -> when True, a trial whose saved checkpoint matches
        #       its hyperparameters, image_size and num_epochs exactly is not trained again; the saved
        #       network is loaded, its per-epoch numbers are printed and plotted as before and only
        #       the test pass is evaluated. Any other trial is trained and saves its checkpoint.
        #       When False every trial trains from scratch and overwrites its previous checkpoint.
        "checkpoints": {
            "use_saved_disk_networks_checkpoints": True,
        },
    }

    # mini-batch size is fixed (64) for all trials, in the A1_T2 files.
    # Both subtasks share the CNN backbone, so their backbone sweeps start from the same values.
    # Subtask 1: the time as one of n_classes bins of 720 / n_classes minutes, run by A1_T2_1.py
    classification_config = {
        "n_classes": 72,                                    # 10-minute bins; all of them in resolution_config
        "activation": ["relu", "gelu", "leaky_relu"],       # relu, gelu, leaky_relu
        "init_name": ["xavier", "kaiming", "default"],      # xavier, kaiming, default
        "optimizer_name": ["SGD", "AdamW", "Adam"],         # SGD, AdamW, Adam
        "learning_rate": [0.0003, 0.001, 0.003],            # 0.001
        # momentum is for SGD only, fixed at 0.9 as in Task 1
        "momentum": 0.9,                                    # 0.9
        "weight_decay": [0.0, 0.0001, 0.001],               # 0.0001
        "dropout": [0.0, 0.2, 0.5],                         # 0.0, 0.2, 0.5
        # number of kernels per conv block, every block halves the image (4 blocks: 75 -> 4)
        "channels": [(16, 32, 64, 128), (32, 64, 128, 256), (64, 128, 256, 512)],
        "kernel_size": 3,                                   # 3
        # width of the hidden layer of the head
        "hidden_size": 256,                                 # 256
        "scheduler_name": ["none", "cosine", "step"],       # none, cosine, step
    }


    resolution_config = {
        "n_classes": [24, 48, 72, 144, 360, 720],           # 30, 15, 10, 5, 2 and 1 minute(s) per class
    }

    # Subtask 2: the time as a number of hours, ex: 3:00 is 3.0 and 5:30 is 5.5, run by A1_T2_2.py
    regression_config = {
        "loss_name": "smooth_l1",                           # all three in loss_config
        "boundary_continuity": True,                        # both in loss_config
        "activation": ["relu", "gelu", "leaky_relu"],       # relu, gelu, leaky_relu
        "init_name": ["xavier", "kaiming", "default"],      # xavier, kaiming, default
        "optimizer_name": ["SGD", "AdamW", "Adam"],         # SGD, AdamW, Adam
        "learning_rate": [0.0003, 0.001, 0.003],            # 0.001
        "momentum": 0.9,                                    # 0.9
        "weight_decay": [0.0, 0.0001, 0.001],               # 0.0001
        "dropout": [0.0, 0.2, 0.5],                         # 0.0, 0.2, 0.5
        "channels": [(16, 32, 64, 128), (32, 64, 128, 256), (64, 128, 256, 512)],
        "kernel_size": 3,                                   # 3
        "hidden_size": 256,                                 # 256
        "scheduler_name": ["none", "cosine", "step"],       # none, cosine, step
    }

    # Subtask 2 question: which loss suits the hours, and what does the boundary discontinuity at 12:00 cost?
    # boundary_continuity False is the plain loss on the numbers, with its jump at 12:00 (boundary discontinuity),
    # True the loss on the shortest difference on the dial, so no jump.
    # dropout 0.0 is the best regression setting of the sweep, so every loss runs both ways there as well,
    # not only at the tuned 0.2: a fair comparison
    loss_config = {
        "loss_name": ["mse", "l1", "smooth_l1"],            # mse, l1, smooth_l1
        "boundary_continuity": [False, True],               # False, True
        "dropout": [0.0, 0.2],                              # 0.0, 0.2
    }

    # Final results on the 150x150 images, as the assignment suggests: the n_best trials of each subtask
    # (lowest validation error on 75x75 - prototypes) are trained again on 150x150 with the same hyperparameters.
    # A 150x150 trial takes much longer time than a 75x75 one, so 2 x 3 = 6 trials instead of all 49.
    final_config = {
        "image_size": 150,                  # 150
        "n_best": 3,                        # trials per subtask
        "num_epochs": 20,                   # epochs per final trial
    }

    # comment a line out to skip that part
    run_task2_experiments(
        global_config=global_config,
        classification_config=classification_config,
        resolution_config=resolution_config,
        regression_config=regression_config,
        loss_config=loss_config,
        final_config=final_config,
    )


if __name__ == "__main__":
    Task2()
