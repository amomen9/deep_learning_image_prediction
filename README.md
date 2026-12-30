# Building MLPs and CNNs for Image Prediction
The repository for the Deep Learning project on image prediction with MLPs and CNNs

## Project structure

Everything in the repository, apart from what **.gitignore** keeps out and the **Report/** folder.

| Path | What it holds |
| --- | --- |
| **Image_Prediction_Task1_notebook.ipynb** | Task 1 notebook: the code of the three **Image_Prediction_T1_*.py** files in order, with a short note before every cell |
| **Image_Prediction_Task2_notebook.ipynb** | Task 2 notebook: the same for the three **Image_Prediction_T2_*.py** files |
| **Image_Prediction_Task1_notebook.py** | the Task 1 notebook converted to one script (the .py copy the task description asks for) |
| **Image_Prediction_Task2_notebook.py** | the Task 2 notebook converted to one script |
| **Image_Prediction_T1_1.py** | Task 1, item 1: MLP on MNIST |
| **Image_Prediction_T1_2_1.py** | Task 1, item 2: reference and configurable MLP and CNN on Fashion-MNIST, one trial (**run_trial**) |
| **Image_Prediction_T1_2_2.py** | Task 1, item 2: CNN on CIFAR-10, the transfer table and early stopping |
| **Image_Prediction_T2_1.py** | Task 2, subtask 1: the time as one of n classes |
| **Image_Prediction_T2_2.py** | Task 2, subtask 2: the time as one number (regression), with and without boundary continuity |
| **Image_Prediction_T2_3.py** | Task 2, subtask 3: multi-head network, hour and minute heads with a joint loss |
| **Experiment_Task1.py** | Task 1 sweep values and driver: Fashion-MNIST sweeps, CIFAR-10 transfer, optimal against baseline, overfitting |
| **Experiment_Task2.py** | Task 2 sweep values and driver: the three subtask sweeps and studies, the final 150x150 runs, overfitting |
| **Library_experiment_orchestrator.py** | runs the trials of both Experiment files, reuses checkpoints, draws the comparison plots and prints the tables |
| **Library_and_hp_sweeps.py** | builds the trials of a sweep (one hyperparameter at a time) and of a full grid |
| **Library_checkpointing.py** | saves a trained trial and finds a matching one again |
| **Library_plotting.py** | every figure of the project |
| **Library_paths.py** | **project_path**, so files land in the project folder whatever folder the code starts from |
| **Library_progress_bar.py** | the tqdm progress bar of the training loops |
| **view_images.py** | shows 16 random clock images and one MNIST and one Fashion-MNIST image |
| **other_files/Image_Prediction_plots.py** | early one-run version of the Fashion-MNIST script, kept for reference |
| **Expermint_Task1_one-run-results.txt** | console output of one full run of **Experiment_Task1.py** |
| **HP_sweeps_Task1.xlsx** | Task 1 sweep results, sheets CNN sweeps, MLP sweeps and CIFAR-10 transfer |
| **MLP-vs-CNN_Cost_Comparison.xlsx** | cost of the optimum MLP against the optimum CNN (training time on GPU and CPU, checkpoint size) |
| **requirements.txt** | pinned package versions |
| **LICENSE** | MIT license |
| **README.md** | this file |
| **.gitignore** | what stays out of the repository (data, caches, LaTeX build files) |
| **assignment_files/** | the task description: **IDL_A1_2026.pdf**, **IDL_A1_2026.docx** and **assignment_description.txt** |
| **checkpoints/FashionMNIST/** | 51 Task 1 trials |
| **checkpoints/CIFAR10/** | 9 Task 1 trials: baseline and 3 best configs, each with and without early stopping, and the overfitting run |
| **checkpoints/Clock75/** | 96 Task 2 prototype trials on 75x75 images |
| **checkpoints/Clock150/** | 15 Task 2 final trials on 150x150 images |
| **plots/Task1/HPO/** | optimal against baseline, training and validation curves of the MLP and the CNN |
| **plots/Task1/HPO/All_sweeps/** | one validation plot per swept hyperparameter, 8 MLP and 11 CNN sweeps on Fashion-MNIST |
| **plots/Task1/mnist_mlp/** | learning curves of the MNIST MLP |
| **plots/Task1/cifar10_cnn/** | CIFAR-10 learning curves of the baseline and the 3 best configs, and the transfer figure |
| **plots/Task1/Overfitting/** | the CIFAR-10 overfitting run |
| **plots/Task2/HPO/** | optimal against baseline for classification, regression and multi-head |
| **plots/Task2/HPO/All_sweeps/** | one validation plot per sweep of the three subtasks, plus the studies: number of classes, loss and boundary continuity (2 plots), alpha and minute head (tradeoff per head, error over the hour) |
| **plots/Task2/classification/** | the 3 best classification trials on 150x150 |
| **plots/Task2/regression/** | the 3 best regression trials on 150x150 |
| **plots/Task2/multi_head/** | the 3 best multi-head trials on 150x150 |
| **plots/Task2/formulations/** | the best trial of every subtask side by side, 75x75 and 150x150 |
| **plots/Task2/Overfitting/** | the classification overfitting run |
| **runs/task1plots/** | TensorBoard logs of the 51 Task 1 runs |
| **runs/task2plots/** | TensorBoard logs of the Task 2 runs |

## About

| Item | Value |
| --- | --- |
| Course | Introduction to Deep Learning, Leiden University, 2026 |
| Subject | Image Prediction: MLP and CNN classifiers (Task 1) and a tell-the-time network (Task 2) |
| Report | Building MLPs and CNNs for Image Prediction, Group 40 |
| Authors | Ali Momen, Maria Garro |
| Code | Python 3.14, PyTorch 2.14.1, torchvision 0.29.1 |
| License | MIT, see **LICENSE** |

## Naming conventions

Words in capitals are placeholders: N is the task number, I the item or subtask, P the part, RUN a run name.

- **Image_Prediction_TN_I.py** or **Image_Prediction_TN_I_P.py** is the code of one subtask. E.g. **Image_Prediction_T1_2_1.py** is Task 1, item 2, part 1 (Fashion-MNIST) and **Image_Prediction_T2_3.py** is Task 2, subtask 3
- **Image_Prediction_TaskN_notebook.ipynb** is the notebook of one task, the code of its **Image_Prediction_T** files in order, and **Image_Prediction_TaskN_notebook.py** the same notebook as one script
- **Experiment_TaskN.py** holds the sweep values of one task and runs them
- **Library_TOPIC.py** is code that both tasks share
- A run name is **DATA_MODEL_HYPERPARAMETER-VALUE**. DATA is **fmnist**, **cifar10**, **clock75** or **clock150** (the image size), MODEL is **mlp**, **cnn**, **cls** (classification), **reg** (regression) or **mh** (multi-head). E.g. **fmnist_cnn_dropout-0.1** is the CNN sweep trial with dropout 0.1 and every other value tuned
- A grid trial chains its pairs, e.g. **clock75_reg_loss_name-l1_boundary_continuity-False_dropout-0.0**, and channels are written as **32x64**
- Endings: **tuned** is the trial of all middle values of the sweep lists, **baseline** and **hpo_baseline** the untuned references, **best1** to **best3** the best configs, then **early_stopping** and **overfitting**
- Checkpoint of a trial: **checkpoints/DATASET/RUN.pt** (weights and per-epoch history) and **checkpoints/DATASET/RUN.txt** (its hyperparameters as JSON)
- Plot: **plots/TaskN/GROUP/Image_Prediction_TN_I_MODEL_WHAT.pdf**, e.g. **Image_Prediction_T1_2_1_cnn_HPO_Optimal-vs-Baseline.pdf**. A sweep plot ends in **HPO_Best-of-HYPERPARAMETER_VALUES.pdf**, with the values tried joined by hyphens
- TensorBoard log: **runs/taskNplots/RUN/**

## Setup

We ran everything with Python 3.14 on an NVIDIA GPU. The code falls back to the CPU when there is none, which works but takes much longer.

    pip install -r requirements.txt

On Windows pip installs the CPU only build of PyTorch. For the GPU build install torch and torchvision from the PyTorch index first, e.g. for CUDA 13.0:

    pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

Jupyter for the notebooks comes with **requirements.txt** as well. VS Code with its Jupyter extension works too.

MNIST, Fashion-MNIST and CIFAR-10 download themselves into **data/** on the first run. The clock images do not. Put **images.npy** and **labels.npy** into **data/Clock/75** and **data/Clock/150** before running Task 2.
When only the 150x150 pair is there, the 75x75 images are made from it with a 2x2 average pooling, so **data/Clock/150** alone is enough.

## Running the experiments

One command per experiment, from the repository root:

    python Image_Prediction_T1_1.py
    python Experiment_Task1.py
    python Experiment_Task2.py

- **Image_Prediction_T1_1.py** is the MNIST example of Task 1, item 1.
- **Experiment_Task1.py** runs the MLP and CNN sweeps on Fashion-MNIST, then trains the 3 best CNN configurations and a baseline on CIFAR-10.
- **Experiment_Task2.py** runs the classification, regression and multi-head sweeps on the 75x75 clock images, then trains the best trials again on 150x150.

The **Image_Prediction_T1_2_*.py** and **Image_Prediction_T2_*.py** files can also run alone, with their tuned values. They hold the networks and the training loops that the two Experiment files call.

### Notebooks

Start Jupyter from the repository root (the notebooks import the **Library_*.py** files from there), open **Image_Prediction_Task1_notebook.ipynb** or **Image_Prediction_Task2_notebook.ipynb** and use Restart and Run All. A notebook runs the same code as its **Image_Prediction_T** files on their own: one training per file with the tuned values, no sweeps and no checkpoints, so it trains from scratch and writes its plots and TensorBoard logs like the .py files do.

The two **Image_Prediction_Task1_notebook.py** and **Image_Prediction_Task2_notebook.py** scripts are the notebooks converted to code, the cells in the same order and the markdown as comments.

## Checkpoints and results

The Experiment files reuse a saved network from **checkpoints/** when its hyperparameters match exactly, so a repeated run only trains what is new. To train everything from scratch, set **use_saved_disk_networks_checkpoints** to False at the top of the Experiment file. Results can differ a little between machines even with the fixed seeds.

So with the checkpoints of this repository both Experiment files give back the numbers, tables and figures of the report without training: a reused trial prints and plots its saved per-epoch history and only the test pass runs again on its saved weights. Seed 30 fixes the data splits and the start of every trial (seed 0 in **Image_Prediction_T1_1.py**). One Fashion-MNIST trial of 10 epochs took about 40 s on our GPU (more in **MLP-vs-CNN_Cost_Comparison.xlsx**).

Plots go to **plots/** and TensorBoard logs go to **runs/**.

Each Experiment file clears its own folder in **runs/** when it starts, so TensorBoard only shows the latest execution:

    tensorboard --logdir runs
