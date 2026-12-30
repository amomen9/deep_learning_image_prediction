"""
Library_experiment_orchestrator.py - Runs the Task 1 and Task 2 trials whose values Experiment_Task1.py and
Experiment_Task2.py hold.

Contents
--------
run_selected_experiments - Top-level driver: wipes the previous TensorBoard runs, runs the sweeps,
                           draws one comparison plot per swept HP, takes the best CNN configs of this
                           execution to CIFAR-10 and prints the transfer table at the end.
run_task1_trial          - One config written out in Experiment_Task1.py, the winner or the baseline of an
                           experiment, ready for plot_learning_curves.
_run_single_trial        - One trial: checkpoint reuse or training through the Image_Prediction file,
                           checkpoint save and the learning-curve plot (saved only, not shown).
_plot_sweeps             - One comparison plot per swept HP, named after the HP and the values tried.
_best_sweep_trials       - The best sweep trials of one model type by validation accuracy.
_print_best_configs      - The best Fashion-MNIST CNN trials, printed right after the Fashion-MNIST sweeps.
_cifar10_hyperparams   - A Fashion-MNIST CNN config in the form Image_Prediction_T1_2_2.py takes.

Task 2 (Experiment_Task2.py)
run_task2_experiments    - Top-level driver of the tell-the-time trials: the classification, regression
                           and multi-head sweeps, the number-of-classes, loss and alpha studies, then
                           their tables and figures and the best trials of each subtask.
run_task2_trial          - run_task1_trial for one of the Task 2 subtasks, called by Experiment_Task2.py.
_run_single_task2_trial  - One Task 2 trial through Image_Prediction_T2_1.py, Image_Prediction_T2_2.py or Image_Prediction_T2_3.py, with the same
                           checkpoint reuse as Task 1.
_print_task2_best        - The 3 best trials of one subtask by validation common sense error.
_compare_task2_formulations - The best trial of every subtask side by side, table and figure.
_run_task2_final         - The best prototype (75x75) trials of every subtask trained again at the
                           final size (150x150), next to their prototype numbers.
_print_task2_sweep_table - Last-epoch validation error of every Task 2 sweep trial, one row per swept HP.
"""
import contextlib
import io
import os
import shutil

from Library_and_hp_sweeps import build_sweep_trials,build_sweep_groups , sweep_plot_name, build_transfer_trials
from Library_and_hp_sweeps import build_grid_trials
from Library_plotting import plot_validation_comparison, plot_hp_sweep, build_hp_legend_labels
from Library_checkpointing import trial_checkpoint_path, load_matching_checkpoint, save_checkpoint
from Library_plotting import plot_learning_curves
from Library_paths import project_path


#Same folder the SummaryWriter of Image_Prediction_T1_2_1.py and Image_Prediction_T1_2_2.py writes into
TENSORBOARD_DIR = project_path("runs" , "task1plots")
# True: a trial reused from its checkpoint replays without its per-epoch lines, one line per trial is enough at the
# end of the notebooks (report_appendix=True of the Experiment files). Off for a normal run
QUIET_REPLAY = False
# the HP sweeps of Task 1 stay in its HPO folder: the winner against the baseline of an experiment there, one
# comparison plot per swept HP in All_sweeps. Any other plot goes to the folder of its experiment
TASK1_HPO_PLOTS_DIR = os.path.join("plots", "Task1", "HPO")
TASK1_SWEEP_PLOTS_DIR = os.path.join("plots", "Task1", "HPO", "All_sweeps")
TASK1_CIFAR10_PLOTS_DIR = os.path.join("plots", "Task1", "cifar10_cnn")


def _run_single_trial(*, dataset, run_name, hyperparams, num_epochs,
                      use_saved_disk_networks_checkpoints, plots_dir=TASK1_HPO_PLOTS_DIR,plot_name= None):
    """Run one trial (one set of hyperparameters) through the Image_Prediction file of its dataset."""
    # imported here, so a dataset no trial uses is never loaded
    if dataset == "CIFAR10":
        import Image_Prediction_T1_2_2 as trial_file
    else:
        import Image_Prediction_T1_2_1 as trial_file

    # ── Checkpoint reuse (as in DeepRL_TSP, without training continuation) ──
    # The sidecar metadata holds every hyperparameter of the trial plus num_epochs,
    # and a saved trial is reused only on an exact match. Reused means not trained
    # again: the Image_Prediction file loads the network and replays the saved epoch numbers.
    checkpoint_path = trial_checkpoint_path(dataset= dataset, run_name=run_name)
    metadata = {
        "dataset": dataset,
        **hyperparams,
        "num_epochs": num_epochs,
        "use_saved_disk_networks_checkpoints": use_saved_disk_networks_checkpoints,
    }
    #the default CNN depth stays out, the way the saved checkpoints have it, so they still match
    if metadata.get("n_conv_layers") == 2:
        del metadata["n_conv_layers"]
    saved =None
    if use_saved_disk_networks_checkpoints :
        saved = load_matching_checkpoint(checkpoint_path=checkpoint_path, metadata=metadata)
        if saved is None :
            print("  [checkpoint] no saved trial matches - training")
        else:
            print(f"  [checkpoint] reusing {os.path.relpath(checkpoint_path)} - training skipped")

    # Image_Prediction file trains (or replays), validates and tests this one trial; a quiet replay drops its per-epoch lines
    with contextlib.redirect_stdout(io.StringIO()) if QUIET_REPLAY and saved is not None else contextlib.nullcontext():
        result = trial_file.run_trial(
            **hyperparams,
            run_name=run_name,
            num_epochs= num_epochs,
            state_dict=None if saved is None else saved["state_dict"],
            history=None if saved is None else saved["history"],
        )

    # ── Persist a freshly trained network, a reused one is on disk already ──
    if saved is None :
        history = {key: result[key] for key in ("train_loss", "train_acc", "val_loss" , "val_acc")}
        # an early stopping trial keeps the weights of its watches too, on reuse they are tested again
        if result.get("early_stopping"):
            history["early_stopping"] = result["early_stopping"]
        save_checkpoint(
            payload={
                "state_dict": result["model"].state_dict(),
                "history": history,
            },
            checkpoint_path=checkpoint_path,
            metadata=metadata,
        )

    # ── Learning curves of this trial, saved to plots_dir ──
    # no window for any of them, the pdfs are what we look at afterwards
    if plot_name is not None:
        plot_learning_curves(
            plot_name,
            result["train_loss"],
            result["train_acc"],
            result["val_loss"],
            result["val_acc"],
            test_acc= result["test_acc"],
            show=False,
            out_dir=plots_dir,
            hyperparams=hyperparams,
        )
    return result


def run_task1_trial(*, global_config, run_name, hyperparams, dataset="FashionMNIST"):
    """One config written out in Experiment_Task1.py, a saved trial with these values is reused.
    dataset: "FashionMNIST" (Image_Prediction_T1_2_1.py) or "CIFAR10" (Image_Prediction_T1_2_2.py, a CNN only, so no model_type)
    Returns its result with its hyperparams, what plot_learning_curves takes as optimal or baseline."""
    result = _run_single_trial(
        dataset=dataset,
        run_name=run_name,
        hyperparams=hyperparams,
        num_epochs=int(global_config["num_epochs"] ),
        use_saved_disk_networks_checkpoints=bool(global_config["checkpoints"]["use_saved_disk_networks_checkpoints"]),
    )
    return {**result, "hyperparams": hyperparams}


def _plot_sweeps(plot_prefix, sweep_groups, results, out_dir, **metric):
    """One comparison plot per swept HP, named after the HP and the values tried.
    ``sweep_groups`` comes from build_sweep_groups, ``metric`` goes to plot_hp_sweep."""
    for key, values, run_names in sweep_groups:
        plot_hp_sweep( key, values, [results[run_name] for run_name in run_names],
                      name=f"{plot_prefix}_HPO_{sweep_plot_name({key: values})}.pdf", out_dir=out_dir, **metric)


def _best_sweep_trials(sweep_results, model_type, n_best=1):
    """The n_best trials of one model type by last-epoch validation accuracy, best first.
    ``sweep_results`` holds (val_acc, run_name, hyperparams)."""
    trials = [trial for trial in sweep_results if trial[2]["model_type"] == model_type]
    return sorted(trials, key= lambda item: item[0], reverse=True)[:n_best]


def _print_best_configs(best) :
    """Print the Fashion-MNIST CNN trials that go on to CIFAR-10, ``best`` comes from _best_sweep_trials."""
    print("\n===============================================")
    print( f"{len(best)} best Fashion-MNIST CNN configurations by validation accuracy (last epoch):")
    for rank, (val_acc, run_name, hyperparams) in enumerate(best, start=1):
        print(f"{rank}. {run_name}: validation accuracy {val_acc:.2f}%")
        print("   " + ", ".join(f"{key}={value}" for key, value in hyperparams.items()))
    print("===============================================")


def _cifar10_hyperparams(hyperparams):
    """A Fashion-MNIST CNN config as Image_Prediction_T1_2_2.py takes it. That file only has a CNN, so no model_type.
    A scheduler or an augmentation stays only when the config uses one, otherwise the key is left out
    the way the saved CIFAR-10 checkpoints have it, so they still match."""
    config ={key: value for key, value in hyperparams.items() if key != "model_type"}
    for key in ("scheduler_name", "augmentation"):
        if config.get(key) == "none":
            del config[key]
    return config


def run_selected_experiments(*, global_config, mlp_config=None, cnn_config=None, cifar10_config=None):
    """Run every Task 1 trial that Experiment_Task1.py asks for, one after another.

    Parameters
    ----------
    global_config : dict
        ``num_epochs`` of every trial and the ``checkpoints`` dict.
    mlp_config, cnn_config : dict or None
        Fashion-MNIST sweeps, run by Image_Prediction_T1_2_1.py. None skips them.
    cifar10_config : dict or None
        ``n_best`` and the ``baseline``. The n_best CNN configs of the sweep of this execution and the
        baseline run on CIFAR-10 by Image_Prediction_T1_2_2.py, for the transfer table and figure. None skips them.

    Returns the best sweep trial of every model type that was swept, {"MLP": ..., "CNN": ...}, each one
    a result with its hyperparams, what plot_learning_curves takes as optimal.
    """
    if cifar10_config is not None and cnn_config is None:
        raise ValueError("cifar10_config needs cnn_config: CIFAR-10 runs the best configs of the CNN sweep." )

    num_epochs =int(global_config["num_epochs"])
    use_saved_disk_networks_checkpoints = bool(
        global_config["checkpoints"]["use_saved_disk_networks_checkpoints"]
    )

    # TensorBoard keeps this execution only, so the previous one goes first
    shutil.rmtree(TENSORBOARD_DIR, ignore_errors=True)

    #(dataset, run_name, hyperparams) of every sweep trial, in run order
    sweep_trials = []
    # (start of the plot names, sweep groups) of every experiment, for the comparison plots
    experiments = []
    if mlp_config is not None:
        sweep_trials += [("FashionMNIST", name, hp) for name,hp in build_sweep_trials("fmnist_mlp", mlp_config)]
        experiments.append(("Image_Prediction_T1_2_1_mlp", build_sweep_groups("fmnist_mlp", mlp_config)) )
    if cnn_config is not None :
        sweep_trials += [("FashionMNIST", name, hp) for name, hp in build_sweep_trials("fmnist_cnn", cnn_config)]
        experiments.append(("Image_Prediction_T1_2_1_cnn",build_sweep_groups("fmnist_cnn", cnn_config)))

    # the CIFAR-10 trials and the Fashion-MNIST baseline, the configs of the best ones are known only after
    # the sweeps but their number is known already
    n_transfer_trials = 0
    if cifar10_config is not None:
        n_transfer_trials= int(cifar10_config["n_best"]) +(2 if cifar10_config.get("baseline") else 0)
        #the CIFAR-10 trials once more for early stopping
        if cifar10_config.get("early_stopping_patience") is not None:
            n_transfer_trials += int(cifar10_config["n_best"]) + (1 if cifar10_config.get("baseline") else 0)
    n_trials= len(sweep_trials) + n_transfer_trials
    print(f"Trials to run: {n_trials}\n")

    # every result by run name, for the summaries at the end
    results= {}

    def run_trials(trials) :
        for dataset, run_name,hyperparams in trials:
            print(f"\nTrial {len(results) + 1}/{n_trials}: {run_name}" )
            results[run_name] = _run_single_trial(
                dataset=dataset,
                run_name=run_name,
                hyperparams=hyperparams,
                num_epochs= num_epochs,
                use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
                plots_dir=TASK1_CIFAR10_PLOTS_DIR,
                #the Fashion-MNIST trials have no plot of their own, they are compared in All_sweeps
                plot_name=f"Image_Prediction_T1_2_{run_name}" if dataset == "CIFAR10" else None,
            )

    run_trials( sweep_trials)

    # (val_acc, run_name, hyperparams) of every sweep trial, the best ones are picked from here
    sweep_results = [(results[run_name]["val_acc"][-1], run_name, hp) for _, run_name, hp in sweep_trials]
    for plot_prefix, sweep_groups in experiments:
        _plot_sweeps( plot_prefix, sweep_groups, results, TASK1_SWEEP_PLOTS_DIR)

    if cifar10_config is not None:
        best = _best_sweep_trials(sweep_results, "CNN", int(cifar10_config["n_best"]))
        _print_best_configs(best)
        transfer_config = {**cifar10_config, "best_configs": [_cifar10_hyperparams(hp) for _, _, hp in best]}

        # transfer configs by short name (baseline, best1, ...), on Fashion-MNIST first
        transfer_configs = {}
        # short name -> Fashion-MNIST run name, the sweep trial with exactly the same hyperparameters when
        # there is one, reused instead of a second run. Every best config has one.
        fashion_run_names = {}
        transfer_trials =[]
        for name, hp in build_transfer_trials("fmnist_cnn", transfer_config):
            short_name = name.rsplit("_",1)[1]
            transfer_configs[short_name] = hp
            # back to the Fashion-MNIST form, a config without these keys has neither of them
            fashion_hp = { "model_type": "CNN", "scheduler_name": "none", "augmentation": "none", **hp}
            twins = [run_name for _,run_name, sweep_hp in sweep_trials if sweep_hp == fashion_hp]
            fashion_run_names[short_name] =twins[0 ] if twins else name
            if not twins:
                transfer_trials.append(("FashionMNIST", name, fashion_hp))
        transfer_trials += [("CIFAR10", name, hp) for name, hp in build_transfer_trials("cifar10_cnn", transfer_config)]
        run_trials(transfer_trials)

        # the same configs on both datasets: do the gains transfer?
        import Image_Prediction_T1_2_2
        short_names = list(transfer_configs)
        Image_Prediction_T1_2_2.compare_transfer(
            short_names,
            [transfer_configs[short_name] for short_name in short_names],
            [results[fashion_run_names[short_name]] for short_name in short_names],
            [results[f"cifar10_cnn_{short_name}"] for short_name in short_names],
            out_dir=TASK1_CIFAR10_PLOTS_DIR,
        )

        # early stopping on CIFAR-10: the same configs again, under their own run names and checkpoints so the
        # trials above stay as they are. Each one trains all the epochs and keeps the weights early stopping
        # would end with as well, then both networks of that one run go through the test set
        patience = cifar10_config.get("early_stopping_patience")
        if patience is not None:
            stopping_results = []
            for name, hp in build_transfer_trials("cifar10_cnn", transfer_config):
                run_name = f"{name}_early_stopping"
                print(f"\nTrial {len(results) + 1}/{n_trials}: {run_name}")
                # no learning-curve plot of its own, so the number of plots stays the same
                results[run_name] = _run_single_trial(
                    dataset="CIFAR10",
                    run_name=run_name,
                    hyperparams={**hp, "early_stopping_patience": patience},
                    num_epochs=num_epochs,
                    use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
                    plot_name=None,
                )
                stopping_results.append(results[run_name])
            Image_Prediction_T1_2_2.compare_early_stopping(short_names, stopping_results, patience)

    # the winner of every experiment, for the optimal plots of Experiment_Task1.py
    optimal= {}
    for model_type in ("MLP", "CNN"):
        for _,run_name, hyperparams in _best_sweep_trials(sweep_results, model_type):
            optimal[model_type] = {**results[run_name], "hyperparams": hyperparams}
    return optimal


# ──────────────────────────────── Task 2 ────────────────────────────────

# Same folder the SummaryWriter of Image_Prediction_T2_1.py, Image_Prediction_T2_2.py and Image_Prediction_T2_3.py writes into
TASK2_TENSORBOARD_DIR = project_path("runs", "task2plots")
# the folders of Task 1 again: the HP sweeps in HPO and All_sweeps, any other plot in the folder of its experiment
TASK2_PLOTS_DIR = os.path.join("plots", "Task2")
TASK2_HPO_PLOTS_DIR = os.path.join("plots", "Task2", "HPO" )
TASK2_SWEEP_PLOTS_DIR = os.path.join("plots", "Task2", "HPO", "All_sweeps")
# start of the plot names of every subtask
TASK2_PLOT_PREFIXES = {"classification": "Image_Prediction_T2_1_classification", "regression": "Image_Prediction_T2_2_regression",
                       "multi_head": "Image_Prediction_T2_3_multi_head"}


def _run_single_task2_trial(*, subtask, run_name, hyperparams, num_epochs, image_size,
                            use_saved_disk_networks_checkpoints, plots_dir=TASK2_HPO_PLOTS_DIR, plot_name=None):
    """Run one Task 2 trial through the Image_Prediction file of its subtask, 'classification', 'regression' or 'multi_head'."""
    # imported here, so a subtask no trial uses is never loaded
    if subtask == "classification" :
        import Image_Prediction_T2_1 as trial_file
    elif subtask == "regression":
        import Image_Prediction_T2_2 as trial_file
    else:
        import Image_Prediction_T2_3 as trial_file

    # one checkpoint folder per image size, so the 75x75 and 150x150 networks never mix
    dataset = f"Clock{image_size}"
    checkpoint_path = trial_checkpoint_path( dataset= dataset, run_name=run_name)
    metadata = {
        "dataset": dataset,
        "subtask": subtask,
        **hyperparams,
        "image_size" : image_size,
        "num_epochs": num_epochs,
        "use_saved_disk_networks_checkpoints": use_saved_disk_networks_checkpoints,
    }
    saved = None
    if use_saved_disk_networks_checkpoints :
        saved = load_matching_checkpoint(checkpoint_path=checkpoint_path, metadata=metadata)
        if saved is None :
            print("  [checkpoint] no saved trial matches - training")
        else:
            print(f"  [checkpoint] reusing {os.path.relpath(checkpoint_path)} - training skipped")

    # Image_Prediction file trains (or replays), validates and tests this one trial; a quiet replay drops its per-epoch lines
    with contextlib.redirect_stdout(io.StringIO()) if QUIET_REPLAY and saved is not None else contextlib.nullcontext():
        result = trial_file.run_trial(
            **hyperparams,
            image_size=image_size,
            run_name=run_name,
            num_epochs= num_epochs,
            state_dict=None if saved is None else saved["state_dict"],
            history=None if saved is None else saved["history"],
        )

    # a freshly trained network goes to disk, with the per-epoch numbers its Image_Prediction file keeps
    if saved is None :
        save_checkpoint(
            payload={
                "state_dict": result["model"].state_dict(),
                "history": {key: result[key] for key in trial_file.history_keys},
            },
            checkpoint_path=checkpoint_path,
            metadata=metadata,
        )

    # loss and common sense error curves of this trial, saved only
    if plot_name is not None:
        plot_learning_curves(
            plot_name,
            result["train_loss"],
            result["train_cse"],
            result["val_loss"],
            result["val_cse"],
            test_acc=result["test_cse"],
            show=False,
            out_dir=plots_dir,
            metric_name="Common sense error",
            metric_unit="min",
            hyperparams=hyperparams,
        )
    return result


def run_task2_trial(*, global_config, subtask, run_name, hyperparams ):
    """One config of a subtask written out in Experiment_Task2.py, a saved trial with these values is reused.
    Returns its result with its hyperparams, what plot_learning_curves takes as optimal or baseline."""
    result = _run_single_task2_trial(
        subtask=subtask,
        run_name=run_name,
        hyperparams=hyperparams,
        num_epochs=int(global_config["num_epochs"] ),
        image_size=int(global_config["image_size"]),
        use_saved_disk_networks_checkpoints=bool(global_config["checkpoints"]["use_saved_disk_networks_checkpoints"]),
    )
    return {**result, "hyperparams": hyperparams}


def _best_by_validation(results, n_best):
    """The n_best of (run_name, hyperparams, result) by last-epoch validation common sense error, lowest first."""
    return sorted(results , key=lambda item: item[2]["val_cse"][-1])[:n_best]


def _print_task2_best(subtask, results, n_best=3):
    """Print the n_best trials of one subtask by last-epoch validation common sense error, lowest first.
    ``results`` holds (run_name, hyperparams, result). Returns the best one."""
    best = _best_by_validation( results, n_best)
    print("\n===============================================")
    print(f"{n_best} best {subtask} configurations by validation common sense error (last epoch):")
    for rank , (run_name, hyperparams, result) in enumerate(best, start=1):
        print(f"{rank}. {run_name}: validation error {result['val_cse'][-1]:.2f} min, "
              f"test error {result['test_cse']:.2f} min")
        print("   " + ", ".join(f"{key}={value}" for key, value in hyperparams.items()))
    print("===============================================")
    return best[0]


def _print_task2_sweep_table(sweep_groups, results):
    """Last-epoch validation common sense error of every sweep trial: one row per swept HP and subtask, the
    values in the order of the config list, the tuned one (the middle one) marked *.
    ``sweep_groups`` holds the build_sweep_groups list of every subtask by subtask name."""
    print("\n===============================================")
    print("Task 2 sweeps, last-epoch validation common sense error (min), * = tuned value:")
    keys = []
    for groups in sweep_groups.values():
        keys += [key for key, _, _ in groups if key not in keys]
    for key in keys:
        print(f"{key}:")
        for subtask, groups in sweep_groups.items():
            group = next((g for g in groups if g[0] == key), None)
            if group is None:
                continue
            _, values, run_names = group
            cells = [f"{value}{'*' if name.endswith('_tuned') else ''} {results[name]['val_cse'][-1]:.2f}"
                     for value, name in zip(values, run_names)]
            print(f"   {subtask:15s}" + " | ".join(cells))
    print("===============================================")


def _compare_task2_formulations(best_trials, image_size):
    """Best trial of every subtask side by side: errors in a table, validation error curves in one figure.
    ``best_trials`` holds (subtask, run_name, result, hyperparams)."""
    print("\n===============================================")
    print("The subtasks against each other, best trial of each (errors in minutes):")
    print(f"{'subtask':15s} {'val err':>7s} {'test err':>8s} {'median':>6s} {'near 12':>7s}  run")
    for subtask, run_name, result, _ in best_trials:
        print(f"{subtask:15s} {result['val_cse'][-1]:7.2f} {result['test_cse']:8.2f} "
              f"{result['test_cse_median']:6.1f} {result['test_cse_near_twelve']:7.2f}  {run_name}")
    print("===============================================")
    plot_validation_comparison(
        [("Validation common sense error (min)", [result["val_cse"] for _, _,result, _ in best_trials])],
        build_hp_legend_labels([subtask.replace("_", "-").capitalize() for subtask, _, _, _ in best_trials],
                               [hyperparams for _, _, _, hyperparams in best_trials]),
        name=f"Image_Prediction_T2_formulations_clock{image_size}.pdf", ylabel="", out_dir=os.path.join(TASK2_PLOTS_DIR, "formulations"),
        yscale="log")


def _run_task2_final(*, finalists, prototype_size, final_size, num_epochs, use_saved_disk_networks_checkpoints,
                     extra_conv_blocks=0):
    """Train the finalists again at final_size with the same hyperparameters, then print every one of them
    next to its prototype numbers. ``finalists`` holds (subtask, run_name, hyperparams, prototype_result).
    ``extra_conv_blocks`` more conv blocks go on top of the backbone, each with the kernels of its last block.
    Returns the best final trial of every subtask, picked by final validation error, as
    (subtask, run_name, result, hyperparams)."""
    finals = []
    # the finalists of a subtask come best first, so their plots are best1, best2, ...
    ranks= {}
    for i, (subtask, run_name, prototype_hyperparams, prototype_result) in enumerate(finalists):
        # the same name with the final size, e.g. clock75_cls_tuned -> clock150_cls_tuned
        final_name = run_name.replace(f"clock{prototype_size}_", f"clock{final_size}_", 1)
        # the bigger image gets the extra blocks, the channels in the checkpoint metadata and the legends show them
        channels = tuple(prototype_hyperparams["channels"])
        hyperparams = {**prototype_hyperparams, "channels": channels + (channels[-1 ],) * extra_conv_blocks}
        print(f"\nFinal trial {i + 1}/{len(finalists)}: {final_name}")
        ranks[subtask] = ranks.get(subtask, 0 ) + 1
        result = _run_single_task2_trial(
            subtask=subtask,
            run_name=final_name,
            hyperparams=hyperparams,
            num_epochs= num_epochs,
            image_size=final_size,
            use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
            plots_dir=os.path.join( TASK2_PLOTS_DIR, subtask),
            plot_name=f"{TASK2_PLOT_PREFIXES[subtask]}_clock{final_size}_best{ranks[subtask]}",
        )
        finals.append((subtask,final_name, prototype_result, result, hyperparams))

    # the validation error picks the best final trial, the test error is only reported
    best = {}
    for subtask, final_name, _, result, hyperparams in finals:
        if subtask not in best or result["val_cse"][-1] < best[subtask][ 2]["val_cse"][-1]:
            best[subtask] = (subtask, final_name, result, hyperparams)

    print("\n===============================================")
    print(f"Final results at {final_size}x{final_size}: the best {prototype_size}x{prototype_size} trials "
          f"trained again (errors in minutes, * = best of its subtask by validation error):")
    print(f"{'subtask':15s} {f'val {prototype_size}':>7s} | {f'val {final_size}':>7s} {'test':>7s} "
          f"{'median':>6s} {'near 12':>7s}  run")
    for subtask, final_name, prototype_result, result, _ in finals:
        mark = "*" if best[subtask][1] == final_name else " "
        print(f"{subtask:15s} {prototype_result['val_cse'][-1]:7.2f} | {result['val_cse'][-1]:7.2f} "
              f"{result['test_cse']:7.2f} {result['test_cse_median']:6.1f} {result['test_cse_near_twelve']:7.2f} "
              f"{mark}{final_name}")
    print("===============================================")
    return [best[subtask] for subtask in ("classification","regression", "multi_head") if subtask in best]


def run_task2_experiments(*, global_config, classification_config= None, resolution_config=None,
                          regression_config=None, loss_config=None, multi_head_config=None, alpha_config=None,
                          final_config=None):
    """Run every Task 2 trial that Experiment_Task2.py asks for, one after another.

    Parameters
    ----------
    global_config : dict
        ``num_epochs`` and ``image_size`` of every trial and the ``checkpoints`` dict.
    classification_config, regression_config, multi_head_config : dict or None
        HP sweeps of subtask 1 (Image_Prediction_T2_1.py), subtask 2 (Image_Prediction_T2_2.py) and subtask 3 (Image_Prediction_T2_3.py). None skips them.
    resolution_config : dict or None
        Grid of number-of-classes values on top of the tuned classification trial.
        Needs classification_config. None skips it.
    loss_config : dict or None
        Grid of loss functions with and without boundary continuity (and any other key it
        lists, e.g. dropout) on top of the tuned regression trial. Needs regression_config.
        None skips it.
    alpha_config : dict or None
        Grid of minute loss weights with both minute heads on top of the tuned multi-head
        trial. Needs multi_head_config. None skips it.
    final_config : dict or None
        Final stage: the ``n_best`` trials of every subtask (by validation error at the
        global image_size) trained again at ``image_size``, for ``num_epochs`` (global
        num_epochs when left out), with ``extra_conv_blocks`` more conv blocks (0 when left out). None skips it.
    """
    num_epochs =int(global_config["num_epochs"])
    image_size = int(global_config["image_size"])
    use_saved_disk_networks_checkpoints = bool(
        global_config["checkpoints"]["use_saved_disk_networks_checkpoints"]
    )

    # TensorBoard keeps this execution only, so the previous one goes first
    shutil.rmtree( TASK2_TENSORBOARD_DIR, ignore_errors= True)

    #(group, subtask, run_name, hyperparams) of every trial, in run order
    trials= []

    def add_trials(group, subtask, named_trials):
        """Append the trials and return their run names; a trial with exactly the hyperparameters of
        one already there (e.g. the tuned one) is not added again and gets that one's name."""
        names = []
        for run_name, hyperparams in named_trials:
            twin = next((trial[2] for trial in trials if trial[1] == subtask and trial[3] == hyperparams), None)
            if twin is None:
                trials.append((group, subtask, run_name, hyperparams))
            names.append( twin or run_name)
        return names

    # run names carry the image size, so the checkpoints of 75x75 and 150x150 runs sit side by side
    studies = {}
    # sweep groups of every subtask, for the comparison plots
    sweep_groups = {}
    for subtask, prefix, sweep_config, grid_config in (
            ("classification", f"clock{image_size}_cls", classification_config, resolution_config),
            ("regression", f"clock{image_size}_reg", regression_config, loss_config),
            ("multi_head", f"clock{image_size}_mh", multi_head_config, alpha_config)):
        if sweep_config is None:
            continue
        sweep_trials= build_sweep_trials(prefix, sweep_config)
        add_trials("sweep", subtask, sweep_trials)
        sweep_groups[subtask] = build_sweep_groups(prefix, sweep_config)
        if grid_config is not None:
            # the tuned trial is the first of the sweep
            studies[subtask] = add_trials("grid", subtask, build_grid_trials(prefix, sweep_trials[0][1], grid_config))

    # every result by run name, for the summaries at the end
    results= {}
    print(f"Trials to run: {len(trials)}\n")
    for i, (group,subtask, run_name, hyperparams) in enumerate(trials):
        print(f"\nTrial {i + 1}/{len(trials)}: {run_name}")
        results[run_name] = _run_single_task2_trial(
            subtask=subtask,
            run_name=run_name,
            hyperparams=hyperparams,
            num_epochs= num_epochs,
            image_size=image_size,
            use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
        )

    hyperparams_of = {trial[2]: trial[3] for trial in trials}

    for subtask, groups in sweep_groups.items():
        _plot_sweeps(TASK2_PLOT_PREFIXES[subtask], groups, results, TASK2_SWEEP_PLOTS_DIR, metric_key="val_cse",
                     metric_label="Validation common sense error (min)", maximize=False)
    if sweep_groups:
        _print_task2_sweep_table(sweep_groups, results)

    # subtask 1: what does a finer classification buy, and what does it cost?
    if "classification" in studies:
        import Image_Prediction_T2_1
        names = studies["classification"]
        Image_Prediction_T2_1.summarize_resolution(names, [hyperparams_of[name] for name in names],
                                     [results[name] for name in names],
                                     name=f"{TASK2_PLOT_PREFIXES['classification']}_HPO_"
                                          f"{sweep_plot_name(resolution_config)}.pdf",
                                     out_dir=TASK2_SWEEP_PLOTS_DIR)
    # subtask 2: which loss, and what does the jump at 12:00 cost?
    if "regression" in studies:
        import Image_Prediction_T2_2
        names = studies["regression"]
        Image_Prediction_T2_2.summarize_losses( names, [hyperparams_of[name] for name in names ],
                                 [results[name] for name in names],
                                 name=f"{TASK2_PLOT_PREFIXES['regression']}_HPO_{sweep_plot_name(loss_config)}.pdf",
                                 out_dir=TASK2_SWEEP_PLOTS_DIR)
    #subtask 3: how much weight does the minute loss need, and what does reading two heads cost?
    if "multi_head" in studies :
        import Image_Prediction_T2_3
        names = studies["multi_head"]
        Image_Prediction_T2_3.summarize_alpha( names, [hyperparams_of[name] for name in names],
                                [results[name] for name in names ],
                                name=f"{TASK2_PLOT_PREFIXES['multi_head']}_HPO_{sweep_plot_name(alpha_config)}.pdf",
                                out_dir=TASK2_SWEEP_PLOTS_DIR)

    # best trial of each subtask over all of its trials, sweeps and studies together
    best_trials =[]
    #(subtask, run_name, hyperparams, result) of the trials that go on to the final size
    finalists = []
    for subtask in ("classification", "regression", "multi_head"):
        subtask_results = [(trial[2], trial[3], results[trial[2]]) for trial in trials if trial[1] == subtask]
        if subtask_results:
            run_name, hyperparams, result = _print_task2_best(subtask, subtask_results)
            best_trials.append((subtask, run_name, result, hyperparams))
            if final_config is not None :
                finalists += [(subtask , *trial) for trial in _best_by_validation(subtask_results, int(final_config["n_best"]))]
    if len(best_trials) >= 2 :
        _compare_task2_formulations(best_trials, image_size)

    # final stage: only the best prototype trials at the final size, as the task description suggests
    if finalists :
        final_size = int(final_config["image_size"])
        if final_size == image_size :
            print( f"\nfinal_config skipped: its image_size is the global one ({image_size}), so the trials above "
                  f"are the final ones already")
            return
        best_final = _run_task2_final(
            finalists=finalists,
            prototype_size=image_size,
            final_size= final_size,
            num_epochs=int(final_config.get("num_epochs", num_epochs)),
            use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
            extra_conv_blocks=int(final_config.get("extra_conv_blocks", 0)),
        )
        if len(best_final) >= 2:
            _compare_task2_formulations(best_final, final_size)
