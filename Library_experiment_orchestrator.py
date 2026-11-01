"""
Library_experiment_orchestrator.py - Runs the Task 1 and Task 2 trials whose values Experiment_Task1.py and
Experiment_Task2.py hold.

Contents
--------
run_selected_experiments - Top-level driver: wipes the previous TensorBoard runs,
                           builds the trials, runs them one by one and prints the
                           scheduler / transform summary and the transfer table at the end.
_run_single_trial        - One trial: checkpoint reuse or training through the A1 file,
                           checkpoint save and the learning-curve plot (saved only, not shown).
_print_best_configs      - The 3 best Fashion-MNIST trials by validation accuracy, printed
                           right after the Fashion-MNIST sweeps.

Task 2 (Experiment_Task2.py)
run_task2_experiments    - Top-level driver of the tell-the-time trials: the classification and
                           regression sweeps, the number-of-classes and loss studies, then their
                           tables and figures and the best trials of each subtask.
_run_single_task2_trial  - One Task 2 trial through A1_T2_1.py or A1_T2_2.py, with the same
                           checkpoint reuse as Task 1.
_print_task2_best        - The 3 best trials of one subtask by validation common sense error.
_compare_task2_formulations - Best classification against best regression trial, table and figure.
_run_task2_final         - The best prototype (75x75) trials of every subtask trained again at the
                           final size (150x150), next to their prototype numbers.
"""
import os
import shutil

from Library_and_hp_sweeps import build_sweep_trials, build_variant_trials, build_transfer_trials
from Library_and_hp_sweeps import build_grid_trials
from Library_plotting import plot_validation_comparison
from Library_checkpointing import trial_checkpoint_path, load_matching_checkpoint, save_checkpoint
from Library_plotting import plot_learning_curves


# Same folder the SummaryWriter of A1_T1_2_1.py and A1_T1_2_2.py writes into
TENSORBOARD_DIR = os.path.join("runs", "task1plots")
# every Task 1 figure goes to plots/Task1, the learning curves of the HP sweep trials
# (mlp_config and cnn_config) to its HPO subfolder
TASK1_PLOTS_DIR = os.path.join("plots", "Task1")
TASK1_HPO_PLOTS_DIR = os.path.join("plots", "Task1", "HPO")


def _run_single_trial(*, dataset, run_name, hyperparams, num_epochs,
                      use_saved_disk_networks_checkpoints, plots_dir=TASK1_PLOTS_DIR):
    """Run one trial (one set of hyperparameters) through the A1 file of its dataset."""
    # imported here, so a dataset no trial uses is never loaded
    if dataset == "CIFAR10":
        import A1_T1_2_2 as trial_file
    else:
        import A1_T1_2_1 as trial_file

    # ── Checkpoint reuse (as in DeepRL_TSP, without training continuation) ──
    # The sidecar metadata holds every hyperparameter of the trial plus num_epochs,
    # and a saved trial is reused only on an exact match. Reused means not trained
    # again: the A1 file loads the network and replays the saved epoch numbers.
    checkpoint_path = trial_checkpoint_path(dataset=dataset, run_name=run_name)
    metadata = {
        "dataset": dataset,
        **hyperparams,
        "num_epochs": num_epochs,
        "use_saved_disk_networks_checkpoints": use_saved_disk_networks_checkpoints,
    }
    saved = None
    if use_saved_disk_networks_checkpoints:
        saved = load_matching_checkpoint(checkpoint_path=checkpoint_path, metadata=metadata)
        if saved is None:
            print("  [checkpoint] no saved trial matches - training")
        else:
            print(f"  [checkpoint] reusing {os.path.relpath(checkpoint_path)} - training skipped")

    # A1 file trains (or replays), validates and tests this one trial
    result = trial_file.run_trial(
        **hyperparams,
        run_name=run_name,
        num_epochs=num_epochs,
        state_dict=None if saved is None else saved["state_dict"],
        history=None if saved is None else saved["history"],
    )

    # ── Persist a freshly trained network, a reused one is on disk already ──
    if saved is None:
        save_checkpoint(
            payload={
                "state_dict": result["model"].state_dict(),
                "history": {key: result[key] for key in ("train_loss", "train_acc", "val_loss", "val_acc")},
            },
            checkpoint_path=checkpoint_path,
            metadata=metadata,
        )

    # ── Learning curves of this trial, saved to plots_dir ──
    # no window for any of them, the pdfs are what we look at afterwards
    plot_learning_curves(
        run_name,
        result["train_loss"],
        result["train_acc"],
        result["val_loss"],
        result["val_acc"],
        test_acc=result["test_acc"],
        show=False,
        out_dir=plots_dir,
    )
    return result


def _print_best_configs(results, n_best=3):
    """Print the n_best Fashion-MNIST trials by last-epoch validation accuracy,
    the ones that go on to CIFAR-10. ``results`` holds (val_acc, run_name, hyperparams)."""
    best = sorted(results, key=lambda item: item[0], reverse=True)[:n_best]
    print("\n===============================================")
    print(f"{n_best} best Fashion-MNIST configurations by validation accuracy (last epoch):")
    for rank, (val_acc, run_name, hyperparams) in enumerate(best, start=1):
        print(f"{rank}. {run_name}: validation accuracy {val_acc:.2f}%")
        print("   " + ", ".join(f"{key}={value}" for key, value in hyperparams.items()))
    print("===============================================")


def run_selected_experiments(*, global_config, mlp_config=None, cnn_config=None, modules_config=None,
                             cifar10_config=None):
    """Run every Task 1 trial that Experiment_Task1.py asks for, one after another.

    Parameters
    ----------
    global_config : dict
        ``num_epochs`` of every trial and the ``checkpoints`` dict.
    mlp_config, cnn_config : dict or None
        Fashion-MNIST sweeps, run by A1_T1_2_1.py. None skips them.
    modules_config : dict or None
        Learning rate schedulers and vision transforms, one at a time on top of
        one base config, run by A1_T1_2_1.py. None skips them.
    cifar10_config : dict or None
        The baseline and the best configs, run on CIFAR-10 by A1_T1_2_2.py and on
        Fashion-MNIST by A1_T1_2_1.py for the transfer table and figure. None skips them.
    """
    num_epochs = int(global_config["num_epochs"])
    use_saved_disk_networks_checkpoints = bool(
        global_config["checkpoints"]["use_saved_disk_networks_checkpoints"]
    )

    # TensorBoard keeps this execution only, so the previous one goes first
    shutil.rmtree(TENSORBOARD_DIR, ignore_errors=True)

    # (group, dataset, run_name, hyperparams) of every trial, in run order
    trials = []
    if mlp_config is not None:
        trials += [("sweep", "FashionMNIST", name, hp) for name, hp in build_sweep_trials("fmnist_mlp", mlp_config)]
    if cnn_config is not None:
        trials += [("sweep", "FashionMNIST", name, hp) for name, hp in build_sweep_trials("fmnist_cnn", cnn_config)]

    # transfer configs by short name (baseline, best1, ...), on Fashion-MNIST first
    transfer_configs = {}
    # short name -> sweep trial with exactly the same hyperparameters, reused instead of a second run
    sweep_twins = {}
    if cifar10_config is not None:
        for name, hp in build_transfer_trials("fmnist_cnn", cifar10_config):
            short_name = name.rsplit("_", 1)[1]
            transfer_configs[short_name] = hp
            fashion_hp = {"model_type": "CNN", **hp}
            twins = [trial[2] for trial in trials if trial[0] == "sweep" and trial[3] == fashion_hp]
            if twins:
                sweep_twins[short_name] = twins[0]
            else:
                trials.append(("transfer", "FashionMNIST", name, fashion_hp))
    if modules_config is not None:
        trials += [("modules", "FashionMNIST", name, hp) for name, hp in build_variant_trials("fmnist_cnn", modules_config)]
    if cifar10_config is not None:
        trials += [("transfer", "CIFAR10", name, hp) for name, hp in build_transfer_trials("cifar10_cnn", cifar10_config)]

    # the sweep trials come first; their last one is followed by the 3 best of them
    n_sweep_trials = sum(1 for trial in trials if trial[0] == "sweep")
    sweep_results = []
    # every result by run name, for the summaries at the end
    results = {}
    modules_results = []

    print(f"Trials to run: {len(trials)}\n")
    for i, (group, dataset, run_name, hyperparams) in enumerate(trials):
        print(f"\nTrial {i + 1}/{len(trials)}: {run_name}")
        result = _run_single_trial(
            dataset=dataset,
            run_name=run_name,
            hyperparams=hyperparams,
            num_epochs=num_epochs,
            use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
            plots_dir=TASK1_HPO_PLOTS_DIR if group == "sweep" else TASK1_PLOTS_DIR,
        )
        results[run_name] = result
        if group == "sweep":
            sweep_results.append((result["val_acc"][-1], run_name, hyperparams))
        elif group == "modules":
            modules_results.append((run_name, result))
        # all sweep trials done, so the 3 best are known before the other trials start
        if i == n_sweep_trials - 1:
            _print_best_configs(sweep_results)

    # Fashion-MNIST run name of a transfer config, its sweep twin when it has one
    def fashion_run_name(short_name):
        return sweep_twins.get(short_name, f"fmnist_cnn_{short_name}")

    # schedulers and transforms next to the base config they change
    if modules_results:
        import A1_T1_2_1
        base_name = modules_config["base_name"]
        reference_name = f"fmnist_cnn_{base_name}"
        if base_name in sweep_twins:
            reference_name += f" ({sweep_twins[base_name]})"
        A1_T1_2_1.summarize_variants(reference_name, results.get(fashion_run_name(base_name)), modules_results)

    # the same configs on both datasets: do the gains transfer?
    if cifar10_config is not None:
        import A1_T1_2_2
        short_names = list(transfer_configs)
        A1_T1_2_2.compare_transfer(
            short_names,
            [transfer_configs[short_name] for short_name in short_names],
            [results[fashion_run_name(short_name)] for short_name in short_names],
            [results[f"cifar10_cnn_{short_name}"] for short_name in short_names],
            legend_parameters=cifar10_config.get("legend_parameters"),
        )


# ──────────────────────────────── Task 2 ────────────────────────────────

# Same folder the SummaryWriter of A1_T2_1.py and A1_T2_2.py writes into
TASK2_TENSORBOARD_DIR = os.path.join("runs", "task2plots")
# learning curves and summary figures of Task 2, the HP sweep trials in their own HPO folder
TASK2_PLOTS_DIR = os.path.join("plots", "Task2")
TASK2_HPO_PLOTS_DIR = os.path.join("plots", "Task2", "HPO")


def _run_single_task2_trial(*, subtask, run_name, hyperparams, num_epochs, image_size,
                            use_saved_disk_networks_checkpoints, plots_dir=TASK2_PLOTS_DIR):
    """Run one Task 2 trial through the A1 file of its subtask, 'classification' or 'regression'."""
    # imported here, so a subtask no trial uses is never loaded
    if subtask == "classification":
        import A1_T2_1 as trial_file
    else:
        import A1_T2_2 as trial_file

    # one checkpoint folder per image size, so the 75x75 and 150x150 networks never mix
    dataset = f"Clock{image_size}"
    checkpoint_path = trial_checkpoint_path(dataset=dataset, run_name=run_name)
    metadata = {
        "dataset": dataset,
        "subtask": subtask,
        **hyperparams,
        "image_size": image_size,
        "num_epochs": num_epochs,
        "use_saved_disk_networks_checkpoints": use_saved_disk_networks_checkpoints,
    }
    saved = None
    if use_saved_disk_networks_checkpoints:
        saved = load_matching_checkpoint(checkpoint_path=checkpoint_path, metadata=metadata)
        if saved is None:
            print("  [checkpoint] no saved trial matches - training")
        else:
            print(f"  [checkpoint] reusing {os.path.relpath(checkpoint_path)} - training skipped")

    # A1 file trains (or replays), validates and tests this one trial
    result = trial_file.run_trial(
        **hyperparams,
        image_size=image_size,
        run_name=run_name,
        num_epochs=num_epochs,
        state_dict=None if saved is None else saved["state_dict"],
        history=None if saved is None else saved["history"],
    )

    # a freshly trained network goes to disk, with the per-epoch numbers its A1 file keeps
    if saved is None:
        save_checkpoint(
            payload={
                "state_dict": result["model"].state_dict(),
                "history": {key: result[key] for key in trial_file.history_keys},
            },
            checkpoint_path=checkpoint_path,
            metadata=metadata,
        )

    # loss and common sense error curves of this trial, saved only
    plot_learning_curves(
        run_name,
        result["train_loss"],
        result["train_cse"],
        result["val_loss"],
        result["val_cse"],
        test_acc=result["test_cse"],
        show=False,
        out_dir=plots_dir,
        metric_name="Common sense error",
        metric_unit="min",
    )
    return result


def _best_by_validation(results, n_best):
    """The n_best of (run_name, hyperparams, result) by last-epoch validation common sense error, lowest first."""
    return sorted(results, key=lambda item: item[2]["val_cse"][-1])[:n_best]


def _print_task2_best(subtask, results, n_best=3):
    """Print the n_best trials of one subtask by last-epoch validation common sense error, lowest first.
    ``results`` holds (run_name, hyperparams, result). Returns the best one."""
    best = _best_by_validation(results, n_best)
    print("\n===============================================")
    print(f"{n_best} best {subtask} configurations by validation common sense error (last epoch):")
    for rank, (run_name, hyperparams, result) in enumerate(best, start=1):
        print(f"{rank}. {run_name}: validation error {result['val_cse'][-1]:.2f} min, "
              f"test error {result['test_cse']:.2f} min")
        print("   " + ", ".join(f"{key}={value}" for key, value in hyperparams.items()))
    print("===============================================")
    return best[0]


def _compare_task2_formulations(best_trials, image_size):
    """Best trial of every subtask side by side: errors in a table, validation error curves in one figure.
    ``best_trials`` holds (subtask, run_name, result)."""
    print("\n===============================================")
    print("Classification against regression, best trial of each (errors in minutes):")
    print(f"{'subtask':15s} {'val err':>7s} {'test err':>8s} {'median':>6s} {'near 12':>7s}  run")
    for subtask, run_name, result in best_trials:
        print(f"{subtask:15s} {result['val_cse'][-1]:7.2f} {result['test_cse']:8.2f} "
              f"{result['test_cse_median']:6.1f} {result['test_cse_near_twelve']:7.2f}  {run_name}")
    print("===============================================")
    plot_validation_comparison(
        [("Validation common sense error (min)", [result["val_cse"] for _, _, result in best_trials])],
        [f"{subtask.capitalize()}, {run_name}" for subtask, run_name, _ in best_trials],
        name=f"clock{image_size}_formulations.pdf", ylabel="", out_dir=TASK2_PLOTS_DIR)


def _run_task2_final(*, finalists, prototype_size, final_size, num_epochs, use_saved_disk_networks_checkpoints):
    """Train the finalists again at final_size with the same hyperparameters, then print every one of them
    next to its prototype numbers. ``finalists`` holds (subtask, run_name, hyperparams, prototype_result).
    Returns the best final trial of every subtask, picked by final validation error, as (subtask, run_name, result)."""
    finals = []
    for i, (subtask, run_name, hyperparams, prototype_result) in enumerate(finalists):
        # the same name with the final size, e.g. clock75_cls_tuned -> clock150_cls_tuned
        final_name = run_name.replace(f"clock{prototype_size}_", f"clock{final_size}_", 1)
        print(f"\nFinal trial {i + 1}/{len(finalists)}: {final_name}")
        result = _run_single_task2_trial(
            subtask=subtask,
            run_name=final_name,
            hyperparams=hyperparams,
            num_epochs=num_epochs,
            image_size=final_size,
            use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
        )
        finals.append((subtask, final_name, prototype_result, result))

    # the validation error picks the best final trial, the test error is only reported
    best = {}
    for subtask, final_name, _, result in finals:
        if subtask not in best or result["val_cse"][-1] < best[subtask][2]["val_cse"][-1]:
            best[subtask] = (subtask, final_name, result)

    print("\n===============================================")
    print(f"Final results at {final_size}x{final_size}: the best {prototype_size}x{prototype_size} trials "
          f"trained again (errors in minutes, * = best of its subtask by validation error):")
    print(f"{'subtask':15s} {f'val {prototype_size}':>7s} | {f'val {final_size}':>7s} {'test':>7s} "
          f"{'median':>6s} {'near 12':>7s}  run")
    for subtask, final_name, prototype_result, result in finals:
        mark = "*" if best[subtask][1] == final_name else " "
        print(f"{subtask:15s} {prototype_result['val_cse'][-1]:7.2f} | {result['val_cse'][-1]:7.2f} "
              f"{result['test_cse']:7.2f} {result['test_cse_median']:6.1f} {result['test_cse_near_twelve']:7.2f} "
              f"{mark}{final_name}")
    print("===============================================")
    return [best[subtask] for subtask in ("classification", "regression") if subtask in best]


def run_task2_experiments(*, global_config, classification_config=None, resolution_config=None,
                          regression_config=None, loss_config=None, final_config=None):
    """Run every Task 2 trial that Experiment_Task2.py asks for, one after another.

    Parameters
    ----------
    global_config : dict
        ``num_epochs`` and ``image_size`` of every trial and the ``checkpoints`` dict.
    classification_config, regression_config : dict or None
        HP sweeps of subtask 1 (A1_T2_1.py) and subtask 2 (A1_T2_2.py). None skips them.
    resolution_config : dict or None
        Grid of number-of-classes values on top of the tuned classification trial.
        Needs classification_config. None skips it.
    loss_config : dict or None
        Grid of loss functions with and without boundary continuity (and any other key it
        lists, e.g. dropout) on top of the tuned regression trial. Needs regression_config.
        None skips it.
    final_config : dict or None
        Final stage: the ``n_best`` trials of every subtask (by validation error at the
        global image_size) trained again at ``image_size``, for ``num_epochs`` (global
        num_epochs when left out). None skips it.
    """
    num_epochs = int(global_config["num_epochs"])
    image_size = int(global_config["image_size"])
    use_saved_disk_networks_checkpoints = bool(
        global_config["checkpoints"]["use_saved_disk_networks_checkpoints"]
    )

    # TensorBoard keeps this execution only, so the previous one goes first
    shutil.rmtree(TASK2_TENSORBOARD_DIR, ignore_errors=True)

    # (group, subtask, run_name, hyperparams) of every trial, in run order
    trials = []

    def add_trials(group, subtask, named_trials):
        """Append the trials and return their run names; a trial with exactly the hyperparameters of
        one already there (e.g. the tuned one) is not added again and gets that one's name."""
        names = []
        for run_name, hyperparams in named_trials:
            twin = next((trial[2] for trial in trials if trial[1] == subtask and trial[3] == hyperparams), None)
            if twin is None:
                trials.append((group, subtask, run_name, hyperparams))
            names.append(twin or run_name)
        return names

    # run names carry the image size, so the plots of 75x75 and 150x150 runs sit side by side
    studies = {}
    for subtask, prefix, sweep_config, grid_config in (
            ("classification", f"clock{image_size}_cls", classification_config, resolution_config),
            ("regression", f"clock{image_size}_reg", regression_config, loss_config)):
        if sweep_config is None:
            continue
        sweep_trials = build_sweep_trials(prefix, sweep_config)
        add_trials("sweep", subtask, sweep_trials)
        if grid_config is not None:
            # the tuned trial is the first of the sweep
            studies[subtask] = add_trials("grid", subtask, build_grid_trials(prefix, sweep_trials[0][1], grid_config))

    # every result by run name, for the summaries at the end
    results = {}
    print(f"Trials to run: {len(trials)}\n")
    for i, (group, subtask, run_name, hyperparams) in enumerate(trials):
        print(f"\nTrial {i + 1}/{len(trials)}: {run_name}")
        results[run_name] = _run_single_task2_trial(
            subtask=subtask,
            run_name=run_name,
            hyperparams=hyperparams,
            num_epochs=num_epochs,
            image_size=image_size,
            use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
            plots_dir=TASK2_HPO_PLOTS_DIR if group == "sweep" else TASK2_PLOTS_DIR,
        )

    hyperparams_of = {trial[2]: trial[3] for trial in trials}

    # subtask 1: what does a finer classification buy, and what does it cost?
    if "classification" in studies:
        import A1_T2_1
        names = studies["classification"]
        A1_T2_1.summarize_resolution(names, [hyperparams_of[name] for name in names],
                                     [results[name] for name in names],
                                     name=f"clock{image_size}_classification_resolution.pdf",
                                     out_dir=TASK2_PLOTS_DIR)
    # subtask 2: which loss, and what does the jump at 12:00 cost?
    if "regression" in studies:
        import A1_T2_2
        names = studies["regression"]
        A1_T2_2.summarize_losses(names, [hyperparams_of[name] for name in names],
                                 [results[name] for name in names],
                                 name=f"clock{image_size}_regression_losses.pdf", out_dir=TASK2_PLOTS_DIR)

    # best trial of each subtask over all of its trials, sweeps and studies together
    best_trials = []
    # (subtask, run_name, hyperparams, result) of the trials that go on to the final size
    finalists = []
    for subtask in ("classification", "regression"):
        subtask_results = [(trial[2], trial[3], results[trial[2]]) for trial in trials if trial[1] == subtask]
        if subtask_results:
            run_name, _, result = _print_task2_best(subtask, subtask_results)
            best_trials.append((subtask, run_name, result))
            if final_config is not None:
                finalists += [(subtask, *trial) for trial in
                              _best_by_validation(subtask_results, int(final_config["n_best"]))]
    if len(best_trials) == 2:
        _compare_task2_formulations(best_trials, image_size)

    # final stage: only the best prototype trials at the final size, as the assignment suggests
    if finalists:
        final_size = int(final_config["image_size"])
        if final_size == image_size:
            print(f"\nfinal_config skipped: its image_size is the global one ({image_size}), so the trials above "
                  f"are the final ones already")
            return
        best_final = _run_task2_final(
            finalists=finalists,
            prototype_size=image_size,
            final_size=final_size,
            num_epochs=int(final_config.get("num_epochs", num_epochs)),
            use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
        )
        if len(best_final) == 2:
            _compare_task2_formulations(best_final, final_size)
