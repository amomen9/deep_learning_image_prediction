"""
Library_experiment_orchestrator.py - Runs the Task 1 trials whose values Experiment.py holds.

Contents
--------
run_selected_experiments - Top-level driver: wipes the previous TensorBoard runs,
                           builds the trials, runs them one by one and prints the
                           scheduler / transform summary and the transfer table at the end.
_run_single_trial        - One trial: checkpoint reuse or training through the A1 file,
                           checkpoint save and the learning-curve plot (saved only, not shown).
_print_best_configs      - The 3 best Fashion-MNIST trials by validation accuracy, printed
                           right after the Fashion-MNIST sweeps.
"""
import os
import shutil

from Library_and_hp_sweeps import build_sweep_trials, build_variant_trials, build_transfer_trials
from Library_checkpointing import trial_checkpoint_path, load_matching_checkpoint, save_checkpoint
from Library_plotting import plot_learning_curves


# Same folder the SummaryWriter of A1_T1_2_1.py and A1_T1_2_2.py writes into
TENSORBOARD_DIR = os.path.join("runs", "task1plots")
# learning curves of the HP sweep trials (mlp_config and cnn_config), every other trial keeps plots/
HPO_PLOTS_DIR = os.path.join("plots", "HPO")


def _run_single_trial(*, dataset, run_name, hyperparams, num_epochs,
                      use_saved_disk_networks_checkpoints, plots_dir="plots"):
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
    """Run every Task 1 trial that Experiment.py asks for, one after another.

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
            plots_dir=HPO_PLOTS_DIR if group == "sweep" else "plots",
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
