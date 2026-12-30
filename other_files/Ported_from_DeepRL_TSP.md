# What came over from DeepRL_TSP

Source project: C:\Users\Ali\git\MyGitHubRepos\Courses Git\DDORWA\Project\DeepRL_TSP
(mostly its Library/ folder and Experiment.py).

Recorded on 2026-11-14. The first ported files landed in commit c0456f2 (2026-11-01,
"Libraries for peripheral tools"), and they grew a lot after that. Nothing here is a
straight copy: every piece was cut down to what this assignment needs and rewritten for
supervised training (epochs, Fashion-MNIST / CIFAR-10 / clock images) instead of RL
(timesteps, repetitions, TSP instances).


## 1. Checkpoint reuse

| Here | There |
|---|---|
| Library_checkpointing.py | Library/Library_checkpointing.py |

Kept:
- a JSON metadata sidecar (.txt) next to every .pt file, holding the trial hyperparameters and num_epochs
- the metadata normalisation (tuples become lists so they survive the JSON round trip) and the
  helpers _metadata_path_for_checkpoint, _normalize_metadata(_value), _metadata_to_text,
  _read_metadata_file, _write_metadata_file
- exact-match reuse, i.e. the DeepRL_TSP behaviour with skip_selection_hyperparameter_match off
- _EXACT_MATCH_EXCLUDED_KEYS / _strip_exact_match_excluded (provenance keys left out of the match)
- atomic saves (write to .tmp_<pid>, then os.replace)

Left behind: training continuation, loose matching, non-overwriting numbered paths,
network down-conversion, actor/critic paths, architecture signatures, instance hashes.

Added here: trial_checkpoint_path (checkpoints/<dataset>/<run_name>.pt) and a payload of
{"state_dict", "history"} so a reused trial replays its per-epoch numbers.


## 2. Experiment orchestrator and config layout

| Here | There |
|---|---|
| Library_experiment_orchestrator.py | Library/Library_experiment_orchestrator.py |
| Experiment_only_sweeps_Task1.py, Experiment_only_sweeps_Task2.py | Experiment.py |

Kept:
- the split between an Experiment file that only holds config dicts and a library that runs them
- the driver name run_selected_experiments(global_config=..., <name>_config=...)
- global_config["checkpoints"]["use_saved_disk_networks_checkpoints"], with the same meaning
  (True: reuse a matching saved network, False: train again and overwrite)
- the sidecar metadata built per trial and checked before training ("Checkpoint reuse (as in
  DeepRL_TSP, without training continuation)" comment in _run_single_trial)

Everything else in the orchestrator (Task 1 / Task 2 drivers, transfer table, final 150x150
runs, TensorBoard wipe) is new to this project.


## 3. Hyperparameter sweeps

| Here | There |
|---|---|
| Library_and_hp_sweeps.py | Library/Helper_jobs_and_hp_sweeps.py |

Only the idea and the name of _sweep_axis (one config entry, scalar or list, turned into a list
of values to sweep). The trial builders (build_sweep_trials, build_sweep_groups, build_grid_trials,
...) are written for this project; the A2C / PPO / SAC job builders were not taken.


## 4. Plotting and the HP legend style

| Here | There |
|---|---|
| Library_plotting.py | Library/Library_plotting.py, Library/Helper_legend.py, legend_parameters in Experiment.py |

Kept:
- the class name LearningCurvePlot and its add_curve(..., label, ls, color) / save(name, out_dir)
  methods (here it has two axes, loss and accuracy, and no confidence bands)
- the "Begin Class ... ####" / "End Class ... ####" markers around the class
- the compact legend: loc="upper center", fontsize 8, handlelength=1.2, handletextpad=0.4,
  borderpad=0.25, labelspacing=0.25, borderaxespad=0.3, placed so it never covers a curve
  (_place_shared_legend)
- the legend table {hp: [label, show]} (HP_LEGEND_PARAMETERS here, legend_parameters there)
- the value format of Helper_legend._fmt_legend: the shorter of normal and scientific form,
  0.001 -> 1e-3 (format_legend_value)
- labels "<name>, label:value, ..." joined with ", ", only the HPs that differ
  (build_hp_legend_labels)

Not taken: TSPAgentPlot, add_shaded_ci, the legend headroom solver, the benchmark line.
The user's standing rule for this is in memory as hp-legend-style.


## 5. Progress bar

| Here | There |
|---|---|
| Library_progress_bar.py | Library/Helper_progress_bar.py |

_create_step_progress_bar with the same tqdm settings (unit "step", the same bar_format,
dynamic_ncols, leave). The position argument and get_unique_filepath were dropped.
Used by Image_Prediction_T1_2_1.py, Image_Prediction_T1_2_2.py, Image_Prediction_T2_1.py, Image_Prediction_T2_2.py and Image_Prediction_T2_3.py.


## 6. Conventions

- the module docstring with a "Contents" list of every function, one line each
- the Library_ / Helper_ file prefix (here everything sits at the project root as Library_*.py,
  there it is a Library/ package)


## Not ported

Agents (A2C, PPO, SAC, DP), the environment, Bello / TSP-Test baselines, aggregation,
continuation analysis, Excel and report helpers, parallel runs, network conversion,
output cleanup.
