"""
Library_and_hp_sweeps.py - Hyperparameter sweeps and trial builders for Experiment_Task1.py and Experiment_Task2.py.

Contents
--------
_sweep_axis              - Normalize one config entry into a list of values to sweep.
_value_text              - Short text of a value for run names.
build_sweep_trials       - One-at-a-time sweeps around the tuned (middle) values.
build_sweep_groups       - The run names of those sweeps per swept key, for its comparison plot.
sweep_plot_name          - Best-of-<HP>_<values tried>, the part of a plot name that says what was swept.
build_best_config_trials - The best configs, trained again on another dataset.
build_transfer_trials    - The baseline (when there is one) and the best configs.
build_grid_trials        - Every combination of a few keys on top of one base config (Task 2 studies).
"""
import itertools


def _sweep_axis(cfg, key):
    """Normalize one config entry into a list of values to sweep.

    Accepts a bare scalar or a list, so a config may write either
    ``"model_type": "CNN"`` or ``"activation": ["relu", "gelu"]``. A tuple is
    one value, e.g. the channels (32, 64).
    """
    raw = cfg[key]
    return list(raw) if isinstance(raw, list) else [raw]


def _value_text(value):
    """Short text of a value for run names, e.g. (16, 32) -> '16x32'."""
    if isinstance(value, (list, tuple)):
        return "x".join(str(v) for v in value)
    return str(value)


def build_sweep_trials(name_prefix, cfg):
    """One sweep per key, one key at a time.

    The middle value of every list is the tuned one, so the middle values
    together make the tuned trial. Every other value then changes only its own
    key on top of the tuned trial. A one-value list stays fixed.

    Returns a list of ``(run_name, hyperparams)``, the tuned trial first.
    """
    axes = {key: _sweep_axis(cfg, key) for key in cfg}
    tuned = {key: values[len(values) // 2] for key, values in axes.items()}

    trials = [(f"{name_prefix}_tuned", dict(tuned))]
    for key, values in axes.items():
        for value in values:
            # the tuned value already runs as the first trial
            if value == tuned[key]:
                continue
            trials.append((f"{name_prefix}_{key}-{_value_text(value)}", {**tuned, key: value}))
    return trials


def build_sweep_groups(name_prefix, cfg):
    """The trials of build_sweep_trials per swept key, for the comparison plot of that key.

    Returns a list of ``(key, values, run_names)`` with one run name per value, in the order of the list.
    """
    groups = []
    for key in cfg:
        values = _sweep_axis(cfg, key)
        if len(values) > 1:
            tuned = values[len(values) // 2]
            groups.append((key, values, [f"{name_prefix}_tuned" if value == tuned
                                         else f"{name_prefix}_{key}-{_value_text(value)}" for value in values]))
    return groups


def sweep_plot_name(cfg):
    """Best-of-<HP>_<values tried delimited with '-'> for every key of ``cfg``, e.g. Best-of-dropout_0.0-0.2-0.5."""
    return "Best-of-" + "_".join(f"{key}_{'-'.join(_value_text(value) for value in _sweep_axis(cfg, key))}"
                                 for key in cfg)


def build_best_config_trials(name_prefix, cfg):
    """The best configs, each one on top of the values they all share.

    Returns a list of ``(run_name, hyperparams)`` in config order.
    """
    return [
        (f"{name_prefix}_best{i + 1}", {**cfg["shared"], **best})
        for i, best in enumerate(cfg["best_configs"])
    ]


def build_transfer_trials(name_prefix, cfg):
    """The baseline (when ``cfg`` has one) and then the best configs, the order of
    the transfer table and figure.

    Returns a list of ``(run_name, hyperparams)``.
    """
    baseline = [(f"{name_prefix}_baseline", dict(cfg["baseline"]))] if cfg.get("baseline") else []
    return baseline + build_best_config_trials(name_prefix, cfg)


def build_grid_trials(name_prefix, base, cfg):
    """Every combination of the values in ``cfg`` on top of the ``base`` hyperparameters,
    e.g. all loss functions with and without boundary continuity.

    Run names list the changed keys with their values, e.g.
    ``{name_prefix}_loss_name-mse_boundary_continuity-False_dropout-0.2``.

    Returns a list of ``(run_name, hyperparams)``.
    """
    keys = list(cfg)
    trials = []
    for values in itertools.product(*(_sweep_axis(cfg, key) for key in keys)):
        changes = dict(zip(keys, values))
        suffix = "_".join(f"{key}-{_value_text(value)}" for key, value in changes.items())
        trials.append((f"{name_prefix}_{suffix}", {**base, **changes}))
    return trials
