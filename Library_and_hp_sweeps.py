"""
Library_and_hp_sweeps.py - Hyperparameter sweeps and trial builders for Experiment.py.

Contents
--------
_sweep_axis              - Normalize one config entry into a list of values to sweep.
_value_text              - Short text of a value for run names.
build_sweep_trials       - One-at-a-time sweeps around the tuned (middle) values.
build_best_config_trials - The best configs, trained again on another dataset.
"""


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


def build_best_config_trials(name_prefix, cfg):
    """The best configs, each one on top of the values they all share.

    Returns a list of ``(run_name, hyperparams)`` in config order.
    """
    return [
        (f"{name_prefix}_best{i + 1}", {**cfg["shared"], **best})
        for i, best in enumerate(cfg["best_configs"])
    ]
