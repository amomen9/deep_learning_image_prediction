"""
Library_checkpointing.py - saves every trained trial to disk and reuses it on the
next runs, so a trial that was trained before is not trained again.

Trimmed port of DeepRL_TSP's ``Library_checkpointing.py``, without its training
continuation. Kept as is:

  * A ``.txt`` JSON metadata *sidecar* is written next to every ``.pt`` recording
    the trial hyperparameters and ``num_epochs``.
  * exact-match check of a saved checkpoint against its sidecar, which is the
    behaviour of DeepRL_TSP with ``skip_selection_hyperparameter_match`` off;
  * atomic saves.

Files live at ``checkpoints/<dataset>/<run_name>.pt`` and hold
``{"state_dict": ..., "history": {...}}``. The history keeps the per-epoch
training / validation loss and accuracy, so a reused trial prints, logs and
plots the same numbers it had when it was trained.
"""

import json
import os

import torch

from Library_paths import project_path


# ── Checkpoint path helper ─────────────────────────────────────────────────
#
# One file per trial: its run name, which already says what the trial changes.
# Saving and reusing both go through here, so from any start folder a trial finds
# its saved file instead of training again and overwriting it.

def trial_checkpoint_path(*, dataset: str, run_name: str) -> str:
    return project_path("checkpoints", str(dataset), f"{run_name}.pt")


# ── Metadata sidecars ───────────────────────────────────────────────────────

def _metadata_path_for_checkpoint(checkpoint_path: str) -> str:
    root, _ext = os.path.splitext(checkpoint_path)
    return f"{root}.txt"


def _normalize_metadata_value(value):
    # tuples become lists, so e.g. channels (32, 64) still match after the JSON round trip
    if isinstance(value, (list, tuple)):
        return [_normalize_metadata_value( item ) for item in value]
    return value


def _normalize_metadata(metadata ):
    if metadata is None :
        return None
    if not isinstance( metadata, dict):
        raise TypeError("metadata must be a dict or None")
    return {str(key): _normalize_metadata_value(value) for key,value in metadata.items()}


def _metadata_to_text(metadata) -> str:
    normalized = _normalize_metadata(metadata)
    if normalized is None :
        return ""
    return json.dumps(normalized, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _read_metadata_file(metadata_path: str):
    if not os.path.isfile(metadata_path):
        return None
    with open(metadata_path, "r", encoding="utf-8") as f:
        raw_text = f.read().strip()
    if not raw_text :
        return {}
    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Checkpoint metadata file '{metadata_path}' does not contain a JSON object." )
    return _normalize_metadata(parsed)


def _write_metadata_file(metadata_path: str, metadata) -> None:
    tmp_path = metadata_path + f".tmp_{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(_metadata_to_text(metadata))
    os.replace(tmp_path, metadata_path)


#Keys recorded in the sidecar for provenance only, so excluded from
# exact-match equality.
_EXACT_MATCH_EXCLUDED_KEYS = (
    "use_saved_disk_networks_checkpoints",
)


def _strip_exact_match_excluded(metadata: dict | None) -> dict | None:
    if not isinstance(metadata, dict ):
        return metadata
    return {k: v for k, v in metadata.items() if k not in _EXACT_MATCH_EXCLUDED_KEYS}


# ── Payload save / load ─────────────────────────────────────────────────────

def load_matching_checkpoint(*, checkpoint_path: str, metadata : dict):
    """Return the saved payload of this trial, or None when it has to be trained.

    The checkpoint is reused only when its sidecar matches ``metadata`` exactly
    after normalization (excluding provenance-only keys), so a network trained
    with other hyperparameters or another number of epochs is never picked."""
    if not os.path.isfile(checkpoint_path ):
        return None
    try:
        saved_metadata = _read_metadata_file(_metadata_path_for_checkpoint(checkpoint_path))
    except Exception :
        return None
    target_metadata = _strip_exact_match_excluded(_normalize_metadata(metadata))
    if _strip_exact_match_excluded(saved_metadata) != target_metadata :
        return None
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    #without the per-epoch history the trial could not print its numbers again
    if not isinstance(payload, dict) or "state_dict" not in payload or "history" not in payload:
        return None
    return payload


def save_checkpoint(*, payload: dict, checkpoint_path: str, metadata : dict | None) -> str:
    """Atomically write the dict ``payload`` to ``checkpoint_path`` (overwriting any
    existing file there) and, if provided, its metadata sidecar."""
    dir_name = os.path.dirname(checkpoint_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok= True)

    tmp_path = checkpoint_path + f".tmp_{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace( tmp_path, checkpoint_path)

    if metadata is not None:
        _write_metadata_file(_metadata_path_for_checkpoint(checkpoint_path), metadata)
    return checkpoint_path
