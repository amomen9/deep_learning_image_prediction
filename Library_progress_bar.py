"""
Library_progress_bar.py - tqdm progress bar for nn training.

Contents
--------
_create_step_progress_bar  - tqdm bar with the project's shared formatting.
"""
from tqdm import tqdm


def _create_step_progress_bar(total, desc, leave=False):
    """Create a tqdm progress bar with the shared project formatting."""

    # same look for every bar in the project
    tqdm_kwargs = {
        "total": total,
        "desc" : desc,
        "unit": "step",
        "bar_format": "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        "dynamic_ncols" : True,
        "leave" : leave,
    }
    return tqdm( **tqdm_kwargs)
