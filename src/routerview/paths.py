from __future__ import annotations

import os
from pathlib import Path

from platformdirs import user_cache_dir

ENV_DATA_DIR = "ROUTERVIEW_DATA_DIR"


def default_data_dir() -> Path:
    """Return the directory used for the JSON cache and UI state."""
    configured = os.environ.get(ENV_DATA_DIR)
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(user_cache_dir("routerview", appauthor=False))
