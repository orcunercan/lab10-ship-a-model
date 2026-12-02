"""Versioned model storage: registry/v0001, v0002, ... never overwritten."""

import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

MODEL_FILE = "model.joblib"
META_FILE = "metadata.json"


class IntegrityError(Exception):
    """The model file does not match the hash recorded when it was saved."""


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def library_versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def list_versions(root):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name[0] == "v")


def next_version(root):
    versions = list_versions(root)
    return f"v{int(versions[-1][1:]) + 1:04d}" if versions else "v0001"


def save_version(model, cfg, metrics, data_id, root, extra=None):
    """Save the model in a new numbered folder with its metadata."""
    version = next_version(root)
    folder = Path(root) / version
    folder.mkdir(parents=True, exist_ok=False)  # refuses to reuse a folder
    joblib.dump(model, folder / MODEL_FILE)
    meta = {
        "version": version,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": cfg.as_dict(),
        "metrics": metrics,
        "data_id": data_id,
        "model_sha256": file_sha256(folder / MODEL_FILE),
        "libraries": library_versions(),
        **(extra or {}),
    }
    (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def load_version(root, version="latest"):
    """Load a version by name, or the highest number for 'latest'."""
    versions = list_versions(root)
    if not versions:
        raise FileNotFoundError(f"no model versions in {root}")
    if version == "latest":
        version = versions[-1]
    if version not in versions:
        raise FileNotFoundError(f"{version} not found in {root}; have {versions}")
    folder = Path(root) / version
    meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    # Check the hash BEFORE loading: a joblib file is a pickle and can run code
    if file_sha256(folder / MODEL_FILE) != meta["model_sha256"]:
        raise IntegrityError(f"{version}/{MODEL_FILE} does not match its recorded hash")
    saved = meta["libraries"]["scikit-learn"]
    if saved != sklearn.__version__:
        warnings.warn(
            f"{version} was saved with scikit-learn {saved}, "
            f"this is {sklearn.__version__}; install the pinned versions",
            stacklevel=2,
        )
    return joblib.load(folder / MODEL_FILE), meta
