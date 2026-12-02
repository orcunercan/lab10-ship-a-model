"""Settings for stationwatch, read in layers so no value is hard-coded."""

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

MODELS = ("logreg", "forest")
ENV_PREFIX = "STATIONWATCH_"


@dataclass(frozen=True)
class Config:
    seed: int = 7
    model: str = "logreg"
    C: float = 1.0  # logistic regression: inverse regularization strength
    n_estimators: int = 100  # random forest: number of trees
    min_samples_leaf: int = 5  # random forest: smallest leaf size
    max_iter: int = 2000
    threshold: float = 0.5  # warn when the chance of running empty reaches this
    runs_dir: str = "runs"
    registry_dir: str = "registry"

    def __post_init__(self):
        # Check every setting as soon as the Config is built, before any training
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        if self.C <= 0:
            raise ValueError(f"C must be positive, got {self.C}")
        if self.n_estimators < 1:
            raise ValueError(
                f"n_estimators must be at least 1, got {self.n_estimators}"
            )
        if self.min_samples_leaf < 1:
            raise ValueError(
                f"min_samples_leaf must be at least 1, got {self.min_samples_leaf}"
            )
        if not 0 < self.threshold < 1:
            raise ValueError(f"threshold must be between 0 and 1, got {self.threshold}")

    def as_dict(self):
        return asdict(self)


FIELD_TYPES = {f.name: f.type for f in fields(Config)}


def _check_names(values, source):
    # A misspelled key (for example "sead") must stop the run, not be ignored
    unknown = sorted(set(values) - set(FIELD_TYPES))
    if unknown:
        raise ValueError(f"unknown setting(s) in {source}: {unknown}")


def _from_environ(environ):
    # STATIONWATCH_SEED=3 becomes {"seed": 3}; text is cast to the field's type
    values = {}
    for key, text in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        name = key[len(ENV_PREFIX) :]
        if name not in FIELD_TYPES:
            name = name.lower()
        _check_names({name: text}, "environment")
        values[name] = FIELD_TYPES[name](text)
    return values


def load_config(path=None, overrides=None, environ=None):
    """Build a Config: defaults < YAML file < environment < overrides."""
    values = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        _check_names(data, path)
        values.update(data)
    values.update(_from_environ(os.environ if environ is None else environ))
    if overrides:
        _check_names(overrides, "overrides")
        values.update(overrides)
    return Config(**values)
