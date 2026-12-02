import pytest

from stationwatch.config import Config
from stationwatch.train import prepare


@pytest.fixture(scope="session")
def cfg():
    # Fixed settings for tests, independent of the YAML files and environment
    return Config(seed=7, model="logreg", C=0.1)


@pytest.fixture(scope="session")
def splits(cfg):
    return prepare(cfg)
