import pytest

from stationwatch.config import load_config


@pytest.fixture
def yaml_file(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("seed: 1\nmodel: forest\nn_estimators: 20\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("environ", "overrides", "expected_seed"),
    [
        ({}, None, 1),  # file only
        ({"STATIONWATCH_SEED": "2"}, None, 2),  # environment beats file
        ({"STATIONWATCH_SEED": "2"}, {"seed": 3}, 3),  # override beats both
    ],
)
def test_precedence(yaml_file, environ, overrides, expected_seed):
    cfg = load_config(yaml_file, overrides, environ=environ)
    assert cfg.seed == expected_seed
    assert cfg.model == "forest"  # still from the file


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model": "svm"}, "model must be one of"),
        ({"C": -1}, "C must be positive"),
        ({"threshold": 1.5}, "threshold must be between"),
        ({"sead": 3}, "unknown setting"),
    ],
)
def test_bad_settings_stop_with_a_clear_message(overrides, message):
    with pytest.raises(ValueError, match=message):
        load_config(None, overrides, environ={})


def test_misspelled_key_in_file_stops(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text("sead: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown setting"):
        load_config(path, environ={})
