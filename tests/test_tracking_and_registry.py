import json

import pytest

from stationwatch.card import REQUIRED_HEADINGS, model_card
from stationwatch.registry import IntegrityError, load_version, save_version
from stationwatch.tracking import RunLog
from stationwatch.train import baseline, train


def test_run_log_records_and_finds_best(tmp_path):
    log = RunLog(tmp_path)
    log.record({"C": 0.1}, {"val_avg_precision": 0.70}, "abc")
    best_id = log.record({"C": 1.0}, {"val_avg_precision": 0.75}, "abc")
    log.record({"C": 10.0}, {"val_avg_precision": 0.72}, "abc")
    runs = log.read()
    assert len(runs) == 3
    assert runs[0]["data_id"] == "abc" and "git_commit" in runs[0]
    assert log.best("val_avg_precision")["run_id"] == best_id


@pytest.fixture
def registry(tmp_path, cfg, splits):
    model, metrics, data_id = train(cfg, splits)
    extra = {"baseline": baseline(cfg, splits)}
    save_version(model, cfg, metrics, data_id, tmp_path, extra)
    save_version(model, cfg, metrics, data_id, tmp_path, extra)
    return tmp_path


def test_two_saves_two_versions(registry):
    assert sorted(p.name for p in registry.iterdir()) == ["v0001", "v0002"]
    first = json.loads((registry / "v0001" / "metadata.json").read_text())
    assert first["version"] == "v0001"  # the second save did not overwrite it
    _, meta = load_version(registry, "v0001")
    assert meta["version"] == "v0001"
    _, meta = load_version(registry)
    assert meta["version"] == "v0002"


def test_damaged_model_is_refused(registry):
    load_version(registry, "v0002")  # loads while untouched
    with open(registry / "v0002" / "model.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(IntegrityError, match="does not match"):
        load_version(registry, "v0002")


def test_missing_version_names_what_exists(registry):
    with pytest.raises(FileNotFoundError, match=r"v9999 not found.*v0001"):
        load_version(registry, "v9999")


def test_model_card_has_headings_and_baseline(registry):
    _, meta = load_version(registry)
    card = model_card(meta)
    for heading in REQUIRED_HEADINGS:
        assert f"## {heading}" in card
    assert "Baseline (validation)" in card
    assert str(meta["baseline"]["val_avg_precision"]) in card
