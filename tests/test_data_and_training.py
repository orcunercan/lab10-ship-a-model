from bike_data import TARGET
from stationwatch.config import Config
from stationwatch.train import baseline, prepare, train


def test_split_sizes_and_no_overlap(splits):
    train_rows, val_rows, test_rows = splits["train"], splits["val"], splits["test"]
    assert (len(train_rows), len(val_rows), len(test_rows)) == (3600, 1200, 1200)
    assert set(train_rows.index).isdisjoint(val_rows.index)
    assert set(train_rows.index).isdisjoint(test_rows.index)
    assert set(val_rows.index).isdisjoint(test_rows.index)
    # Stratified: each part keeps about one in four labelled 1
    for part in (train_rows, val_rows, test_rows):
        assert abs(part[TARGET].mean() - 0.25) < 0.01


def test_same_config_repeats_and_new_seed_changes_data(cfg, splits):
    _, first, data_a = train(cfg, splits)
    _, second, data_b = train(cfg, prepare(cfg))
    assert first == second  # identical, not just close
    assert data_a == data_b
    other = prepare(Config(seed=8, model="logreg", C=0.1))
    assert other["data_id"] != data_a


def test_models_beat_the_baseline(cfg, splits):
    base = baseline(cfg, splits)
    _, logreg, _ = train(cfg, splits)
    _, forest, _ = train(Config(seed=7, model="forest", n_estimators=50), splits)
    for metrics in (logreg, forest):
        assert metrics["val_avg_precision"] > base["val_avg_precision"] + 0.3
        assert metrics["val_recall"] > base["val_recall"]
