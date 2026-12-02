import pytest

from stationwatch.serve import chance_empty
from stationwatch.train import train

GOOD = {
    "hour": 8,
    "weekday": 1,
    "temp_c": 18,
    "rain_mm": 0,
    "capacity": 19,
    "bikes_now": 3,
    "event_nearby": 0,
    "minutes_since_restock": 400,
}


@pytest.fixture(scope="module")
def model(cfg, splits):
    return train(cfg, splits)[0]


def test_good_input_gives_a_probability(model):
    p = chance_empty(model, GOOD)
    assert 0.0 <= p <= 1.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"hour": None}, "Please fill in hour"),
        ({"hour": 3}, "hour must be between 5 and 22"),
        ({"rain_mm": -1}, "rain_mm must be between"),
        ({"bikes_now": 25}, "cannot be more than capacity"),
    ],
)
def test_bad_input_gives_a_clear_message(model, change, message):
    with pytest.raises(ValueError, match=message):
        chance_empty(model, {**GOOD, **change})
