"""Gradio app: serve one saved version, chosen by environment variables.

$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python -m stationwatch.serve
"""

import os

import gradio as gr
import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import IntegrityError, load_version

# Allowed range for each input; anything outside gets a clear message
RANGES = {
    "hour": (5, 22),
    "weekday": (0, 6),
    "temp_c": (-30, 40),
    "rain_mm": (0, 50),
    "capacity": (1, 60),
    "bikes_now": (0, 60),
    "event_nearby": (0, 1),
    "minutes_since_restock": (0, 1440),
}


def check_inputs(values):
    """Return the inputs as a one-row table, or raise ValueError with a reason."""
    for name in FEATURES:
        value = values.get(name)
        if value is None or value == "":
            raise ValueError(f"Please fill in {name}.")
        low, high = RANGES[name]
        if not low <= float(value) <= high:
            raise ValueError(f"{name} must be between {low} and {high}, got {value}.")
    if float(values["bikes_now"]) > float(values["capacity"]):
        raise ValueError("bikes_now cannot be more than capacity.")
    return pd.DataFrame([{name: float(values[name]) for name in FEATURES}])


def chance_empty(model, values):
    """The model's chance that the station runs empty in the next hour."""
    row = check_inputs(values)
    return float(model.predict_proba(row)[0, 1])


def build_app(model, meta):
    threshold = meta["config"]["threshold"]

    def predict(*inputs):
        try:
            p = chance_empty(model, dict(zip(FEATURES, inputs, strict=True)))
        except ValueError as err:
            raise gr.Error(str(err)) from None  # a clear message, not a traceback
        action = "WARNING: send a van" if p >= threshold else "no warning"
        return f"Chance of running empty in the next hour: {p:.0%} ({action})"

    inputs = [
        gr.Number(label="hour (5-22)", value=8),
        gr.Number(label="weekday (0=Mon ... 6=Sun)", value=1),
        gr.Number(label="temp_c", value=18),
        gr.Number(label="rain_mm", value=0),
        gr.Number(label="capacity (docks)", value=19),
        gr.Number(label="bikes_now", value=3),
        gr.Number(label="event_nearby (0 or 1)", value=0),
        gr.Number(label="minutes_since_restock", value=400),
    ]
    return gr.Interface(
        fn=predict,
        inputs=inputs,
        outputs=gr.Textbox(label="Result"),
        title=f"stationwatch {meta['version']}: will this station run out of bikes?",
        flagging_mode="never",
    )


def main():
    root = os.environ.get("MODEL_ROOT", "registry")
    version = os.environ.get("MODEL_VERSION", "latest")
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "7860"))
    try:
        model, meta = load_version(root, version)
    except (FileNotFoundError, IntegrityError) as err:
        raise SystemExit(f"stationwatch: cannot start: {err}") from None
    print(
        f"stationwatch: serving {meta['version']} from {root} on http://{host}:{port}"
    )
    build_app(model, meta).launch(server_name=host, server_port=port)


if __name__ == "__main__":
    main()
