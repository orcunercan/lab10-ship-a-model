"""Write the model card from the saved metadata, so the numbers cannot drift."""

from pathlib import Path

REQUIRED_HEADINGS = ["Intended use", "Model", "Data", "Results", "Limits"]

# The judgement a person has to write; the code cannot know these
INTENDED_USE = (
    "Teaching example for AIGC 5005 Lab 10. For the operations team of the "
    "invented Lakeshore Bike Share: it estimates the chance that a station runs "
    "out of bikes in the next hour, so a van can be sent early. It supports a "
    "person's decision; it is not meant to dispatch vans on its own."
)
LIMITS = [
    "Trained only on 6,000 invented station-hours from bike_data.py; it has "
    "never seen real stations, real riders or real weather.",
    "It has not seen hours before 5:00 or after 22:00, holidays, or stations "
    "with a capacity other than 15, 19, 23, 27 or 35 docks.",
    "It sees one station at a time and knows nothing about nearby stations.",
    "Performance over time (seasons, new stations) was not tested.",
]


def describe_model(cfg):
    if cfg["model"] == "logreg":
        return f"Logistic regression (C={cfg['C']}, max_iter={cfg['max_iter']})"
    return (
        f"Random forest ({cfg['n_estimators']} trees, "
        f"min_samples_leaf={cfg['min_samples_leaf']})"
    )


def results_table(meta):
    m, b = meta["metrics"], meta["baseline"]
    t = meta.get("test_metrics")
    rows = [
        ("Average precision", "avg_precision"),
        ("ROC AUC", "roc_auc"),
        ("Accuracy", "accuracy"),
        ("Recall (empties caught)", "recall"),
        ("Precision (warnings that were right)", "precision"),
        ("Missed empty stations", "missed_empty"),
        ("False alarms", "false_alarms"),
    ]
    head = "| Measure | Baseline (validation) | Model (validation) |"
    line = "|---|---|---|"
    if t:
        head += " Model (test, scored once) |"
        line += "---|"
    out = [head, line]
    for label, key in rows:
        row = f"| {label} | {b['val_' + key]} | {m['val_' + key]} |"
        if t:
            row += f" {t['test_' + key]} |"
        out.append(row)
    return "\n".join(out)


def model_card(meta):
    cfg = meta["config"]
    lib = meta["libraries"]
    t = meta.get("test_metrics")
    if t:
        test_note = (
            "The test rows were scored once, after this model was chosen on the "
            "validation rows."
        )
        weak = (
            f"On the {t['test_missed_empty'] + t['test_caught_empty']} test "
            f"station-hours that ran empty it missed {t['test_missed_empty']}, and "
            f"it raised {t['test_false_alarms']} false alarms "
            f"(warning threshold {cfg['threshold']})."
        )
    else:
        test_note = (
            "The test rows were not scored for this version, because it was not "
            "the chosen model. Only the chosen version is scored on test, once."
        )
        weak = (
            f"On the validation rows it missed {meta['metrics']['val_missed_empty']} "
            f"empty station-hours and raised {meta['metrics']['val_false_alarms']} "
            f"false alarms (warning threshold {cfg['threshold']})."
        )
    limits = "\n".join(f"- {x}" for x in LIMITS)
    return f"""# Model card: stationwatch {meta["version"]}

## Intended use

{INTENDED_USE}

## Model

{describe_model(cfg)}, seed {cfg["seed"]}, warning threshold {cfg["threshold"]}.
Saved {meta["created"]} with Python {lib["python"]} and scikit-learn \
{lib["scikit-learn"]}.

## Data

6,000 invented station-hours from `make_station_hours()` in bike_data.py, about one
in four labelled as running empty. Split once, stratified 60/20/20 into training,
validation and test rows with seed {cfg["seed"]}. Training data fingerprint
`{meta["data_id"]}`.

## Results

The baseline always answers "will not run empty". The model was chosen on
validation average precision. {test_note}

{results_table(meta)}

Where it does worst: {weak}

## Limits

{limits}
"""


def write_card(meta, folder):
    path = Path(folder) / "MODEL_CARD.md"
    path.write_text(model_card(meta), encoding="utf-8")
    return path
