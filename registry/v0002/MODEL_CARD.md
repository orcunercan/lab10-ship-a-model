# Model card: stationwatch v0002

## Intended use

Teaching example for AIGC 5005 Lab 10. For the operations team of the invented Lakeshore Bike Share: it estimates the chance that a station runs out of bikes in the next hour, so a van can be sent early. It supports a person's decision; it is not meant to dispatch vans on its own.

## Model

Logistic regression (C=0.01, max_iter=2000), seed 7, warning threshold 0.5.
Saved 2026-12-02T15:11:10 with Python 3.12.16 and scikit-learn 1.9.1.

## Data

6,000 invented station-hours from `make_station_hours()` in bike_data.py, about one
in four labelled as running empty. Split once, stratified 60/20/20 into training,
validation and test rows with seed 7. Training data fingerprint
`0b7d00b946ccc0cc`.

## Results

The baseline always answers "will not run empty". The model was chosen on
validation average precision. The test rows were scored once, after this model was chosen on the validation rows.

| Measure | Baseline (validation) | Model (validation) | Model (test, scored once) |
|---|---|---|---|
| Average precision | 0.2517 | 0.7844 | 0.7789 |
| ROC AUC | 0.5 | 0.9169 | 0.9094 |
| Accuracy | 0.7483 | 0.8458 | 0.8492 |
| Recall (empties caught) | 0.0 | 0.5033 | 0.5265 |
| Precision (warnings that were right) | 0.0 | 0.8128 | 0.8071 |
| Missed empty stations | 302 | 150 | 143 |
| False alarms | 0 | 35 | 38 |

Where it does worst: On the 302 test station-hours that ran empty it missed 143, and it raised 38 false alarms (warning threshold 0.5).

## Limits

- Trained only on 6,000 invented station-hours from bike_data.py; it has never seen real stations, real riders or real weather.
- It has not seen hours before 5:00 or after 22:00, holidays, or stations with a capacity other than 15, 19, 23, 27 or 35 docks.
- It sees one station at a time and knows nothing about nearby stations.
- Performance over time (seasons, new stations) was not tested.
