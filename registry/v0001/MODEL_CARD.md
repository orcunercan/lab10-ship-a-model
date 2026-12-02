# Model card: stationwatch v0001

## Intended use

Teaching example for AIGC 5005 Lab 10. For the operations team of the invented Lakeshore Bike Share: it estimates the chance that a station runs out of bikes in the next hour, so a van can be sent early. It supports a person's decision; it is not meant to dispatch vans on its own.

## Model

Random forest (200 trees, min_samples_leaf=5), seed 7, warning threshold 0.5.
Saved 2026-12-02T15:11:00 with Python 3.12.16 and scikit-learn 1.9.1.

## Data

6,000 invented station-hours from `make_station_hours()` in bike_data.py, about one
in four labelled as running empty. Split once, stratified 60/20/20 into training,
validation and test rows with seed 7. Training data fingerprint
`0b7d00b946ccc0cc`.

## Results

The baseline always answers "will not run empty". The model was chosen on
validation average precision. The test rows were not scored for this version, because it was not the chosen model. Only the chosen version is scored on test, once.

| Measure | Baseline (validation) | Model (validation) |
|---|---|---|
| Average precision | 0.2517 | 0.7694 |
| ROC AUC | 0.5 | 0.9072 |
| Accuracy | 0.7483 | 0.8508 |
| Recall (empties caught) | 0.0 | 0.6391 |
| Precision (warnings that were right) | 0.0 | 0.7338 |
| Missed empty stations | 302 | 109 |
| False alarms | 0 | 70 |

Where it does worst: On the validation rows it missed 109 empty station-hours and raised 70 false alarms (warning threshold 0.5).

## Limits

- Trained only on 6,000 invented station-hours from bike_data.py; it has never seen real stations, real riders or real weather.
- It has not seen hours before 5:00 or after 22:00, holidays, or stations with a capacity other than 15, 19, 23, 27 or 35 docks.
- It sees one station at a time and knows nothing about nearby stations.
- Performance over time (seasons, new stations) was not tested.
