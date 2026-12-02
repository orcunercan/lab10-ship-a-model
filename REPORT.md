# Hand-over note: stationwatch v0002

**What it is.** Version `v0002` is a logistic regression (C = 0.01) that estimates
the chance a station runs out of bikes in the next hour. It warns when that chance
reaches 0.5. Start it from the repository root with
`$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve`.

**How I chose it.** About one station-hour in four runs empty, so a model that
always says "no" is 75% accurate and catches nothing. I therefore chose on
validation average precision, which rewards ranking the stations that really run
empty first. The most-common-label baseline scored 0.252. I tried four logistic
regressions and three random forests. They scored between 0.768 and 0.784, a gap
of about 0.017, which is the size of the seed range below, so they are
effectively tied. I broke the tie by taking the top score, which is also the
simplest and most strongly regularized model.

**What it scores.** Over seeds 7, 8 and 9 the chosen settings gave a validation
average precision of 0.775 on average (range 0.768 to 0.784). I scored the test
rows once, for this model only: average precision 0.779, ROC AUC 0.909, accuracy
0.849. Accuracy hides the most important figure: of the 302 test station-hours
that ran empty, the model warned about 159 and **missed 143**. It also raised 38
false alarms, so about four warnings in five were right.

**How to trace and repeat it.** The settings, data fingerprint
(`0b7d00b946ccc0cc`), metrics and library versions are in
`registry/v0002/metadata.json`; every run, with its Git commit, is in
`runs/runs.jsonl`. `python -m stationwatch.cli sweep` recreates `reports/`.

**Where it fails.** Treat a warning as fairly reliable, but do not treat silence
as "safe": at this threshold about half of the empty stations get no warning. A
lower threshold would catch more at the cost of more van trips; I did not tune it,
and that trade-off is yours to decide. The model was trained on invented data
only. It has not seen real stations, holidays, hours outside 5:00 to 22:00,
station sizes other than the five in the data, or effects between neighbouring
stations, and I did not test how it holds up over time.
