# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)

Run: `$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve`

## What it does

For the invented Lakeshore Bike Share, stationwatch estimates the chance that a
station runs out of bikes in the next hour, so the operations team can send a van
early. It is trained on 6,000 invented station-hours from `bike_data.py`, tracked
run by run, saved as numbered versions with a model card, and served as a Gradio
app that reads its settings from the environment.

## How to run it (conda, the sweep, the app, pytest)

Run every command from the repository root, because `bike_data.py` sits there.

```powershell
conda env create -f environment.yml
conda activate lab10-ship-a-model

# Tracked sweep: baseline + 7 runs, seed repeats, one test score
# Recreates reports/results.csv, reports/seeds.csv and reports/final.json
python -m stationwatch.cli sweep

# Save a model as a new version (never overwrites an earlier one)
python -m stationwatch.cli save --config configs/base.yaml

# The app
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python -m stationwatch.serve

# Checks
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Configuration (the order of precedence, and .env.example)

All settings live in one frozen `Config` dataclass (`src/stationwatch/config.py`):
seed, model type, `C` for logistic regression, `n_estimators` and
`min_samples_leaf` for the random forest, the warning threshold, and the folders
for runs and versions. The Config is checked when it is built, so a bad value
(for example `model: svm` or `C: -1`) or a misspelled name (`sead: 3`) stops the
run with a clear message before anything is trained.

Settings are read in layers, weakest first; the last layer wins:

1. defaults in the code
2. a YAML file (`configs/base.yaml`, `configs/forest.yaml`)
3. environment variables starting with `STATIONWATCH_` (for example `STATIONWATCH_SEED=3`)
4. values passed directly (the sweep's overrides from `configs/sweep.yaml`)

`.env.example` names the environment variables without secret values. Copy it to
`.env` for your own use; `.env` is listed in `.gitignore` and is never committed.
No token or password is needed for this project.

## Data and split

`make_station_hours()` with its default arguments gives 6,000 rows; 1,509 (about
one in four) ran empty. Because of that, a model that always says "no" is right
75% of the time and catches no empty station, so accuracy is not the measure to
choose on. The rows are split once, stratified 60/20/20 (3,600 / 1,200 / 1,200)
with the Config's seed, before anything is fitted. A fingerprint (a hash) of the
training rows is stored with every run (`0b7d00b946ccc0cc` for seed 7).

## Experiments (what you tried, how you chose, the seeds)

Every run is written to `runs/runs.jsonl` as it happens, with its settings, the
data fingerprint, the Git commit and validation metrics only. The table of runs
is `reports/results.csv`.

- Baseline: most common label (always "will not run empty").
- Logistic regression with C = 0.01, 0.1, 1.0, 10.0.
- Random forest with 50, 200, 400 trees.

The model is chosen on **validation average precision**: it measures how well
the model ranks the station-hours that really ran empty above the others, it
does not reward the many "no" rows, and it does not depend on one threshold.
On a tie the earlier, simpler run wins.

| Candidate | Validation average precision |
|---|---|
| Baseline (most common) | 0.252 |
| Logistic regression, C = 0.01 | 0.784 |
| Logistic regression, C = 0.1 | 0.777 |
| Logistic regression, C = 1.0 | 0.775 |
| Logistic regression, C = 10.0 | 0.775 |
| Random forest, 400 trees | 0.772 |
| Random forest, 200 trees | 0.769 |
| Random forest, 50 trees | 0.768 |

The top two settings were repeated on seeds 7, 8 and 9 (`reports/seeds.csv`).
C = 0.01 gave a mean of 0.775 (range 0.768 to 0.784) and C = 0.1 a mean of 0.773
(range 0.764 to 0.777). All candidates are within about 0.017 of each other,
which is about the size of the seed range, so they are effectively tied. Only the
chosen model was scored on the test rows, once (`reports/final.json`).

## Versions (what each version is, and the pickle warning)

| Version | Model | Test scored? |
|---|---|---|
| `registry/v0001` | Random forest, 200 trees (`configs/forest.yaml`), for comparison | No, not the chosen model |
| `registry/v0002` | Logistic regression, C = 0.01 (`configs/base.yaml`), **the chosen model** | Yes, once |

Each version folder holds `model.joblib`, `metadata.json` (settings, metrics,
data fingerprint, library versions and the SHA-256 hash of the model file) and a
`MODEL_CARD.md` written by the code from that metadata. A save always creates
the next number and never overwrites an earlier version. Loading recomputes the
hash first and refuses a file that does not match.

**Pickle warning:** joblib files are pickles, and loading a pickle can run any
code it contains. The hash only proves the file is the one that was saved, not
that it is safe. Only load model files this project saved itself; never load a
`.joblib` file from someone else.

## Running the app (environment variables, which version you ship)

The app reads `MODEL_ROOT` and `MODEL_VERSION` from the environment (and
optionally `HOST` and `PORT`, default `127.0.0.1:7860`). **The shipped version is
`v0002`.** If you save a new version, the app keeps serving the one named in
`MODEL_VERSION` until you change it.

The app takes the eight inputs and returns the chance of running empty in the
next hour, with a warning when it reaches the threshold (0.5). A missing or
out-of-range input gives a clear message, and a version that does not exist stops
the app at start-up with a message naming the versions that do. Evidence is in
`reports/app_check.txt`.

### Optional: in a Docker container

The `Dockerfile` packages Python 3.12, the pinned libraries in `requirements.txt`,
the code and the `registry/` folder into one image. Save the versions first,
because the image copies `registry/` when it is built. The image tag matches the
shipped version. `.dockerignore` keeps `.env`, the Git history and the tests out
of the image.

```powershell
docker build -t stationwatch:v0002 .
docker run --rm -p 7860:7860 stationwatch:v0002
docker run --rm -p 7860:7860 -e MODEL_VERSION=v0001 stationwatch:v0002
```

Open http://127.0.0.1:7860. Settings change with `-e`, without a rebuild. If you
save a new version, build a new image with a new tag; otherwise the container
keeps serving the model it was built with.

## Tests

`python -m pytest` runs 21 tests in a few seconds, in `tests/`:

- configuration precedence: file, environment, override (parametrized)
- invalid and misspelled settings stop with a clear message
- split sizes and no overlap between train, validation and test
- the same Config gives identical metrics and fingerprint; a new seed gives a new fingerprint
- both kinds of model beat the most-common-label baseline
- the run log records runs and finds the best
- two saves give two versions; loading by name and as latest
- a damaged model file is refused; a missing version names the ones that exist
- the model card has the required headings and shows the baseline
- the app gives a probability for good input and a clear message for bad input

## Limitations

- The data is invented; the model has never seen real stations, riders or weather.
- At the 0.5 threshold it misses about half of the stations that run empty
  (143 of 302 on the test rows). The threshold was not tuned.
- It has not seen hours outside 5:00 to 22:00, holidays, or other station sizes.
- It looks at one station at a time and ignores nearby stations.
- Behaviour over time (seasons, new stations) was not tested.
