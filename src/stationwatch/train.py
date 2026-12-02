"""Build, fit and score the models and the baseline."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.data import fingerprint, load_data, split_data, xy


def build_model(cfg):
    # Every random choice uses the seed from the Config
    if cfg.model == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=cfg.C, max_iter=cfg.max_iter, random_state=cfg.seed),
        )
    return RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        min_samples_leaf=cfg.min_samples_leaf,
        random_state=cfg.seed,
        n_jobs=1,
    )


def score(model, X, y, threshold):
    """Scores for the 'runs empty' class; accuracy alone would flatter a 'no' model."""
    proba = model.predict_proba(X)[:, 1]
    warn = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, warn, labels=[0, 1]).ravel()
    return {
        "avg_precision": round(float(average_precision_score(y, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "accuracy": round(float(accuracy_score(y, warn)), 4),
        "recall": round(float(recall_score(y, warn, zero_division=0)), 4),
        "precision": round(float(precision_score(y, warn, zero_division=0)), 4),
        "missed_empty": int(fn),
        "false_alarms": int(fp),
        "caught_empty": int(tp),
    }


def prefixed(metrics, prefix):
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def prepare(cfg):
    """Split once with the Config's seed and fingerprint the training rows."""
    train, val, test = split_data(load_data(), cfg.seed)
    return {"train": train, "val": val, "test": test, "data_id": fingerprint(train)}


def train(cfg, splits=None):
    """Fit one model; return it with its validation metrics and data id."""
    splits = splits or prepare(cfg)
    X_train, y_train = xy(splits["train"])
    model = build_model(cfg).fit(X_train, y_train)
    metrics = prefixed(score(model, *xy(splits["val"]), cfg.threshold), "val")
    return model, metrics, splits["data_id"]


def baseline(cfg, splits=None):
    """The most-common-label baseline, scored on the same validation rows."""
    splits = splits or prepare(cfg)
    model = DummyClassifier(strategy="most_frequent").fit(*xy(splits["train"]))
    return prefixed(score(model, *xy(splits["val"]), cfg.threshold), "val")


def final_test_score(model, cfg, splits):
    """Score the test rows. Call this only for the chosen model, once."""
    return prefixed(score(model, *xy(splits["test"]), cfg.threshold), "test")
