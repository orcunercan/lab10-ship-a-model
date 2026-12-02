"""Load the station-hour records, split them once and fingerprint them."""

import hashlib

import numpy as np
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


def load_data():
    # Default arguments, so everyone works on the same 6,000 rows
    return make_station_hours()


def split_data(df, seed):
    """Stratified 60/20/20 split into train, validation and test rows."""
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return train, val, test


def xy(frame):
    return frame[FEATURES], frame[TARGET]


def fingerprint(frame):
    """A short hash of the rows themselves, so changed data gets a new id."""
    digest = hashlib.sha256()
    values = np.ascontiguousarray(frame.to_numpy())
    digest.update(str(values.shape).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()[:16]
