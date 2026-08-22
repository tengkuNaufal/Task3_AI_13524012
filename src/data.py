"""Data loading & CV split helpers for the DereDetector competition."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["deredere", "kuudere", "tsundere"]
LAB2ID = {l: i for i, l in enumerate(LABELS)}
SEED = 42
N_FOLDS = 5


def load_data():
    train = pd.read_csv(ROOT / "train.csv", encoding="utf-8-sig")
    test = pd.read_csv(ROOT / "test.csv", encoding="utf-8-sig")
    train["y"] = train["label"].map(LAB2ID)
    train["img_path"] = train["file_name"].apply(lambda f: str(ROOT / "train" / f))
    test["img_path"] = test["file_name"].apply(lambda f: str(ROOT / "test" / f))
    return train, test


def folds(y, n_splits=N_FOLDS, seed=SEED):
    """Deterministic stratified folds; returns array of fold ids."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    f = np.zeros(len(y), dtype=int)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        f[va] = k
    return f
