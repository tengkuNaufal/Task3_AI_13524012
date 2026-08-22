"""Out-of-fold evaluation utilities shared by every pipeline."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.base import clone


def oof_predict(make_model, X, y, fold_ids, X_test=None, n_classes=3):
    """Fit `make_model()` per fold. Returns OOF probabilities and mean test probabilities."""
    oof = np.zeros((len(y), n_classes))
    test_p = None
    for k in np.unique(fold_ids):
        tr, va = fold_ids != k, fold_ids == k
        m = make_model()
        Xtr = X[tr] if not hasattr(X, "iloc") else X.iloc[tr]
        Xva = X[va] if not hasattr(X, "iloc") else X.iloc[va]
        m.fit(Xtr, y[tr])
        oof[va] = m.predict_proba(Xva)
        if X_test is not None:
            p = m.predict_proba(X_test)
            test_p = p if test_p is None else test_p + p
    if test_p is not None:
        test_p /= len(np.unique(fold_ids))
    return oof, test_p


def score(y, proba):
    pred = proba.argmax(1)
    return {
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
    }
