"""Cheap post-hoc adjustments on top of the existing blend, judged honestly.

Anything with a fitted parameter is scored with per-fold selection (the parameter for
fold k is chosen on the other folds only), the same discipline used for the blend weights.
"""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import grid_weights, load, nested_weight_eval, weighted
from cv import score
from data import LABELS, ROOT, folds, load_data

warnings.filterwarnings("ignore")
ART = ROOT / "artifacts"


def norm(p):
    return p / p.sum(1, keepdims=True)


def prior_correct(p, target_prior, n_iter=50):
    """Saerens-Latinne-Decaestecker EM: reweight class posteriors so the predicted
    marginal matches a target prior, without refitting the model."""
    w = np.ones(p.shape[1])
    for _ in range(n_iter):
        q = norm(p * w)
        w_new = target_prior / q.mean(0)
        if np.abs(w_new - w).max() < 1e-9:
            break
        w = w_new
    return norm(p * w)


def hard_prior_match(p, target_counts):
    """Assign labels so the predicted class counts exactly match target_counts,
    greedily by confidence margin (a cheap transport-style assignment)."""
    n, k = p.shape
    order = np.argsort(-p.max(1))
    left = target_counts.astype(int).copy()
    pred = np.full(n, -1)
    for i in order:
        for c in np.argsort(-p[i]):
            if left[c] > 0:
                pred[i] = c
                left[c] -= 1
                break
        if pred[i] < 0:
            pred[i] = int(p[i].argmax())
    return pred


def temper(p, t):
    return norm(np.clip(p, 1e-12, 1) ** t)


def nested_scalar(fn, grid, p, y, fid):
    """Pick the scalar parameter on the other folds, apply it to the held-out fold."""
    pred = np.zeros(len(y), dtype=int)
    picked = []
    for k in np.unique(fid):
        inner = fid != k
        best = max(grid, key=lambda g: accuracy_score(y[inner], fn(p[inner], g).argmax(1)))
        picked.append(best)
        pred[fid == k] = fn(p[fid == k], best).argmax(1)
    return {"acc": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro")}, picked


if __name__ == "__main__":
    train, test = load_data()
    y = train["y"].values
    fid = folds(y)
    ALL = ["ft_distilroberta", "emb_svc", "tfidf_svc", "clip_lr", "cnn_lr"]
    oof, tst = load(ALL)
    BLEND = ["ft_distilroberta", "emb_svc", "tfidf_svc"]

    print("=== 1. finer weight grid (honest, per-fold selection) ===")
    for step in [0.1, 0.05]:
        hon, _ = nested_weight_eval(BLEND, oof, y, fid, step)
        opt, w = grid_weights(BLEND, oof, y, step)
        print(f"  step={step}: optimistic {opt:.4f}  honest {hon['acc']:.4f}  "
              f"F1 {hon['macro_f1']:.4f}  w={dict(zip(BLEND, np.round(w, 2)))}")

    _, w_best = grid_weights(BLEND, oof, y, 0.05)
    p = weighted([oof[n] for n in BLEND], w_best)
    base = score(y, p)
    print(f"\nbaseline blend (weights on full OOF): {base['acc']:.4f} / {base['macro_f1']:.4f}")

    prior = np.bincount(y, minlength=3) / len(y)
    print(f"train prior           : {np.round(prior, 3)}")
    print(f"blend predicted margin: {np.round(np.bincount(p.argmax(1), minlength=3) / len(y), 3)}")

    print("\n=== 2. prior correction (parameter-free EM to the train prior) ===")
    pc = prior_correct(p, prior)
    print("  ", {k: round(v, 4) for k, v in score(y, pc).items()})

    print("\n=== 3. hard count matching to the train prior ===")
    pred = hard_prior_match(p, prior * len(y))
    print("  ", {"acc": round(accuracy_score(y, pred), 4),
                 "macro_f1": round(f1_score(y, pred, average="macro"), 4)})

    print("\n=== 4. temperature on the blend (honest) ===")
    hon, picked = nested_scalar(temper, [0.5, 0.75, 1.0, 1.5, 2.0, 3.0], p, y, fid)
    print("  ", {k: round(v, 4) for k, v in hon.items()}, "picked", picked)

    print("\n=== 5. per-class bias, honest (search on simplex of log-offsets) ===")
    grid = [np.array(b) for b in itertools.product([-0.3, -0.15, 0, 0.15, 0.3], repeat=3)]
    fn = lambda pp, b: norm(np.clip(pp, 1e-12, 1) * np.exp(b))
    hon, picked = nested_scalar(fn, grid, p, y, fid)
    print("  ", {k: round(v, 4) for k, v in hon.items()})
    print("   picked per fold:", [np.round(b, 2).tolist() for b in picked])
