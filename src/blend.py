"""Late fusion: weighted geometric/arithmetic blends and a stacked meta-learner
over component OOF probabilities."""
import sys, itertools, warnings
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, folds, ROOT
from cv import score, oof_predict
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
ART = ROOT / "artifacts"


def load(names):
    oof = {n: np.load(ART / f"oof_{n}.npy") for n in names}
    tst = {n: np.load(ART / f"test_{n}.npy") for n in names}
    return oof, tst


def weighted(parts, w, geometric=True):
    if geometric:
        z = sum(wi * np.log(np.clip(p, 1e-9, 1)) for p, wi in zip(parts, w))
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)
    z = sum(wi * p for p, wi in zip(parts, w))
    return z / z.sum(1, keepdims=True)


def grid_weights(names, oof, y, step=0.1, geometric=True):
    """Coarse simplex search over blend weights, scored on OOF."""
    parts = [oof[n] for n in names]
    ks = np.arange(0, 1 + 1e-9, step)
    best = (0, None)
    for w in itertools.product(ks, repeat=len(names)):
        if abs(sum(w) - 1) > 1e-6:
            continue
        s = score(y, weighted(parts, w, geometric))["acc"]
        if s > best[0]:
            best = (s, w)
    return best


def stack(names, oof, tst, y, fid):
    X = np.hstack([np.log(np.clip(oof[n], 1e-9, 1)) for n in names])
    Xt = np.hstack([np.log(np.clip(tst[n], 1e-9, 1)) for n in names])
    mk = lambda: LogisticRegression(C=1.0, max_iter=2000, multi_class="multinomial")
    return oof_predict(mk, X, y, fid, Xt)


if __name__ == "__main__":
    train, test = load_data()
    y = train["y"].values; fid = folds(y)
    names = sys.argv[1:] or ["tfidf_svc", "emb_svc", "clip_lr", "cnn_lr"]
    oof, tst = load(names)

    print("--- singles ---")
    for n in names:
        print(f"{n:18s} {score(y, oof[n])['acc']:.4f}")

    print("--- pairwise geometric blends ---")
    for a, b in itertools.combinations(names, 2):
        s, w = grid_weights([a, b], oof, y, 0.05)
        print(f"{a} + {b}: acc={s:.4f} w={w}")

    print("--- all-component blend ---")
    s, w = grid_weights(names, oof, y, 0.1)
    print(f"geometric acc={s:.4f} w={dict(zip(names, w))}")

    print("--- stacked LR ---")
    so, st = stack(names, oof, tst, y, fid)
    print("stack", score(y, so))


def nested_weight_eval(names, oof, y, fid, step=0.1, geometric=True):
    """Honest-ish estimate of the blend: the weights for fold k are searched on the
    other folds only, so the reported number does not include weight-tuning
    optimism. (Component OOF probabilities themselves are still OOF, so this is
    not a fully nested CV - see the notebook discussion.)"""
    pred = np.zeros(len(y), dtype=int)
    chosen = []
    for k in range(fid.max() + 1):
        inner = fid != k
        sub = {n: oof[n][inner] for n in names}
        _, w = grid_weights(names, sub, y[inner], step, geometric)
        chosen.append(w)
        p = weighted([oof[n][fid == k] for n in names], w, geometric)
        pred[fid == k] = p.argmax(1)
    from sklearn.metrics import accuracy_score, f1_score
    return {"acc": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro")}, chosen
