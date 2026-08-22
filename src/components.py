"""Every pipeline is reduced to one thing: out-of-fold class probabilities on train
plus averaged class probabilities on test, all computed on the identical 5-fold
split. That makes the pipelines comparable, and stackable, without re-plumbing."""
import sys, warnings
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, folds, ROOT
from cv import oof_predict, score
from text_clean import clean

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler, Normalizer

warnings.filterwarnings("ignore")
ART = ROOT / "artifacts"
E = lambda n, s: np.load(ART / f"{n}_{s}.npy")


def tfidf_union():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, strip_accents="unicode"))


def build(name, train, test, y, fid):
    """Return (oof, test_proba) for one named pipeline."""
    if name == "tfidf_svc":            # non-transformer, text
        mk = lambda: make_pipeline(tfidf_union(), CalibratedClassifierCV(LinearSVC(C=0.5), cv=3))
        return oof_predict(mk, train["personality"].map(clean), y, fid, test["personality"].map(clean))

    if name == "cnn_lr":               # non-transformer, image
        mk = lambda: make_pipeline(Normalizer(), StandardScaler(), LogisticRegression(C=0.003, max_iter=3000))
        return oof_predict(mk, E("img_convnext_tiny", "train"), y, fid, E("img_convnext_tiny", "test"))

    if name == "emb_svc":              # transformer text encoder, frozen
        X = np.hstack([E("txt_bge", "train"), E("txt_e5base", "train")])
        Xt = np.hstack([E("txt_bge", "test"), E("txt_e5base", "test")])
        mk = lambda: make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=0))
        return oof_predict(mk, X, y, fid, Xt)

    if name == "clip_lr":              # transformer image encoder, frozen
        mk = lambda: make_pipeline(Normalizer(), StandardScaler(), LogisticRegression(C=0.03, max_iter=3000))
        return oof_predict(mk, E("img_clip", "train"), y, fid, E("img_clip", "test"))

    if name == "emb_clip_svc":         # early fusion of both frozen encoders
        X = np.hstack([E("txt_bge", "train"), E("txt_e5base", "train"), E("img_clip", "train")])
        Xt = np.hstack([E("txt_bge", "test"), E("txt_e5base", "test"), E("img_clip", "test")])
        mk = lambda: make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=0))
        return oof_predict(mk, X, y, fid, Xt)

    raise KeyError(name)


def get(name, train, test, y, fid, refresh=False):
    fo, ft = ART / f"oof_{name}.npy", ART / f"test_{name}.npy"
    if fo.exists() and ft.exists() and not refresh:
        return np.load(fo), np.load(ft)
    oof, tp = build(name, train, test, y, fid)
    np.save(fo, oof); np.save(ft, tp)
    return oof, tp


if __name__ == "__main__":
    train, test = load_data()
    y = train["y"].values; fid = folds(y)
    names = sys.argv[1:] or ["tfidf_svc", "cnn_lr", "emb_svc", "clip_lr", "emb_clip_svc"]
    for n in names:
        oof, _ = get(n, train, test, y, fid, refresh=True)
        s = score(y, oof)
        print(f"{n:14s} acc={s['acc']:.4f} macroF1={s['macro_f1']:.4f}", flush=True)
