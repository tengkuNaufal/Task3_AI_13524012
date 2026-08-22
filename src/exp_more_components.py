"""Cheap ways to strengthen the text side: a proper sweep of the frozen-embedding head,
and extra low-cost components that give the blend a different view of the same text.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv import oof_predict, score
from data import ROOT, folds, load_data
from text_clean import clean

from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")
ART = ROOT / "artifacts"
E = lambda n, s: np.load(ART / f"{n}_{s}.npy")

train, test = load_data()
y = train["y"].values
fid = folds(y)
txt = train["personality"].map(clean)
txt_te = test["personality"].map(clean)

Xc = np.hstack([E("txt_bge", "train"), E("txt_e5base", "train")])
Xc_te = np.hstack([E("txt_bge", "test"), E("txt_e5base", "test")])

print("=== A. emb_svc head sweep (current: C=3, gamma=scale -> 0.6563) ===")
best = (0, None)
for C in [1, 2, 3, 5, 8, 15, 30]:
    for g in ["scale", 3e-4, 6e-4, 1.2e-3]:
        mk = lambda C=C, g=g: make_pipeline(StandardScaler(),
                                            SVC(C=C, gamma=g, probability=True, random_state=0))
        oof_, _ = oof_predict(mk, Xc, y, fid)
        s = score(y, oof_)
        if s["acc"] > best[0]:
            best = (s["acc"], (C, g), s["macro_f1"])
            print(f"  C={C} gamma={g}: acc={s['acc']:.4f} f1={s['macro_f1']:.4f}  <-- best", flush=True)
print("  best:", best)

print("\n=== B. alternative heads on the same embeddings ===")
for tag, mk in [
    ("SVC on L2-normalised", lambda: make_pipeline(Normalizer(), SVC(C=10, probability=True, random_state=0))),
    ("MLP 256", lambda: make_pipeline(StandardScaler(),
                                      MLPClassifier((256,), alpha=1e-2, max_iter=600, random_state=0))),
    ("SVD256 + SVC", lambda: make_pipeline(StandardScaler(), TruncatedSVD(256, random_state=0),
                                           StandardScaler(), SVC(C=3, probability=True, random_state=0))),
]:
    oof_, _ = oof_predict(mk, Xc, y, fid)
    print(f"  {tag:22s} {score(y, oof_)}", flush=True)

print("\n=== C. extra cheap components (diversity for the blend) ===")
word = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")
char = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                               sublinear_tf=True, strip_accents="unicode")
CANDIDATES = {
    "tfidf_svd_svc": lambda: make_pipeline(make_union(word(), char()), TruncatedSVD(300, random_state=0),
                                           StandardScaler(), SVC(C=3, probability=True, random_state=0)),
    "cnb": lambda: make_pipeline(word(), ComplementNB(alpha=0.3)),
    "char_svc": lambda: make_pipeline(char(), CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)),
    "word_lr": lambda: make_pipeline(word(), LogisticRegression(C=4, max_iter=3000)),
}
for name, mk in CANDIDATES.items():
    oof_, tst_ = oof_predict(mk, txt, y, fid, txt_te)
    np.save(ART / f"oof_{name}.npy", oof_)
    np.save(ART / f"test_{name}.npy", tst_)
    print(f"  {name:16s} {score(y, oof_)}", flush=True)
