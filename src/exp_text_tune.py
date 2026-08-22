"""Grid over the non-transformer text pipeline."""
import sys, warnings, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, folds
from cv import oof_predict, score
from text_clean import strip_own_name, clean
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline, make_union
warnings.filterwarnings("ignore")

train, test = load_data()
y = train["y"].values; fid = folds(y)

raw = train["personality"].map(clean)
anon = train.apply(lambda r: clean(strip_own_name(r["personality"], r["character_name"])), axis=1)

def union(wmax, cmin, cmax, mdf):
    return make_union(
        TfidfVectorizer(ngram_range=(1, wmax), min_df=mdf, sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(cmin, cmax), min_df=3,
                        sublinear_tf=True, strip_accents="unicode", lowercase=True))

print("=== name anonymisation ===")
for tag, X in [("raw", raw), ("anon", anon)]:
    mk = lambda: make_pipeline(union(2, 3, 5, 2), CalibratedClassifierCV(LinearSVC(C=0.5), cv=3))
    oof, _ = oof_predict(mk, X, y, fid)
    print(f"{tag:6s} {score(y, oof)}", flush=True)

print("=== LinearSVC C sweep (anon) ===")
for C in [0.1, 0.25, 0.5, 1.0, 2.0]:
    mk = lambda C=C: make_pipeline(union(2, 3, 5, 2), CalibratedClassifierCV(LinearSVC(C=C), cv=3))
    oof, _ = oof_predict(mk, anon, y, fid)
    s = score(y, oof); print(f"C={C:<5} acc={s['acc']:.4f} f1={s['macro_f1']:.4f}", flush=True)

print("=== ngram shapes (anon, C=0.5) ===")
for wmax, cmin, cmax, mdf in itertools.product([1, 2], [2, 3], [5, 6], [1, 2]):
    mk = lambda a=(wmax, cmin, cmax, mdf): make_pipeline(union(*a), CalibratedClassifierCV(LinearSVC(C=0.5), cv=3))
    oof, _ = oof_predict(mk, anon, y, fid)
    s = score(y, oof)
    print(f"w1-{wmax} c{cmin}-{cmax} mdf{mdf}: acc={s['acc']:.4f} f1={s['macro_f1']:.4f}", flush=True)
