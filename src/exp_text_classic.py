"""Non-transformer text baselines: TF-IDF variants x linear/NB/tree models."""
import sys, warnings
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from data import load_data, folds, SEED
from cv import oof_predict, score

warnings.filterwarnings("ignore")

train, test = load_data()
y = train["y"].values
fid = folds(y)
Xtr, Xte = train["personality"], test["personality"]

word = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                               strip_accents="unicode", stop_words=None)
char = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                               sublinear_tf=True, strip_accents="unicode")

CONFIGS = {
    "word+LR":        lambda: make_pipeline(word(), LogisticRegression(C=4, max_iter=3000)),
    "char+LR":        lambda: make_pipeline(char(), LogisticRegression(C=4, max_iter=3000)),
    "word+char+LR":   lambda: make_pipeline(make_union(word(), char()), LogisticRegression(C=4, max_iter=3000)),
    "word+char+SVC":  lambda: make_pipeline(make_union(word(), char()),
                                            CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)),
    "word+CNB":       lambda: make_pipeline(word(), ComplementNB(alpha=0.3)),
    "word+SVD+RF":    lambda: make_pipeline(word(), TruncatedSVD(200, random_state=SEED),
                                            RandomForestClassifier(600, random_state=SEED, n_jobs=-1)),
}

for name, mk in CONFIGS.items():
    oof, _ = oof_predict(mk, Xtr, y, fid, Xte)
    s = score(y, oof)
    print(f"{name:16s} acc={s['acc']:.4f} macroF1={s['macro_f1']:.4f}", flush=True)
