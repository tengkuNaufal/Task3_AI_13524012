"""Frozen transformer embeddings + linear head."""
import sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, folds, ROOT
from cv import oof_predict, score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

train, test = load_data()
y = train["y"].values; fid = folds(y)
ART = ROOT / "artifacts"
keys = sys.argv[1:] or ["minilm", "mpnet"]

for k in keys:
    p = ART / f"txt_{k}_train.npy"
    if not p.exists():
        print("missing", k); continue
    X, Xt = np.load(p), np.load(ART / f"txt_{k}_test.npy")
    for name, mk in [
        ("LR C=1",   lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=4000))),
        ("LR C=10",  lambda: make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=4000))),
        ("LR C=100", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=4000))),
        ("SVC rbf",  lambda: make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=0))),
    ]:
        oof, _ = oof_predict(mk, X, y, fid, Xt)
        s = score(y, oof)
        print(f"{k:8s} {name:10s} acc={s['acc']:.4f} macroF1={s['macro_f1']:.4f}", flush=True)
