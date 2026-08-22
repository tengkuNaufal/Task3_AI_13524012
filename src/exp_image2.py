"""Image-only comparison: CNN (non-transformer) vs CLIP ViT (transformer)."""
import sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, folds, ROOT
from cv import oof_predict, score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, Normalizer
warnings.filterwarnings("ignore")

train, test = load_data()
y = train["y"].values; fid = folds(y)
ART = ROOT / "artifacts"

for arch in ["resnet50", "convnext_tiny", "clip"]:
    X, Xt = np.load(ART / f"img_{arch}_train.npy"), np.load(ART / f"img_{arch}_test.npy")
    rows = []
    for tag, mk in [
        ("LR C=.003", lambda: make_pipeline(Normalizer(), StandardScaler(), LogisticRegression(C=0.003, max_iter=3000))),
        ("LR C=.03",  lambda: make_pipeline(Normalizer(), StandardScaler(), LogisticRegression(C=0.03, max_iter=3000))),
        ("SVC C=1",   lambda: make_pipeline(StandardScaler(), SVC(C=1, probability=True, random_state=0))),
        ("SVC C=10",  lambda: make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=0))),
    ]:
        oof, _ = oof_predict(mk, X, y, fid)
        s = score(y, oof); rows.append((s["acc"], tag, s["macro_f1"]))
        print(f"{arch:14s} {tag:10s} acc={s['acc']:.4f} f1={s['macro_f1']:.4f}", flush=True)
    print(f"  -> best {arch}: {max(rows)[0]:.4f} ({max(rows)[1]})", flush=True)
