"""SVC head sweep over frozen embeddings + concatenation study."""
import sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, folds, ROOT
from cv import oof_predict, score
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, Normalizer
warnings.filterwarnings("ignore")

train, test = load_data()
y = train["y"].values; fid = folds(y)
ART = ROOT / "artifacts"
L = lambda k, s: np.load(ART / f"txt_{k}_{s}.npy")

best = {}
for k in ["bge", "e5base", "mpnet", "minilm"]:
    X, Xt = L(k, "train"), L(k, "test")
    for C in [1, 3, 10, 30, 100]:
        for g in ["scale", 0.5, 1.0]:
            mk = lambda C=C, g=g: make_pipeline(StandardScaler(), SVC(C=C, gamma=g, probability=True, random_state=0))
            oof, _ = oof_predict(mk, X, y, fid)
            s = score(y, oof)
            if s["acc"] > best.get(k, (0,))[0]:
                best[k] = (s["acc"], C, g, s["macro_f1"])
    print(f"{k:8s} best acc={best[k][0]:.4f} f1={best[k][3]:.4f} (C={best[k][1]}, gamma={best[k][2]})", flush=True)

print("=== concat bge+e5base ===")
Xc = np.hstack([L("bge", "train"), L("e5base", "train")])
for C in [3, 10, 30]:
    mk = lambda C=C: make_pipeline(StandardScaler(), SVC(C=C, probability=True, random_state=0))
    oof, _ = oof_predict(mk, Xc, y, fid)
    print(f"C={C}: {score(y, oof)}", flush=True)
