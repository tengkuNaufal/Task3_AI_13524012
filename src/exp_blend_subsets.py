"""Which subset of components is actually worth blending, judged honestly."""
import itertools, sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, folds
from blend import load, grid_weights, nested_weight_eval, weighted
from cv import score
warnings.filterwarnings("ignore")

train, test = load_data(); y = train["y"].values; fid = folds(y)
ALL = ["ft_distilroberta", "emb_svc", "tfidf_svc", "clip_lr", "cnn_lr"]
oof, tst = load(ALL)

print(f"{'subset':52s} {'optimistic':>10s} {'honest':>8s} {'honestF1':>9s}")
results = []
for r in range(1, 6):
    for sub in itertools.combinations(ALL, r):
        if "ft_distilroberta" not in sub:
            continue
        step = 0.1 if r <= 4 else 0.1
        opt, _ = grid_weights(list(sub), oof, y, step)
        hon, _ = nested_weight_eval(list(sub), oof, y, fid, step)
        results.append((hon["acc"], hon["macro_f1"], opt, sub))
        print(f"{'+'.join(s.replace('_distilroberta','') for s in sub):52s} "
              f"{opt:10.4f} {hon['acc']:8.4f} {hon['macro_f1']:9.4f}", flush=True)

print("\nbest by honest accuracy:")
for h, f1, opt, sub in sorted(results, reverse=True)[:5]:
    print(f"  {h:.4f} (F1 {f1:.4f})  {sub}")
