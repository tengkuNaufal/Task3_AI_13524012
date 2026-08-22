"""Search the blend weights on out-of-fold probabilities and persist them.

Writes artifacts/blend_weights.json, which both the notebook and predict.py read.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import grid_weights, load, nested_weight_eval, weighted
from cv import score
from data import ROOT, folds, load_data

ART = ROOT / "artifacts"
# Chosen by the subset study in src/exp_blend_subsets.py: judged with per-fold weight
# selection, these three text pipelines are the best combination, and every subset that
# adds an image pipeline scores lower. See section 7 of the notebook.
BLEND = ["ft_distilroberta", "emb_svc", "tfidf_svc"]
ALL_COMPONENTS = ["ft_distilroberta", "emb_svc", "tfidf_svc", "clip_lr", "cnn_lr"]

if __name__ == "__main__":
    train, test = load_data()
    y = train["y"].values
    fid = folds(y)
    oof, tst = load(ALL_COMPONENTS)

    acc, w = grid_weights(BLEND, oof, y, step=0.1)
    weights = {n: round(float(wi), 3) for n, wi in zip(BLEND, w)}
    honest, per_fold = nested_weight_eval(BLEND, oof, y, fid, step=0.1)

    for n in ALL_COMPONENTS:
        print(f"  {n:18s} {score(y, oof[n])['acc']:.4f}")
    print(f"blend (weights fit on all OOF, optimistic): {acc:.4f}")
    print(f"blend (weights fit per fold, honest)      : {honest['acc']:.4f} "
          f"macroF1={honest['macro_f1']:.4f}")
    print("weights:", weights)

    (ART / "blend_weights.json").write_text(json.dumps(weights, indent=2))
    np.save(ART / "oof_blend.npy", weighted([oof[n] for n in BLEND], w))
    np.save(ART / "test_blend.npy", weighted([tst[n] for n in BLEND], w))
    print(f"wrote {ART / 'blend_weights.json'}")
