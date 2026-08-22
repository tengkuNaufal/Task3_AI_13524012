"""Greedy forward selection of blend components, scored with per-fold weight selection.

Enumerating every subset over a large pool would itself over-fit the OOF rows through
sheer multiplicity, so this adds one component at a time and stops as soon as the honest
score stops improving.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import grid_weights, nested_weight_eval, weighted
from cv import score
from data import ROOT, folds, load_data

warnings.filterwarnings("ignore")
ART = ROOT / "artifacts"

POOL = ["ft_distilroberta", "ft_dr_s7", "emb_svc", "tfidf_svc", "char_svc",
        "cnb", "tfidf_svd_svc", "word_lr", "clip_lr", "cnn_lr"]


def available(pool):
    return [n for n in pool if (ART / f"oof_{n}.npy").exists()
            and (ART / f"test_{n}.npy").exists()]


def main():
    train, test = load_data()
    y = train["y"].values
    fid = folds(y)
    names = available(POOL)
    oof = {n: np.load(ART / f"oof_{n}.npy") for n in names}
    tst = {n: np.load(ART / f"test_{n}.npy") for n in names}

    print("pool (single-model OOF accuracy):")
    for n in sorted(names, key=lambda n: -score(y, oof[n])["acc"]):
        print(f"  {n:18s} {score(y, oof[n])['acc']:.4f}")

    chosen, best = [], {"acc": 0.0, "macro_f1": 0.0}
    while True:
        cand, cand_score = None, None
        for n in names:
            if n in chosen:
                continue
            trial = chosen + [n]
            hon, _ = (nested_weight_eval(trial, oof, y, fid, 0.1) if len(trial) > 1
                      else (score(y, oof[n]), None))
            if cand_score is None or hon["acc"] > cand_score["acc"]:
                cand, cand_score = n, hon
        if cand_score["acc"] <= best["acc"] + 1e-9:
            print(f"\nno further gain (best candidate {cand} -> {cand_score['acc']:.4f}); stopping")
            break
        chosen.append(cand)
        best = cand_score
        print(f"\n+ {cand:18s} honest acc {best['acc']:.4f}  macroF1 {best['macro_f1']:.4f}")
        if len(chosen) == len(names):
            break

    print("\n=== selected ===")
    opt, w = grid_weights(chosen, oof, y, 0.1) if len(chosen) > 1 else (best["acc"], [1.0])
    print("components:", chosen)
    print("weights   :", {n: round(float(x), 2) for n, x in zip(chosen, w)})
    print(f"optimistic {opt:.4f}   honest {best['acc']:.4f}   macroF1 {best['macro_f1']:.4f}")
    return chosen, w, oof, tst, y


if __name__ == "__main__":
    main()
