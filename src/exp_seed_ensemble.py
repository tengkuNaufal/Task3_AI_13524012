"""Does averaging two fine-tuning seeds actually help?

Seed averaging is a variance-reduction mechanism rather than a search over the validation
rows, so unlike component selection its gain does not come with selection optimism. It is
still checked with the same per-fold weight discipline as everything else.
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
L = lambda n, k: np.load(ART / f"{k}_{n}.npy")


def geo_mean(parts):
    z = sum(np.log(np.clip(p, 1e-9, 1)) for p in parts) / len(parts)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


if __name__ == "__main__":
    train, test = load_data()
    y = train["y"].values
    fid = folds(y)

    seeds = [n for n in ["ft_distilroberta", "ft_dr_s7"] if (ART / f"oof_{n}.npy").exists()]
    print("fine-tune runs found:", seeds)
    for n in seeds:
        print(f"  {n:18s} {score(y, L('train' if False else n, 'oof'))}"
              if False else f"  {n:18s} {score(y, np.load(ART / f'oof_{n}.npy'))}")

    if len(seeds) < 2:
        sys.exit("second seed not finished yet")

    oof_s = [np.load(ART / f"oof_{n}.npy") for n in seeds]
    tst_s = [np.load(ART / f"test_{n}.npy") for n in seeds]
    ft_oof, ft_tst = geo_mean(oof_s), geo_mean(tst_s)
    print("\nseed-averaged fine-tune:", {k: round(v, 4) for k, v in score(y, ft_oof).items()})
    print("agreement between the two seeds:",
          round(float(np.mean(oof_s[0].argmax(1) == oof_s[1].argmax(1))), 4))

    np.save(ART / "oof_ft_seedavg.npy", ft_oof)
    np.save(ART / "test_ft_seedavg.npy", ft_tst)

    others = ["emb_svc", "tfidf_svc"]
    oof = {n: np.load(ART / f"oof_{n}.npy") for n in others}
    tst = {n: np.load(ART / f"test_{n}.npy") for n in others}

    print("\n=== blend comparison (all honest, per-fold weight selection) ===")
    for tag, key, o, t in [("single seed", "ft_distilroberta",
                            np.load(ART / "oof_ft_distilroberta.npy"),
                            np.load(ART / "test_ft_distilroberta.npy")),
                           ("seed average", "ft_seedavg", ft_oof, ft_tst)]:
        oof[key], tst[key] = o, t
        names = [key] + others
        opt, w = grid_weights(names, oof, y, 0.1)
        hon, per_fold = nested_weight_eval(names, oof, y, fid, 0.1)
        stable = len({tuple(np.round(x, 3)) for x in per_fold}) == 1
        print(f"  {tag:13s} optimistic {opt:.4f}  honest {hon['acc']:.4f}  "
              f"macroF1 {hon['macro_f1']:.4f}  weights {dict(zip(names, np.round(w, 2)))}"
              f"  {'[same weights in all folds]' if stable else '[weights vary by fold]'}")
