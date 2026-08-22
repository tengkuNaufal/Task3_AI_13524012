"""Pick the final blend on honest (per-fold) evaluation and write submission.csv.

Compares the shipped three-way blend against the same blend with the fine-tuned encoder
replaced by an average of two fine-tuning seeds. Seed averaging is variance reduction
rather than a search over validation rows, so its gain does not carry selection optimism -
but it still has to beat the incumbent on the honest number, by more than a rounding
error, before it is adopted.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import grid_weights, nested_weight_eval, weighted
from cv import score
from data import LABELS, ROOT, folds, load_data

warnings.filterwarnings("ignore")
ART = ROOT / "artifacts"
OTHERS = ["emb_svc", "tfidf_svc"]
MIN_GAIN = 0.003          # ~2 rows out of 707; below this it is a coin flip


def geo_mean(parts):
    z = sum(np.log(np.clip(p, 1e-9, 1)) for p in parts) / len(parts)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def evaluate(names, oof, tst, y, fid):
    opt, w = grid_weights(names, oof, y, 0.1)
    hon, per_fold = nested_weight_eval(names, oof, y, fid, 0.1)
    stable = len({tuple(np.round(x, 3)) for x in per_fold}) == 1
    return {"names": names, "opt": opt, "hon": hon, "w": w, "stable": stable}


def main():
    train, test = load_data()
    y = train["y"].values
    fid = folds(y)

    oof = {n: np.load(ART / f"oof_{n}.npy") for n in OTHERS}
    tst = {n: np.load(ART / f"test_{n}.npy") for n in OTHERS}

    seeds = [n for n in ["ft_distilroberta", "ft_dr_s7"]
             if (ART / f"oof_{n}.npy").exists() and (ART / f"test_{n}.npy").exists()]
    for n in seeds:
        oof[n], tst[n] = np.load(ART / f"oof_{n}.npy"), np.load(ART / f"test_{n}.npy")
        print(f"  {n:18s} OOF {score(y, oof[n])['acc']:.4f}")

    candidates = [evaluate(["ft_distilroberta"] + OTHERS, oof, tst, y, fid)]
    if len(seeds) == 2:
        oof["ft_seedavg"] = geo_mean([oof[n] for n in seeds])
        tst["ft_seedavg"] = geo_mean([tst[n] for n in seeds])
        np.save(ART / "oof_ft_seedavg.npy", oof["ft_seedavg"])
        np.save(ART / "test_ft_seedavg.npy", tst["ft_seedavg"])
        print(f"  {'ft_seedavg':18s} OOF {score(y, oof['ft_seedavg'])['acc']:.4f}"
              f"   (seed agreement {np.mean(oof[seeds[0]].argmax(1) == oof[seeds[1]].argmax(1)):.3f})")
        candidates.append(evaluate(["ft_seedavg"] + OTHERS, oof, tst, y, fid))

    print("\n=== honest comparison ===")
    for c in candidates:
        print(f"  {c['names'][0]:18s} optimistic {c['opt']:.4f}  honest {c['hon']['acc']:.4f}  "
              f"macroF1 {c['hon']['macro_f1']:.4f}  "
              f"{'[same weights all folds]' if c['stable'] else '[weights vary]'}  "
              f"{dict(zip(c['names'], np.round(c['w'], 2)))}")

    incumbent = candidates[0]
    best = incumbent
    if len(candidates) > 1:
        challenger = candidates[1]
        gain = challenger["hon"]["acc"] - incumbent["hon"]["acc"]
        if gain > MIN_GAIN:
            best = challenger
            print(f"\nadopting the seed average: +{gain * 100:.2f} accuracy points, "
                  f"above the {MIN_GAIN * 100:.1f}-point threshold")
        else:
            print(f"\nkeeping the single seed: seed averaging moved the honest score by "
                  f"{gain * 100:+.2f} points, within noise")

    weights = {n: round(float(w), 3) for n, w in zip(best["names"], best["w"])}
    (ART / "blend_weights.json").write_text(json.dumps(weights, indent=2))
    (ROOT / "models" / "blend_weights.json").write_text(json.dumps(weights, indent=2))

    p_test = weighted([tst[n] for n in best["names"]], best["w"])
    sub = pd.DataFrame({"character_id": test.character_id,
                        "label": [LABELS[i] for i in p_test.argmax(1)]})
    sample = pd.read_csv(ROOT / "sample_submission.csv", encoding="utf-8-sig")
    assert list(sub.columns) == list(sample.columns) and len(sub) == len(sample)
    assert set(sub.character_id) == set(sample.character_id)

    prev = None
    if (ROOT / "submission.csv").exists():
        prev = pd.read_csv(ROOT / "submission.csv")
    sub.to_csv(ROOT / "submission.csv", index=False)

    print(f"\nfinal blend : {weights}")
    print(f"honest OOF  : acc {best['hon']['acc']:.4f}  macroF1 {best['hon']['macro_f1']:.4f}")
    print(f"wrote submission.csv ({len(sub)} rows)  {sub.label.value_counts().to_dict()}")
    if prev is not None:
        merged = prev.merge(sub, on="character_id", suffixes=("_old", "_new"))
        changed = (merged.label_old != merged.label_new).sum()
        print(f"rows changed vs previous submission: {changed} / {len(merged)}")


if __name__ == "__main__":
    main()
