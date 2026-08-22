"""Inference with the saved DereDetector model.

    python src/predict.py --text-file bio.txt --image portrait.jpg
    python src/predict.py --csv test.csv --image-dir test --out submission.csv

Loads the persisted heads from models/ plus the pretrained frozen encoders, blends the
component probabilities with the weights chosen on out-of-fold data, and prints or writes
the predicted dere type. Nothing here generates text - every model is discriminative.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import LABELS, ROOT

MODELS = ROOT / "models"
DEFAULT_WEIGHTS = {"ft_distilroberta": 0.5, "emb_svc": 0.3, "tfidf_svc": 0.2}


def load_weights():
    f = MODELS / "blend_weights.json"
    return json.loads(f.read_text()) if f.exists() else DEFAULT_WEIGHTS


class DereDetector:
    def __init__(self, weights=None):
        self.w = weights or load_weights()
        self.heads = {n: joblib.load(MODELS / f"{n}.joblib")
                      for n in ["tfidf_svc", "emb_svc", "clip_lr", "cnn_lr"]
                      if (MODELS / f"{n}.joblib").exists()}
        self._enc = None
        self._ft = None

    # ---- lazily built feature extractors -------------------------------------
    @property
    def ft(self):
        if self._ft is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            d = MODELS / "ft_distilroberta_full"
            self._ft = (AutoTokenizer.from_pretrained(d),
                        AutoModelForSequenceClassification.from_pretrained(d).eval())
        return self._ft

    @torch.no_grad()
    def p_finetuned(self, texts):
        tok, model = self.ft
        enc = tok(list(texts), padding=True, truncation=True, max_length=288,
                  return_tensors="pt")
        return torch.softmax(model(**enc).logits, -1).numpy()

    def p_embeddings(self, texts):
        from text_embed import embed
        X = np.hstack([embed(list(texts), "bge"), embed(list(texts), "e5base")])
        return self.heads["emb_svc"].predict_proba(X)

    def p_tfidf(self, texts):
        from text_clean import clean
        return self.heads["tfidf_svc"].predict_proba([clean(t) for t in texts])

    def p_clip(self, image_paths):
        from image_features import clip_embed
        return self.heads["clip_lr"].predict_proba(clip_embed(list(image_paths)))

    # ---- blending -------------------------------------------------------------
    def predict_proba(self, texts, image_paths=None):
        parts, weights = [], []
        have_ft = (MODELS / "ft_distilroberta_full").exists()
        available = {
            "ft_distilroberta": (lambda: self.p_finetuned(texts)) if have_ft else None,
            "emb_svc": lambda: self.p_embeddings(texts),
            "tfidf_svc": lambda: self.p_tfidf(texts),
            "clip_lr": (lambda: self.p_clip(image_paths)) if image_paths is not None else None,
        }
        for name, w in self.w.items():
            fn = available.get(name)
            if not w or fn is None:
                continue
            parts.append(np.log(np.clip(fn(), 1e-9, 1)))
            weights.append(w)
        if not parts:
            raise RuntimeError("no component produced a prediction")
        z = sum(wi * p for p, wi in zip(parts, weights)) / sum(weights)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def predict(self, texts, image_paths=None):
        p = self.predict_proba(texts, image_paths)
        return [LABELS[i] for i in p.argmax(1)], p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--text-file")
    ap.add_argument("--image")
    ap.add_argument("--csv", help="csv with character_id, personality, file_name")
    ap.add_argument("--image-dir")
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()

    det = DereDetector()

    if a.csv:
        import pandas as pd
        df = pd.read_csv(a.csv, encoding="utf-8-sig")
        paths = ([str(Path(a.image_dir) / f) for f in df.file_name]
                 if a.image_dir else None)
        labels, proba = det.predict(df.personality.tolist(), paths)
        pd.DataFrame({"character_id": df.character_id, "label": labels}).to_csv(
            a.out, index=False)
        print(f"wrote {a.out}  ({len(labels)} rows)")
        return

    text = a.text or Path(a.text_file).read_text(encoding="utf-8")
    labels, proba = det.predict([text], [a.image] if a.image else None)
    print(f"\nprediction: {labels[0]}")
    for lab, p in sorted(zip(LABELS, proba[0]), key=lambda t: -t[1]):
        print(f"  {lab:9s} {p:.3f}  {'#' * int(round(p * 40))}")


if __name__ == "__main__":
    main()
