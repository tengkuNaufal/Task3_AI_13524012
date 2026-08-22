"""Fit every component of the final blend on 100% of the training data and save it.

The cross-validated numbers in the notebook come from fold models; this script produces
the single artefact set that `predict.py` (and the Kaggle submission) actually uses.
"""
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import LABELS, ROOT, SEED, load_data
from text_clean import clean
from finetune import TextDS, make_collate, set_seed

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC, LinearSVC

ART = ROOT / "artifacts"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
E = lambda n, s: np.load(ART / f"{n}_{s}.npy")


def fit_sklearn_parts(train, y):
    """The three frozen-feature heads. Feature extractors are pretrained and
    re-downloaded at inference time, so only the heads need persisting."""
    tfidf = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                            strip_accents="unicode"),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                            sublinear_tf=True, strip_accents="unicode"),
        ),
        CalibratedClassifierCV(LinearSVC(C=0.5), cv=3),
    ).fit(train.personality.map(clean), y)
    joblib.dump(tfidf, MODELS / "tfidf_svc.joblib")

    emb = make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=0))
    emb.fit(np.hstack([E("txt_bge", "train"), E("txt_e5base", "train")]), y)
    joblib.dump(emb, MODELS / "emb_svc.joblib")

    clip = make_pipeline(Normalizer(), StandardScaler(),
                         LogisticRegression(C=0.03, max_iter=3000))
    clip.fit(E("img_clip", "train"), y)
    joblib.dump(clip, MODELS / "clip_lr.joblib")

    cnn = make_pipeline(Normalizer(), StandardScaler(),
                        LogisticRegression(C=0.003, max_iter=3000))
    cnn.fit(E("img_convnext_tiny", "train"), y)
    joblib.dump(cnn, MODELS / "cnn_lr.joblib")
    print("saved sklearn heads", flush=True)


def fit_encoder(train, y, model_id="distilroberta-base", epochs=4, lr=3e-5,
                bs=16, max_len=288):
    """Same recipe as the CV folds, trained on every row."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(model_id)
    ids = tok(list(train.personality), truncation=True, max_length=max_len)["input_ids"]
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loader = DataLoader(TextDS(ids, y), batch_size=bs, shuffle=True,
                        collate_fn=make_collate(tok.pad_token_id))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=len(loader) * epochs, pct_start=0.1,
        anneal_strategy="linear")

    t0 = time.time()
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for batch in loader:
            opt.zero_grad()
            out = model(**batch)
            out.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += out.loss.item()
        print(f"  full-data ep{ep} loss={tot / len(loader):.4f} {time.time() - t0:.0f}s",
              flush=True)

    out_dir = MODELS / "ft_distilroberta_full"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print("saved", out_dir, flush=True)


if __name__ == "__main__":
    train, test = load_data()
    y = train["y"].values
    fit_sklearn_parts(train, y)
    if "--skip-encoder" not in sys.argv:
        fit_encoder(train, y)
    if (ART / "blend_weights.json").exists():
        (MODELS / "blend_weights.json").write_text(
            (ART / "blend_weights.json").read_text())
    print("labels:", LABELS)
