# %% [markdown]
# # DereDetector - Multimodal Dere-Type Classification
#
# **Task #3 Seleksi Laboratorium Intelegensi Buatan** | Kaggle: *DereDetector*
#
# Given an anime character's **personality description (text)** and their
# **portrait (image)**, predict their *dere* archetype:
# `deredere`, `kuudere`, or `tsundere`.
#
# ---
#
# ## 1. Problem understanding and hypotheses
#
# The three archetypes are defined by **how a character expresses affection**, not by
# what they do:
#
# | archetype | core behaviour | lexical fingerprint I expect |
# |---|---|---|
# | **deredere** | openly warm, affectionate to everyone | *cheerful, energetic, friendly, loves, kind, smile* |
# | **kuudere** | calm, blunt, emotionally flat on the surface | *calm, cold, stoic, quiet, emotionless, rarely, distant* |
# | **tsundere** | hostile outside, soft underneath | *harsh, insult, denies, embarrassed, blush, stubborn* |
#
# That leads to four hypotheses which structure the whole notebook:
#
# **H1 - Text carries almost all the signal.** The label describes *behaviour*, and
# behaviour is what the bios describe. A portrait can only carry stylistic correlates
# (colour palette, expression, pose).
#
# **H2 - The signal is partly lexical and partly relational.** "She is cold" is a
# bag-of-words cue. "She *acts* cold *but* secretly worries about him" is the definition
# of tsundere, and a bag of words destroys it - the contrast lives in word order. So
# TF-IDF should score decently and then hit a hard ceiling, while a contextual encoder
# should be able to go past it.
#
# **H3 - Frozen sentence embeddings will underperform their reputation.** They compress a
# ~200-word bio into one vector optimised for *semantic similarity*, and two bios can be
# semantically near-identical ("a high-school girl who fights") while having opposite dere
# types. Fine-tuning should beat them clearly.
#
# **H4 - The image is weak but not redundant with the text.** If true, the best fusion is
# *late* (blend probabilities) rather than *early* (concatenate features), because a weak
# 512-d image vector concatenated onto a strong 1536-d text vector mostly gives an SVM
# more room to overfit.
#
# ### Rules I am working under
# * no external data,
# * pretrained models allowed,
# * **no generative LLM / VLM at prediction time.**
#
# Everything below uses *discriminative* encoders only (RoBERTa-family encoders, CLIP's
# image tower as a feature extractor, CNNs, TF-IDF, SVM, logistic regression). No text is
# generated anywhere in the pipeline.

# %%
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from data import LABELS, load_data, folds          # noqa: E402
from cv import oof_predict, score                  # noqa: E402

ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

# Heavy steps (CNN / CLIP / encoder feature extraction, fine-tuning) cache their output in
# artifacts/. Flip this to True to recompute from scratch - on a CPU-only box the full
# rebuild takes roughly two hours, dominated by the 5-fold fine-tune.
REBUILD_HEAVY = False

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"deredere": "#e8743b", "kuudere": "#3f8cd6", "tsundere": "#7d55c7"}

train, test = load_data()
y = train["y"].values
fold_id = folds(y)
print(f"train {train.shape}   test {test.shape}")
train.head(3)

# %% [markdown]
# ## 2. EDA
#
# ### 2.1 Labels, splits, and the things that would invalidate the CV

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
vc = train["label"].value_counts().loc[LABELS]
vc.plot.bar(ax=ax[0], color=[PALETTE[l] for l in LABELS], rot=0)
ax[0].set_title("Class distribution (train)")
ax[0].set_ylabel("count")
for i, v in enumerate(vc):
    ax[0].text(i, v + 3, f"{v}  ({v / len(train):.1%})", ha="center")

pd.crosstab(fold_id, train["label"])[LABELS].plot.bar(
    stacked=True, ax=ax[1], color=[PALETTE[l] for l in LABELS], rot=0)
ax[1].set_title("Stratified 5-fold split")
ax[1].set_xlabel("fold")
plt.tight_layout()
plt.show()

print("majority-class baseline :", f"{train['label'].value_counts(normalize=True).max():.4f}")
print("uniform-random baseline :", f"{1 / 3:.4f}")

# %%
# Integrity checks: anything non-zero here would make the CV estimate optimistic.
checks = {
    "duplicate character_id (train)": train["character_id"].duplicated().sum(),
    "duplicate bio text (train)": train["personality"].duplicated().sum(),
    "character_id shared train/test": len(set(train.character_id) & set(test.character_id)),
    "character_name shared train/test": len(set(train.character_name) & set(test.character_name)),
    "missing values (train)": int(train.isna().sum().sum()),
    "missing values (test)": int(test.isna().sum().sum()),
    "image files missing (train)": sum(not Path(p).exists() for p in train.img_path),
    "image files missing (test)": sum(not Path(p).exists() for p in test.img_path),
}
pd.Series(checks).to_frame("count")

# %% [markdown]
# Train and test are disjoint at the character level, so there is no identity leakage and
# a stratified `KFold` over characters is a fair proxy for the leaderboard.
#
# ### 2.2 The obvious shortcut, and why it is not available
#
# These bios are scraped from fandom wikis, where an editor will often name the archetype
# out loud ("*some classmates even consider her a kuudere*"). If those words survived, the
# task would collapse into a keyword lookup. They did not:

# %%
kw = ["tsundere", "kuudere", "kudere", "dandere", "deredere", "yandere", "tsun", "dere"]
leak = pd.DataFrame(
    {
        "train hits": [train.personality.str.contains(k, case=False).sum() for k in kw],
        "test hits": [test.personality.str.contains(k, case=False).sum() for k in kw],
    },
    index=kw,
)
leak["train label split"] = [
    train[train.personality.str.contains(k, case=False)].label.value_counts().to_dict()
    if train.personality.str.contains(k, case=False).any()
    else "-"
    for k in kw
]
leak

# %% [markdown]
# Every explicit archetype word has been scrubbed. The surviving hits on the substring
# `dere` are ordinary English words (*wan-**dere**-d*, *consi-**dere**-d*, ...) and their
# label split is essentially the class prior, so they carry nothing. **The task has to be
# solved from behaviour described in prose.**
#
# ### 2.3 Text length

# %%
train["n_words"] = train.personality.str.split().str.len()
test["n_words"] = test.personality.str.split().str.len()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for lab in LABELS:
    sns.kdeplot(train.loc[train.label == lab, "n_words"], ax=ax[0],
                label=lab, color=PALETTE[lab], fill=True, alpha=0.15)
ax[0].set_title("Bio length by class")
ax[0].set_xlabel("words")
ax[0].legend()
sns.histplot(train.n_words, ax=ax[1], bins=30, color="#888888", label="train", stat="density")
sns.histplot(test.n_words, ax=ax[1], bins=30, color="#e8743b", label="test",
             stat="density", alpha=0.5)
ax[1].set_title("train vs test length")
ax[1].legend()
plt.tight_layout()
plt.show()

print(train.groupby("label")["n_words"].agg(["mean", "median", "max"]).round(1))

# %% [markdown]
# Length is nearly identical across classes (mean 173-176 words) and across train/test, so
# it is not a usable feature - but the hard ceiling near ~240 words matters for modelling:
# the bios are **truncated by the organisers**, so a transformer needs ~290 tokens to see
# all of one (measured in section 4), and the *end* of a bio is not systematically less
# informative than the start.
#
# ### 2.4 Which words actually separate the classes?
#
# Weighted log-odds with an uninformative Dirichlet prior (Monroe et al., 2008), which is
# far more stable than raw frequency ratios on 700 short documents.

# %%
from sklearn.feature_extraction.text import CountVectorizer

cv_ = CountVectorizer(min_df=5, stop_words="english", strip_accents="unicode")
counts = cv_.fit_transform(train.personality)
vocab = np.array(cv_.get_feature_names_out())
total = np.asarray(counts.sum(0)).ravel()
prior = 500.0 * total / total.sum()

logodds = {}
for lab in LABELS:
    yi = (train.label == lab).values
    a = np.asarray(counts[yi].sum(0)).ravel() + prior
    b = np.asarray(counts[~yi].sum(0)).ravel() + prior
    delta = np.log(a / (a.sum() - a)) - np.log(b / (b.sum() - b))
    logodds[lab] = delta / np.sqrt(1 / a + 1 / b)      # z-score

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True)
for ax_, lab in zip(axes, LABELS):
    z = logodds[lab]
    idx = np.argsort(z)[::-1][:15][::-1]
    ax_.barh(vocab[idx], z[idx], color=PALETTE[lab])
    ax_.set_title(f"{lab}\nmost over-represented words")
plt.tight_layout()
plt.show()

# %% [markdown]
# This is the most reassuring plot in the notebook: **the signal is real and it is
# semantic, not artefactual.** `kuudere` is built on *calm / cold / emotions / stoic /
# rarely*, `tsundere` on *annoyed / insults / embarrassed / anger*, `deredere` on *cheerful
# / friendly / loves / kind*. These are exactly the fingerprints predicted in H1, and they
# are what a lexical model will latch onto.
#
# Two secondary observations:
# * `kuudere` skews male and `deredere` female in these bios (pronoun table below). A model
#   can exploit that, which is a fairness caveat I return to in the error analysis.
# * The tsundere vocabulary is *contrastive* (`but`, `denies`, `actually`) - a hint that
#   word order matters, i.e. H2.

# %%
pron = pd.DataFrame({w: train.personality.str.lower().str.count(rf"\b{w}\b")
                     for w in ["she", "her", "he", "his"]})
pron["label"] = train.label.values
(pron.groupby("label").mean().round(2)
 .assign(**{"female/male ratio": lambda d: ((d.she + d.her) / (d.he + d.his)).round(2)}))

# %% [markdown]
# ### 2.5 The images

# %%
from PIL import Image
from image_features import load_rgb

meta = []
for p, lab in zip(train.img_path, train.label):
    with Image.open(p) as im:
        meta.append((im.size[0], im.size[1], im.mode, Path(p).suffix, lab))
meta = pd.DataFrame(meta, columns=["w", "h", "mode", "ext", "label"])
meta["aspect"] = meta.w / meta.h

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
sns.histplot(meta.aspect, bins=40, ax=ax[0], color="#3f8cd6")
ax[0].set_title("aspect ratio (w/h)")
meta["mode"].value_counts().plot.bar(ax=ax[1], rot=0, color="#7d55c7")
ax[1].set_title("colour mode")
meta["ext"].value_counts().plot.bar(ax=ax[2], rot=0, color="#e8743b")
ax[2].set_title("file type")
plt.tight_layout()
plt.show()
print(meta[["w", "h"]].describe().round(0).loc[["min", "50%", "max"]])

# %%
fig, axes = plt.subplots(3, 6, figsize=(13, 7.5))
for r, lab in enumerate(LABELS):
    sub = train[train.label == lab].sample(6, random_state=0)
    for c, (_, row) in enumerate(sub.iterrows()):
        axes[r, c].imshow(load_rgb(row.img_path))
        axes[r, c].axis("off")
    axes[r, 0].set_title(lab, loc="left", color=PALETTE[lab], fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# The portraits are cutouts on **transparent backgrounds** (mostly RGBA WEBP) at wildly
# different aspect ratios - full-body shots next to head-and-shoulders crops. Two
# consequences for preprocessing:
#
# 1. **Alpha has to be composited onto a fixed background before resizing.** If it is
#    dropped naively, PIL leaves whatever happens to sit in the RGB channels of fully
#    transparent pixels, and the "background" becomes a per-image random pattern that a CNN
#    will happily fit.
# 2. Eyeballing the grid, there is no human-visible separation between the classes.
#    Whatever the image contributes will be subtle (palette, expression, posture) - which is
#    H4, and is why the image pipeline ends up with a small but non-zero role.
