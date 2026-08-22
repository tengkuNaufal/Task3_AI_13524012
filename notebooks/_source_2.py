# %% [markdown]
# ## 3. Preprocessing and feature engineering
#
# ### 3.1 Evaluation protocol - fixed first, before any modelling
#
# 707 training rows is small enough that a single hold-out split would have a standard
# error of roughly +/- 3.5 accuracy points, which is larger than most of the differences I
# am about to measure. So **every** pipeline in this notebook is evaluated the same way:
#
# * stratified 5-fold, `shuffle=True`, `random_state=42`, **generated once** in
#   `src/data.py` and reused everywhere;
# * each pipeline emits out-of-fold (OOF) probabilities for all 707 training rows plus
#   test probabilities averaged over the 5 fold-models;
# * that makes any two pipelines comparable row-by-row, and makes them stackable later
#   without re-plumbing anything.
#
# ### 3.2 Text
#
# Deliberately light. Whitespace normalisation only, and *no* stopword removal or
# stemming: `but`, `however`, `rarely`, `not` are function words and they are precisely the
# ones that mark the tsundere contrast.
#
# One preprocessing idea was worth testing rather than assuming - **character-name
# anonymisation**. The character's own name appears in 91% of the bios, and a linear model
# could memorise individual characters instead of learning behaviour:

# %%
from text_clean import clean, strip_own_name

ex = train.iloc[1]
print("RAW :", ex.personality[:220], "...\n")
print("ANON:", strip_own_name(ex.personality, ex.character_name)[:220], "...")

# %%
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC


def tfidf_union():
    """Word n-grams catch the vocabulary, char n-grams catch morphology
    (`cheerful`/`cheerfully`/`cheerfulness`) and survive the odd typo."""
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        strip_accents="unicode"),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, strip_accents="unicode"),
    )


anon = train.apply(lambda r: clean(strip_own_name(r.personality, r.character_name)), axis=1)
rows = []
for tag, X in [("raw text", train.personality.map(clean)), ("names removed", anon)]:
    mk = lambda: make_pipeline(tfidf_union(), CalibratedClassifierCV(LinearSVC(C=0.5), cv=3))
    oof_, _ = oof_predict(mk, X, y, fold_id)
    rows.append({"variant": tag, **score(y, oof_)})
pd.DataFrame(rows).round(4)

# %% [markdown]
# Anonymisation changes accuracy by less than half a point - within noise. That is a
# *useful negative result*: since train and test share no character names (section 2.1),
# names cannot leak, and the model is evidently not leaning on them. I keep the raw text,
# which is marginally better and one moving part fewer.
#
# ### 3.3 Images
#
# The one genuinely necessary step, as diagnosed in section 2.5 - flatten alpha onto white
# **before** the backbone's own resize/normalise transform:
#
# ```python
# def load_rgb(path, bg=(255, 255, 255)):
#     im = Image.open(path)
#     if im.mode in ("RGBA", "LA", "P"):
#         im = im.convert("RGBA")
#         canvas = Image.new("RGB", im.size, bg)
#         canvas.paste(im, mask=im.split()[-1])   # alpha as the paste mask
#         im = canvas
#     return im.convert("RGB")
# ```
#
# No augmentation is used, because no image model here is trained end-to-end - every image
# pipeline is a frozen backbone plus a linear head, so augmentation would only blur the
# frozen features.

# %% [markdown]
# ## 4. Pipeline A - no transformer anywhere
#
# Constraint: not a single attention layer, in either modality.
#
# * **Text**: TF-IDF (word 1-2 grams + character 3-5 grams) -> linear SVM, probability
#   calibrated so the output can be blended later.
# * **Image**: ConvNeXt-Tiny / ResNet-50 pretrained on ImageNet, global-pooled features ->
#   logistic regression. ConvNeXt is a pure convolutional network - it borrows design
#   *choices* from transformers but contains no attention.
#
# ### 4.1 Text side - how far does a bag of words go?

# %%
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB

word = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                               strip_accents="unicode")
char = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                               sublinear_tf=True, strip_accents="unicode")

classic = {
    "word TF-IDF + LogReg": lambda: make_pipeline(word(), LogisticRegression(C=4, max_iter=3000)),
    "char TF-IDF + LogReg": lambda: make_pipeline(char(), LogisticRegression(C=4, max_iter=3000)),
    "word+char + LogReg": lambda: make_pipeline(tfidf_union(), LogisticRegression(C=4, max_iter=3000)),
    "word+char + LinearSVC": lambda: make_pipeline(tfidf_union(),
                                                   CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)),
    "word TF-IDF + ComplementNB": lambda: make_pipeline(word(), ComplementNB(alpha=0.3)),
    "word TF-IDF + SVD + RandomForest": lambda: make_pipeline(
        word(), TruncatedSVD(200, random_state=42),
        RandomForestClassifier(600, random_state=42, n_jobs=-1)),
}

txt = train.personality.map(clean)
rows = []
for name, mk in classic.items():
    oof_, _ = oof_predict(mk, txt, y, fold_id)
    rows.append({"model": name, **score(y, oof_)})
classic_res = pd.DataFrame(rows).sort_values("acc", ascending=False).round(4)
classic_res

# %% [markdown]
# Two things to read off this table.
#
# **The linear models all land in a narrow band around 0.55-0.61.** A hyper-parameter sweep
# over `C`, n-gram ranges and `min_df` (`src/exp_text_tune.py`) moved this by less than one
# point in either direction - the band is a property of the representation, not of the
# tuning. This is the TF-IDF ceiling that H2 predicted.
#
# **The tree ensemble collapses to near-majority.** That is not a bug: 700 documents x 200
# SVD components is a regime where axis-aligned splits have almost no chance of finding the
# diffuse, additive evidence that separates these classes, while a linear margin over
# thousands of sparse features handles it naturally. Text of this shape is linear-model
# territory, and it is worth showing the failure rather than quietly dropping it.
#
# ### 4.2 Image side - ImageNet CNN features

# %%
from sklearn.preprocessing import Normalizer, StandardScaler

if REBUILD_HEAVY:
    from image_features import cached, cnn_embed
    for arch in ["resnet50", "convnext_tiny"]:
        for split, df in [("train", train), ("test", test)]:
            cached(f"img_{arch}_{split}", cnn_embed, df.img_path.tolist(), arch=arch)

E = lambda n, s: np.load(ART / f"{n}_{s}.npy")

rows = []
for arch in ["resnet50", "convnext_tiny"]:
    X = E(f"img_{arch}", "train")
    for C in [0.003, 0.01, 0.05]:
        mk = lambda C=C: make_pipeline(Normalizer(), StandardScaler(),
                                       LogisticRegression(C=C, max_iter=3000))
        oof_, _ = oof_predict(mk, X, y, fold_id)
        rows.append({"backbone": arch, "dim": X.shape[1], "C": C, **score(y, oof_)})
pd.DataFrame(rows).sort_values("acc", ascending=False).round(4)

# %% [markdown]
# ConvNeXt-Tiny tops out around **0.43** against a 0.39 majority baseline. It is above
# chance - so the portraits are not pure noise - but only barely.
#
# The reason is a **domain gap**: ImageNet features encode object identity ("this is a
# person, wearing clothes, outdoors"), and every image here is the same object. What
# separates a kuudere portrait from a deredere one is expression and colour grading, which
# ImageNet training had no reason to make linearly decodable. Section 5.2 tests whether a
# backbone trained on image-*text* pairs does better on exactly the same pixels.

# %% [markdown]
# ## 5. Pipeline B - transformer architectures
#
# Three variants of increasing commitment, so the comparison isolates *what kind* of
# transformer use pays off, not just "transformer vs not".

# %% [markdown]
# ### 5.1 Frozen sentence encoders + a non-linear head
#
# `BAAI/bge-base-en-v1.5` and `intfloat/e5-base-v2`: pretrained BERT-family encoders, each
# bio pooled into one L2-normalised vector, backbone never updated.

# %%
if REBUILD_HEAVY:
    from text_embed import embed
    for key in ["minilm", "mpnet", "bge", "e5base"]:
        for split, df in [("train", train), ("test", test)]:
            f = ART / f"txt_{key}_{split}.npy"
            if not f.exists():
                np.save(f, embed(df.personality.tolist(), key))

from sklearn.svm import SVC

rows = []
for key, nice in [("minilm", "all-MiniLM-L6-v2"), ("mpnet", "all-mpnet-base-v2"),
                  ("bge", "bge-base-en-v1.5"), ("e5base", "e5-base-v2")]:
    X = E(f"txt_{key}", "train")
    for head, mk in [
        ("LogReg (linear)", lambda: make_pipeline(StandardScaler(),
                                                  LogisticRegression(C=1, max_iter=4000))),
        ("SVC-RBF (non-linear)", lambda: make_pipeline(StandardScaler(),
                                                       SVC(C=3, probability=True, random_state=0))),
    ]:
        oof_, _ = oof_predict(mk, X, y, fold_id)
        rows.append({"encoder": nice, "head": head, **score(y, oof_)})
frozen_res = pd.DataFrame(rows).round(4)
frozen_res.pivot(index="encoder", columns="head", values="acc")

# %% [markdown]
# Two clear effects.
#
# **The head matters as much as the encoder.** Going from a linear head to an RBF kernel is
# worth ~6 accuracy points on `bge`/`e5`. Dere type is not a linear direction in
# similarity space: "warm" and "cold" bios sit in different *regions*, not on opposite ends
# of one axis, and only a kernel can carve that.
#
# **The retrieval-trained encoders (`bge`, `e5`) beat the similarity-trained ones
# (`MiniLM`, `mpnet`) by a wide margin.** MiniLM and mpnet are distilled on short
# sentence-pair objectives; averaged over a 200-word bio their vector is dominated by topic
# ("magic high school", "pirate crew") rather than by manner. `bge`/`e5` were trained to
# keep long passages discriminative, which is what this task needs.
#
# The two good encoders make *different* mistakes, so concatenating them helps:

# %%
Xc = np.hstack([E("txt_bge", "train"), E("txt_e5base", "train")])
mk = lambda: make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=0))
oof_, _ = oof_predict(mk, Xc, y, fold_id)
print("bge + e5 concatenated ->", {k: round(v, 4) for k, v in score(y, oof_).items()})

# %% [markdown]
# ### 5.2 CLIP ViT as an image encoder
#
# Same pixels as section 4.2, different pretraining. CLIP's image tower is used purely as a
# **feature extractor** - `get_image_features` - so nothing is generated and the
# no-generative-VLM rule holds.

# %%
if REBUILD_HEAVY:
    from image_features import cached, clip_embed
    for split, df in [("train", train), ("test", test)]:
        cached(f"img_clip_{split}", clip_embed, df.img_path.tolist())

rows = []
for arch, nice in [("convnext_tiny", "ConvNeXt-Tiny (CNN, ImageNet)"),
                   ("resnet50", "ResNet-50 (CNN, ImageNet)"),
                   ("clip", "CLIP ViT-B/32 (transformer, image-text)")]:
    X = E(f"img_{arch}", "train")
    best = max(
        (score(y, oof_predict(lambda C=C: make_pipeline(Normalizer(), StandardScaler(),
                                                        LogisticRegression(C=C, max_iter=3000)),
                              X, y, fold_id)[0]) for C in [0.003, 0.01, 0.03, 0.1]),
        key=lambda s: s["acc"])
    rows.append({"image backbone": nice, "dim": X.shape[1], **best})
img_res = pd.DataFrame(rows).round(4)
img_res

# %% [markdown]
# **CLIP is worth roughly +7 accuracy points over the ImageNet CNNs on identical pixels.**
# This is the cleanest architectural result in the notebook, and the reason is the
# pretraining objective rather than attention itself: CLIP was trained to align images with
# *free-form captions*, so its visual space has axes for exactly the adjectives this task
# needs - "smiling", "serious", "angry", "cute", "cool" - whereas ImageNet's 1000 object
# classes never required them.
#
# It is still only ~0.50. The portrait genuinely does not determine the archetype.
