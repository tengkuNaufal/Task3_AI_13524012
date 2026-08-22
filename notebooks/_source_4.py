# %% [markdown]
# ## 8. Error analysis
#
# All of the following uses the OOF predictions of the final blend, so every row is
# scored by a model that never saw it during training.

# %%
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

final_oof = weighted([oof[n] for n in BLEND], best_w)
pred = final_oof.argmax(1)
print(classification_report(y, pred, target_names=LABELS, digits=3))

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=LABELS).plot(
    ax=ax[0], cmap="Blues", colorbar=False, values_format="d")
ax[0].set_title("final blend - counts")
ConfusionMatrixDisplay(confusion_matrix(y, pred, normalize="true"),
                       display_labels=LABELS).plot(ax=ax[1], cmap="Blues", colorbar=False)
ax[1].set_title("normalised by true class")
for a in ax:
    a.grid(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 8.1 Where the confusions concentrate

# %%
cm = confusion_matrix(y, pred, normalize="true")
pairs = [(LABELS[i], LABELS[j], cm[i, j]) for i in range(3) for j in range(3) if i != j]
pd.DataFrame(sorted(pairs, key=lambda t: -t[2]),
             columns=["true", "predicted as", "rate"]).round(3)

# %% [markdown]
# **Everything drifts toward `tsundere`.** It is the largest class (39%), and it is also the
# only one defined by a *contrast* rather than by a consistent manner - so any bio containing
# both warm and cold evidence looks tsundere-ish to the model. Two consequences visible in
# the table: `tsundere` has the highest recall (0.739) but the lowest precision (0.644), and
# the single biggest error mass is `kuudere` bios read as `tsundere`. That confusion is
# semantically the right mistake to make - a blunt, emotionally flat character and a
# hostile-but-soft one share most of their surface vocabulary, and only the presence of a
# hidden warm side separates them.
#
# ### 8.2 Confidence is informative - the model knows when it is guessing

# %%
conf = final_oof.max(1)
bins = pd.cut(conf, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01],
              labels=["<0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", ">0.8"])
acc_by_conf = pd.DataFrame({"correct": pred == y, "bin": bins}).groupby("bin", observed=True)
tbl = acc_by_conf.agg(n=("correct", "size"), accuracy=("correct", "mean")).round(3)

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
tbl["accuracy"].plot.bar(ax=ax[0], color="#3f8cd6", rot=0)
ax[0].axhline(1 / 3, ls="--", c="grey")
ax[0].set_title("accuracy by confidence bin")
ax[0].set_ylabel("accuracy")
for i, (n, a_) in enumerate(zip(tbl.n, tbl.accuracy)):
    ax[0].text(i, a_ + 0.02, f"n={n}", ha="center", fontsize=8)
sns.kdeplot(conf[pred == y], ax=ax[1], label="correct", fill=True, alpha=0.2, color="#2a9d5c")
sns.kdeplot(conf[pred != y], ax=ax[1], label="wrong", fill=True, alpha=0.2, color="#c0392b")
ax[1].set_title("confidence distribution")
ax[1].legend()
plt.tight_layout()
plt.show()
tbl

# %% [markdown]
# Accuracy rises monotonically with confidence, from 0.50 in the lowest bin to 0.92 above
# 0.8 - a well-behaved, usable confidence signal despite nothing being explicitly calibrated
# end to end. That matters for the product framing: a threshold at 0.6 keeps 44% of the rows
# and is right about 82% of the time on them, so a system that abstains below 0.6 and defers
# to a human is far more useful than its 0.70 headline suggests.
#
# ### 8.3 Is the error rate driven by bio length, or by gender?

# %%
err = pd.DataFrame({
    "correct": pred == y,
    "true": train.label.values,
    "n_words": train.n_words.values,
    "conf": conf,
})
err["length band"] = pd.qcut(err.n_words, 4)
err["is_female_bio"] = (
    train.personality.str.lower().str.count(r"\b(she|her)\b").values
    > train.personality.str.lower().str.count(r"\b(he|his)\b").values)

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
err.groupby("length band", observed=True)["correct"].mean().plot.bar(
    ax=ax[0], color="#7d55c7", rot=20)
ax[0].set_title("accuracy by bio length quartile")
ax[0].set_ylim(0, 1)
(err.groupby(["true", "is_female_bio"], observed=True)["correct"].mean()
    .unstack().plot.bar(ax=ax[1], rot=0))
ax[1].set_title("accuracy by class x bio-gender")
ax[1].legend(title="female-coded bio")
ax[1].set_ylim(0, 1)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 8.4 Reading the actual failures
#
# The ten most confidently wrong bios - the cases worth reading by hand, because a
# confidently wrong model is either learning a real spurious cue or facing a genuinely
# ambiguous label.

# %%
worst = (pd.DataFrame({
    "character": train.character_name.values,
    "true": train.label.values,
    "pred": [LABELS[i] for i in pred],
    "p(pred)": final_oof.max(1).round(3),
    "p(true)": final_oof[np.arange(len(y)), y].round(3),
    "bio": train.personality.str.slice(0, 180).values,
}).loc[pred != y].sort_values("p(pred)", ascending=False).head(10))

for _, r in worst.iterrows():
    print(f"[{r['true']} -> {r['pred']}  p={r['p(pred)']:.2f}]  {r['character']}")
    print(f"    {r['bio']}...\n")

# %% [markdown]
# ### 8.5 Does the ensemble fix what the individual models get wrong?

# %%
rows = []
for n in BLEND:
    ok = oof[n].argmax(1) == y
    rows.append({
        "pipeline": n,
        "own accuracy": ok.mean(),
        "blend rescues (it wrong, blend right)": ((~ok) & (pred == y)).mean(),
        "blend breaks (it right, blend wrong)": (ok & (pred != y)).mean(),
    })
pd.DataFrame(rows).round(4)

# %% [markdown]
# ## 9. Explainability
#
# Three complementary views: what the lexical model learned globally, what the fine-tuned
# encoder uses on a *specific* bio, and what the image models are actually looking at.
#
# ### 9.1 Global - the lexical model's weights
#
# The linear SVM over TF-IDF is fully transparent: its coefficients are the model.

# %%
from explain import top_lexical_features

lex = make_pipeline(tfidf_union(), LinearSVC(C=0.5)).fit(train.personality.map(clean), y)
vec, clf = lex[0], lex[-1]
tops = top_lexical_features(vec, clf, k=14)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
for ax_, lab in zip(axes, LABELS):
    feats = [(w, c) for w, c in tops[lab]["pro"] if " " not in w][:12][::-1]
    ax_.barh([w for w, _ in feats], [c for _, c in feats], color=PALETTE[lab])
    ax_.set_title(f"{lab}: strongest positive weights")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 9.2 Local - sentence-level occlusion on the fine-tuned encoder
#
# Leave-one-sentence-out: drop each sentence, re-run the model, and record how far the
# predicted class probability falls. It is model-agnostic and faithful to the model that
# actually ships, unlike attention weights (which are not explanations of the output).

# %%
from explain import sentence_occlusion

MODELS_DIR = ROOT / "models"
HAVE_FINAL = (MODELS_DIR / "ft_distilroberta_full").exists()

if HAVE_FINAL:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    _tok = AutoTokenizer.from_pretrained(MODELS_DIR / "ft_distilroberta_full")
    _mdl = AutoModelForSequenceClassification.from_pretrained(
        MODELS_DIR / "ft_distilroberta_full").eval()

    @torch.no_grad()
    def ft_proba(texts):
        enc = _tok(list(texts), padding=True, truncation=True, max_length=288,
                   return_tensors="pt")
        return torch.softmax(_mdl(**enc).logits, -1).numpy()
else:
    print("models/ft_distilroberta_full missing - run `python src/train_final.py` first")


def show_occlusion(text, title):
    sents, contrib, base, t = sentence_occlusion(ft_proba, text)
    print(f"{title}\n  predicted: {LABELS[t]}  "
          f"({dict(zip(LABELS, base.round(3)))})\n")
    order = np.argsort(-np.abs(contrib))
    for i in order:
        bar = ("+" if contrib[i] > 0 else "-") * int(round(abs(contrib[i]) * 60))
        print(f"  {contrib[i]:+.3f} {bar}")
        print(f"         {sents[i][:150]}")
    return sents, contrib


if HAVE_FINAL:
    # a test-set bio: the model has never seen this row
    row = test.iloc[7]
    show_occlusion(row.personality, f"TEST bio - {row.character_name}")

# %% [markdown]
# ### 9.3 What the image models look at
#
# **Grad-CAM on the CNN** shows *where* in the portrait the convolutional features come
# from. Note this is the ImageNet backbone with a linear head fitted on top, so it is
# explaining the weakest component - which is precisely why it is informative.

# %%
import torch
import torchvision.models as tvm
from torchvision.models import ConvNeXt_Tiny_Weights

from explain import gradcam
from image_features import load_rgb

weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
cam_model = tvm.convnext_tiny(weights=weights)
cam_model.classifier[2] = torch.nn.Linear(768, 3)
# Fit the 3-way head on the frozen features and transplant it into the backbone, so
# Grad-CAM explains a *dere* decision rather than an ImageNet one. The head used here
# skips the Normalizer of the scored pipeline: it is a per-sample positive rescale, so
# it leaves the class direction - all Grad-CAM depends on - unchanged.
head = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=3000))
head.fit(E("img_convnext_tiny", "train"), y)
W = head[-1].coef_ @ np.diag(1 / head[0].scale_)
with torch.no_grad():
    cam_model.classifier[2].weight.copy_(torch.tensor(W, dtype=torch.float32))
    cam_model.classifier[2].bias.copy_(torch.tensor(head[-1].intercept_, dtype=torch.float32))
cam_model.eval()
tf = weights.transforms()

fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
picks = train.groupby("label").head(2).iloc[[0, 1, 2, 3, 4, 5]]
for ax_, (_, r) in zip(axes.ravel(), picks.iterrows()):
    im = load_rgb(r.img_path)
    x = tf(im).unsqueeze(0)
    cam = gradcam(cam_model, x, cam_model.features[-1])
    ax_.imshow(im.resize((224, 224)))
    ax_.imshow(np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224))),
               cmap="jet", alpha=0.45)
    ax_.set_title(r.label, color=PALETTE[r.label], fontsize=10)
    ax_.axis("off")
for ax_ in axes.ravel()[len(picks):]:
    ax_.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# **CLIP prompt probe.** CLIP puts images and text in one space, so I can ask which of a
# set of hand-written descriptions each class's portraits sit closest to. This reads out
# what the strongest image component encodes - and it is still a similarity computation, so
# no generation is involved.

# %%
from explain import clip_prompt_probe

prompts = [
    "a smiling, cheerful anime character",
    "an anime character with a cold, expressionless face",
    "an angry or annoyed anime character",
    "a shy, blushing anime character",
    "an anime character in a dark colour palette",
    "an anime character in a bright, warm colour palette",
]
sample = train.groupby("label", group_keys=False).apply(lambda d: d.sample(30, random_state=0))
probe = clip_prompt_probe(sample.img_path.tolist(), prompts)
probe_df = (pd.DataFrame(probe, columns=[p[:42] for p in prompts])
            .assign(label=sample.label.values).groupby("label").mean())

fig, ax = plt.subplots(figsize=(9, 3.2))
sns.heatmap(probe_df.round(3), annot=True, cmap="Purples", ax=ax, cbar=False)
ax.set_title("mean CLIP image-text affinity per class (rows sum to 1)")
plt.tight_layout()
plt.show()
