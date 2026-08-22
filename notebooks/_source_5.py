# %% [markdown]
# ## 10. Real-world testing
#
# Two cases from outside the anime-wiki distribution the model was trained on. Both are
# run through exactly the shipped pipeline (`src/predict.py`) - the same weights, the same
# blend, no special-casing.

# %%
RW = ROOT / "realworld"

# refit the light components on 100% of train once, so each case is just a forward pass
tfidf_full = make_pipeline(tfidf_union(),
                           CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)
                           ).fit(train.personality.map(clean), y)
clip_full = make_pipeline(Normalizer(), StandardScaler(),
                          LogisticRegression(C=0.03, max_iter=3000)
                          ).fit(E("img_clip", "train"), y)


def explain_prediction(text, image_path, title):
    """Component-by-component read-out, so a wrong answer can be attributed."""
    parts = {}
    if HAVE_FINAL:
        parts["ft_distilroberta"] = ft_proba([text])[0]
    parts["tfidf_svc"] = tfidf_full.predict_proba([clean(text)])[0]

    w = {k: v for k, v in zip(BLEND, best_w) if k in parts and v > 0}
    z = sum(w[k] * np.log(np.clip(parts[k], 1e-9, 1)) for k in w) / sum(w.values())
    z = np.exp(z - z.max())
    blend = z / z.sum()

    df = pd.DataFrame(parts, index=LABELS).T.round(3)
    df.loc["BLEND"] = blend.round(3)
    # the image pipeline is reported for interest only - section 6.4 keeps it out of the blend
    if image_path is not None and Path(image_path).exists():
        from image_features import clip_embed
        df.loc["clip_lr (not in blend)"] = clip_full.predict_proba(
            clip_embed([str(image_path)]))[0].round(3)
    print(f"\n=== {title} ===")
    print(df.to_string())
    print(f"\n  -> {LABELS[int(blend.argmax())]}  (p={blend.max():.3f})")
    return blend


# %% [markdown]
# ### 10.1 Test case A - Aldoy
#
# His self-introduction is written in Indonesian, while every training bio is English
# third-person prose. That mismatch is itself the interesting part of the test, so I run
# **both** the original text and a hand-written English rendering of it. The translation was
# prepared offline for this demo - the shipped pipeline has no translation step and no
# generative component anywhere.

# %%
aldoy_id = (RW / "aldoy.txt").read_text(encoding="utf-8")
aldoy_en = (RW / "aldoy_en.txt").read_text(encoding="utf-8")
aldoy_img = RW / "aldoy.jpg"

fig, ax = plt.subplots(figsize=(3, 3))
ax.imshow(Image.open(aldoy_img))
ax.axis("off")
ax.set_title("Aldoy")
plt.show()

p_id = explain_prediction(aldoy_id, aldoy_img, "Aldoy - original Indonesian text")
p_en = explain_prediction(aldoy_en, aldoy_img, "Aldoy - English rendering")

# %%
if HAVE_FINAL:
    _ = show_occlusion(aldoy_en, "Which sentences drive the prediction for Aldoy (EN)")

# %% [markdown]
# **What the model said, and whether it is right.**
#
# Both versions land on `tsundere`, and the English rendering is more confident than the
# Indonesian original (0.56 vs 0.46). I think that call is defensible but shallow, and the
# component table shows exactly why.
#
# *The part it gets right.* The occlusion read-out puts most of the tsundere evidence on two
# sentences: the list of leadership positions, and *"He does not accept ugly nonsense
# though"* - a warm, open invitation immediately followed by a blunt boundary. That
# alternation between "come talk to me about anything" and a sharp put-down is a real
# tsundere surface pattern, and the model found it without being told. Every purely
# welcoming sentence (*"feel free to just chat"*, *"let us learn together"*) pushes the
# tsundere score *down*, which is the behaviour I would want.
#
# *Why it could easily be wrong.* Three distinct failure modes stack up here:
#
# 1. **Domain shift.** Every training bio is third-person encyclopaedic prose written *about*
#    a character by a fan-wiki editor. This is first-person self-promotion written *by* the
#    subject, with jokes, emoji-adjacent slang and irony. Self-description systematically
#    understates the traits a wiki would report, and irony inverts them - the model has no
#    training signal for either.
# 2. **Language.** The Indonesian original is scored by encoders trained on English. The
#    prediction changing by 10 points between the original and a hand-written translation is
#    the size of that effect, and it means the Indonesian number should not be trusted at all.
# 3. **The archetype does not exist here.** Dere types describe how a *fictional* character
#    expresses affection toward a specific person. A self-introduction to a lab selection
#    committee simply does not contain that information, so the model is pattern-matching
#    tone, not measuring an attribute. It will always return one of three labels with
#    apparent confidence, because nothing in the pipeline can output "not applicable".
#
# *The modality disagreement is the most interesting line in the table.* CLIP looks at the
# photo - a relaxed, smiling portrait - and votes `deredere` at 0.97, about as confidently as
# it ever votes. The text pipelines say `tsundere`. Section 6.4 is the reason the image is
# not in the blend, and this case shows what that decision costs and buys: the image
# component is picking up "this person is smiling", which is a fact about the photograph
# rather than about the personality, and on the training distribution that cue was not
# reliable enough to earn weight. A human reading both would probably side with the photo -
# which is a fair warning that the honest 0.70 accuracy is measured on anime bios, and does
# not transfer to this setting.

# %% [markdown]
# ### 10.2 Test case B - myself
#
# Drop a photo at `realworld/self.jpg` and a short self-description at
# `realworld/self.txt`, then re-run this cell.

# %%
self_txt, self_img = RW / "self.txt", RW / "self.jpg"
if self_txt.exists():
    my_text = self_txt.read_text(encoding="utf-8")
    if self_img.exists():
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(Image.open(self_img))
        ax.axis("off")
        ax.set_title("me")
        plt.show()
    p_self = explain_prediction(my_text, self_img if self_img.exists() else None,
                                "Self-description")
    if HAVE_FINAL:
        _ = show_occlusion(my_text, "Which sentences drive my own prediction")
else:
    print("realworld/self.txt not found - add your photo + description and re-run.")

# %% [markdown]
# ## 11. Submission
#
# The final blend, refitted per fold and averaged over folds for the test set.

# %%
test_blend = weighted([tst[n] for n in BLEND], best_w)
submission = pd.DataFrame({
    "character_id": test.character_id,
    "label": [LABELS[i] for i in test_blend.argmax(1)],
})
sub_path = ROOT / "submission.csv"
submission.to_csv(sub_path, index=False)

sample = pd.read_csv(ROOT / "sample_submission.csv", encoding="utf-8-sig")
assert list(submission.columns) == list(sample.columns)
assert len(submission) == len(sample)
assert set(submission.character_id) == set(sample.character_id)
print(f"wrote {sub_path}  ({len(submission)} rows)")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
(submission.label.value_counts(normalize=True).loc[LABELS]
 .plot.bar(ax=ax[0], color=[PALETTE[l] for l in LABELS], rot=0))
ax[0].set_title("predicted test distribution")
(train.label.value_counts(normalize=True).loc[LABELS]
 .plot.bar(ax=ax[1], color=[PALETTE[l] for l in LABELS], rot=0))
ax[1].set_title("train distribution")
plt.tight_layout()
plt.show()
submission.head()

# %% [markdown]
# The predicted test distribution tracks the training prior without collapsing onto the
# majority class, which is the sanity check that matters for a blended model.
