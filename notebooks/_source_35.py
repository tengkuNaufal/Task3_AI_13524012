# %% [markdown]
# ## 7. Architecture comparison
#
# Everything measured on the same 5-fold split, sorted by OOF accuracy. The blend row uses
# the honest per-fold weight selection from section 6.4.

# %%
rows = []
for n in list(oof):
    rows.append({"pipeline": n, "modality": MODALITY[n][0], "family": MODALITY[n][1],
                 "detail": MODALITY[n][2], **score(y, oof[n])})
rows.append({"pipeline": "BLEND (final)", "modality": "text",
             "family": "late fusion", "detail": " + ".join(BLEND), **honest})
comparison = (pd.DataFrame(rows).sort_values("acc", ascending=False)
              .reset_index(drop=True).round(4))
comparison["lift over majority"] = (comparison.acc - 0.3904).round(4)
comparison

# %%
fig, ax = plt.subplots(figsize=(9.5, 4.2))
c = comparison.sort_values("acc")
colors = {"no transformer": "#9aa0a6", "transformer (frozen)": "#3f8cd6",
          "transformer (fine-tuned)": "#7d55c7", "late fusion": "#e8743b"}
ax.barh(c.pipeline, c.acc, color=[colors[f] for f in c.family])
ax.axvline(0.3904, ls="--", c="#c0392b")
ax.set_xlim(0.3, 0.8)
ax.set_xlabel("OOF accuracy")
for i, v in enumerate(c.acc):
    ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in colors.values()]
ax.legend(handles + [plt.Line2D([0], [0], ls="--", c="#c0392b")],
          list(colors) + ["majority baseline"], loc="lower right", fontsize=8)
ax.set_title("Every pipeline, one split")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 7.1 Why each architecture lands where it does
#
# **TF-IDF + LinearSVC (no transformer, text).** Gets a long way on pure vocabulary, because
# the classes really do have distinct word fingerprints (section 2.4). It then stops, for a
# reason no amount of tuning fixes: a bag of words cannot represent *"acts harsh **but**
# secretly cares"*. It sees `harsh` and `cares` as two independent votes for two different
# classes and averages them into confusion — which is the definition of a tsundere bio.
# Cheap, transparent, and a genuinely strong floor.
#
# **ImageNet CNN (no transformer, image).** The weakest pipeline. The failure is the
# pretraining objective, not the convolution: ImageNet features answer "what object is
# this", and every image here is the same object — one anime character on a transparent
# background. The features that would help (expression, colour temperature, posture) were
# never made linearly decodable, and 707 examples is nowhere near enough to learn them from
# scratch.
#
# **Frozen sentence encoders (transformer, text).** Beat TF-IDF, but by less than their
# reputation suggests, and *only* with a non-linear head. A sentence embedding is optimised
# to answer "are these two texts about the same thing", so it preserves topic strongly and
# manner weakly. Two bios about a swordswoman at a magic academy land next to each other
# whether one is icy and the other bubbly. H3 confirmed.
#
# **CLIP ViT (transformer, image).** Same pixels as the CNN, ~7 points better, because it
# was pretrained on image–caption pairs and therefore has directions for adjectives like
# "smiling", "cold", "angry". The lesson is that *what the backbone was trained to predict*
# dominated *what the backbone is architecturally* — the transformer part is incidental here.
#
# **Fine-tuned DistilRoBERTa (transformer, text).** The clear winner among single models and
# the largest single effect in the notebook. Unlike the frozen encoder it can reshape its
# representation around *this* label, and unlike TF-IDF its self-attention can bind "acts
# cold" to "but blushes" across a clause boundary. 707 examples is enough only because it is
# adapting an existing model of English rather than learning one.
#
# **Early fusion (concatenate features).** Actively harmful (section 6.1) — 512 weak
# dimensions bolted onto 1536 strong ones give the kernel more room to overfit, with nothing
# forcing the image block to be down-weighted.
#
# **Late fusion (blend probabilities).** Best overall, but *only over the text pipelines*.
# Section 6.4 is the key result: once weights are selected honestly, adding either image
# pipeline makes the blend worse, not better.
#
# ### 7.2 What I got wrong
#
# Of the four hypotheses in section 1, three survived and one did not.
#
# | | prediction | outcome |
# |---|---|---|
# | **H1** | text carries almost all the signal | **confirmed** — best image pipeline 0.50 vs best text 0.68 |
# | **H2** | TF-IDF plateaus, a contextual model passes it | **confirmed** — TF-IDF pinned near 0.61 under every sweep; fine-tuning reached 0.68 |
# | **H3** | frozen embeddings underperform fine-tuning | **confirmed**, and by more than expected |
# | **H4** | the image is weak but complementary, so late fusion helps | **refuted** — the image is weak *and* redundant; every honest blend containing it scores lower |
#
# H4 is the one worth dwelling on, because the naive version of this analysis would have
# "confirmed" it. Blending all five components and reading the number off the same OOF rows
# used to fit the weights gives a comfortable-looking result. The per-fold weight search is
# what exposes it as an artefact. The general lesson: *any* hyper-parameter chosen on a
# validation set — including ensemble weights — has to be re-selected inside the evaluation
# loop before its gain can be believed.
#
# ### 7.3 Final architecture, and why
#
# ```
#   bio text ──┬─► DistilRoBERTa (fine-tuned, 4 ep, 288 tok) ─► p1 ┐
#              ├─► bge + e5 embeddings ─► SVC-RBF            ─► p2 ├─ weighted geometric ─► dere type
#              └─► TF-IDF word+char    ─► LinearSVC (cal.)   ─► p3 ┘        mean
#
#   portrait ──── built, measured, and left out of the blend (section 6.4);
#                 still loadable in predict.py for inspection
# ```
#
# Three reasons for this choice, in order of weight:
#
# 1. **It is the best configuration under honest selection**, and uniquely among the subsets
#    tested its honest and optimistic scores are *identical* — all five independent per-fold
#    searches picked the same weights. A gain that does not move when the selection procedure
#    is tightened is a real gain.
# 2. **The three components fail differently for structural reasons**, not by luck: one reads
#    word identity, one reads passage-level similarity, one reads contextual syntax. The
#    correctness-correlation matrix in 6.2 shows the pairwise correlations are well below 1,
#    and the blend converts that into roughly +1.4 points over the best single model.
# 3. **It is honest about the image.** Shipping a multimodal blend that scores worse than a
#    text-only one, purely because the task is framed as multimodal, would be optimising for
#    appearances. The image pipelines stay in the repository, fully evaluated, with the
#    measurement that says they do not earn a place in the decision.
#
# The costs I accepted: about 3x the inference cost of the single fine-tuned model, and a
# system that is harder to explain end-to-end than any one part. For a leaderboard with 302
# test rows that is free. For a latency-bound product I would ship the fine-tuned encoder
# alone — it gives up ~1.4 points for a third of the cost and a much simpler failure surface.
#
# **What would change this decision:** the image needs to reach roughly 0.60 on its own
# before late fusion could pay, which on this evidence means fine-tuning the vision backbone
# end-to-end rather than freezing it — not feasible on 707 images and a CPU, but the obvious
# first experiment given a GPU.
