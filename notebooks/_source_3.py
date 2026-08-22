# %% [markdown]
# ### 5.3 Fine-tuning the encoder end-to-end
#
# The frozen encoders above never got to *change* their representation for this task. Here
# `distilroberta-base` is fine-tuned end-to-end with a classification head, once per fold,
# on the same split.
#
# Choices, and why:
#
# | choice | value | reason |
# |---|---|---|
# | backbone | `distilroberta-base` (6 layers, 82M) | everything runs CPU-only; a 6-layer encoder is the largest model that fits ~80 min for a full 5-fold CV |
# | `max_len` | 288 tokens | measured below - covers 97% of bios intact; the organisers already truncated them, so cutting further would drop real evidence |
# | padding | dynamic per batch | mean length is 216 vs a 288 cap, so this removes ~25% of the compute for identical results |
# | epochs / lr | 4 / 3e-5 one-cycle | 707 rows x 4 epochs is where the loss flattens without the fold scores falling apart |
# | batch | 16 | largest that keeps CPU throughput per sample sensible |
#
# The full loop lives in `src/finetune.py`; the cell below only reports its cached output.

# %%
from transformers import AutoTokenizer

tok_ = AutoTokenizer.from_pretrained("distilroberta-base")
tok_len = np.array([len(tok_(t)["input_ids"])
                    for t in pd.concat([train.personality, test.personality])])
print(f"token length: median {np.median(tok_len):.0f}  p95 {np.percentile(tok_len, 95):.0f}  "
      f"max {tok_len.max()}")
for cap in [128, 192, 256, 288, 320]:
    print(f"  max_len={cap:3d} keeps {(tok_len <= cap).mean():6.1%} of bios whole")

# %%
if REBUILD_HEAVY:
    from finetune import run
    run("distilroberta-base", "ft_distilroberta", epochs=4, lr=3e-5, bs=16, max_len=288)

oof_ft = np.load(ART / "oof_ft_distilroberta.npy")
per_fold = pd.DataFrame(
    [{"fold": k, **score(y[fold_id == k], oof_ft[fold_id == k])}
     for k in range(fold_id.max() + 1)]).round(4)
print(per_fold.to_string(index=False))
print("\npooled OOF:", {k: round(v, 4) for k, v in score(y, oof_ft).items()})

# %% [markdown]
# **This is the single biggest jump in the notebook.** Fine-tuning beats the best frozen
# encoder by a wide margin, and beats TF-IDF by more still - confirming H2 and H3 together.
# The frozen encoder had to answer "which bios are *similar* to this one"; the fine-tuned
# encoder gets to answer "which parts of this bio predict *this* label", and it rearranges
# its own representation to do so. On 707 examples that is enough because the backbone is
# only adapting an existing English representation, not learning language from scratch.
#
# The fold-to-fold spread is wide, so it is worth checking whether that is training
# instability or fold difficulty. Comparing per-fold accuracy across *all* pipelines settles
# it - the cell below is generated after the components are built in section 6.

# %% [markdown]
# ## 6. Multimodal fusion
#
# Five pipelines now produce OOF probabilities on the identical split. `src/components.py`
# rebuilds the four frozen-feature ones; the fine-tuned one is loaded from cache.

# %%
from components import get as get_component

COMPONENTS = ["tfidf_svc", "cnn_lr", "emb_svc", "clip_lr", "emb_clip_svc"]
oof, tst = {}, {}
for name in COMPONENTS:
    oof[name], tst[name] = get_component(name, train, test, y, fold_id, refresh=REBUILD_HEAVY)
oof["ft_distilroberta"] = np.load(ART / "oof_ft_distilroberta.npy")
tst["ft_distilroberta"] = np.load(ART / "test_ft_distilroberta.npy")

per_fold_all = pd.DataFrame(
    {n: [score(y[fold_id == k], oof[n][fold_id == k])["acc"] for k in range(fold_id.max() + 1)]
     for n in ["tfidf_svc", "emb_svc", "ft_distilroberta", "clip_lr", "cnn_lr"]},
    index=[f"fold{k}" for k in range(fold_id.max() + 1)]).round(3)
per_fold_all["fold mean"] = per_fold_all.mean(1).round(3)
print(per_fold_all.to_string())

MODALITY = {
    "tfidf_svc": ("text", "no transformer", "TF-IDF word+char -> LinearSVC"),
    "cnn_lr": ("image", "no transformer", "ConvNeXt-Tiny (ImageNet) -> LogReg"),
    "emb_svc": ("text", "transformer (frozen)", "bge + e5 embeddings -> SVC-RBF"),
    "clip_lr": ("image", "transformer (frozen)", "CLIP ViT-B/32 -> LogReg"),
    "emb_clip_svc": ("text+image", "transformer (frozen)", "early fusion: bge+e5+CLIP -> SVC-RBF"),
    "ft_distilroberta": ("text", "transformer (fine-tuned)", "distilroberta-base fine-tuned"),
}
# %% [markdown]
# **Fold 2 is simply the hard fold.** Every pipeline - lexical, frozen-embedding, CLIP,
# fine-tuned - drops on it together, and the fine-tune's dip there tracks the others rather
# than standing out. So the spread is fold difficulty, not an unstable training run, and the
# right response is to read pooled OOF numbers rather than any single fold. With ~141
# validation rows per fold, one standard error is about 3.7 accuracy points.

# %%
summary = pd.DataFrame([
    {"pipeline": n, "modality": MODALITY[n][0], "family": MODALITY[n][1],
     "detail": MODALITY[n][2], **score(y, oof[n])}
    for n in oof]).sort_values("acc", ascending=False).round(4)
summary

# %% [markdown]
# ### 6.1 Early fusion does not work here
#
# `emb_clip_svc` concatenates the 1536-d text embedding with the 512-d CLIP image
# embedding and fits one SVC on the result. Compare it against text-only `emb_svc`:

# %%
pd.DataFrame([
    {"fusion": "text only (bge+e5)", **score(y, oof["emb_svc"])},
    {"fusion": "early: concat text + CLIP image", **score(y, oof["emb_clip_svc"])},
]).round(4)

# %% [markdown]
# Concatenation *loses* accuracy. With 707 rows, adding 512 weakly-informative dimensions
# gives the kernel more room to fit noise, and there is no mechanism forcing it to weight
# the image block down. This is H4 confirmed: the fusion has to happen at the decision
# level, where each modality's influence is one explicit scalar.
#
# ### 6.2 Late fusion - are the pipelines actually complementary?
#
# Before blending, check that the components disagree in a *useful* way. Two models that
# are both 65% accurate but always wrong on the same rows cannot help each other.

# %%
from blend import grid_weights, load, nested_weight_eval, weighted

corr = pd.DataFrame(
    {a: {b: np.mean(oof[a].argmax(1) == oof[b].argmax(1)) for b in oof} for a in oof})
correct = pd.DataFrame({n: (oof[n].argmax(1) == y) for n in oof})

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
sns.heatmap(corr.round(2), annot=True, cmap="Blues", vmin=0.3, vmax=1, ax=ax[0], cbar=False)
ax[0].set_title("prediction agreement between pipelines")
sns.heatmap(correct.corr().round(2), annot=True, cmap="RdBu_r", vmin=-1, vmax=1,
            ax=ax[1], cbar=False)
ax[1].set_title("correlation of *correctness* (error diversity)")
plt.tight_layout()
plt.show()

oracle = correct[["ft_distilroberta", "emb_svc", "tfidf_svc", "clip_lr"]].any(axis=1).mean()
print(f"oracle (at least one of the 4 chosen components is right): {oracle:.4f}")

# %% [markdown]
# The image pipelines have the *lowest* correctness-correlation with the text pipelines —
# they are weak, but they are weak in a different direction, which is what a blend could in
# principle exploit. The oracle shows how much headroom exists if the weights are right.
#
# ### 6.3 Weighted geometric blend, and the optimism problem
#
# Probabilities are blended in log space (a weighted geometric mean), which behaves better
# than an arithmetic mean when one component is confidently right and another is diffusely
# unsure. Weights come from a coarse simplex grid search on the OOF matrix.
#
# Searching weights on the same OOF rows the blend is then scored on **inflates the score**.
# So every blend below is reported twice: once with weights fitted on all of the OOF
# (optimistic), and once with the weight search re-run inside each fold, so the weights
# applied to fold *k* never saw fold *k* (honest). Only the honest column is used to choose.

# %%
ALL_C = ["ft_distilroberta", "emb_svc", "tfidf_svc", "clip_lr", "cnn_lr"]
best_acc_all, best_w_all = grid_weights(ALL_C, oof, y, step=0.1)
honest_all, _ = nested_weight_eval(ALL_C, oof, y, fold_id, step=0.1)
print("all five components")
print("  weights (fit on all OOF):", {n: round(float(w), 2) for n, w in zip(ALL_C, best_w_all)})
print(f"  optimistic {best_acc_all:.4f}   honest {honest_all['acc']:.4f}")

# %% [markdown]
# ### 6.4 Which components actually belong in the blend?
#
# Rather than assume all five help, every subset containing the fine-tuned encoder is scored
# with the honest procedure (also available standalone as `src/exp_blend_subsets.py`).

# %%
import itertools

rows = []
for r in range(1, len(ALL_C) + 1):
    for sub in itertools.combinations(ALL_C, r):
        if "ft_distilroberta" not in sub:
            continue
        opt, _ = grid_weights(list(sub), oof, y, 0.1)
        hon, _ = nested_weight_eval(list(sub), oof, y, fold_id, 0.1)
        rows.append({
            "components": " + ".join(s.replace("_distilroberta", "") for s in sub),
            "n": r,
            "has image": any(s in ("clip_lr", "cnn_lr") for s in sub),
            "optimistic": opt,
            "honest acc": hon["acc"],
            "honest macroF1": hon["macro_f1"],
        })
subsets = pd.DataFrame(rows).sort_values("honest acc", ascending=False).round(4)
subsets.head(8)

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for flag, colour, lbl in [(False, "#3f8cd6", "text only"),
                          (True, "#e8743b", "includes an image pipeline")]:
    d = subsets[subsets["has image"] == flag]
    ax.scatter(d["optimistic"], d["honest acc"], c=colour, label=lbl, s=48, alpha=0.85)
lims = [subsets[["optimistic", "honest acc"]].min().min() - 0.005,
        subsets[["optimistic", "honest acc"]].max().max() + 0.005]
ax.plot(lims, lims, ls="--", c="grey", lw=1)
ax.set_xlabel("optimistic (weights fit on all OOF)")
ax.set_ylabel("honest (weights fit per fold)")
ax.set_title("Every blend subset: how much of the gain survives?")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **This plot overturns hypothesis H4.** I expected the image pipelines to be weak but
# complementary, so that late fusion would let them add a little. The honest column says
# otherwise:
#
# * every subset containing an image pipeline sits *below* the diagonal — its apparent gain
#   comes from fitting the weights on the rows being scored, and evaporates under per-fold
#   selection;
# * the best honest configuration is the **three text pipelines** and nothing else;
# * for that subset optimistic and honest are *identical*, because all five independent
#   per-fold searches chose the same weights. There is nothing left to over-fit.
#
# The error-diversity matrix in 6.2 was real — the image models do fail differently — but
# "different" is not the same as "useful". They are near chance often enough that the weight
# a blend would have to give them costs more than their independence is worth. This is the
# result I would have been most tempted to hide, and it is the one that most changes the
# final design.

# %%
BLEND = ["ft_distilroberta", "emb_svc", "tfidf_svc"]
best_acc, best_w = grid_weights(BLEND, oof, y, step=0.1)
honest, per_fold_w = nested_weight_eval(BLEND, oof, y, fold_id, step=0.1)
print("chosen blend:", {n: round(float(w), 2) for n, w in zip(BLEND, best_w)})
print(f"optimistic {best_acc:.4f}   honest {honest['acc']:.4f}  "
      f"macroF1 {honest['macro_f1']:.4f}")
print()
print("weights chosen inside each fold:")
for k, w in enumerate(per_fold_w):
    print(f"  fold {k}: {dict(zip(BLEND, np.round(w, 2)))}")

# %% [markdown]
# The weight distribution deserves a second look: **TF-IDF gets the largest share despite
# being the weakest of the three.** That is not a bug in the search. In a geometric blend the
# *shape* of a component's probabilities matters as much as its accuracy, and the calibrated
# linear SVM produces broad, well-spread distributions that damp the fine-tuned encoder's
# sharp — and occasionally confidently wrong — ones. The encoder supplies the accuracy;
# TF-IDF supplies the doubt.
#
# (One caveat stated plainly: the *component* probabilities are out-of-fold, but their
# hyper-parameters were chosen while looking at OOF scores, so even the honest figure
# carries some selection optimism. The leaderboard score is the real arbiter.)
