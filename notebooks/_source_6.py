# %% [markdown]
# ## 12. Limitations and what I would do next
#
# **Where the estimate could still be optimistic.** Component hyper-parameters (`C`, kernel,
# n-gram ranges, `max_len`) were chosen while looking at OOF scores. The per-fold weight
# search in section 6.3 removes the *blend-level* optimism but not that selection
# optimism. With 707 rows the honest uncertainty on any single number here is roughly
# +/- 2 points, so the ranking of the top few rows is more trustworthy than their exact gaps.
#
# **A fairness caveat worth stating out loud.** The pronoun table in section 2.4 shows
# `kuudere` bios skew male and `deredere` bios skew female. The model has every incentive to
# use that, and the accuracy-by-gender plot in section 8.3 shows it does not treat the two
# groups equally. On an anime-character leaderboard that is harmless; in the "predict a
# person's archetype" framing of section 10 it is not, because the system would be reading
# gender as evidence about personality. Any real deployment should be tested for that
# explicitly, and probably have the pronouns neutralised at input.
#
# **The label itself is fuzzy.** Dere types are fan taxonomy, not ground truth. A character
# can be tsundere toward one person and deredere toward everyone else, and section 8.4 shows
# several confident errors that are really annotation disagreements. The irreducible error
# here is well above zero, which is the most likely explanation for the ceiling around 0.7.
#
# **What I would try with more compute:**
# 1. **A bigger backbone.** Everything here is CPU-bound; `deberta-v3-base` or
#    `roberta-large` fine-tuned would very likely add several points, since the jump from
#    frozen to fine-tuned was the largest single effect measured.
# 2. **Multi-seed averaging of the fine-tune.** Fold-to-fold spread suggests seed variance
#    is a real part of the error; averaging 3-5 seeds is a cheap, reliable gain.
# 3. **Joint multimodal fine-tuning** (cross-attention between CLIP patch tokens and text
#    tokens) rather than late fusion. Justified only if the image were stronger than 0.50 -
#    on this evidence, late fusion is the right cost/benefit call.
# 4. **Sentence-level modelling.** The occlusion analysis shows one or two sentences usually
#    carry the label; an attention-pooled sentence encoder could focus on them instead of
#    averaging a 200-word bio.
#
# ## 13. Reproducing this
#
# ```bash
# pip install -r requirements.txt
#
# # 1. frozen features (CNN, CLIP, sentence encoders) -> artifacts/
# python src/build_image_feats.py
# python src/build_clip.py
# python src/build_text_embeds.py bge e5base
#
# # 2. 5-fold fine-tune -> artifacts/oof_ft_distilroberta.npy (~80 min on CPU)
# python src/finetune.py --model distilroberta-base --tag ft_distilroberta
#
# # 3. component OOF probabilities + blend weights
# python src/components.py
# python src/fit_blend.py
#
# # 4. fit every component on 100% of train and save -> models/
# python src/train_final.py
#
# # 5. predictions
# python src/predict.py --csv test.csv --image-dir test --out submission.csv
# python src/predict.py --text-file realworld/aldoy_en.txt --image realworld/aldoy.jpg
#
# # 6. rebuild and re-execute this notebook
# python src/build_notebook.py
# jupyter nbconvert --to notebook --execute notebooks/dere.ipynb --inplace
# ```
#
# Every split is seeded (`SEED = 42` in `src/data.py`) and shared by all pipelines, so the
# numbers above are reproducible end to end.
