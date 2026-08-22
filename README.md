# Task3_AI_13524012 — DereDetector

Multimodal classification of anime characters into three *dere* archetypes
(`deredere`, `kuudere`, `tsundere`) from a **personality description** and a
**portrait**, for the Kaggle competition *DereDetector* (Task #3, Seleksi
Laboratorium Intelegensi Buatan).

Everything in the prediction path is **discriminative** — RoBERTa-family encoders,
CLIP's image tower used as a feature extractor, CNNs, SVMs, logistic regression.
No generative LLM or VLM is used anywhere, and no external data is used.

---

## Results

All numbers are out-of-fold on one fixed stratified 5-fold split
(`SEED = 42`, generated once in `src/data.py` and shared by every pipeline).

| pipeline | modality | family | OOF accuracy | macro F1 |
|---|---|---|---|---|
| **final blend** (fine-tune + embeddings + TF-IDF) | text | late fusion | **0.6987** | **0.7008** |
| DistilRoBERTa fine-tuned | text | transformer (fine-tuned) | 0.6846 | 0.6868 |
| bge + e5 embeddings → SVC-RBF | text | transformer (frozen) | 0.6563 | 0.6560 |
| early fusion: bge + e5 + CLIP → SVC-RBF | text+image | transformer (frozen) | 0.6464 | 0.6484 |
| TF-IDF word+char → LinearSVC | text | no transformer | 0.6110 | 0.6118 |
| CLIP ViT-B/32 → LogReg | image | transformer (frozen) | 0.5035 | 0.5059 |
| ConvNeXt-Tiny (ImageNet) → LogReg | image | no transformer | 0.4314 | 0.4298 |

Baselines: majority class **0.3904**, uniform random **0.3333**.

The blend row is the *honest* figure — its weights are re-searched inside each fold, so
they never see the rows they are scored on. Blending all five pipelines instead scores
0.7044 with weights fitted on the full OOF but only **0.6860** under per-fold selection:
the image pipelines' apparent contribution does not survive honest evaluation, so the
final model is the three text pipelines. Section 6.4 of the notebook has the full subset
study; the image pipelines remain in the repository, measured and documented.

## Round 2: what was tried after the first leaderboard score, and rejected

Public leaderboard: **0.67663** (rank 16) for the three-way text blend, against a 0.6987
honest OOF estimate — a gap of about one standard error on 302 test rows.

Six further ideas were tested. **None survived honest evaluation, so `submission.csv` is
unchanged.** Recorded here because the negative results are the useful part:

| attempt | honest OOF | verdict |
|---|---|---|
| incumbent: fine-tune + embeddings + TF-IDF | **0.6987** | kept — optimistic = honest, identical weights in all 5 folds |
| finer weight grid (step 0.05) | 0.6902 | rejected — looks better optimistically (0.7001), worse honestly |
| prior correction (EM to the train prior) | 0.7001 | no change; the blend already matches the prior |
| hard class-count matching | 0.6761 | rejected |
| per-class bias / temperature search | 0.6874 | rejected |
| greedy forward selection over 9 components | 0.7016 | rejected — +0.29 pt is far inside noise, and the optimistic-honest gap widened from 0 to 1 pt |
| second fine-tuning seed, averaged | 0.6846 | rejected — seed 7 scored 0.6676 on its own and dragged the average down |
| second seed as a separate blend component | 0.6860 | rejected — the weight search assigned it **0.0** |

The pattern is consistent: every configuration that beat the incumbent on the optimistic
number lost to it on the honest one. The incumbent remains the only configuration whose
per-fold weight searches all agree, which is why it is still the shipped model.

What would plausibly help, given more than a CPU and a few hours: a stronger backbone
(`deberta-v3-base` or `roberta-base`) fine-tuned end to end. Fine-tuning was the single
largest effect measured, and it is the one lever that was left unexplored purely for lack
of compute.

## Repository layout

```
Task3_AI_13524012/
├── src/
│   ├── data.py              # loading + the single shared CV split
│   ├── cv.py                # out-of-fold evaluation helper
│   ├── text_clean.py        # text normalisation, name anonymisation
│   ├── text_embed.py        # frozen sentence-encoder embeddings (bge, e5, ...)
│   ├── image_features.py    # alpha compositing, CNN + CLIP image embeddings
│   ├── finetune.py          # 5-fold end-to-end fine-tuning of an encoder
│   ├── components.py        # every pipeline -> OOF + test probabilities
│   ├── blend.py             # weighted geometric blending + nested weight search
│   ├── fit_blend.py         # searches and persists the blend weights
│   ├── explain.py           # lexical weights, sentence occlusion, Grad-CAM, CLIP probe
│   ├── train_final.py       # refit everything on 100% of train -> models/
│   ├── predict.py           # inference CLI
│   ├── build_notebook.py    # assembles notebooks/dere.ipynb from notebooks/_source*.py
│   ├── build_docx.py        # generates the docs/ answer document skeleton
│   └── exp_*.py             # the sweeps quoted in the notebook
├── notebooks/
│   ├── dere.ipynb           # the notebook (generated, with outputs)
│   └── _source*.py          # its source, in `# %%` cell format
├── docs/
│   ├── Task3_AI_13524012.docx  # written answers, editable source
│   └── Task3_AI_13524012.pdf   # the same, exported for submission
├── realworld/               # the two real-world test cases from the brief
├── artifacts/               # cached features, OOF probabilities, blend weights
├── requirements.txt
└── submission.csv           # the Kaggle submission
```

## Setup

```bash
pip install -r requirements.txt
```

The two image folders (`train/`, `test/`, about 30 MB and 1009 portraits) are **not
tracked in git** — download them from the competition's data tab and unpack them next to
`train.csv` and `test.csv` before rebuilding anything. The CSVs themselves are tracked, so
the text-only pipelines run without them.

CPU-only is fine — that is what this was developed on. A full rebuild takes roughly
two hours, dominated by the 5-fold fine-tune.

## Reproducing

```bash
# 1. frozen features (CNN, CLIP, sentence encoders) -> artifacts/
python src/build_image_feats.py
python src/build_clip.py
python src/build_text_embeds.py bge e5base

# 2. 5-fold fine-tune -> artifacts/oof_ft_distilroberta.npy   (~80 min on CPU)
python src/finetune.py --model distilroberta-base --tag ft_distilroberta

# 3. component OOF probabilities, then the blend weights
python src/components.py
python src/fit_blend.py

# 4. refit every component on 100% of train and save -> models/
python src/train_final.py

# 5. rebuild + re-execute the notebook
python src/build_notebook.py
jupyter nbconvert --to notebook --execute notebooks/dere.ipynb --inplace
```

## Inference with the saved model

The trained model lives in `models/` (download link below). Once it is in place:

```bash
# whole Kaggle test set -> submission.csv
python src/predict.py --csv test.csv --image-dir test --out submission.csv

# a single person
python src/predict.py --text-file realworld/aldoy_en.txt --image realworld/aldoy.jpg
```

or from Python:

```python
from src.predict import DereDetector

det = DereDetector()
labels, proba = det.predict(["He rarely smiles and answers in single words."],
                            ["portrait.jpg"])          # image is optional
print(labels[0], proba[0])
```

`predict.py` drops any component whose input is missing and renormalises the
remaining blend weights, so a row with no usable portrait still gets a text-only
prediction rather than an error.

Two inference paths exist and they agree on **94.4%** of the test rows:

* `submission.csv` averages the five fold-models' test probabilities — the standard,
  slightly more robust choice, and what is submitted;
* `predict.py` uses the single set of components refit on 100% of the training data —
  the path a deployment would take.

Reproduce the comparison with
`python src/predict.py --csv test.csv --image-dir test --out artifacts/submission_from_saved_model.csv`.

## Saved model

**Google Drive:** _<add link — upload the `models/` folder>_

Contains:

| file | what it is |
|---|---|
| `ft_distilroberta_full/` | DistilRoBERTa fine-tuned on 100% of train (HF format) |
| `emb_svc.joblib` | SVC-RBF head over concatenated bge + e5 embeddings |
| `tfidf_svc.joblib` | calibrated LinearSVC over word + char TF-IDF |
| `clip_lr.joblib` | logistic regression over CLIP ViT-B/32 image embeddings |
| `cnn_lr.joblib` | logistic regression over ConvNeXt-Tiny image embeddings |
| `blend_weights.json` | the blend weights, searched on out-of-fold probabilities |

The frozen backbones (`bge-base-en-v1.5`, `e5-base-v2`, `CLIP ViT-B/32`,
`ConvNeXt-Tiny`) are public pretrained checkpoints and are downloaded on first use,
so they are not duplicated in the archive.

## Written answers (Skyfall / Vesper / Spectre)

`docs/Task3_AI_13524012.pdf` holds the three written sections of the brief — *Persepsi
terhadap Machine Learning* (Skyfall), *Machine Learning di Dunia Nyata* (Vesper), and
*Pengembangan Diri dan Tanggung Jawab* (Spectre). They are personal reflections written by
hand, as the brief requires; this repository covers the *Arsitektur dan Pipeline
Multimodal* section.

The editable source is `docs/Task3_AI_13524012.docx`, regenerated with:

```bash
python src/build_docx.py
```

It lays out the cover page, the three headings with their kode soal, and all 22
sub-questions, ready for the answers to be typed in and exported to PDF.

## Bonus

**Video presentation:** _<add YouTube link if the bonus is done>_
