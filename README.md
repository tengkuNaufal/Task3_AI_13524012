# Task3_AI_13524012 — DereDetector

Klasifikasi multimodal karakter anime ke dalam tiga arketipe *dere*
(`deredere`, `kuudere`, `tsundere`) berdasarkan **deskripsi kepribadian** dan **potret karakter**, untuk kompetisi Kaggle *DereDetector* (Task #3, Seleksi Laboratorium Intelegensi Buatan).

Seluruh proses prediksi bersifat **diskriminatif** — menggunakan encoder keluarga RoBERTa, *image tower* CLIP sebagai ekstraktor fitur, CNN, SVM, dan regresi logistik. Tidak ada LLM atau VLM generatif yang digunakan di mana pun, dan tidak menggunakan data eksternal.

---

## Hasil

Seluruh angka merupakan hasil *out-of-fold* (OOF) pada satu pembagian *stratified 5-fold* yang tetap (`SEED = 42`), dibuat sekali di `src/data.py` dan digunakan bersama oleh seluruh pipeline.

| Pipeline                                           | Modalitas     | Keluarga Model             | Akurasi OOF |   Macro F1 |
| -------------------------------------------------- | ------------- | -------------------------- | ----------: | ---------: |
| **final blend** (*fine-tune* + embedding + TF-IDF) | teks          | *late fusion*              |  **0.6987** | **0.7008** |
| DistilRoBERTa *fine-tuned*                         | teks          | transformer (*fine-tuned*) |      0.6846 |     0.6868 |
| bge + e5 embeddings → SVC-RBF                      | teks          | transformer (*frozen*)     |      0.6563 |     0.6560 |
| *early fusion*: bge + e5 + CLIP → SVC-RBF          | teks + gambar | transformer (*frozen*)     |      0.6464 |     0.6484 |
| TF-IDF word + char → LinearSVC                     | teks          | tanpa transformer          |      0.6110 |     0.6118 |
| CLIP ViT-B/32 → LogReg                             | gambar        | transformer (*frozen*)     |      0.5035 |     0.5059 |
| ConvNeXt-Tiny (ImageNet) → LogReg                  | gambar        | tanpa transformer          |      0.4314 |     0.4298 |

Baseline:

* Kelas mayoritas: **0.3904**
* Random seragam: **0.3333**

Baris **blend** merupakan angka yang paling valid (*honest*). Bobot dicari ulang di dalam setiap *fold*, sehingga model tidak pernah melihat baris yang digunakan untuk evaluasi.

Sebagai perbandingan, melakukan *blending* terhadap kelima pipeline menghasilkan skor **0.7044** jika bobot dicari menggunakan seluruh OOF. Namun, ketika menggunakan pemilihan bobot per-*fold* yang lebih valid, skornya hanya **0.6860**. Artinya, kontribusi pipeline berbasis gambar yang terlihat pada evaluasi optimistis tidak bertahan pada evaluasi yang jujur.

Karena itu, model final menggunakan **tiga pipeline berbasis teks**. Pipeline gambar tetap disimpan di repository, diukur, dan didokumentasikan.

Bagian 6.4 pada notebook berisi studi subset secara lengkap.

---

## Putaran 2: eksperimen setelah skor leaderboard pertama dan alasan ditolak

Leaderboard publik: **0.67663** (peringkat 16) untuk *three-way text blend*, dibandingkan dengan estimasi OOF *honest* sebesar **0.6987** — selisih sekitar satu *standard error* pada 302 data uji.

Enam ide tambahan diuji. **Tidak ada yang lolos evaluasi *honest*, sehingga `submission.csv` tidak berubah.** Hasil negatif ini tetap dicatat karena memberikan informasi penting:

| Percobaan                                                | OOF *honest* | Keputusan                                                                                                                |
| -------------------------------------------------------- | -----------: | ------------------------------------------------------------------------------------------------------------------------ |
| *incumbent*: fine-tune + embeddings + TF-IDF             |   **0.6987** | dipertahankan — skor optimistis = skor *honest*, bobot identik pada seluruh 5 *fold*                                     |
| *weight grid* lebih halus (langkah 0.05)                 |       0.6902 | ditolak — terlihat lebih baik secara optimistis (0.7001), tetapi lebih buruk secara *honest*                             |
| Koreksi prior (EM terhadap *train prior*)                |       0.7001 | tidak ada perubahan; blend sudah sesuai dengan prior                                                                     |
| *Hard class-count matching*                              |       0.6761 | ditolak                                                                                                                  |
| Pencarian *per-class bias / temperature*                 |       0.6874 | ditolak                                                                                                                  |
| *Greedy forward selection* terhadap 9 komponen           |       0.7016 | ditolak — peningkatan 0.29 poin jauh berada dalam batas noise, dan gap optimistis-*honest* melebar dari 0 menjadi 1 poin |
| *Fine-tuning* dengan seed kedua, kemudian dirata-ratakan |       0.6846 | ditolak — seed 7 hanya mendapat 0.6676 secara individual dan menurunkan hasil rata-rata                                  |
| Seed kedua sebagai komponen *blend* terpisah             |       0.6860 | ditolak — pencarian bobot memberikan bobot **0.0**                                                                       |

Polanya konsisten: setiap konfigurasi yang mengungguli model awal pada angka optimistis justru kalah pada evaluasi *honest*.

Model *incumbent* tetap menjadi satu-satunya konfigurasi yang seluruh pencarian bobot per-*fold*-nya memberikan hasil yang konsisten. Karena itu, model tersebut tetap digunakan sebagai model yang dikirimkan (*shipped model*).

### Apa yang kemungkinan besar dapat meningkatkan performa?

Jika tersedia lebih dari CPU dan waktu beberapa jam, pendekatan yang paling masuk akal adalah menggunakan *backbone* yang lebih kuat seperti:

* `deberta-v3-base`
* `roberta-base`

keduanya di-*fine-tune* secara *end-to-end*.

*Fine-tuning* merupakan faktor dengan pengaruh terbesar yang berhasil diukur. Ini juga menjadi satu-satunya pendekatan utama yang belum dieksplorasi karena keterbatasan komputasi.

---

## Struktur Repository

```text
Task3_AI_13524012/
├── src/
│   ├── data.py              # pemuatan data + satu pembagian CV bersama
│   ├── cv.py                # helper evaluasi out-of-fold
│   ├── text_clean.py        # normalisasi teks, anonimisasi nama
│   ├── text_embed.py        # embedding sentence-encoder yang frozen (bge, e5, ...)
│   ├── image_features.py    # alpha compositing, CNN + embedding gambar CLIP
│   ├── finetune.py          # fine-tuning encoder end-to-end dengan 5-fold
│   ├── components.py        # setiap pipeline -> probabilitas OOF + test
│   ├── blend.py             # geometric blending berbobot + nested weight search
│   ├── fit_blend.py         # mencari dan menyimpan bobot blend
│   ├── explain.py           # lexical weights, sentence occlusion, Grad-CAM, CLIP probe
│   ├── train_final.py       # melatih ulang seluruh komponen pada 100% data train -> models/
│   ├── predict.py           # CLI untuk inference
│   ├── build_notebook.py    # menyusun notebooks/dere.ipynb dari notebooks/_source*.py
│   ├── build_docx.py        # membuat kerangka dokumen jawaban
│   └── exp_*.py             # eksperimen yang dikutip di notebook
├── notebooks/
│   ├── dere.ipynb           # notebook (dihasilkan dengan output)
│   └── _source*.py          # sumber notebook dalam format sel `# %%`
├── docs/
│   ├── Task3_AI_13524012.docx  # jawaban tertulis, sumber yang dapat diedit
│   └── Task3_AI_13524012.pdf   # versi PDF untuk pengumpulan
├── realworld/               # dua kasus uji dunia nyata dari brief
├── artifacts/               # fitur cache, probabilitas OOF, bobot blend
├── requirements.txt
└── submission.csv           # submission Kaggle
```

---

## Instalasi

```bash
pip install -r requirements.txt
```

Dua folder gambar (`train/`, `test/`, sekitar 30 MB dan berisi 1009 potret) **tidak disimpan di Git**. Unduh keduanya dari bagian data kompetisi dan ekstrak di samping `train.csv` dan `test.csv` sebelum melakukan *rebuild*.

File CSV sendiri disimpan di repository, sehingga pipeline yang hanya menggunakan teks dapat dijalankan tanpa data gambar.

Komputer berbasis CPU saja sudah cukup karena sistem ini memang dikembangkan menggunakan CPU.

*Full rebuild* membutuhkan waktu sekitar **dua jam**, dengan waktu terbesar digunakan untuk proses *fine-tuning* 5-fold.

---

## Reproduksi

```bash
# 1. Fitur frozen (CNN, CLIP, sentence encoder) -> artifacts/
python src/build_image_feats.py
python src/build_clip.py
python src/build_text_embeds.py bge e5base

# 2. Fine-tuning 5-fold -> artifacts/oof_ft_distilroberta.npy
#    (~80 menit menggunakan CPU)
python src/finetune.py --model distilroberta-base --tag ft_distilroberta

# 3. Probabilitas OOF setiap komponen, kemudian bobot blend
python src/components.py
python src/fit_blend.py

# 4. Melatih ulang setiap komponen menggunakan 100% data train
#    dan menyimpannya -> models/
python src/train_final.py

# 5. Rebuild + menjalankan ulang notebook
python src/build_notebook.py
jupyter nbconvert --to notebook --execute notebooks/dere.ipynb --inplace
```

---

## Inference dengan Model yang Telah Disimpan

Model terlatih berada di folder `models/`.

Setelah model tersedia:

```bash
# seluruh data test Kaggle -> submission.csv
python src/predict.py --csv test.csv --image-dir test --out submission.csv

# satu karakter
python src/predict.py --text-file realworld/aldoy_en.txt --image realworld/aldoy.jpg
```

Atau melalui Python:

```python
from src.predict import DereDetector

det = DereDetector()

labels, proba = det.predict(
    ["He rarely smiles and answers in single words."],
    ["portrait.jpg"]
)  # gambar bersifat opsional

print(labels[0], proba[0])
```

`predict.py` akan menghapus komponen yang inputnya tidak tersedia dan menormalisasi ulang bobot *blend* yang tersisa. Dengan demikian, data yang tidak memiliki potret yang dapat digunakan tetap memperoleh prediksi berbasis teks, bukan menghasilkan error.

Terdapat dua jalur inference dan keduanya memberikan hasil yang sama pada **94.4% data test**:

1. `submission.csv` merata-ratakan probabilitas test dari lima model *fold*. Ini merupakan pilihan standar yang sedikit lebih robust dan merupakan hasil yang dikirimkan ke Kaggle.
2. `predict.py` menggunakan satu set komponen yang dilatih ulang menggunakan **100% data training**. Jalur ini lebih merepresentasikan cara sistem akan digunakan ketika di-*deploy*.

Perbandingan dapat direproduksi menggunakan:

```bash
python src/predict.py \
    --csv test.csv \
    --image-dir test \
    --out artifacts/submission_from_saved_model.csv
```

---

## Model yang Disimpan

**Google Drive:** [https://drive.google.com/drive/folders/14AVltLygTeoGuYzCSWWED7emsasOIS_e?usp=drive_link](https://drive.google.com/drive/folders/14AVltLygTeoGuYzCSWWED7emsasOIS_e?usp=drive_link)

Berisi:

| File                     | Keterangan                                                                |
| ------------------------ | ------------------------------------------------------------------------- |
| `ft_distilroberta_full/` | DistilRoBERTa yang di-*fine-tune* menggunakan 100% data train (format HF) |
| `emb_svc.joblib`         | Head SVC-RBF di atas gabungan embedding bge + e5                          |
| `tfidf_svc.joblib`       | LinearSVC terkalibrasi menggunakan TF-IDF word + char                     |
| `clip_lr.joblib`         | Regresi logistik menggunakan embedding gambar CLIP ViT-B/32               |
| `cnn_lr.joblib`          | Regresi logistik menggunakan embedding gambar ConvNeXt-Tiny               |
| `blend_weights.json`     | Bobot *blend* yang dicari berdasarkan probabilitas out-of-fold            |

*Backbone* yang bersifat *frozen* (`bge-base-en-v1.5`, `e5-base-v2`, `CLIP ViT-B/32`, dan `ConvNeXt-Tiny`) merupakan *checkpoint* pretrained publik dan akan diunduh saat pertama kali digunakan, sehingga tidak digandakan di dalam arsip.

---

## Jawaban Tertulis (Skyfall / Vesper / Spectre)

`docs/Task3_AI_13524012.pdf` berisi tiga bagian jawaban tertulis dari *brief*:

* **Persepsi terhadap Machine Learning (Skyfall)**
* **Machine Learning di Dunia Nyata (Vesper)**
* **Pengembangan Diri dan Tanggung Jawab (Spectre)**

Jawaban tersebut merupakan refleksi pribadi yang ditulis secara manual sesuai dengan ketentuan *brief*. Repository ini berfokus pada bagian **Arsitektur dan Pipeline Multimodal**.

