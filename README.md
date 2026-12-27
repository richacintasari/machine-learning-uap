# Analisis Sentimen Ulasan Aplikasi Bank Digital Indonesia (Jago, Aladin, Byond) menggunakan BiLSTM dan IndoBERT Berbasis Web

## 1. Project Description

**Latar belakang.** Banyak pengguna bank digital menyampaikan pengalaman mereka melalui ulasan aplikasi. Namun, jumlah ulasan yang sangat besar membuatnya sulit dibaca satu per satu. Oleh karena itu, analisis sentimen digunakan untuk mengelompokkan ulasan secara otomatis ke dalam kategori positif, netral, atau negatif.

**Tujuan.**
- Mengklasifikasikan sentimen ulasan aplikasi Jago, Aladin, dan Byond.
- Membandingkan kinerja BiLSTM dan IndoBERT.
- Menyediakan aplikasi web yang mudah digunakan pengguna awam.

**Dataset.** 155.967 ulasan (Jago 68.719, Byond 57.005, Aladin 30.243). Label dibuat dari rating: 1–2 negatif, 3 netral, 4–5 positif. Setelah membuang ulasan kurang dari 2 kata dan duplikat tersisa 125.828 ulasan, dibagi secara stratified menjadi 100.662 latih, 12.583 validasi, dan 12.583 uji. Distribusi: positif 56,7%, negatif 37,9%, netral 5,4%.

**Sumber Dataset.** https://www.kaggle.com/datasets/achmadathazayyan/review-aplikasi-bank-syariah-play-store

## 2. Installation Steps

```bash
git clone [https://github.com/richacintasari/machine-learning-uap.git]
cd [machine-learning-uap]
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

## 3. Model Description

**Preprocessing** (`preprocess.py`, dipakai saat training dan di web): huruf kecil, hapus URL, emoji, dan tanda baca, ringkas huruf berulang, normalisasi kata tidak baku.

**BiLSTM.** Embedding 128, hidden 128 dua arah, max pooling, dropout 0,4, vocab 30.000, panjang maksimum 64. Adam (lr 0,001), batch 128, early stopping (berhenti di epoch 6).

**IndoBERT.** `indobenchmark/indobert-base-p1` yang di-fine-tune, panjang maksimum 96, batch 32, lr 2e-5, AdamW, 3 epoch. Checkpoint terbaik (epoch 2) dipilih dari macro-F1 validasi.

Kedua model memakai **class weights** untuk mengatasi ketidakseimbangan kelas.

**Ensemble.** `0,9 × probabilitas IndoBERT + 0,1 × probabilitas BiLSTM`. Bobot dipilih pada data validasi.

## 4. Results and Analysis

Hasil pada data uji (12.583 ulasan):

| Model | Accuracy | Macro-F1 | Weighted-F1 | F1 negatif | F1 netral | F1 positif |
|---|---|---|---|---|---|---|
| BiLSTM | 0,8067 | 0,6687 | 0,8408 | 0,8028 | 0,2841 | 0,9193 |
| IndoBERT | 0,8449 | 0,6948 | 0,8668 | 0,8480 | 0,3032 | 0,9331 |
| Ensemble | 0,8450 | 0,6962 | 0,8671 | 0,8485 | 0,3073 | 0,9329 |

![Perbandingan model](results/comparison.png)

| BiLSTM | IndoBERT | Ensemble |
|---|---|---|
| ![BiLSTM](results/cm_bilstm.png) | ![IndoBERT](results/cm_indobert.png) | ![Ensemble](results/cm_ensemble.png) |

**Analisis.**
- IndoBERT unggul dari BiLSTM: accuracy naik 3,8 poin dan macro-F1 naik 2,6 poin.
- Ensemble hanya sedikit lebih baik dari IndoBERT (macro-F1 +0,14 poin), sehingga peningkatannya tidak berarti secara praktis.
- Kelas netral paling lemah (precision IndoBERT 0,22). Datanya sedikit, dan label dari rating 3 sering tidak sesuai dengan isi teks.
- Akurasi IndoBERT per aplikasi: Aladin 89,0%, Byond 83,9%, Jago 82,6%.

**Upaya peningkatan akurasi:** normalisasi kata tidak baku, class weights, early stopping, pemilihan checkpoint terbaik, dan ensemble berbobot.

## 5. Live Demo Link

[https://sentimenlybankdigital.streamlit.app/]
