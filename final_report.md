# Laporan Akhir: Named Entity Recognition for Indonesian Wikipedia

## 1. Ringkasan Hasil

Proyek ini membangun pipeline *Named Entity Recognition* (NER) untuk mendeteksi batas dan tipe entitas **orang (`PER`)**, **organisasi (`ORG`)**, dan **lokasi (`LOC`)** pada teks Wikipedia berbahasa Indonesia (`unimelb-nlp/wikiann`, konfigurasi `id`) menggunakan format tag IOB2/BIO. Seluruh tahapan dijalankan dari direktori proyek dengan lingkungan virtual Python `3.15.2` (`.venv`) pada perangkat CPU (`AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`, 16 *logical processors*), seed `42`, dan konfigurasi terkunci sebelum evaluasi akhir.

- **Model Terpilih:** `crf_context_affix_c005_005` (*Linear-Chain CRF* L-BFGS dengan fitur token lokal, konteks jendela ±1/±2, prefiks/sufiks karakter 1–3, *word shape*, posisi urutan, regularisasi `c1=0.05, c2=0.05`, serta validasi/perbaikan BIO deterministik).
- **Metrik Utama Evaluasi Akhir (`test`, $n = 10.000$ urutan, $11.447$ entitas):**
  - **Model Terpilih (`crf_context_affix_c005_005`):** Micro-F1 **`0.8647`** (Micro-Precision `0.8683`, Micro-Recall `0.8611`, Token Accuracy `0.9346`).
  - **Baseline (`baseline_majority_dict`):** Micro-F1 **`0.2210`** (Micro-Precision `0.1870`, Micro-Recall `0.2703`, Token Accuracy `0.6760`).
  - **Selisih Performa (Terpilih − Baseline):** **`+0.6436`** Micro-F1 (`+64.36` poin persentase).
- **Temuan Terpenting:**
  1. **Risiko Kebocoran Data Awal Tinggi:** Dataset mentah memiliki `1.341` urutan token unik yang tumpang tindih antara `train` dan `test` (`6.126` baris `train`) serta `833` antara `validation` dan `test` (`3.011` baris `validation`). Penyaringan berprioritas `test > validation > train` menghilangkan seluruh kebocoran lintas-split (`0` overlap tersisa).
  2. **Keunggulan Pemodelan Sekuensial:** Pada set fitur `context_affix` yang sama pada split `validation` tersaring ($n = 6.989$), *Linear-Chain CRF* (`0.8217` Micro-F1) mengungguli klasifikasi token independen `logreg_sgd_context_affix` (`0.6680` Micro-F1) dengan selisih `+0.1537` meskipun akurasi tokennya hanya berselisih `0.0259` (`0.9171` vs `0.8912`), karena CRF memodelkan transisi `B-X -> I-X` secara utuh.
  3. **Pergeseran Distribusi `LOC` antara `validation` dan `test`:** Performa `test` (`0.8647` F1) lebih tinggi daripada `validation` tersaring (`0.8217` F1), terutama karena `test` resmi mempertahankan `2.567` duplikat internal identik dan `2.072` entitas `LOC` sepanjang 4 token yang berulang secara struktural, sedangkan overlap tersebut telah dibersihkan dari `validation` dan `train`.
  4. **Keterbatasan Domain WikiAnn:** `100%` urutan dalam dataset ini memiliki minimal satu entitas (`no_entity_sequences = 0`), sehingga model CRF cenderung menandai kata berkapital di awal kalimat tanpa entitas sebagai entitas (teramati pada contoh uji inferensi `ex-05-no-entity`).

---

## 2. Data dan Pembagian

### 2.1 Kontrak Dataset Sumber

Dataset lokal dimuat melalui `datasets.load_from_disk("dataset")` dan diverifikasi terhadap `dataset/manifest.json` serta `dataset/train/dataset_info.json`:

- **Repositori & Konfigurasi:** `unimelb-nlp/wikiann`, konfigurasi `id`
- **Revisi:** `f0a3be6dc5564c0cc4150bb660144800a1f539d4`
- **Skema Kolom:** `tokens` (`List(Value('string'))`), `ner_tags` (`List(ClassLabel)`), `langs` (`List(Value('string'))`), `spans` (`List(Value('string'))`)
- **Urutan Label BIO Resmi:** `0: O`, `1: B-PER`, `2: I-PER`, `3: B-ORG`, `4: I-ORG`, `5: B-LOC`, `6: I-LOC`
- **ID Stabil & Ketertelusuran:** Setiap baris diberi `example_id` berformat `<source_split>:<row_index:05d>` dan dicatat di [assignments.jsonl](outputs/splits/assignments.jsonl) dengan `split_id = 32a6ae98b9308c78` (seed `42`).

### 2.2 Audit Anomali, Duplikasi, dan Kebocoran

Pemeriksaan menyeluruh pada 40.000 baris awal (`outputs/data_audit.json`) menunjukkan:

- **Integritas Struktur & BIO Awal:** `0` urutan kosong, `0` token kosong atau spasi saja, `0` ketidakcocokan panjang `tokens` vs `ner_tags`, `0` tag tidak dikenal, dan `0` transisi `I-X` tanpa pendahulu `B-X`/`I-X` yang sah di ketiga split.
- **Irisan Lintas-Split (berdasarkan tuple token persis):**
  - `train ∩ test`: **`1.341`** urutan unik (`6.126` baris `train`)
  - `validation ∩ test`: **`833`** urutan unik (`3.011` baris `validation`)
  - `train ∩ validation` (awal): **`1.353`** urutan unik (`1.143` baris `train` tersisa setelah overlap `test` dikeluarkan)
  - `train ∩ (validation ∪ test)`: **`2.180`** urutan unik
  - Konflik anotasi lintas-split: **`1`** urutan (`["I", "Am", "Legend", "''"]`, `B-LOC` di `train` vs `B-ORG` di `validation`).
- **Duplikasi dan Konflik Internal:**
  - `train` awal: `14.160` tuple token unik, `1.352` kelompok duplikat bertag identik (`5.839` baris tambahan), dan **`1`** kelompok konflik anotasi internal (`["I", "Need", "Romance", "2012", "''"]` pada baris `16143` vs `19166`: token `"2012"` berlabel `O` vs `I-ORG`).
  - `validation` awal: `7.525` tuple token unik, `549` kelompok duplikat identik (`2.475` baris tambahan), `0` konflik internal.
  - `test` awal: `7.432` tuple token unik, `584` kelompok duplikat identik (`2.567` baris tambahan), dan **`1`** kelompok konflik internal (`["Leo", "Soekoto", ",", "SJ", "."]` pada baris `1114` dengan `SJ -> O` vs baris `8562` dengan `SJ -> B-ORG`).

### 2.3 Aturan Penyaringan dan Ukuran Sebelum vs Sesudah

Aturan pembagian menerapkan prioritas `test > validation > train`:

1. Pertahankan seluruh baris `test` resmi yang valid (`10.000` baris). Konflik internal `test` pada baris `1114` dan `8562` dipertahankan apa adanya agar ground truth tolok ukur resmi tidak diubah, dan dicatat perlakuannya pada bagian evaluasi.
2. Dari `validation`, keluarkan `3.011` baris yang tuple tokennya muncul di `test` (`reason: overlap_with_test`).
3. Dari `train`, keluarkan `6.126` baris yang tumpang tindih dengan `test` (`overlap_with_test`) dan `1.143` baris yang tumpang tindih dengan `validation` tersaring (`overlap_with_validation`). Pada sisa `train`, keluarkan kedua baris dari `1` kelompok konflik internal (`train_internal_label_conflict`: `2` baris), lalu gabungkan duplikat bertag sama secara deterministik dengan mempertahankan `row_index` terkecil dan mengeluarkan `750` baris duplikat tambahan (`train_duplicate_same_tags`).
4. Verifikasi pasca-penyaringan memastikan **`0` overlap** antara `train`, `validation`, dan `test`, serta seluruh tipe entitas (`PER`, `ORG`, `LOC`) terwakili pada ketiga split.

| Split | Urutan Awal | Token Awal | Urutan Akhir | Token Akhir | `PER` (Akhir) | `ORG` (Akhir) | `LOC` (Akhir) | Tanpa Entitas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 20.000 | 124.125 | 11.979 | 82.053 | 6.015 | 5.506 | 3.166 | 0 |
| `validation` | 10.000 | 61.913 | 6.989 | 46.210 | 3.344 | 3.311 | 1.723 | 0 |
| `test` | 10.000 | 61.834 | 10.000 | 61.834 | 3.969 | 3.733 | 3.745 | 0 |

---

## 3. Metode

### 3.1 Preprocessing dan Ekstraksi Fitur

Implementasi berada di [features.py](src/ner_id/features.py) dan [bio.py](src/ner_id/bio.py). Tokenisasi asli dan bentuk kapitalisasi dipertahankan tanpa mengubah teks sumber. Dua skema fitur diuji:

1. **`basic`:** Fitur token lokal saat ini saja (`bias`, `word.exact`, `word.lower`, `word.istitle`, `word.isupper`, `word.isdigit`, `word.is_punct`, `word.has_digit`, `word.has_hyphen`, `BOS`, `EOS`).
2. **`context_affix`:** Seluruh fitur lokal ditambah:
   - Bentuk huruf kecil dan *word shape* / *short shape* (`X`, `x`, `d`), panjang token, tanda hubung/titik/garis miring/apostrof.
   - Prefiks (`pref1`–`pref3`) dan sufiks karakter (`suf1`–`suf3`).
   - Fitur posisi (`BOS`, `EOS`, `is_second`, `is_second_last`, `seq_len_bucket`).
   - Konteks tetangga `-1` dan `+1` (kata asli, huruf kecil, kapitalisasi, digit, tanda baca, *shape*, sufiks `suf2`/`suf3`, serta bigram kata dan pola kapitalisasi `-1+0` dan `0+1`), ditambah konteks jauh `-2` dan `+2`.

Baik tahap evaluasi maupun inferensi memakai fungsi ekstraksi rentang (`extract_entities`) dan perbaikan BIO deterministik (`repair_bio_tags`) yang sama: tag tak dikenal dipetakan ke `O`, dan `I-X` tanpa pendahulu `B-X`/`I-X` yang sah diubah menjadi `B-X`.

### 3.2 Baseline dan Kandidat Model

Semua model dilatih pada `11.979` urutan `train` tersaring (`seed=42`) dan dievaluasi pada `6.989` urutan `validation` tersaring ([pipeline.py](src/ner_id/pipeline.py), [models.py](src/ner_id/models.py)):

1. **`baseline_majority_dict`:** Kamus *surface token* ke tag BIO mayoritas pada `train` (pemecah seri deterministik berdasarkan urutan label resmi), fallback `O` untuk token OOV, diikuti perbaikan BIO.
2. **`crf_basic`:** *Linear-Chain CRF* (`sklearn-crfsuite`, `algorithm="lbfgs"`, `c1=0.1, c2=0.1`, `max_iterations=150`, `all_possible_transitions=True`) dengan fitur `basic`.
3. **`logreg_sgd_context_affix`:** Klasifikasi token independen (`DictVectorizer` + `SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=50, tol=1e-3, random_state=42)`) pada fitur `context_affix` + perbaikan BIO.
4. **Kandidat *Linear-Chain CRF* `context_affix`:** Empat pengaturan regularisasi L1/L2 (`c1, c2`): `(0.1, 0.1)`, `(0.05, 0.05)`, `(0.5, 0.1)`, dan `(0.1, 0.01)` pada urutan utuh.

### 3.3 Prosedur Pemilihan Model

Pemilihan model dikunci menggunakan metrik **strict IOB2 entity micro-F1 pada split `validation` tersaring**. Seluruh 7 eksperimen selesai dengan status `completed` tanpa peringatan konvergensi. `crf_context_affix_c005_005` dipilih karena meraih Validation Micro-F1 tertinggi (`0.8217`) sekaligus unggul pada Precision, Recall, dan F1 ketiga tipe entitas (`PER`, `ORG`, `LOC`). Konfigurasi efektif disimpan di [effective_config.json](outputs/effective_config.json) sebelum tahap evaluasi `test` dijalankan.

---

## 4. Hasil Evaluasi

### 4.1 Hasil Pemilihan pada Split Validation Tersaring ($n = 6.989$ urutan)

*Catatan: Angka di bawah berasal dari tahap pelatihan/validasi ([experiments.csv](outputs/training/experiments.csv)) dan dipisahkan dari evaluasi akhir `test`.*

| Model | Tipe | Durasi (dtk) | Val Micro-P | Val Micro-R | Val Micro-F1 | Val `PER` F1 | Val `ORG` F1 | Val `LOC` F1 | Token Acc | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_majority_dict` | `majority_dict` | 0.58 | 0.2479 | 0.3211 | 0.2798 | 0.3284 | 0.2333 | 0.2803 | 0.7254 | `completed` |
| `logreg_sgd_context_affix` | `logreg_token` | 36.57 | 0.6130 | 0.7338 | 0.6680 | 0.7451 | 0.6085 | 0.6256 | 0.8912 | `completed` |
| `crf_basic` | `linear_chain_crf` | 27.12 | 0.7818 | 0.7238 | 0.7517 | 0.8070 | 0.7246 | 0.6833 | 0.8870 | `completed` |
| `crf_context_affix_c05_01` | `linear_chain_crf` | 70.04 | 0.8141 | 0.8031 | 0.8086 | 0.8471 | 0.7892 | 0.7696 | 0.9100 | `completed` |
| `crf_context_affix_c01_001` | `linear_chain_crf` | 68.55 | 0.8159 | 0.8085 | 0.8122 | 0.8488 | 0.7980 | 0.7678 | 0.9123 | `completed` |
| `crf_context_affix_c01_01` | `linear_chain_crf` | 151.36 | 0.8247 | 0.8161 | 0.8204 | 0.8566 | 0.8051 | 0.7783 | 0.9164 | `completed` |
| **`crf_context_affix_c005_005`** | `linear_chain_crf` | 103.31 | **0.8261** | **0.8173** | **0.8217** | **0.8576** | **0.8069** | **0.7794** | **0.9171** | `completed` |

### 4.2 Hasil Evaluasi Akhir pada Split Test Resmi ($n = 10.000$ urutan, $61.834$ token, $11.447$ entitas)

Evaluasi dijalankan ulang dengan memuat model tersimpan (`outputs/models/baseline/` dan `outputs/models/selected/`) pada `split_id = 32a6ae98b9308c78` ([final.json](outputs/metrics/final.json), aturan pembulatan: presisi penuh di JSON, 4 desimal pada tabel laporan; seluruh kelompok memiliki dukungan $>0$).

| Model | Peran | Micro-P | Micro-R | Micro-F1 | Token Acc | Perbaikan BIO |
|---|---|---:|---:|---:|---:|---:|
| `baseline_majority_dict` | Baseline | 0.1870 | 0.2703 | 0.2210 | 0.6760 | 0 |
| `crf_context_affix_c005_005` | Terpilih | **0.8683** | **0.8611** | **0.8647** | **0.9346** | 0 |
| **Selisih (Terpilih − Baseline)** | — | **+0.6813** | **+0.5908** | **+0.6436** | **+0.2585** | — |

#### Metrik per Tipe Entitas pada Test ($n = 10.000$ urutan)

| Tipe | Dukungan | Baseline P | Baseline R | Baseline F1 | Terpilih P | Terpilih R | Terpilih F1 | Selisih F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PER` | 3.969 | 0.2933 | 0.3714 | 0.3277 | 0.8715 | 0.8866 | **0.8790** | +0.5512 |
| `ORG` | 3.733 | 0.1982 | 0.2832 | 0.2332 | 0.8485 | 0.8028 | **0.8251** | +0.5919 |
| `LOC` | 3.745 | 0.0910 | 0.1503 | 0.1134 | 0.8834 | 0.8921 | **0.8877** | +0.7744 |

#### Performa Menurut Panjang Rentang Entitas pada Test (Model Terpilih)

| Kelompok Panjang | Dukungan (`test`) | Prediksi | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Entitas 1 Token | 1.676 | 1.585 | 1.232 | 0.7773 | 0.7351 | 0.7556 |
| Entitas $\ge 2$ Token | 9.771 | 9.767 | 8.625 | 0.8831 | 0.8827 | 0.8829 |

*Mengapa entitas multi-token lebih unggul daripada 1-token?* Pada struktur artikel Wikipedia, entitas multi-token seperti nama orang 2–3 kata (`Joko Widodo`) dan lokasi berstruktur (`Kota , Provinsi`) memiliki pola kapitalisasi dan konteks kata hubung yang konsisten (`di`, `,`, `ALIH`), sementara entitas 1-token sering kali berupa akronim, nama tunggal asing, atau judul pendek dengan konteks minimal sehingga lebih rentan tertukar tipe atau terlewat.

*Perlakuan konflik pada evaluasi:* Konflik internal `test` pada urutan `["Leo", "Soekoto", ",", "SJ", "."]` (`test:01114` menandai `SJ` sebagai `O`, sedangkan `test:08562` menandai `SJ` sebagai `B-ORG`) tetap dihitung sesuai ground truth masing-masing baris; model terpilih memprediksi `["B-PER", "I-PER", "O", "O", "O"]`, sehingga tepat pada `test:01114` (`F1 = 1.0`) dan menerima 1 `missed_entity` pada `test:08562` (`F1 = 0.6667`).

---

## 5. Visualisasi dan Pemeriksaan Kesalahan

### 5.1 Visualisasi Wajib

![Dukungan Tipe Entitas per Split Tersaring](outputs/figures/01_entity_type_counts.png)

![Distribusi Panjang Entitas Menurut Tipe](outputs/figures/02_entity_lengths.png)

![Metrik Evaluasi Entitas pada Test](outputs/figures/03_entity_metrics.png)

![Kategori Kesalahan Rentang dan Tipe pada Test](outputs/figures/04_entity_errors.png)

Dari grafik di atas terlihat bahwa:
- `01_entity_type_counts.png` dan `02_entity_lengths.png` memperlihatkan ketimpangan tipe setelah penghapusan overlap: `LOC` pada `train` (`3.166`) dan `validation` (`1.723`) lebih sedikit daripada `PER` dan `ORG`, sementara entitas `LOC` pada `test` memiliki porsi besar entitas 4-token (`2.072` dari `3.745` entitas `LOC` pada `test`).
- `03_entity_metrics.png` menunjukkan `crf_context_affix_c005_005` melampaui baseline di seluruh kategori (`82.5%`–`88.8%` F1 vs `11.3%`–`32.8%` F1). Tipe terlemah pada model terpilih adalah `ORG` (`82.5%` F1, khususnya Recall `80.3%`).
- `04_entity_errors.png` memperlihatkan pergeseran drastis pola kesalahan antara baseline dan CRF. Baseline didominasi `boundary_error_same_type` (`6.495`) dan `spurious_prediction` (`6.185`) karena kamus token independen memecah frasa multi-token menjadi banyak entitas tunggal yang keliru batas. Sebaliknya, pada CRF terpilih, `9.857` dari `11.447` entitas referensi cocok persis (`exact_match`).

### 5.2 Ringkasan Kesalahan Pencocokan 1-ke-1 pada Test

Urutan prioritas pencocokan 1-ke-1 yang dicatat dalam evaluator:
1. `exact_match` -> 2. `boundary_error_same_type` (tumpang tindih, tipe sama, irisan terbesar lebih dulu) -> 3. `type_error_same_boundary` -> 4. `other_overlap_error` -> 5. `missed_entity` (FN) -> 6. `spurious_prediction` (FP).

| Kategori | Baseline (`test`) | Terpilih (`test`) | `PER` (Terpilih) | `ORG` (Terpilih) | `LOC` (Terpilih) |
|---|---:|---:|---:|---:|---:|
| `exact_match` | 3.094 | **9.857** | 3.519 | 2.997 | 3.341 |
| `boundary_error_same_type` | 6.495 | 426 | 126 | 189 | 111 |
| `type_error_same_boundary` | 377 | 684 | 207 | 336 | 141 |
| `other_overlap_error` | 396 | 135 | 31 | 50 | 54 |
| `missed_entity` (FN) | 1.085 | 345 | 86 | 161 | 98 |
| `spurious_prediction` (FP) | 6.185 | 250 | — | — | — |

Kesalahan terbesar model terpilih adalah **`type_error_same_boundary`** (`684` kasus, hampir setengahnya pada referensi `ORG`: `336` kasus) dan **`boundary_error_same_type`** (`426` kasus, `189` pada `ORG`), karena nama organisasi, karya/album, dan lokasi berbahasa asing dalam artikel Wikipedia sering memiliki pola kapitalisasi serupa dengan nama orang atau tempat.

### 5.3 Contoh Kualitatif (Terpilih Secara Deterministik)

- **1-Token Berhasil (`test:00015`):** `["Ia", "lahir", "di", "Paris", ",", "Perancis", "."]` -> Referensi & Terpilih sama persis: `LOC("Paris")`, `LOC("Perancis")` (`F1 = 1.0`), sedangkan Baseline salah melabeli `"Paris"` sebagai `ORG` karena kata `"Paris"` lebih sering muncul di nama klub/organisasi pada `train` tanpa melihat konteks preposisi `"di"`.
- **1-Token Gagal (`test:00010`):** `["Lalu", ",", "Hades", "menculik", "Proserpine", "kedunia", "bawah", "."]` -> Referensi `LOC("Hades")`; Terpilih memprediksi `ORG("Proserpine")` (`missed_entity=1`, `spurious_prediction=1`, `F1 = 0.0`). Ini menunjukkan lemahnya generalisasi CRF terhadap entitas mitologi/langka yang jarang muncul di teks pelatihan.
- **Multi-Token Berhasil (`test:00000`):** `["ALIH", "Taman", "Nasional", "Tunku", "Abdul", "Rahman"]` -> Referensi & Terpilih tepat `ORG("Taman Nasional Tunku Abdul Rahman")` (`F1 = 1.0`), sedangkan Baseline memecahnya menjadi `ORG("Taman Nasional")` dan `PER("Tunku Abdul Rahman")`.
- **Multi-Token Gagal (`test:00004`):** `["ALIH", "Progresif", "Demokratik", "Tribun", "-", "Bahrain"]` -> Referensi `ORG("Progresif Demokratik Tribun - Bahrain")`; Terpilih memotong sebelum tanda hubung menjadi `ORG("Progresif Demokratik Tribun")` (`boundary_error_same_type=1`, `F1 = 0.0`). Tanda baca `-` sering berfungsi sebagai pemisah entitas di kalimat biasa sehingga CRF memutus rentang lebih awal.
- **Entitas Berdekatan (`test:00191`):** `["Good", "Job", ",", "Good", "Job", "''"]` -> Referensi: `ORG("Good Job ,")` lalu `ORG("Good Job")` (`end_token == next.start_token == 3`); Terpilih memprediksi `PER("Good Job")` dan `ORG("Good Job")` (`F1 = 0.5`), meleset pada koma penutup dan tipe frasa pertama.

---

## 6. Reproduksi dan Penggunaan

### 6.1 Pembuatan Lingkungan dan Uji *Smoke Run*

*Smoke run* memakai flag `--smoke` pada `prepare` (mengambil sampel deterministik `300` baris `train`, `150` `validation`, dan `150` `test` dari pool bersih dengan `seed=42`) dan menyimpan artefak terpisah di `outputs/smoke/`:

```powershell
python -m venv .venv --system-site-packages
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py --help
.venv\Scripts\python.exe run.py --output-dir outputs/smoke prepare --seed 42 --smoke
.venv\Scripts\python.exe run.py --output-dir outputs/smoke train --seed 42
.venv\Scripts\python.exe run.py --output-dir outputs/smoke evaluate
.venv\Scripts\python.exe run.py --output-dir outputs/smoke visualize
.venv\Scripts\python.exe run.py --output-dir outputs/smoke predict --input examples/inference.jsonl --output outputs/smoke/predictions/examples.jsonl
```

### 6.2 Perintah Eksperimen Penuh (Yang Benar-Benar Dijalankan)

```powershell
.venv\Scripts\python.exe run.py prepare --seed 42
.venv\Scripts\python.exe run.py train --seed 42
.venv\Scripts\python.exe run.py evaluate
.venv\Scripts\python.exe run.py visualize
.venv\Scripts\python.exe run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

### 6.3 Hasil Uji Inferensi (`examples/inference.jsonl` -> `outputs/predictions/examples.jsonl`)

Model dimuat ulang dalam proses baru dari `outputs/models/selected/` dan diuji pada 6 kasus kontrak (minimal, nama majemuk, tanda baca, organisasi dengan kurung, kalimat tanpa entitas, dan daftar token kosong `[]`):

- `ex-01-minimal`: `["Universitas", "Indonesia", "berada", "di", "Depok", "."]` -> `ORG("Universitas Indonesia")` `[0, 2)`, `LOC("Depok")` `[4, 5)`
- `ex-02-compound`: `["Presiden", "Joko", "Widodo", "mengunjungi", "Kementerian", "Perhubungan", "Republik", "Indonesia", "di", "Jakarta", "Pusat", "."]` -> `PER("Joko Widodo")` `[1, 3)`, `ORG("Kementerian Perhubungan Republik Indonesia di Jakarta Pusat")` `[4, 11)`
- `ex-03-punctuation`: `["Mohammad", "Hatta", "lahir", "di", "Bukittinggi", ",", "Sumatera", "Barat", "pada", "tahun", "1902", "."]` -> `PER("Mohammad Hatta")` `[0, 2)`, `LOC("Bukittinggi")` `[4, 5)`, `LOC("Sumatera Barat")` `[6, 8)`
- `ex-04-org-parens`: `["PT", "Kereta", "Api", "Indonesia", "(", "Persero", ")", "beroperasi", "di", "Pulau", "Jawa", "."]` -> `ORG("PT Kereta Api Indonesia")` `[0, 4)`, `LOC("Pulau Jawa")` `[9, 11)`
- `ex-05-no-entity`: `["Hujan", "ringan", "turun", ...]` -> `ORG("Hujan")` `[0, 1)` (*false positive* akibat bias kapital awal kalimat pada WikiAnn tanpa contoh negatif berentitas nol)
- `ex-06-empty`: `[]` -> `tags: []`, `entities: []`

Validasi skema masukan invalid juga terverifikasi menghasilkan galat dengan nomor baris dan penyebab (berkas kosong, JSON rusak di baris 2, dan field `tokens` hilang di baris 1).

### 6.4 Aplikasi Streamlit & Screenshot Halaman

Jalankan aplikasi interaktif bertema gelap ([.streamlit/config.toml](.streamlit/config.toml)) dengan perintah:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Seluruh halaman telah diverifikasi di browser desktop (`1440px`, tanpa *horizontal overflow*, input valid dan invalid diuji) dan tangkapan layar *full-page* tersimpan di:

- Halaman Inferensi Interaktif: [inference.png](outputs/screenshots/inference.png)
- Halaman Evaluasi & Model: [evaluation.png](outputs/screenshots/evaluation.png)
- Halaman Audit Data & Kasus Kesalahan: [data_audit.png](outputs/screenshots/data_audit.png)

### 6.5 Tautan Artefak Utama

- Titik masuk CLI & dependensi: [run.py](run.py), [requirements.txt](requirements.txt), [app.py](app.py)
- Audit & pembagian data: [data_audit.json](outputs/data_audit.json), [assignments.jsonl](outputs/splits/assignments.jsonl), [split_meta.json](outputs/splits/split_meta.json)
- Pelatihan & konfigurasi terkunci: [experiments.csv](outputs/training/experiments.csv), [selection.json](outputs/training/selection.json), [effective_config.json](outputs/effective_config.json)
- Model tersimpan: [outputs/models/baseline/](outputs/models/baseline/metadata.json), [outputs/models/selected/](outputs/models/selected/metadata.json)
- Evaluasi & prediksi: [final.json](outputs/metrics/final.json), [evaluation.jsonl](outputs/predictions/evaluation.jsonl), [examples.jsonl](outputs/predictions/examples.jsonl)
