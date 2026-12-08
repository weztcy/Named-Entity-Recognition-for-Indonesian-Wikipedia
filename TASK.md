# Named Entity Recognition for Indonesian Wikipedia

## 1. Tujuan dan definisi selesai

Deteksi batas dan tipe entitas orang (`PER`), organisasi (`ORG`), serta lokasi (`LOC`) dalam teks Wikipedia berbahasa Indonesia. Keluaran mencakup satu tag per token dan daftar rentang entitas yang dapat diperiksa kembali.

Kerjakan proyek dari direktori ini. Mulai dengan memeriksa data lokal, jalankan pelatihan dan evaluasi, muat ulang model untuk inferensi, lalu selesaikan visualisasi dan laporan. Simpan metrik dan contoh prediksi dari eksekusi yang benar-benar dijalankan. Jika model utama kalah dari baseline, laporkan perbandingan akhir apa adanya. Gunakan temuan dari validasi untuk membantu menjelaskan selisih.

## 2. Penyiapan lingkungan

1. Periksa versi Python, RAM, ruang disk, dan perangkat komputasi yang tersedia. Gunakan lingkungan virtual dengan versi Python yang kompatibel dengan dependensi proyek. Catat versi Python dan perangkat yang benar-benar dipakai.
2. Buat `requirements.txt` berisi dependensi yang dipakai beserta versinya. Gunakan `datasets` untuk membaca data lokal, pustaka pemodelan yang diperlukan untuk metode di bawah, dan pustaka plotting yang dapat berjalan tanpa antarmuka grafis.
3. Buat `run.py` sebagai titik masuk utama dengan subperintah `prepare`, `train`, `evaluate`, `visualize`, dan `predict`. Pisahkan implementasi ke modul jika membantu keterbacaan. Resolusikan lokasi data dan output dari direktori proyek ini. Sediakan opsi global `--output-dir` agar smoke run dan eksperimen terpisah dapat memakai lokasi keluaran sendiri.
4. Untuk smoke run, gunakan sejumlah kecil baris dari split train dan split tuning. Periksa bahwa pemuatan data, pelatihan singkat, penyimpanan model, pemuatan ulang, serta prediksi berjalan. Simpan hasil terpisah memakai `--output-dir outputs/smoke` dan dokumentasikan cara menentukan subset smoke run.

Contoh urutan perintah dari root proyek setelah kode dan dependensi tersedia.

```text
python -m pip install -r requirements.txt
python run.py --help
python run.py prepare --seed 42
python run.py train --seed 42
python run.py evaluate
python run.py visualize
python run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

Mulai dengan seed `42` dan simpan seed yang dijalankan di konfigurasi. Jika perlu membatasi komputasi, lakukan pilot sebelum pelatihan penuh. Tetapkan ukuran subset secara deterministik di dalam split masing-masing dan simpan ID yang digunakan. Pertahankan aturan pengelompokan dan prosedur evaluasi di bagian berikut. Jelaskan cakupan hasil dan ukuran aktual jika memakai subset.

## 3. Kontrak dataset

WikiAnn konfigurasi `id` menyediakan 20.000 urutan `train`, 10.000 `validation`, dan 10.000 `test`. Gunakan `tokens` sebagai input dan `ner_tags` sebagai label BIO. Ambil penamaan dan urutan tag dari metadata. Simpan asal setiap urutan memakai split dan indeks baris.

- Muat dataset lokal memakai `datasets.load_from_disk("dataset")`. Cocokkan split, kolom, tipe, dan ukuran awal dengan `dataset/manifest.json` serta metadata split. Catat nama sumber, konfigurasi, dan revisi.
- Kerjakan normalisasi, pembagian data, dan pembuatan fitur di kode proyek. Simpan seluruh turunan di luar `dataset/` agar salinan sumber tetap dapat dimuat ulang.
- Tetapkan ID stabil. Gunakan ID bawaan bila tersedia. Sertakan nama split asal dan indeks baris asal dalam tabel pembagian agar setiap contoh dapat ditelusuri.

## 4. Audit dan pembagian data

### Pemeriksaan

1. Cek token kosong, panjang `tokens` dan `ner_tags`, nilai tag yang tidak dikenal, serta transisi BIO. Validasi bahwa tag `I-X` mengikuti `B-X` atau `I-X` untuk tipe yang sama. Hitung kasus yang berbeda dan periksa contoh aslinya sebelum memutuskan perlakuan.
2. Ekstrak rentang entitas berdasarkan BIO. Hitung jumlah dan panjang entitas menurut tipe, status tanpa entitas, frekuensi tag, serta panjang urutan dalam token.
3. Hitung irisan berdasarkan tuple token yang sama persis. Data awal memiliki 1.341 urutan unik yang sama antara train dan test, serta 833 antara validation dan test. Bedakan urutan berulang dengan tag identik dari urutan berulang yang anotasinya berbeda.

### Split, duplikasi, dan kebocoran

1. Pakai split resmi dengan prioritas test, validation, lalu train. Pertahankan test resmi yang valid. Dari validation, keluarkan urutan yang juga ada di test. Dari train, keluarkan urutan yang juga ada pada validation tersaring atau test.
2. Di train, gabungkan duplikat dengan anotasi sama secara deterministik. Jika urutan yang sama memiliki anotasi konflik, keluarkan kelompok tersebut dari data latih dan catat jumlahnya. Laporkan konflik yang ditemukan pada evaluasi dan jelaskan perlakuannya.
3. Simpan jumlah urutan, jumlah token, dan dukungan entitas per tipe setelah penyaringan. Pastikan kunci urutan yang dipakai untuk pembagian bebas overlap sesuai aturan di atas.

### Artefak tahap prepare

- Simpan `outputs/data_audit.json` dengan skema, ukuran awal dan akhir, data kosong atau invalid, jumlah duplikasi dan overlap, aturan penyaringan, serta statistik yang diperlukan oleh visualisasi.
- Simpan `outputs/splits/assignments.jsonl` dengan `source_split`, `row_index`, `example_id`, dan `role` untuk setiap baris. Untuk baris yang dikeluarkan, cantumkan `reason`. Simpan seed dan identitas daftar pembagian agar train dan evaluate memuat daftar yang sama.
- Periksa bahwa data yang dipakai pada train, tuning, dan evaluasi akhir memiliki pembagian sesuai aturan di atas. Periksa kelas, label, atau kelompok yang diperlukan masih terwakili setelah penyaringan. Tetapkan keputusan sebelum memeriksa skor evaluasi akhir.

## 5. Preprocessing, baseline, dan pelatihan

### Preprocessing

1. Pertahankan tokenisasi asli serta bentuk kapitalisasi. Bentuk fitur token saat ini dan tetangga, huruf kecil sebagai fitur tambahan, awalan dan akhiran karakter, judul atau huruf besar, digit, tanda baca, serta posisi awal dan akhir urutan.
2. Gunakan abstraksi yang sama untuk mengubah tag BIO menjadi daftar rentang pada evaluasi dan inferensi. Jika mencoba transformer, selaraskan subtoken dengan indeks token asli, pilih aturan agregasi dan masking yang konsisten, lalu hasilkan kembali satu tag per token.

### Eksperimen dan pemilihan model

1. Bangun baseline kamus token ke tag mayoritas berdasarkan train, dengan fallback `O` untuk token yang tidak dikenal. Terapkan aturan BIO yang deterministik, misalnya mengubah `I-X` tanpa pendahulu yang sah menjadi `B-X`.
2. Latih linear-chain CRF dengan fitur lokal dan tag pada urutan utuh. Bandingkan fitur dasar dengan penambahan konteks dan afiks atau uji beberapa pengaturan regularisasi.
3. Terapkan validasi BIO pada keluaran model. Pilih model dan konfigurasi berdasarkan micro-F1 tingkat entitas pada validation. Jika menguji model token classification tambahan, masukkan hasil validation ke tabel yang sama.

- Latih baseline dan kandidat pada data train yang ditetapkan. Fit transformasi yang mempelajari statistik, kosakata, bobot, atau parameter di train. Pakai validasi untuk pemilihan kandidat, hyperparameter, ambang, checkpoint, dan aturan decoding. Kunci konfigurasi sebelum tahap evaluasi akhir.
- Catat setiap eksperimen di `outputs/training/experiments.csv`, termasuk nama model, parameter, jumlah contoh, seed, durasi, metrik validasi, dan status. Catat peringatan seperti kegagalan konvergensi atau checkpoint yang berhenti lebih awal. Simpan keputusan dan alasan pemilihan di `outputs/training/selection.json`.
- Simpan baseline yang dapat dijalankan ulang dan model terpilih di `outputs/models/`. Sertakan preprocessing, tokenizer atau kosakata, daftar label, ambang, serta pengaturan decoding jika dipakai. Jika baseline tidak memerlukan bobot, simpan konfigurasi dan aturan yang cukup untuk menjalankannya kembali. Simpan konfigurasi efektif di `outputs/effective_config.json`, termasuk revisi data dan referensi pembagian.
- Jika suatu tahap gagal, simpan catatan penyebab dan konfigurasi. Lanjutkan dengan konfigurasi yang layak atau checkpoint lengkap. Gunakan satu pasangan model dan pembagian yang jelas ketika menghasilkan prediksi, metrik, dan grafik akhir.

## 6. Evaluasi akhir dan pemeriksaan kesalahan

1. Pakai evaluasi entitas strict IOB2. Sebuah prediksi benar jika label tipe serta indeks awal dan akhir cocok dengan anotasi. Hitung micro-precision, micro-recall, dan micro-F1 seluruh entitas, serta precision, recall, F1, dan dukungan per tipe.
2. Identifikasi kesalahan batas dengan tipe sama, kesalahan tipe dengan batas sama, rentang lain yang bertumpang tindih, entitas terlewat, dan prediksi tanpa pasangan. Cocokkan prediksi dan referensi satu kali per rentang saat meringkas kategori dan catat urutan prioritasnya.
3. Tinjau contoh entitas satu token dan beberapa token serta contoh dengan entitas berdekatan. Laporkan jumlah dan kualitas contoh dengan panjang yang berbeda.

- Jalankan baseline dan model terpilih pada ID evaluasi akhir yang sama setelah keputusan dikunci. Beri nama split yang benar pada semua tabel dan grafik. Laporkan jumlah contoh yang mendasari setiap metrik atau kelompok.
- Simpan angka akhir di `outputs/metrics/final.json`. Simpan satu baris per contoh per model di `outputs/predictions/evaluation.jsonl`, dengan ID, model, split, target, keluaran, dan skor yang diperlukan untuk menghitung ulang metrik. Catat aturan pembulatan, satuan, dan kelompok tanpa dukungan.
- Pilih contoh pemeriksaan dengan aturan yang dicatat. Sertakan contoh berhasil dan gagal sejauh tersedia, kaitkan temuan dengan hipotesis yang dapat diperiksa, dan bedakan pengamatan kualitatif dari hasil metrik agregat.

## 7. Inferensi dari model tersimpan

- Masukan minimal adalah `{"tokens":["Universitas","Indonesia","berada","di","Depok","."]}`. Kembalikan `tags` dan `entities` dengan `start_token` inklusif, `end_token` eksklusif, `type`, dan token atau teks entitas.
- Uji urutan dengan nama majemuk, tanda baca, urutan tanpa entitas, dan daftar kosong. Periksa panjang `tags` sama dengan panjang input, seluruh rentang valid, dan urutan BIO sah.

- Buat `examples/inference.jsonl` dengan contoh buatan baru yang sesuai skema. Jalankan `predict` dalam proses baru dan periksa format serta jumlah keluaran sesuai input valid.
- Berikan pesan yang mencantumkan nomor baris dan penyebab jika input kosong atau skemanya salah. Gunakan artefak tersimpan untuk menjalankan preprocessing, pemetaan label, ambang, dan decoding yang sama dengan evaluasi.

## 8. Visualisasi PNG wajib

| Berkas | Isi |
|---|---|
| `01_entity_type_counts.png` | Dukungan PER, ORG, dan LOC per split setelah penyaringan. |
| `02_entity_lengths.png` | Distribusi panjang entitas dalam token menurut tipe. |
| `03_entity_metrics.png` | Precision, recall, dan F1 per tipe pada test, dengan dukungan serta metrik mikro. |
| `04_entity_errors.png` | Jumlah kategori kesalahan rentang dan tipe berdasarkan prosedur pencocokan yang dicatat. |

Hasilkan gambar dengan `python run.py visualize` dari audit, prediksi, dan metrik yang tersimpan. Simpan setiap gambar sebagai PNG di `outputs/figures/`. Beri judul, satuan, label sumbu, legenda, dan nama split sesuai kebutuhan. Pastikan gambar dapat dibuka, angka cocok dengan artefak sumber, dan panel, label, serta legenda terbaca utuh pada ukuran ekspor. Masukkan gambar yang paling informatif ke laporan dan tautkan PNG lainnya memakai path relatif.

## 9. Aplikasi Streamlit wajib

1. Buat aplikasi Streamlit sebagai bagian wajib dari proyek agar pengguna dapat mencoba inferensi dengan input sendiri dan melihat hasilnya secara interaktif.
2. Pakai model, preprocessing, dan ambang atau decoding yang disimpan oleh pipeline. Sediakan validasi input, pesan kesalahan yang terbaca, dan hasil yang sesuai kontrak inferensi. Gunakan `.streamlit/config.toml` dengan tema berikut.

   ```toml
   [theme]
   base = "dark"
   ```

3. Jalankan aplikasi dengan perintah yang didokumentasikan, misalnya `python -m streamlit run app.py`. Buka setiap halaman di browser pada ukuran desktop, coba input valid dan invalid, serta periksa navigasi dan tampilan tema gelap.
4. Inventarisasi semua halaman yang dapat diakses. Pada setiap halaman, tampilkan hasil representatif, tunggu grafik dan konten dinamis selesai dirender, buka bagian yang diperlukan, lalu gulir untuk memuat konten yang muncul saat digulir. Atur teks, tabel, dan grafik agar semua konten penting dapat terlihat tanpa gulir horizontal atau panel internal yang menyembunyikan hasil.
5. Ambil satu screenshot PNG *full-page* untuk setiap halaman, dari bagian teratas sampai terbawah. Simpan sebagai `outputs/screenshots/<nama-halaman>.png`. Buka kembali setiap gambar dan cek bagian atas, tengah, dan bawah untuk memastikan konten lengkap, terbaca, serta bebas dari bagian terpotong, tumpang tindih, atau pemuatan yang belum selesai. Ulangi tangkapan jika ada masalah. Tautkan seluruh screenshot dan sebutkan cara menjalankan aplikasi di laporan.

## 10. Isi final_report.md

Buat `final_report.md` di root proyek setelah menjalankan eksperimen. Sertakan bagian berikut.

1. **Ringkasan hasil** — tujuan, model terpilih, metrik utama aktual, dan temuan terpenting.
2. **Data dan pembagian** — sumber, revisi, skema, tabel ukuran sebelum dan sesudah penyaringan, strategi split, dan hasil audit risiko kebocoran.
3. **Metode** — preprocessing, baseline, kandidat, pengaturan pelatihan, perangkat, seed, prosedur pemilihan, dan alasan keputusan.
4. **Hasil evaluasi** — tabel baseline dan model terpilih, ukuran setiap split, metrik utama dan pendukung, serta selisih performa. Pisahkan hasil validasi dari hasil evaluasi akhir. Jika evaluasi tidak dapat menghitung metrik tertentu, jelaskan sebabnya.
5. **Visualisasi dan pemeriksaan kesalahan** — gambar PNG, interpretasi yang terhubung dengan grafik, contoh prediksi dan referensi, serta pola kesalahan dan keterbatasan.
6. **Reproduksi dan penggunaan** — perintah lengkap yang benar-benar dipakai, contoh inferensi, tautan artefak utama. Sertakan perintah menjalankan aplikasi Streamlit dan tautan ke seluruh screenshot.

## 11. Pemeriksaan sebelum selesai

- [ ] `prepare`, `train`, `evaluate`, `visualize`, dan `predict` telah dijalankan dari root proyek dengan konfigurasi yang dicatat.
- [ ] Pembagian data, ukuran aktual, dan semua penyaringan dapat ditelusuri melalui artefak. Evaluasi membandingkan model pada ID yang sama dengan keputusan yang dikunci dari validasi.
- [ ] Baseline dan model terpilih menghasilkan prediksi evaluasi. Metrik dapat dihitung ulang dari prediksi dan konfigurasi evaluator.
- [ ] Model yang dimuat ulang dapat memproses contoh baru dalam proses terpisah. Pemeriksaan spesifik proyek di bagian inferensi telah dijalankan.
- [ ] Semua visualisasi wajib berupa PNG yang sudah dibuka dan diperiksa. `final_report.md` memuat angka aktual dan tautan lokalnya dapat dibuka.
- [ ] Aplikasi Streamlit tersedia, dapat dijalankan, dan memakai tema gelap, semua halaman telah diuji, dan setiap halaman memiliki screenshot PNG *full-page* yang utuh.
