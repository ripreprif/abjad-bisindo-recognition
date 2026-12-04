# Pengenal Abjad Isyarat BISINDO

Aplikasi web berbasis **Streamlit** untuk mengenali **huruf A–Z Bahasa Isyarat Indonesia (BISINDO)** dari satu foto tangan, lengkap dengan visualisasi kerangka tangan, skor keyakinan, 3 kandidat teratas, serta penjelasan alur keputusan. Dibuat untuk tugas mata kuliah Kecerdasan Buatan (Computer Vision).

---

## Arsitektur & Cara Kerja

```text
Foto (Upload / Kamera Timer)
  └─► Validasi & Resize (ai_core.baca_gambar)
        └─► MediaPipe HandLandmarker (21 titik × maks. 2 tangan, urut kiri→kanan)
              └─► Normalisasi 84 fitur (pusat & skala seragam)
                    └─► [Pipeline Model] +231 fitur jarak → StandardScaler → Calibrated SVM
                          └─► Prediksi Top-3 Huruf + Skor Keyakinan + Kerangka Tangan
```

MediaPipe hanya bertugas mendeteksi koordinat 21 titik sendi per tangan; ia tidak memahami abjad BISINDO. Pengetahuan BISINDO berasal dari model **Support Vector Machine (SVM)** yang dilatih menggunakan dataset berlabel A–Z.

### Ekstraksi Fitur (`ai_core.py`)
1. **84 Fitur Dasar (`hitung_fitur`)**: Koordinat `(x, y)` dari 21 titik sendi untuk maksimal 2 tangan (`2 × 21 × 2 = 84` angka). Seluruh titik dipusatkan terhadap rata-rata posisi dan diskalakan terhadap rentang maksimum agar posisi dan ukuran tangan di foto tidak memengaruhi hasil. Jika hanya 1 tangan terdeteksi, slot tangan kedua diisi `0`.
2. **231 Fitur Jarak (`tambah_jarak`)**: Dihitung otomatis di dalam *pipeline* model (`PAKAI_FITUR_JARAK = True` di `latih_model.py`) dari 11 titik penting per tangan (pergelangan, pangkal jari, dan ujung jari — total 22 titik untuk 2 tangan, menghasilkan $\binom{22}{2} = 231$ jarak Euclidean berpasangan). Fitur jarak ini membuat model lebih tahan terhadap variasi kemiringan tangan maupun perbedaan kamera/subjek.

---

## Fitur Aplikasi (`app.py`)

Aplikasi memiliki 3 halaman utama pada menu samping (*sidebar*):

1. **Beranda**
   - Ringkasan fungsi aplikasi dengan ilustrasi SVG kerangka 21 titik tangan.
   - Panduan penggunaan dan tips pengambilan foto yang baik.
   - Daftar huruf yang dikenali oleh model (`A–Z`).
2. **Uji coba**
   - **Sumber gambar**:
     - *Upload foto* (JPG/JPEG/PNG, maks. 5 MB, min. 100 piksel).
     - *Foto dari kamera* menggunakan komponen kustom (`komponen_kamera/index.html`) dengan timer otomatis 4 detik (**Pose, 1, 2, 3**) sehingga pengguna bisa berpose dengan kedua tangan tanpa menyentuh mouse.
   - **Pengaturan skenario**:
     - *Ambang keyakinan minimum (%)* (default `60%`): hasil di bawah ambang ditandai **Ragu-ragu**.
     - *Sensitivitas deteksi tangan* (`0.1–0.9`, default `0.3`): mengatur `min_hand_detection_confidence` dan `min_hand_presence_confidence` MediaPipe.
   - **Hasil & Penjelasan**:
     - Foto dengan gambar kerangka tangan (hijau-merah).
     - Lensa skor keyakinan, 3 kandidat huruf teratas, peringatan jika hanya 1 tangan terdeteksi, serta panel *expander* **"Bagaimana hasil ini didapat?"**.
     - **Riwayat skenario** yang mencatat seluruh percobaan, lengkap dengan tombol **Skenario baru** (reset input tanpa menghapus riwayat) dan **Hapus riwayat**.
3. **Tentang dan keterbatasan**
   - Diagram alur sistem dan daftar keterbatasan model.

---

## Struktur Folder

```text
BISINDO-Recognition/
├── app.py                     # Antarmuka web Streamlit (Beranda, Uji coba, Tentang)
├── ai_core.py                 # Modul inti AI: validasi, deteksi MediaPipe, fitur, prediksi, visualisasi
├── styles.css                 # Gaya tampilan (liquid glass, tema terang)
├── diagnosa_deteksi.py        # Diagnosa deteksi dataset & ekstraksi -> data/processed/landmarks.csv
├── latih_model.py             # Pelatihan SVM, validasi silang per blok foto, kalibrasi skor, & evaluasi
├── komponen_kamera/           # Komponen kamera HTML/JS dengan timer 4 detik
│   └── index.html
├── .streamlit/
│   └── config.toml            # Konfigurasi tema dan batas unggah (5 MB)
├── data/
│   ├── raw/.../A..Z/          # Dataset foto mentah per huruf
│   └── processed/             # landmarks.csv (dihasilkan oleh diagnosa_deteksi.py)
├── hasil/                     # confusion_matrix.png (dihasilkan oleh latih_model.py)
└── models/
    ├── hand_landmarker.task   # Model MediaPipe Hand Landmarker
    └── bisindo_svm.joblib     # Pipeline model SVM terkalibrasi
```

---

## Dependensi

- **Python** `>= 3.12`
- **streamlit** `>= 1.40` (membutuhkan `st.container(key=...)` dan `st.rerun`)
- **mediapipe** `>= 0.10` (API `HandLandmarker`)
- **opencv-python** `>= 4.8`
- **scikit-learn** `>= 1.3` (`SVC`, `CalibratedClassifierCV`, `GridSearchCV`, `GroupKFold`, `GroupShuffleSplit`)
- **pandas** `>= 2.0`
- **numpy** `>= 1.26`
- **matplotlib** `>= 3.8`
- **joblib**

---

## Persiapan & Instalasi

1. Buat dan aktifkan virtual environment (Python 3.12+):
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install streamlit mediapipe opencv-python scikit-learn pandas numpy matplotlib joblib
   ```
2. Unduh model MediaPipe Hand Landmarker ke `models/hand_landmarker.task`:
   ```
   https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
   ```
3. Ekstrak dataset BISINDO ke `data/raw/...` sehingga folder `A` sampai `Z` berada langsung di dalamnya, lalu sesuaikan `DATA_DIR` di `diagnosa_deteksi.py`.

---

## Cara Menjalankan

Buka `diagnosa_deteksi.py` dan `latih_model.py` di VS Code, lalu jalankan **cell demi cell** (tombol *Run Cell* di atas tiap `# %%`).

| Urutan | File / Perintah | Output |
|---|---|---|
| 1 | `diagnosa_deteksi.py` (cell 1–5) | `data/processed/landmarks.csv` |
| 2 | `latih_model.py` (cell 1–5) | `models/bisindo_svm.joblib` dan `hasil/confusion_matrix.png` |
| 3 | `streamlit run app.py` | Aplikasi web di `http://localhost:8501` |

> Buka aplikasi melalui `localhost` agar browser mengizinkan akses kamera.

---

## Catatan Teknis Pelatihan & Evaluasi

- **Evaluasi jujur tanpa kebocoran data (*data leakage*)**: Foto dengan nomor berurutan dalam dataset sangat mirip/hampir kembar. Oleh karena itu, `latih_model.py` mengelompokkan data per **blok 20 nomor foto** (`GroupShuffleSplit` & `GroupKFold`) sehingga foto dari blok yang sama tidak terbagi ke data latih dan data uji sekaligus. Skrip juga menghitung akurasi pembagian acak (`train_test_split`) sebagai pembanding.
- **Strategi cadangan deteksi**: Pada `diagnosa_deteksi.py` (cell 4), gambar yang gagal terdeteksi pada pengaturan standar (`0.3`) dicoba ulang secara berurutan dengan ambang longgar (`0.1`), pemotongan bagian tengah 70% yang diperbesar 2× (`potong_tengah`), serta kombinasi keduanya.
- **Kalibrasi probabilitas**: Model akhir dilatih pada seluruh data menggunakan `CalibratedClassifierCV(..., cv=3)` agar `predict_proba()` menghasilkan skor keyakinan yang terkalibrasi.
- **Eksperimen fitur jarak**: Pengaruh fitur jarak dapat dibandingkan dengan mengubah `PAKAI_FITUR_JARAK = True/False` di `latih_model.py`.

---

## Hasil Evaluasi (Isi dari Output Anda)

| Metrik | Nilai |
|---|---|
| Gambar terproses | … dari … |
| Akurasi uji (per blok foto) | … |
| Akurasi pembagian acak (pembanding) | … |
| Pasangan huruf paling tertukar | … |

---

## Keterbatasan

- Dataset menggunakan kamera *fisheye*, sehingga tampilan dan proporsi tangan pada webcam biasa dapat berbeda.
- Huruf dua tangan yang saling menumpuk atau menyatu berpotensi gagal terdeteksi oleh MediaPipe.
- Aplikasi mengenali satu huruf statis per foto; belum mendukung pengenalan kata atau gerakan berkelanjutan.
- Skor keyakinan merupakan estimasi probabilitas model, bukan jaminan kebenaran mutlak.

---

- *Dataset: BISINDO (Mendeley Data) https://data.mendeley.com/datasets/4xnkvr88tk/1*
- *Deteksi tangan: Google MediaPipe Hand Landmarker*
