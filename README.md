# Pengenal Abjad Isyarat BISINDO

Aplikasi web yang mengenali **huruf A–Z Bahasa Isyarat Indonesia (BISINDO)** dari satu foto tangan, lengkap dengan skor keyakinan dan penjelasan hasilnya. Dibuat untuk tugas mata kuliah Kecerdasan Buatan (Computer Vision).

## Cara kerja

```
Foto → MediaPipe (21 titik sendi × 2 tangan) → normalisasi + fitur jarak → SVM → huruf + skor
```

MediaPipe hanya menandai posisi sendi jari, ia tidak tahu BISINDO. Pengetahuan BISINDO ada di model SVM yang dilatih dari dataset berlabel A–Z.

## Fitur aplikasi

| Syarat tugas | Wujudnya |
|---|---|
| Beranda dan petunjuk | Halaman **Beranda** |
| Form masukan + validasi | Upload foto atau kamera dengan timer (Pose, 1, 2, 3); validasi format, ukuran, file rusak, tangan tidak terdeteksi |
| Modul inti AI | `ai_core.py` |
| Hasil dan penjelasan | Huruf, skor keyakinan, 3 kandidat teratas, kerangka tangan, alur keputusan, keterbatasan |
| Jalankan ulang | Tombol **Skenario baru** dan tabel **Riwayat** |

## Struktur folder

```
BISINDO-Recognition/
├── app.py                  # tampilan aplikasi (Streamlit)
├── ai_core.py              # modul inti AI: deteksi tangan, fitur, prediksi
├── styles.css              # gaya tampilan (liquid glass, tema terang)
├── diagnosa_deteksi.py     # ekstraksi titik tangan dari dataset -> landmarks.csv
├── latih_model.py          # melatih dan menyimpan model
├── komponen_kamera/        # kamera dengan timer 4 detik
├── .streamlit/config.toml  # tema dan batas unggah 5 MB
├── data/raw/.../A..Z/      # dataset (foto per huruf)
├── data/processed/         # landmarks.csv (dibuat otomatis)
└── models/                 # hand_landmarker.task + bisindo_svm.joblib
```

## Dependensi
# Dependensi proyek (Python 3.12). Pasang dengan:  pip install -r requirements.txt
# Angka = versi minimum yang dibutuhkan kode. Versi yang dipakai saat pengembangan ada di README.
streamlit>=1.40         # aplikasi web (butuh st.container(key=...) dan st.rerun)
mediapipe>=0.10         # deteksi 21 titik tangan (API HandLandmarker)
opencv-python>=4.8      # baca gambar, kamera, gambar kerangka
numpy>=1.26
pandas>=2.0
scikit-learn>=1.3       # SVM, kalibrasi skor, pencarian parameter
matplotlib>=3.8         # confusion matrix dan contoh gambar

## Persiapan

1. Python 3.12, lalu buat dan aktifkan lingkungan virtual:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install streamlit mediapipe opencv-python scikit-learn pandas numpy matplotlib
   ```
2. Unduh model tangan MediaPipe ke `models/hand_landmarker.task`:
   `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
3. Ekstrak dataset BISINDO ke `data/raw/...` sehingga folder `A` sampai `Z` ada langsung di dalamnya. Sesuaikan `DATA_DIR` di `diagnosa_deteksi.py`.

## Menjalankan

Buka `diagnosa_deteksi.py` dan `latih_model.py` di VS Code, lalu jalankan **cell demi cell** (tombol *Run Cell* di atas tiap `# %%`).

| Urutan | File | Hasil |
|---|---|---|
| 1 | `diagnosa_deteksi.py` (cell 1–5) | `data/processed/landmarks.csv` |
| 2 | `latih_model.py` (cell 1–5) | `models/bisindo_svm.joblib` dan `hasil/confusion_matrix.png` |
| 3 | `streamlit run app.py` | Aplikasi di `http://localhost:8501` |

Buka aplikasi lewat `localhost` supaya browser mengizinkan kamera.

## Catatan penting

- **Evaluasi jujur.** Foto bernomor berdekatan hampir kembar, jadi data dibagi per **blok 20 nomor foto**. Akurasi uji lebih rendah daripada pembagian acak, tetapi lebih mendekati kenyataan.
- **Gambar yang gagal terdeteksi** dicoba ulang dengan ambang longgar dan perbesaran bagian tengah (`diagnosa_deteksi.py` cell 4).
- **Fitur jarak** antar titik penting bisa dinyalakan atau dimatikan lewat `PAKAI_FITUR_JARAK` di `latih_model.py` untuk dibandingkan.

## Hasil (isi dari output Anda)

| Ukuran | Nilai |
|---|---|
| Gambar terproses | … dari … |
| Akurasi uji (per blok foto) | … |
| Akurasi pembagian acak (pembanding) | … |
| Pasangan huruf paling tertukar | … |

## Keterbatasan

- Dataset memakai kamera fisheye, sehingga hasil di webcam bisa berbeda.
- Huruf dua tangan yang saling menyatu bisa gagal terdeteksi.
- Satu huruf per foto; belum mengenali kata atau gerakan.
- Skor keyakinan adalah perkiraan model, bukan jaminan.

Dataset: BISINDO (Mendeley Data). Deteksi tangan: Google MediaPipe Hand Landmarker.