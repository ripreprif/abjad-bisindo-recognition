"""Aplikasi Pengenal Abjad Isyarat BISINDO.

Jalankan dengan: streamlit run app.py

File-file proyek:
  app.py            -> tampilan aplikasi (file ini)
  ai_core.py        -> modul inti AI: deteksi tangan, fitur, prediksi huruf
  styles.css        -> gaya liquid glass tema terang
  komponen_kamera/  -> kamera dengan timer 4 detik (Pose, 1, 2, 3)
"""
import base64
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import ai_core as ai

FOLDER = Path(__file__).parent
st.set_page_config(page_title="Pengenal Abjad BISINDO", page_icon=":material/waving_hand:", layout="wide")


# ======================================================================
# 1. ALAT BANTU TAMPILAN
# ======================================================================
def tampil(html):
    """Tampilkan HTML. Spasi awal tiap baris dibuang agar Markdown tidak mengira ini blok kode."""
    st.markdown(" ".join(baris.strip() for baris in html.splitlines()), unsafe_allow_html=True)


def persen(nilai):
    """Format angka gaya Indonesia: 82.4 -> '82,4'."""
    return f"{nilai:.1f}".replace(".", ",")


# Pasang gaya liquid glass dari styles.css
st.markdown(f"<style>{(FOLDER / 'styles.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Kamera dengan timer: komponen kecil di folder komponen_kamera/
kamera_timer = components.declare_component("kamera_timer", path=str(FOLDER / "komponen_kamera"))

# 21 titik kerangka tangan terbuka untuk ilustrasi beranda (kotak gambar 200 x 210)
TITIK_TANGAN = [
    (100, 196), (72, 172), (52, 146), (38, 122), (28, 100),     # pergelangan + ibu jari
    (78, 122), (72, 88), (68, 64), (65, 42),                    # telunjuk
    (100, 116), (100, 78), (100, 52), (100, 28),                # jari tengah
    (121, 122), (127, 88), (131, 66), (134, 46),                # jari manis
    (140, 136), (151, 110), (158, 92), (164, 76),               # kelingking
]


def svg_tangan():
    """Gambar SVG kerangka tangan: garis sambungan + 21 titik."""
    garis = "".join(
        f'<path class="tangan__garis" pathLength="1" style="--i:{i}" '
        f'd="M{TITIK_TANGAN[a][0]} {TITIK_TANGAN[a][1]}L{TITIK_TANGAN[b][0]} {TITIK_TANGAN[b][1]}"/>'
        for i, (a, b) in enumerate(ai.SAMBUNGAN)
    )
    titik = "".join(
        f'<circle class="tangan__titik" style="--i:{i}" cx="{x}" cy="{y}" r="4.5"/>'
        for i, (x, y) in enumerate(TITIK_TANGAN)
    )
    return (f'<svg class="tangan" viewBox="0 0 200 210" role="img" '
            f'aria-label="Ilustrasi kerangka tangan dengan 21 titik sendi">{garis}{titik}</svg>')


# ======================================================================
# 2. PERSIAPAN: model AI dan data sesi
# ======================================================================
if not ai.MODEL_PATH.exists() or not ai.HAND_MODEL.exists():
    st.error("File model belum lengkap. Pastikan `models/bisindo_svm.joblib` dan "
             "`models/hand_landmarker.task` ada.")
    st.stop()


@st.cache_resource          # dimuat sekali saja, bukan setiap kali halaman diperbarui
def ambil_model():
    return ai.muat_model()


@st.cache_resource
def ambil_detektor(sensitivitas):
    return ai.buat_detektor(sensitivitas)


model = ambil_model()
if not hasattr(model, "predict_proba"):
    st.error("Model belum bisa memberi skor keyakinan. Latih ulang model dengan skor "
             "(lihat panduan di notebook), lalu simpan lagi.")
    st.stop()

if "riwayat" not in st.session_state:
    st.session_state.riwayat = []       # catatan semua skenario yang sudah dijalankan
if "kunci" not in st.session_state:
    st.session_state.kunci = 0          # dinaikkan saat "Skenario baru" supaya input kosong lagi


# ======================================================================
# 3. HALAMAN BERANDA: fungsi dan cara pakai aplikasi
# ======================================================================
def halaman_beranda():
    tampil(f"""
    <section class="kaca hero">
    <div>
    <h1>Kenali huruf isyarat BISINDO dari satu foto</h1>
    <p>Foto tangan diubah menjadi kerangka 21 titik, lalu model AI menebak huruf A sampai Z
    beserta tingkat keyakinannya.</p>
    </div>
    {svg_tangan()}
    </section>
    """)

    tampil("""
    <div class="bantuan">
    <section class="kaca">
    <h2>Cara menggunakan</h2>
    <ol>
    <li>Buka menu <b>Uji coba</b> di panel kiri.</li>
    <li>Pilih sumber gambar (upload foto atau kamera dengan timer), lalu atur skenario.</li>
    <li>Tekan <b>Kenali huruf</b> (atau tunggu hitungan timer selesai) dan baca hasilnya.</li>
    <li>Ubah pengaturan atau ganti foto untuk mencoba skenario lain. Semua hasil tercatat di riwayat.</li>
    </ol>
    </section>
    <section class="kaca">
    <h2>Tips foto yang baik</h2>
    <ul>
    <li>Tangan terlihat jelas dan tidak terpotong.</li>
    <li>Cahaya cukup dan tidak membelakangi lampu atau jendela.</li>
    <li>Pakai dua tangan jika huruf tersebut memang memakai dua tangan.</li>
    <li>Format JPG atau PNG, maksimal 5 MB.</li>
    </ul>
    </section>
    </div>
    """)

    huruf = "".join(f"<li>{h}</li>" for h in model.classes_)
    tampil(f'<section class="kaca"><h2>Huruf yang dikenali</h2><ul class="huruf-daftar">{huruf}</ul></section>')


# ======================================================================
# 4. HALAMAN UJI COBA: form masukan -> proses AI -> hasil -> riwayat
# ======================================================================
def form_skenario():
    """Form masukan: sumber gambar dan pengaturan. Mengembalikan pilihan pengguna beserta fotonya."""
    sumber = st.radio("Sumber gambar", ["Upload foto", "Foto dari kamera"], horizontal=True)

    kolom1, kolom2 = st.columns(2)
    ambang = kolom1.slider("Ambang keyakinan minimum (%)", 0, 100, 60,
                           help="Hasil dengan skor di bawah angka ini ditandai ragu-ragu.")
    sensitivitas = kolom2.slider("Sensitivitas deteksi tangan", 0.1, 0.9, 0.3, 0.1,
                                 help="Makin kecil, tangan makin mudah terdeteksi (tapi bisa salah deteksi).")

    kunci = st.session_state.kunci
    data_foto, nama_file, waktu_foto = None, "", None      # kosong sampai pengguna memilih foto

    if sumber == "Upload foto":
        berkas = st.file_uploader("Pilih foto (JPG/PNG)", key=f"unggah_{kunci}")
        if berkas:
            data_foto, nama_file = berkas.getvalue(), berkas.name
    else:
        st.caption("Tekan Mulai timer, lalu bentuk huruf. Hitungan: Pose, 1, 2, 3. "
                   "Foto diambil dan dikenali otomatis, tanpa perlu menyentuh mouse.")
        hasil_kamera = kamera_timer(key=f"kamera_{kunci}", default=None)
        if hasil_kamera:       # foto dikirim sebagai teks base64, ubah kembali jadi data gambar
            data_foto = base64.b64decode(hasil_kamera["gambar"].split(",", 1)[1])
            nama_file, waktu_foto = "kamera.jpg", hasil_kamera["waktu"]

    return sumber, ambang, sensitivitas, data_foto, nama_file, waktu_foto


def tombol_aksi():
    """Tiga tombol. Mengembalikan True kalau 'Kenali huruf' ditekan."""
    t1, t2, t3, _ = st.columns([1, 1, 1, 2], gap="small")
    proses = t1.button("Kenali huruf", type="primary")
    if t2.button("Skenario baru"):          # kosongkan input, riwayat tetap
        st.session_state.kunci += 1
        st.rerun()
    if t3.button("Hapus riwayat"):
        st.session_state.riwayat = []
        st.rerun()
    return proses


def proses_gambar(data_foto, nama_file, sumber, ambang, sensitivitas):
    """Satu skenario: validasi input -> deteksi tangan -> prediksi huruf -> tampilkan -> catat."""
    # a) Validasi input; pesan error menjelaskan cara memperbaikinya
    if data_foto is None:
        st.error("Belum ada gambar. Upload foto atau ambil foto dari kamera dulu.")
        return
    try:
        gambar = ai.baca_gambar(data_foto, nama_file)
    except ValueError as e:
        st.error(f"Input tidak valid: {e}")
        return

    # b) Modul inti AI (lihat ai_core.py)
    tangan = ai.deteksi_tangan(gambar, ambil_detektor(sensitivitas))
    if not tangan:
        st.warning("Tidak ada tangan yang terdeteksi. Coba foto yang lebih terang, tangan lebih "
                   "dekat, atau turunkan nilai sensitivitas.")
        return
    top3 = ai.prediksi_top3(model, ai.hitung_fitur(tangan))
    huruf, skor = top3[0]
    diterima = skor * 100 >= ambang

    # c) Tampilkan hasil dan catat ke riwayat
    tampilkan_hasil(gambar, tangan, top3, ambang, diterima)
    st.session_state.riwayat.append({
        "No": len(st.session_state.riwayat) + 1,
        "Sumber": sumber,
        "Ambang (%)": ambang,
        "Sensitivitas": sensitivitas,
        "Jumlah tangan": len(tangan),
        "Huruf": huruf,
        "Skor (%)": round(skor * 100, 1),
        "Status": "Diterima" if diterima else "Ragu-ragu",
    })


def tampilkan_hasil(gambar, tangan, top3, ambang, diterima):
    """Panel hasil: foto + kerangka, huruf dalam lensa, 3 kandidat, status, dan penjelasan."""
    huruf, skor = top3[0]
    with st.container(key="pane-hasil"):
        st.subheader("Hasil")
        kiri, kanan = st.columns(2)

        with kiri:
            st.image(ai.gambar_kerangka(gambar, tangan), caption="Kerangka tangan yang terdeteksi")

        with kanan:
            baris = "".join(
                f'<li style="--p:{p * 100:.1f}"><span class="peringkat__huruf">{h}</span>'
                f'<span class="peringkat__bar" aria-hidden="true"></span>'
                f'<span class="peringkat__nilai">{persen(p * 100)}%</span></li>'
                for h, p in top3
            )
            tampil(f"""
            <div class="hasil">
            <div>
            <div class="lensa" style="--p:{skor * 100:.1f}" role="img"
            aria-label="Huruf {huruf}, skor keyakinan {persen(skor * 100)} persen">
            <span class="lensa__huruf" aria-hidden="true">{huruf}</span>
            </div>
            <p class="hasil__skor">{persen(skor * 100)}% yakin<small>Huruf terdeteksi</small></p>
            </div>
            <div>
            <p class="hasil__judul">Tiga kandidat teratas</p>
            <ol class="peringkat">{baris}</ol>
            </div>
            </div>
            """)

        if diterima:
            st.success(f"Hasil diterima: skor di atas ambang {ambang}%.")
        else:
            st.warning(f"Model ragu-ragu: skor di bawah ambang {ambang}%. Coba foto yang lebih jelas.")
        if len(tangan) == 1:
            st.info("Hanya 1 tangan terdeteksi. Banyak huruf BISINDO memakai dua tangan, "
                    "jadi hasil bisa kurang tepat.")

        with st.expander("Bagaimana hasil ini didapat?"):
            st.markdown(
                f"1. **Deteksi tangan:** MediaPipe menemukan **{len(tangan)} tangan**, masing-masing 21 titik sendi.\n"
                "2. **Normalisasi:** titik dipusatkan dan diskalakan agar posisi dan ukuran tangan di foto "
                "tidak memengaruhi hasil.\n"
                "3. **Klasifikasi:** 84 angka (2 tangan × 21 titik × x,y) dimasukkan ke model SVM, yang memberi "
                "skor untuk tiap huruf.\n"
                f"4. **Aturan keputusan:** huruf dengan skor tertinggi dipilih. Jika skor ≥ {ambang}% hasil "
                "**diterima**, jika tidak ditandai **ragu-ragu**."
            )


def tabel_riwayat():
    """Tabel semua skenario yang sudah dijalankan (tabel HTML biasa agar mudah dibaca pembaca layar)."""
    tabel = pd.DataFrame(st.session_state.riwayat).to_html(index=False, border=0, classes="riwayat", justify="left")
    tampil(f'<div class="gulir" role="region" aria-label="Riwayat skenario" tabindex="0">{tabel}</div>')


def halaman_uji_coba():
    st.title("Uji coba")

    with st.container(key="pane-skenario"):
        st.subheader("Atur skenario")
        sumber, ambang, sensitivitas, data_foto, nama_file, waktu_foto = form_skenario()
        kenali_ditekan = tombol_aksi()

    # Foto baru dari timer langsung dikenali. Tombol "Kenali huruf" dipakai untuk mengulang dengan pengaturan lain.
    foto_timer_baru = waktu_foto is not None and waktu_foto != st.session_state.get("foto_terproses")
    if kenali_ditekan or foto_timer_baru:
        if foto_timer_baru:
            st.session_state.foto_terproses = waktu_foto
        proses_gambar(data_foto, nama_file, sumber, ambang, sensitivitas)

    with st.container(key="pane-riwayat"):
        st.subheader("Riwayat skenario")
        if st.session_state.riwayat:
            tabel_riwayat()
        else:
            st.caption("Belum ada skenario. Jalankan satu skenario di atas, hasilnya tercatat di sini.")


# ======================================================================
# 5. HALAMAN TENTANG: alur sistem dan keterbatasan hasil
# ======================================================================
def halaman_tentang():
    st.title("Tentang dan keterbatasan")

    tampil("""
    <section class="kaca jarak">
    <h2>Alur sistem</h2>
    <ol class="alur">
    <li>Foto<small>Upload atau kamera</small></li>
    <li>Titik tangan<small>21 titik per tangan (MediaPipe)</small></li>
    <li>Normalisasi<small>Posisi dan ukuran diseragamkan</small></li>
    <li>Klasifikasi<small>Model SVM menilai tiap huruf</small></li>
    <li>Hasil<small>Huruf dan skor keyakinan</small></li>
    </ol>
    </section>
    """)

    with st.container(key="pane-batas"):
        st.subheader("Keterbatasan hasil")
        st.markdown(
            "- Model hanya dilatih pada dataset BISINDO tertentu, sehingga orang, latar, atau kamera yang "
            "sangat berbeda bisa menurunkan akurasi.\n"
            "- Tangan kecil, buram, atau tertutup dapat gagal terdeteksi.\n"
            "- Huruf yang bentuknya mirip bisa tertukar. Lihat 3 kandidat teratas untuk melihat keraguan model.\n"
            "- Aplikasi mengenali satu huruf per foto, bukan kata atau kalimat.\n"
            "- Skor keyakinan adalah perkiraan model, bukan jaminan kebenaran."
        )


# ======================================================================
# 6. MENU SAMPING: pilih halaman
# ======================================================================
with st.sidebar:
    tampil("""
    <div class="merek">
    <span class="merek__lensa" aria-hidden="true"></span>
    <div><div class="merek__nama">BISINDO</div><div class="merek__sub">Pengenal abjad isyarat</div></div>
    </div>
    """)
    menu = st.radio("Menu", ["Beranda", "Uji coba", "Tentang dan keterbatasan"], label_visibility="collapsed")

if menu == "Beranda":
    halaman_beranda()
elif menu == "Uji coba":
    halaman_uji_coba()
else:
    halaman_tentang()