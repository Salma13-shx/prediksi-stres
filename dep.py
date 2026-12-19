# -*- coding: utf-8 -*-
"""Aplikasi Streamlit - Prediksi Tingkat Stres Pelajar dan Mahasiswa
Memakai tiga model hasil kode Python (sel 16):
  - model_decision_tree.pkl, model_knn.pkl, model_mlp.pkl : pipeline + model
  - hasil_evaluasi.csv    : tabel evaluasi tiga algoritma (sel 13)
Jalankan: streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Tingkat Stres", page_icon="🧠", layout="wide")

FOLDER = Path(__file__).parent
FITUR = ["Student_Type", "Sleep_Hours", "Study_Hours", "Social_Media_Hours",
         "Attendance", "Exam_Pressure", "Family_Support", "Month"]


FILE_MODEL = {
    "Decision Tree": "model_decision_tree.pkl",
    "KNN": "model_knn.pkl",
    "MLP": "model_mlp.pkl",
}


@st.cache_resource
def muat_model():
    return {nama: joblib.load(FOLDER / f) for nama, f in FILE_MODEL.items()}


@st.cache_data
def muat_hasil():
    return pd.read_csv(FOLDER / "hasil_evaluasi.csv").set_index("Algoritma")


try:
    semua_model = muat_model()
    hasil = muat_hasil()
except FileNotFoundError:
    st.error("File model (**model_decision_tree.pkl**, **model_knn.pkl**, **model_mlp.pkl**) "
             "atau **hasil_evaluasi.csv** tidak ditemukan. Jalankan semua sel pada kode Python "
             "sampai sel 16, lalu letakkan file-file itu di folder yang sama dengan app.py.")
    st.stop()

# Model terbaik dipilih berdasarkan F1-score validasi silang (sama seperti sel 15)
nama_terbaik = hasil["F1 CV"].idxmax()

st.sidebar.title("🧠 Menu")
menu = st.sidebar.radio("Pilih halaman", ["Beranda", "Prediksi Tingkat Stres", "Evaluasi Model"],
                        label_visibility="collapsed")
st.sidebar.caption(f"Model terbaik: **{nama_terbaik}**")

# ---------------------------------------------------------------- Beranda
if menu == "Beranda":
    st.title("Prediksi Tingkat Stres Pelajar dan Mahasiswa")
    st.write("Aplikasi ini memprediksi apakah seorang pelajar atau mahasiswa termasuk kelas "
             "**Stres** atau **Tidak Stres** berdasarkan gaya hidupnya. Model yang dipakai adalah "
             "hasil perbandingan Decision Tree, KNN, dan MLP.")

    a, b, c, d = st.columns(4)
    a.metric("Algoritma dibandingkan", 3)
    b.metric("Fitur prediktor", len(FITUR))
    c.metric("Kelas target", 2)
    d.metric("Model terbaik", nama_terbaik)

    st.subheader("Alur klasifikasi")
    st.write("**1. Input data** → **2. Preprocessing** (imputasi, standardisasi, one-hot) "
             "→ **3. Klasifikasi** → **4. Hasil prediksi dan probabilitas**")

    st.subheader("Ringkasan hasil pada data uji")
    ringkas = hasil.loc[nama_terbaik]
    m = st.columns(5)
    for kol, nama in zip(m, ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]):
        kol.metric(nama, f"{ringkas[nama]:.4f}")
    st.caption("Precision, recall, dan F1-score dihitung untuk kelas Stres. "
               "Rincian lengkap ada di halaman Evaluasi Model.")

# --------------------------------------------------------------- Prediksi
elif menu == "Prediksi Tingkat Stres":
    st.title("Prediksi Tingkat Stres")
    st.write("Isi karakteristik pelajar atau mahasiswa, lalu tekan **Prediksi**.")
    c1, c2 = st.columns(2)
    with c1:
        tipe = st.selectbox("Tipe pelajar", ["school", "college", "working_student"], index=1)
        tidur = st.slider("Jam tidur per hari (Sleep_Hours)", 2.0, 10.0, 6.0, 0.5)
        belajar = st.slider("Jam belajar per hari (Study_Hours)", 0.0, 22.0, 5.0, 0.5)
        sosmed = st.slider("Jam media sosial per hari (Social_Media_Hours)", 0.0, 10.0, 4.0, 0.5)
    with c2:
        hadir = st.slider("Kehadiran % (Attendance)", 0, 100, 80)
        tekanan = st.slider("Tekanan ujian 1-10 (Exam_Pressure)", 1, 10, 8)
        dukungan = st.slider("Dukungan keluarga 1-10 (Family_Support)", 1, 10, 4)
        bulan = st.slider("Bulan pencatatan 1-12 (Month)", 1, 12, 6)

    data = pd.DataFrame([{
        "Student_Type": tipe, "Sleep_Hours": tidur, "Study_Hours": belajar,
        "Social_Media_Hours": sosmed, "Attendance": hadir, "Exam_Pressure": tekanan,
        "Family_Support": dukungan, "Month": bulan,
    }])[FITUR]

    urutan = [nama_terbaik] + [n for n in FILE_MODEL if n != nama_terbaik]
    pilihan = st.selectbox("Model yang dipakai", urutan,
                           format_func=lambda n: n + (" (model terbaik)" if n == nama_terbaik else ""))
    model = semua_model[pilihan]

    if st.button("Prediksi", type="primary"):
        prob = model.predict_proba(data)[0]
        kelas = int(model.predict(data)[0])
        st.subheader("Data yang diproses")
        st.dataframe(data, hide_index=True)
        st.subheader(f"Hasil prediksi ({pilihan})")
        if kelas == 1:
            st.error("Prediksi: **STRES**")
        else:
            st.success("Prediksi: **TIDAK STRES**")
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas Tidak Stres", f"{prob[0] * 100:.2f}%")
        m2.metric("Probabilitas Stres", f"{prob[1] * 100:.2f}%")
        st.progress(float(prob[1]), text="Probabilitas kelas Stres")

        st.subheader("Perbandingan ketiga model untuk data yang sama")
        baris = []
        for nama, m_ in semua_model.items():
            p = m_.predict_proba(data)[0]
            baris.append({"Model": nama,
                          "Prediksi": "Stres" if p[1] >= 0.5 else "Tidak Stres",
                          "Probabilitas Tidak Stres (%)": round(p[0] * 100, 2),
                          "Probabilitas Stres (%)": round(p[1] * 100, 2)})
        st.dataframe(pd.DataFrame(baris), hide_index=True)
        st.caption("Persentase adalah keluaran model untuk satu data masukan, bukan accuracy "
                   "model pada data uji. Hasil bersifat alat bantu skrining awal, bukan diagnosis.")

# ---------------------------------------------------------------- Evaluasi
else:
    st.title("Evaluasi Model")
    st.subheader("Perbandingan tiga algoritma pada data uji")
    kolom = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "F1 CV"]
    tabel = hasil[kolom].round(4).sort_values("F1 CV", ascending=False)
    st.dataframe(tabel)
    st.caption("Precision, recall, dan F1-score untuk kelas Stres. "
               "F1 CV adalah rata-rata F1-score validasi silang 5 lipatan pada data latih.")

    st.subheader("Grafik perbandingan")
    st.bar_chart(tabel[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]])

    st.subheader("Alasan pemilihan model")
    st.success(f"Model terbaik: **{nama_terbaik}** "
               f"(F1-score CV {hasil.loc[nama_terbaik, 'F1 CV']:.4f}, "
               f"F1-score uji {hasil.loc[nama_terbaik, 'F1-Score']:.4f}, "
               f"ROC-AUC {hasil.loc[nama_terbaik, 'ROC-AUC']:.4f}).")
    st.write("Model dipilih berdasarkan **F1-score kelas stres pada validasi silang**, karena kelas "
             "stres hanya sekitar 30% dari data sehingga accuracy saja kurang tepat.")

    st.subheader("Batas penggunaan")
    st.write("- Model hanya membedakan dua kelas (Stres dan Tidak Stres), bukan tingkat berat ringannya stres.\n"
             "- Model dilatih pada satu dataset dan belum diuji pada data dari sumber atau populasi lain.\n"
             "- Sebagian siswa stres tidak terdeteksi, dan sebagian siswa tidak stres ditandai stres.\n"
             "- Gunakan hanya sebagai alat bantu skrining awal, bukan diagnosis atau dasar keputusan utama.")
