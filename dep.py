# Jalankan: streamlit run app.py   (setelah stress_model.py membuat model_terbaik.pkl)
import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model_terbaik.pkl")

st.title("Prediksi Tingkat Stres Mahasiswa/Pelajar")
data = {
    "Student_Type": st.selectbox("Tipe", ["school", "college", "working_student"]),
    "Sleep_Hours": st.number_input("Jam tidur per hari", 0.0, 24.0, 7.0),
    "Study_Hours": st.number_input("Jam belajar per hari", 0.0, 24.0, 4.0),
    "Social_Media_Hours": st.number_input("Jam media sosial per hari", 0.0, 24.0, 3.0),
    "Attendance": st.number_input("Kehadiran (%)", 0.0, 100.0, 80.0),
    "Exam_Pressure": st.slider("Tekanan ujian", 1, 10, 5),
    "Family_Support": st.slider("Dukungan keluarga", 1, 10, 6),
    "Month": st.slider("Bulan", 1, 12, 6),
}

if st.button("Prediksi"):
    baru = pd.DataFrame([data])
    prediksi = model.predict(baru)[0]
    prob = model.predict_proba(baru)[0][1]
    if prediksi == 1:
        st.error(f"Terindikasi STRES (probabilitas: {prob:.1%})")
    else:
        st.success(f"Tidak terindikasi stres (probabilitas stres: {prob:.1%})")
