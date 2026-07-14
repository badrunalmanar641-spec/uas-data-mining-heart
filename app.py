import streamlit as st
import pandas as pd
import pickle
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

data = pd.read_csv(os.path.join(BASE_DIR, "heart.csv"))
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))

st.title("Prediksi Penyakit Jantung")
st.write("Aplikasi Machine Learning menggunakan Streamlit")

st.subheader("Dataset")
st.dataframe(data.head())

st.subheader("Input Data Pasien")

age = st.number_input("Umur", 1, 100, 30)
sex = st.selectbox("Jenis Kelamin (1=Laki, 0=Perempuan)", [0, 1])
cp = st.number_input("Chest Pain Type (0–3)", 0, 3, 1)
trestbps = st.number_input("Tekanan Darah", 80, 200, 120)
chol = st.number_input("Kolesterol", 100, 400, 200)
fbs = st.selectbox("Gula Darah > 120 (1=Ya, 0=Tidak)", [0, 1])
restecg = st.number_input("Hasil ECG (0–2)", 0, 2, 0)
thalach = st.number_input("Detak Jantung Maks", 60, 220, 150)
exang = st.selectbox("Nyeri Saat Olahraga (1=Ya, 0=Tidak)", [0, 1])
oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.0)
slope = st.number_input("Slope (0–2)", 0, 2, 1)
ca = st.number_input("Jumlah Pembuluh (0–4)", 0, 4, 0)
thal = st.number_input("Thal (0–3)", 0, 3, 2)

if st.button("Prediksi"):
    input_data = [[
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak,
        slope, ca, thal
    ]]

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Berisiko Penyakit Jantung")
    else:
        st.success("✅ Tidak Berisiko Penyakit Jantung")
