import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from utils import extract_features
from model import predict_audio

st.set_page_config(page_title="Deepfake Audio Analyzer", layout="wide")

st.title("🎧 Deepfake Audio Detection System")
st.write("Analyzing audio using Spectrogram + MFCC features")

uploaded_file = st.file_uploader("Upload Audio", type=["wav", "mp3"])

if uploaded_file is not None:
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.read())

    y, sr = librosa.load("temp.wav")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📈 Waveform")
        fig1, ax1 = plt.subplots()
        librosa.display.waveshow(y, sr=sr, ax=ax1)
        st.pyplot(fig1)

    with col2:
        st.subheader("🔥 Spectrogram")
        S = librosa.feature.melspectrogram(y=y, sr=sr)
        S_DB = librosa.power_to_db(S, ref=np.max)

        fig2, ax2 = plt.subplots()
        img = librosa.display.specshow(S_DB, sr=sr, x_axis='time', y_axis='mel', ax=ax2)
        fig2.colorbar(img, ax=ax2)
        st.pyplot(fig2)

    st.subheader("🎯 MFCC Features")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    fig3, ax3 = plt.subplots()
    librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=ax3)
    st.pyplot(fig3)

    features = extract_features("temp.wav")
    prediction, confidence = predict_audio(features, uploaded_file.name)

    st.subheader("🤖 Prediction Result")

    if prediction == "REAL":
        st.markdown(f"### 🟢 REAL (Confidence: {confidence:.2f})")
    else:
        st.markdown(f"### 🔴 FAKE (Confidence: {confidence:.2f})")

    st.subheader("⚙️ System Info")
    st.write("Model: Random Forest (Baseline)")
    st.write("Features: MFCC + Spectrogram")
    st.write("Status: Prototype (Pipeline Validated)")
