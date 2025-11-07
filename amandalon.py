import os
import json
import joblib
import difflib
import pandas as pd
import numpy as np
import streamlit as st
from typing import Dict, Any
from sklearn.linear_model import LinearRegression
import google.generativeai as genai

# =========================
# KONFIGURASI GEMINI API
# =========================
API_KEY = "AIzaSyDroAc4EZjR5QaJO0F0MMwVB5ODaALgQHU"  # ganti jika perlu

if not API_KEY:
    st.error("❌ API Key Gemini belum diatur.")
else:
    genai.configure(api_key=API_KEY)

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="🚘 Prediksi Harga Mobil + Chat Gemini",
    layout="wide",
    page_icon="🚗",
)

# =========================
# CSS KUSTOM
# =========================
st.markdown("""
<style>
:root {
    --primary-color: #00b4d8;
    --secondary-color: #0077b6;
    --bg-dark: #0e1117;
    --text-light: #f1f1f1;
    --shadow: 0 0 25px rgba(0,180,216,0.3);
}
body, .stApp {
    background-color: var(--bg-dark);
    color: var(--text-light);
    font-family: "Poppins", sans-serif;
}
.main-header {
    font-size: 2.4em;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(270deg, #00b4d8, #48cae4, #0077b6);
    background-size: 400% 400%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradientFlow 8s ease infinite;
    margin-bottom: 25px;
}
@keyframes gradientFlow {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
.chat-container {
    background: rgba(255,255,255,0.05);
    border-radius: 14px;
    padding: 15px;
    box-shadow: 0 0 15px rgba(0,180,216,0.15);
}
.chat-bubble-user {
    background: linear-gradient(135deg, #0077b6, #0096c7);
    color: white;
    border-radius: 20px 20px 0 20px;
    padding: 10px 15px;
    margin: 10px 0;
    max-width: 85%;
}
.chat-bubble-ai {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 20px 20px 20px 0;
    padding: 10px 15px;
    margin: 10px 0;
    max-width: 85%;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-header'>🚘 Prediksi Harga Mobil + Chat Gemini AI</div>", unsafe_allow_html=True)

# =========================
# FUNGSI PENDUKUNG
# =========================
@st.cache_resource
def load_model_if_exists(path: str):
    """Memuat model jika tersedia, atau buat dummy model jika gagal."""
    if os.path.exists(path):
        try:
            st.sidebar.info("✅ Model ditemukan dan dimuat dari disk.")
            return joblib.load(path)
        except Exception as e:
            st.sidebar.error(f"⚠ Gagal memuat model.pkl: {e}")
            st.sidebar.warning("🔄 Menggunakan model dummy sementara.")
            return LinearRegression().fit(np.random.rand(10, 3), np.random.rand(10))
    else:
        st.sidebar.warning("⚠ Model tidak ditemukan. Menggunakan model dummy.")
        return LinearRegression().fit(np.random.rand(10, 3), np.random.rand(10))


def prepare_input(form_data: Dict[str, Any], example_schema: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{k: form_data.get(k, v) for k, v in example_schema.items()}])


def save_to_dataset(input_df: pd.DataFrame, prediction: float, path: str):
    df_to_save = input_df.copy()
    df_to_save["prediction"] = prediction
    if os.path.exists(path):
        dataset = pd.read_csv(path)
        dataset = pd.concat([dataset, df_to_save], ignore_index=True)
    else:
        dataset = df_to_save
    dataset.to_csv(path, index=False)
    return dataset


def gemini_estimate_price(prompt: str):
    """Gunakan Gemini untuk estimasi harga mobil berdasarkan deskripsi pengguna."""
    try:
        model_gemini = genai.GenerativeModel("gemini-2.0-flash")
        response = model_gemini.generate_content(f"""
Kamu adalah asisten harga mobil di Indonesia.
saya tidak bisa , Berikan estimasi harga mobil dalam Rupiah berdasarkan deskripsi pengguna.
Gunakan format singkat dan jelas dan saya tidak bisa memberikan infomasi lain selain tentang mobil.

Pertanyaan pengguna:
{prompt}

Format jawaban:
💬 [penjelasan singkat]
💰 Perkiraan harga: Rp [kisaran harga]
""")
        return response.text.strip()
    except Exception as e:
        return f"⚠ Gagal memanggil Gemini API: {e}"


def local_chat_response(user_message: str, last_prediction=None, last_input=None, df=None):
    msg = user_message.lower().strip()

    if msg in ["model", "daftar model", "model mobil"]:
        if df is not None and not df.empty and "model" in df.columns:
            all_models = sorted(df["model"].dropna().unique().tolist())
            return "🚗 Jenis mobil yang tersedia:\n" + ", ".join(all_models[:50])
        else:
            return "Dataset belum dimuat atau kolom 'model' tidak ditemukan."

    if "harga" in msg:
        if df is not None and not df.empty and "model" in df.columns and "price" in df.columns:
            models = df["model"].dropna().unique().tolist()
            best_match = difflib.get_close_matches(msg, [m.lower() for m in models], n=1, cutoff=0.6)
            if best_match:
                found = best_match[0]
                matched_model = next((m for m in models if m.lower() == found), found)
                avg_price = df[df["model"].str.lower() == matched_model.lower()]["price"].mean()
                if pd.notna(avg_price):
                    harga_rupiah = avg_price * 20000
                    return f"💰 Harga rata-rata {matched_model} sekitar *Rp {harga_rupiah:,.0f}* (≈ £{avg_price:,.2f})."
                else:
                    return f"Harga {matched_model} belum tersedia di dataset."
            else:
                return gemini_estimate_price(user_message)
        else:
            return gemini_estimate_price(user_message)

    elif any(x in msg for x in ["halo", "hai", "hi"]):
        return "Halo! 👋 Ketik 'model' untuk lihat daftar mobil, atau tanya harga, misalnya: 'harga avanza'."

    else:
        if any(word in msg for word in ["mobil", "tahun", "manual", "automatic", "bensin", "diesel"]):
            return gemini_estimate_price(user_message)
        return "Ketik 'model' untuk lihat daftar mobil, atau tanya harga langsung seperti 'harga agya'. 🚗"

# =========================
# MUAT MODEL & DATA
# =========================
MODEL_PATH = "model.pkl"
DATASET_PATH = "toyota.csv"
EXAMPLE_PATH = "example_schema.json"

model = load_model_if_exists(MODEL_PATH)

try:
    df = pd.read_csv(DATASET_PATH)
    st.sidebar.success(f"📊 Dataset dimuat ({len(df)} baris)")
except Exception as e:
    st.sidebar.warning(f"⚠ Gagal memuat dataset: {e}")
    df = pd.DataFrame()

try:
    with open(EXAMPLE_PATH, "r") as f:
        example_schema = json.load(f)
except:
    example_schema = {
        "model": "Avanza", "year": 2020, "transmission": "Manual",
        "mileage": 15000, "fuelType": "Bensin", "tax": 1500000,
        "mpg": 14.5, "engineSize": 1.3
    }

st.sidebar.info("🤖 Gemini API aktif untuk estimasi tambahan harga mobil.")

# =========================
# ANTARMUKA
# =========================
left, right = st.columns([1.2, 1])

with left:
    st.subheader("🚘 Form Prediksi Harga Mobil")
    with st.form("form_prediksi"):
        inputs = {}
        model_list = df["model"].dropna().unique().tolist() if not df.empty else ["Avanza", "Yaris", "Rush"]
        inputs["model"] = st.selectbox("Model Mobil", model_list)
        inputs["year"] = st.number_input("Tahun Produksi", 1990, 2025, int(example_schema.get("year", 2020)))
        inputs["transmission"] = st.selectbox("Transmisi", ["Manual", "Automatic"])
        inputs["mileage"] = st.number_input("Jarak Tempuh (km)", 0, 500000, int(example_schema.get("mileage", 15000)))
        inputs["fuelType"] = st.selectbox("Jenis Bahan Bakar", ["Bensin", "Diesel", "Hybrid"])
        inputs["tax"] = st.number_input("Pajak Tahunan (Rp)", 0, 10000000, int(example_schema.get("tax", 1500000)))
        mpg_value = float(example_schema.get("mpg", 14.5))
        inputs["mpg"] = st.number_input("Efisiensi BBM (km/l)", 0.0, max(100.0, mpg_value), mpg_value)
        inputs["engineSize"] = st.number_input("Kapasitas Mesin (L)", 0.0, 5.0, float(example_schema.get("engineSize", 1.3)))
        submitted = st.form_submit_button("🚀 Prediksi Harga")

    if submitted and model is not None:
        X = prepare_input(inputs, example_schema)
        pred = model.predict(X)
        price = float(pred[0])
        harga_rupiah = price * 20000
        save_to_dataset(X, price, DATASET_PATH)
        st.success(f"💰 Estimasi harga {inputs['model']} sekitar *Rp {harga_rupiah:,.0f}* (≈ £{price:,.2f})")
        st.session_state["last_prediction"] = price
        st.session_state["last_input"] = inputs

with right:
    st.subheader("💬 Chat Asisten (Lokal + Gemini)")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
    for role, msg in st.session_state.chat_history:
        bubble = "chat-bubble-user" if role == "user" else "chat-bubble-ai"
        st.markdown(f"<div class='{bubble}'>{msg}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    user_msg = st.text_input("Ketik pertanyaan di sini...")
    if st.button("Kirim 💬"):
        if user_msg.strip():
            st.session_state.chat_history.append(("user", user_msg))
            response = local_chat_response(
                user_msg,
                st.session_state.get("last_prediction"),
                st.session_state.get("last_input"),
                df
            )
            st.session_state.chat_history.append(("assistant", response))
            st.rerun()

st.markdown("---")
st.caption("✨ Aplikasi prediksi harga mobil + chat Gemini AI (model gemini-2.0-flash) ✨")
