import streamlit as st
import joblib
import numpy as np
from scipy.sparse import hstack
from feature_engineering import extract_features
from sms_model import predict_sms   

# ---------- LOAD MODELS ----------
url_model = joblib.load("models/xgb_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
threshold = joblib.load("models/threshold.pkl")
numeric_columns = joblib.load("models/numeric_columns.pkl")

# ---------- UI ----------
st.title("🔐 AI Fraud Detection System")

option = st.sidebar.selectbox(
    "Choose Detection Type",
    ["URL Detection", "SMS Detection"]
)

# ================== URL DETECTION ==================
if option == "URL Detection":

    url_input = st.text_input("Enter URL")

    if st.button("Analyze URL"):

        # 1️⃣ Extract numeric features
        features_df = extract_features(url_input)

        for col in numeric_columns:
            if col not in features_df.columns:
                features_df[col] = np.nan

        features_df = features_df[numeric_columns]

        # 2️⃣ TF-IDF
        url_tfidf = tfidf.transform([url_input])

        # 3️⃣ Combine
        final_input = hstack([url_tfidf, features_df])

        # 4️⃣ Predict
        prob = url_model.predict_proba(final_input)[:,1][0]

        if prob > threshold:
            st.error(f"⚠️ Phishing URL (Confidence: {prob:.2f})")
        else:
            st.success(f"✅ Legitimate URL (Confidence: {1-prob:.2f})")

# ================== SMS DETECTION ==================
elif option == "SMS Detection":

    sms_input = st.text_area("Enter SMS text")

    if st.button("Analyze SMS"):

        result = predict_sms(sms_input)

        if result == 1:
            st.error("⚠️ Spam SMS")
        else:
            st.success("✅ Legitimate SMS")