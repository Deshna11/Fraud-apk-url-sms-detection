"""
Tests multiple URLs against the model to check accuracy.
"""
import joblib
import numpy as np
from scipy.sparse import hstack
from feature_engineering import extract_features

url_model = joblib.load("models/xgb_model_v2.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
threshold = joblib.load("models/threshold.pkl")
numeric_columns = joblib.load("models/numeric_columns.pkl")

print(f"Threshold: {float(threshold):.4f}\n")

test_urls = [
    ("https://www.google.com", "SHOULD BE SAFE"),
    ("https://www.github.com", "SHOULD BE SAFE"),
    ("http://verify-account-paypal.phishing.ru/login.php", "SHOULD BE DANGER"),
    ("http://192.168.1.1/secure/bank/login?redirect=steal", "SHOULD BE DANGER"),
    ("http://bit.ly/3xyz-free-iphone-click-here", "SHOULD BE SUSPICIOUS"),
]

for url, expected in test_urls:
    features_df = extract_features(url)
    for col in numeric_columns:
        if col not in features_df.columns:
            features_df[col] = np.nan
    features_df = features_df[numeric_columns]
    url_tfidf = tfidf.transform([url])
    final_input = hstack([url_tfidf, features_df])
    prob = float(url_model.predict_proba(final_input)[:,1][0])
    result = "DANGER" if prob > float(threshold) else "SAFE"
    print(f"URL   : {url[:60]}")
    print(f"Prob  : {prob:.4f} | Result: {result} | Expected: {expected}")
    print("-" * 65)
