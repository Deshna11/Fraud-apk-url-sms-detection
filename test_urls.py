import requests
import json
import time

time.sleep(2)  # Give server time to reload

urls = [
    "https://www.google.com",
    "http://paypal-secure-login.verify-account.ru/login.php",
    "http://192.168.1.1/bank/secure/login?redirect=steal",
    "http://update-your-amazon-account.ml/verify",
]

for u in urls:
    try:
        r = requests.post("http://127.0.0.1:8000/scan/url", json={"url": u}, timeout=10)
        d = r.json()
        print(f"{d['status'].upper():12} conf={d['confidence']:.2f}  {u[:60]}")
    except Exception as e:
        print(f"ERROR on {u}: {e}")
