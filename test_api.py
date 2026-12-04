import pandas as pd
import requests

df = pd.read_csv("data/creditcard.csv")

for label in [1, 0]:
    row = df[df["Class"] == label].iloc[0]
    payload = {"v": [float(row[f"V{i}"]) for i in range(1, 29)], "amount": float(row["Amount"])}
    r = requests.post("http://127.0.0.1:8000/predict", json=payload)
    print(f"Actual class {label} ->", r.json())

print(requests.get("http://127.0.0.1:8000/stats").json())