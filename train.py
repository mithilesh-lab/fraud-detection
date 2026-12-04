import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from xgboost import XGBClassifier

# 1. Load data
df = pd.read_csv("data/creditcard.csv")
print("Shape:", df.shape)
print(df["Class"].value_counts())

# 2. Separate features (X) and the answer (y)
df = df.drop(columns=["Time"])          # Time isn't useful for this model
X = df.drop(columns=["Class"])
y = df["Class"]

# 3. Split into train/test. stratify keeps the fraud ratio equal in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_test = X_train.copy(), X_test.copy()

# 4. Scale Amount (it's on a much bigger range than V1..V28)
scaler = StandardScaler()
X_train["Amount"] = scaler.fit_transform(X_train[["Amount"]])
X_test["Amount"] = scaler.transform(X_test[["Amount"]])

# 5. Handle class imbalance: tell the model fraud cases matter more
ratio = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=ratio,
    eval_metric="aucpr",
    random_state=42,
)
model.fit(X_train, y_train)

# 6. Evaluate
probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

print(classification_report(y_test, preds, digits=4))
print("ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
print("PR-AUC :", round(average_precision_score(y_test, probs), 4))

# 7. Save model + scaler for the API
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/fraud_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
print("Saved model.")