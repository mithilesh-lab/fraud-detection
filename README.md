# Credit Card Fraud Detection

This project is a machine learning-based system that detects potentially fraudulent credit card transactions. I built it using Python and XGBoost, with FastAPI to make the trained model accessible through an API.

The main challenge with this dataset is that fraudulent transactions make up a very small percentage of all transactions. The model needs to identify these unusual transactions without incorrectly flagging too many legitimate ones.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- FastAPI
- Uvicorn
- Joblib

## Dataset

I used the Credit Card Fraud Detection dataset from Kaggle (MLG-ULB).

The dataset contains:
- 284,807 credit card transactions
- 492 fraudulent transactions
- 28 anonymized features (V1–V28)
- Transaction amount and class labels

The `Class` column identifies whether a transaction is fraudulent (1) or legitimate (0).

**Dataset:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download `creditcard.csv` and place it inside the `data` folder.

## How It Works

1. Load and preprocess the transaction dataset.
2. Separate the input features from the target variable.
3. Split the data into training and testing sets while maintaining the fraud ratio.
4. Scale the transaction amount using StandardScaler.
5. Train an XGBoost classifier with class imbalance handling.
6. Evaluate the model using classification metrics, ROC-AUC and PR-AUC.
7. Save the trained model and scaler using Joblib.
8. Use FastAPI to serve predictions through an API.

## Running the Project

Clone the repository:

```bash
git clone https://github.com/mithilesh-lab/fraud-detection.git
cd fraud-detection
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset and place it at:

```text
data/creditcard.csv
```

Train the model:

```bash
python train.py
```

Start the API:

```bash
python -m uvicorn app:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | Predict whether a transaction is fraudulent |
| GET | `/stats` | View prediction statistics |

## Testing

I created a separate `test_api.py` script to test the API using actual transactions from the dataset.

A test run produced the following results:

| Actual Transaction | Fraud Probability | Prediction |
|---|---:|---|
| Fraudulent | 99.99% | Fraud |
| Legitimate
