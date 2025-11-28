from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# ---------- Load artifacts ----------
artifacts = joblib.load("loan_model.joblib")

model = artifacts["model"]
pt = artifacts["pt"]
cols_to_transform = artifacts["cols_to_transform"]
feature_columns = artifacts["feature_columns"]
education_map = artifacts["education_map"]
self_employed_map = artifacts["self_employed_map"]

app = FastAPI(title="Loan Approval Prediction API")

# ---------- Request schema ----------
class LoanInput(BaseModel):
    # make names match your dataframe columns (without loan_status)
    no_of_dependents: int
    education: str           # "Graduate" / "Not Graduate"
    self_employed: str       # "Yes" / "No"
    income_annum: float
    loan_amount: float
    loan_term: int
    cibil_score: float
    residential_assets_value: float
    commercial_assets_value: float
    luxury_assets_value: float
    bank_asset_value: float


# ---------- Simple health check ----------
@app.get("/")
def read_root():
    return {"message": "Loan Prediction API is running"}


# ---------- Prediction endpoint ----------
@app.post("/predict")
def predict_loan(data: LoanInput):
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])

    # Clean text + map categorical
    df["education"] = df["education"].astype(str).str.strip()
    df["self_employed"] = df["self_employed"].astype(str).str.strip()

    df["education"] = df["education"].map(education_map)
    df["self_employed"] = df["self_employed"].map(self_employed_map)

    # Power transform numeric columns using saved transformer
    df[cols_to_transform] = pt.transform(df[cols_to_transform])

    # Reorder columns to match training order
    df = df[feature_columns]

    # Predict
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0][1]  # probability for class 1 (Approved)

    status = "Approved" if pred == 1 else "Rejected"

    return {
        "prediction": int(pred),
        "status": status,
        "approval_probability": float(proba),
    }
