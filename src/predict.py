import json
import joblib
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

PRE = joblib.load(RESULTS / "pre.joblib")
CLF = XGBClassifier()
CLF.load_model(str(RESULTS / "xgb_model.json"))
INFO = json.load(open(RESULTS / "model_info.json"))
THRESHOLD = INFO["threshold"]


def _proba(df: pd.DataFrame):
    return CLF.predict_proba(PRE.transform(df))[:, 1]


def predict_one(row: dict):
    prob = float(_proba(pd.DataFrame([row]))[0])
    return prob, prob >= THRESHOLD


def predict_many(df: pd.DataFrame):
    probs = _proba(df)
    return probs, probs >= THRESHOLD