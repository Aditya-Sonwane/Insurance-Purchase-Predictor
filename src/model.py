from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "insurance_customers.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MODEL_VERSION = 1

TARGET = "interested"
NUMERIC = ["age", "annual_premium"]
CATEGORICAL = ["gender", "vehicle_age", "vehicle_damage", "previously_insured"]
FEATURES = NUMERIC + CATEGORICAL
GENDER = ["Female", "Male"]
VEHICLE_AGE = ["< 1 Year", "1-2 Year", "> 2 Years"]
YES_NO = ["No", "Yes"]
LABELS = {"age": "Age", "annual_premium": "Annual premium", "gender": "Gender",
          "vehicle_age": "Vehicle age", "vehicle_damage": "Past vehicle damage",
          "previously_insured": "Already has vehicle insurance"}


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["vehicle_damage"] = df["vehicle_damage"].map({"Yes": "Yes", "No": "No"})
    df["previously_insured"] = df["previously_insured"].map({1: "Yes", 0: "No"})
    return df


def _log(x):
    return np.log1p(x)


def preprocessor():
    num = Pipeline([("log", FunctionTransformer(_log)), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("age", StandardScaler(), ["age"]),
        ("premium", num, ["annual_premium"]),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL),
    ])


def candidates(seed=42):
    """The five classifiers from the brief with the hyper-parameter grids tuned by GridSearchCV."""
    return {
        "Logistic Regression": (LogisticRegression(max_iter=1000), {"clf__C": [0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=seed),
                          {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [20, 100, 300]}),
        "Random Forest": (RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=-1),
                          {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [20, 50, 100]}),
        "SVM (RBF)": (SVC(kernel="rbf", random_state=seed), {"clf__C": [0.5, 2], "clf__gamma": ["scale"]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=seed),
                              {"clf__n_estimators": [100, 200], "clf__max_depth": [2, 3],
                               "clf__learning_rate": [0.05, 0.1]}),
    }


def build(estimator):
    return Pipeline([("pre", preprocessor()), ("clf", estimator)])


def to_frame(values):
    row = {"age": values["age"], "annual_premium": values["annual_premium"],
           "gender": values["gender"], "vehicle_age": values["vehicle_age"],
           "vehicle_damage": values["vehicle_damage"], "previously_insured": values["previously_insured"]}
    return pd.DataFrame([row])[FEATURES]


def predict_interest(model, values):
    return float(model.predict_proba(to_frame(values))[0, 1])


def band(p, cuts):
    low, high = cuts
    return "low" if p < low else "high" if p >= high else "medium"
