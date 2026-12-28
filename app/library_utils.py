"""קוד משותף למחברות ולאפליקציה, כדי שהנתונים יעובדו בדיוק באותה דרך בשני המקומות."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "library_dataset.csv"
MODELS_DIR = ROOT / "models"

REFERENCE_YEAR = 2026
TEST_MONTHS = [10, 11, 12]
REG_TARGET = "expected_demand_next_month"
CLF_TARGET = "popularity_level"
LEVELS = ["Low", "Medium", "High"]
CONDITION_ORDER = ["Poor", "Fair", "Good", "Excellent"]

RAW_FEATURES = [
    "pages", "year_published", "genre", "language", "condition", "author_popularity",
    "available_copies", "previous_month_borrows", "borrows_last_3_months",
    "borrows_last_6_months", "avg_borrow_days",
]
NUMERIC = [
    "pages", "author_popularity", "available_copies", "previous_month_borrows",
    "borrows_last_3_months", "borrows_last_6_months", "avg_borrow_days",
    "age_book", "borrows_monthly_avg", "borrows_per_copy", "recent_trend",
]
NOMINAL = ["genre", "language"]
ORDINAL = ["condition"]


def load_data():
    return pd.read_csv(DATA_PATH)


def chronological_split(df):
    """אימון: חודשים 1-9. בדיקה: חודשים 10-12. שורה בלי חודש נשארת באימון."""
    df = df.sort_values("month", na_position="first", kind="stable")
    is_test = df["month"].isin(TEST_MONTHS)
    return df[~is_test], df[is_test]


def add_features(X):
    """מאפיינים חדשים. כל שורה מחושבת רק מעצמה, ולכן אין כאן דליפת מידע."""
    X = X.copy()
    X["age_book"] = REFERENCE_YEAR - X["year_published"]
    X["borrows_monthly_avg"] = X["borrows_last_6_months"] / 6
    X["borrows_per_copy"] = X["previous_month_borrows"] / X["available_copies"].clip(lower=1)
    X["recent_trend"] = X["previous_month_borrows"] - X["borrows_last_3_months"] / 3
    return X


def make_preprocessor():
    """כל מה ש'נלמד' (חציון, שכיח, ממוצע, סטיית תקן) נלמד רק בזמן fit, כלומר מנתוני האימון."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    nominal = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    ordinal = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("ordinal", OrdinalEncoder(categories=[CONDITION_ORDER])),
                        ("scale", StandardScaler())])
    return ColumnTransformer([("num", numeric, NUMERIC), ("nom", nominal, NOMINAL),
                              ("ord", ordinal, ORDINAL)])


def make_pipeline(model):
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", make_preprocessor()), ("model", model)])
