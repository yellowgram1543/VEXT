# Reference solution for the B6.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMBERS, CATEGORIES = ["area", "rooms", "age", "distance"], ["district", "condition"]


def clean(table):
    return table.drop_duplicates().drop(columns="commission").reset_index(drop=True)


def percent_error(y, guess):
    y, guess = np.asarray(y, dtype=float), np.asarray(guess, dtype=float)
    return float(100 * np.mean(np.abs(guess - y) / y))


def prepare(X):
    X = X.copy()
    X["area"] = X["area"].where(~(X["area"] > 400), X["area"] / 10.764)
    X["age"] = 2026 - X["built"]
    return X


def build(estimator):
    numbers = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categories = Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="unknown")), ("encode", OneHotEncoder(handle_unknown="ignore"))])
    pipe = Pipeline([
        ("prepare", FunctionTransformer(prepare)),
        ("columns", ColumnTransformer([("numbers", numbers, NUMBERS), ("categories", categories, CATEGORIES)])),
        ("model", estimator),
    ])
    return TransformedTargetRegressor(pipe, func=np.log, inverse_func=np.exp)


def compare(models, X, y):
    folds = KFold(5, shuffle=True, random_state=0)
    return {name: float(-100 * cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_percentage_error").mean()) for name, model in models.items()}


def error_by_group(y, guess, groups):
    y, guess, groups = np.asarray(y), np.asarray(guess), np.asarray(groups)
    errors = {g: percent_error(y[groups == g], guess[groups == g]) for g in np.unique(groups)}
    return dict(sorted(errors.items(), key=lambda item: -item[1]))


def train_final(table):
    table = clean(table)
    return build(GradientBoostingRegressor(random_state=0)).fit(table.drop(columns="price"), table["price"])
