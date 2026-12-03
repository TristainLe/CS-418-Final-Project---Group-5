"""Machine learning part (Progress Report section 6), owned by Kim Ngan Tran.

ML1 = logistic regression, ML2 = random forest. Both predict the AAER
fraud label (red_flag) and are compared with two baselines.

Run from the repo root:
    python kimMLTasks.py
"""
import warnings
import zipfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# numpy 2.0 on macOS (Accelerate BLAS) emits false "overflow/divide by zero
# encountered in matmul" warnings even on clean, finite data. Hide only those.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

DATA_PATH = "data/processed/company_year.csv.zip"
BENEISH = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI", "TATA"]
HYPOTHESIS = ["rec_minus_rev_growth", "rev_growth", "rec_growth", "roa",
              "cfo_to_assets", "accruals_ratio", "ni_up_cfo_down",
              "debt_to_equity", "current_ratio", "log_assets"]
FEATURES = BENEISH + HYPOTHESIS
M_CUTOFF = -1.78
TRAIN_YEARS = [2010, 2011]
TEST_YEARS = [2012, 2013]
TOP_FRAC = 0.05          # flag the riskiest 5% of test company-years
RANDOM_STATE = 42


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column at the 1st/99th percentiles learned from the training data."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, self.lower * 100, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper * 100, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def load_data():
    with zipfile.ZipFile(DATA_PATH) as z:
        with z.open("company_year.csv") as f:
            df = pd.read_csv(f)
    # Ratios can be infinite when a denominator is zero; treat those as missing.
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    df = df[df["red_flag"].notna()].copy()
    return df


def make_splits(X, y, groups, n_splits=3, n_repeats=5):
    """Repeated stratified CV with each company kept in one fold only."""
    splits = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
        splits.extend(cv.split(X, y, groups))
    return splits


def build_pipeline(model):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        Winsorizer(0.01, 0.99),
        StandardScaler(),
        model,
    )


def evaluate(name, y_true, score, flagged):
    """Metrics for one model. `flagged` is the boolean decision, `score` ranks risk."""
    y_true = np.asarray(y_true)
    return {
        "model": name,
        "flagged": int(flagged.sum()),
        "caught": int(y_true[flagged].sum()),
        "total_frauds": int(y_true.sum()),
        "precision": precision_score(y_true, flagged, zero_division=0),
        "recall": recall_score(y_true, flagged, zero_division=0),
        "f1": f1_score(y_true, flagged, zero_division=0),
        "roc_auc": roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else 0.5,
        "pr_auc": average_precision_score(y_true, score),
    }


def top_frac_flags(score, frac=TOP_FRAC):
    k = int(np.ceil(frac * len(score)))
    flags = np.zeros(len(score), dtype=bool)
    flags[np.argsort(-score)[:k]] = True
    return flags


def main():
    print("Loading data...")
    df = load_data()

    train = df[df["fiscal_year"].isin(TRAIN_YEARS)]
    test = df[df["fiscal_year"].isin(TEST_YEARS)]
    X_train, y_train = train[FEATURES].to_numpy(), train["red_flag"].astype(int).to_numpy()
    X_test, y_test = test[FEATURES].to_numpy(), test["red_flag"].astype(int).to_numpy()
    print(f"Train {TRAIN_YEARS}: {len(train)} rows, {y_train.sum()} frauds")
    print(f"Test  {TEST_YEARS}: {len(test)} rows, {y_test.sum()} frauds")

    splits = make_splits(X_train, y_train, train["cik"].to_numpy())

    # ML1: logistic regression
    print("\nTuning ML1 (logistic regression)...")
    lr_search = GridSearchCV(
        build_pipeline(LogisticRegression(class_weight="balanced", max_iter=5000)),
        param_grid={"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]},
        cv=splits, scoring="roc_auc", n_jobs=1,
    )
    lr_search.fit(X_train, y_train)
    print(f"Best params: {lr_search.best_params_}")
    lr_score = lr_search.predict_proba(X_test)[:, 1]

    # ML2: random forest
    print("\nTuning ML2 (random forest)...")
    rf_search = GridSearchCV(
        build_pipeline(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                              random_state=RANDOM_STATE, n_jobs=-1)),
        param_grid={"randomforestclassifier__min_samples_leaf": [1, 5, 20],
                    "randomforestclassifier__max_features": ["sqrt", 0.5]},
        cv=splits, scoring="roc_auc", n_jobs=1,
    )
    rf_search.fit(X_train, y_train)
    print(f"Best params: {rf_search.best_params_}")
    rf_score = rf_search.predict_proba(X_test)[:, 1]

    # Results on the test years
    # Missing M-Scores count as "not flagged" and rank as the lowest risk.
    m_raw = test["m_score"].to_numpy()
    m_score = np.where(np.isnan(m_raw), np.nanmin(m_raw) - 1, m_raw)
    results = [
        evaluate("Always 'not flagged'", y_test, np.zeros(len(y_test)),
                 np.zeros(len(y_test), dtype=bool)),
        evaluate(f"Beneish rule (M > {M_CUTOFF})", y_test, m_score, m_score > M_CUTOFF),
        evaluate("ML1: Logistic regression", y_test, lr_score, top_frac_flags(lr_score)),
        evaluate("ML2: Random forest", y_test, rf_score, top_frac_flags(rf_score)),
    ]
    print(f"\nResults on test years {TEST_YEARS} (ML models flag the top {TOP_FRAC:.0%}):")
    print(pd.DataFrame(results).set_index("model").round(3).to_string())

    # Feature importance
    lr_coef = lr_search.best_estimator_.named_steps["logisticregression"].coef_[0]
    rf_imp = rf_search.best_estimator_.named_steps["randomforestclassifier"].feature_importances_
    print("\nTop 5 features, logistic regression (absolute coefficient):")
    print(pd.Series(np.abs(lr_coef), index=FEATURES).nlargest(5).round(3).to_string())
    print("\nTop 5 features, random forest (importance):")
    print(pd.Series(rf_imp, index=FEATURES).nlargest(5).round(3).to_string())


if __name__ == "__main__":
    main()
