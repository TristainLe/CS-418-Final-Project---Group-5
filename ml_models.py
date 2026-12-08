"""Machine learning models for the red-flag detector.

ML1 = logistic regression. (Kim Ngan Tran). 
ML2 = random forest (Kim Ngan Tran). 
=> Both predict the AAER fraud label (red_flag) and are compared with two baselines.
ML3 = K-means clustering into Typical / Cash-rich / Weak performance groups,
then compares fraud and M-Score flag rates across the groups (Tristain Le).
ML4 = gradient boosting (Kim Ngan Tran) that predicts next-year financial distress for
companies that are healthy this year. Unlike the fraud label, this label
exists for every year, so there are thousands of positive cases.

Run from the repo root:
    python ml_models.py
"""
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# numpy 2.0 on macOS (Accelerate BLAS) emits false "overflow/divide by zero
# encountered in matmul" warnings even on clean, finite data. Hide only those.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

DATA_PATH = "data/processed/company_year.csv.zip"
BENEISH = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI", "TATA"]
HYPOTHESIS = ["rev_growth", "rec_growth", "rec_minus_rev_growth", "roa",
              "cfo_to_assets", "accruals_ratio", "ni_up_cfo_down",
              "debt_to_equity", "current_ratio", "log_assets"]
FEATURES = HYPOTHESIS + BENEISH   
M_CUTOFF = -1.78
TRAIN_YEARS = [2010, 2011]
TEST_YEARS = [2012, 2013]
TOP_FRAC = 0.05          # flag the riskiest 5% of test company-years
RANDOM_STATE = 42
PERF_COLS = ["roa", "cfo_to_assets", "rev_growth", "accruals_ratio",
             "debt_to_equity", "current_ratio"]   # ML3 clustering features
MIN_ASSETS = 10e6        # ML3 and ML4 drop companies with less than $10M in total assets
DISTRESS_LOSS = -0.20    # ML4: distress = negative equity or net loss > 20% of total assets
DISTRESS_TRAIN_YEARS = list(range(2010, 2021))   # labels come from fiscal years 2011-2021
DISTRESS_TEST_YEARS = [2021, 2022, 2023, 2024]   # labels come from fiscal years 2022-2025
DISTRESS_TOP_FRAC = 0.10  # about the base rate, so flag the riskiest 10%


def load_data():
    with zipfile.ZipFile(DATA_PATH) as z:
        with z.open("company_year.csv") as f:
            df = pd.read_csv(f)
    # Ratios can be infinite when a denominator is zero; treat those as missing.
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    df = df[df["red_flag"].notna()].copy()
    return df


def make_splits(X, y, groups, n_splits=3, n_repeats=5):
    splits = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
        splits.extend(cv.split(X, y, groups))
    return splits


def tune(name, model, param_grid, X_train, y_train, splits, scale=True):
    """Same as the notebook's run_model: median impute, (scale), tune on CV ROC-AUC."""
    steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else []) + [model]
    pipe = make_pipeline(*steps)
    est_name = pipe.steps[-1][0]
    search = GridSearchCV(pipe, {f"{est_name}__{k}": v for k, v in param_grid.items()},
                          scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
                          refit="roc_auc", cv=splits, n_jobs=1)
    print(f"\nTuning {name}...")
    search.fit(X_train, y_train)
    cv, i = pd.DataFrame(search.cv_results_), search.best_index_
    print(f"Best params: { {k.split('__', 1)[1]: v for k, v in search.best_params_.items()} }")
    print(f"CV on train years: ROC-AUC {cv.loc[i, 'mean_test_roc_auc']:.3f} "
          f"± {cv.loc[i, 'std_test_roc_auc']:.3f}, PR-AUC {cv.loc[i, 'mean_test_pr_auc']:.4f} "
          f"(random = {np.mean(y_train):.4f})")
    return search


def evaluate(name, y_true, score, flagged):
    """Metrics for one model. `flagged` is the boolean decision, `score` ranks risk."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(flagged, dtype=bool)
    return {
        "model": name,
        "flagged": int(flagged.sum()),
        "caught": int(y_true[flagged].sum()),
        "total_frauds": int(y_true.sum()),
        "accuracy": accuracy_score(y_true, flagged),
        "precision": precision_score(y_true, flagged, zero_division=0),
        "recall": recall_score(y_true, flagged, zero_division=0),
        "f1": f1_score(y_true, flagged, zero_division=0),
        "roc_auc": roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else 0.5,
        "pr_auc": average_precision_score(y_true, score),
    }


def top_frac_flags(score, frac=TOP_FRAC):
    """Flag the riskiest `frac` of rows (same as the notebook's top_share)."""
    s = pd.Series(np.asarray(score, dtype=float)).fillna(-np.inf).to_numpy()
    k = max(1, int(round(len(s) * frac)))
    flags = np.zeros(len(s), dtype=bool)
    flags[np.argsort(-s, kind="stable")[:k]] = True
    return flags


def train_vs_test(models, X_train, y_train, X_test, y_test, frac=TOP_FRAC):
    """Compare each tuned model on the training years, in cross-validation and on the test years.

    `models` maps a name to a fitted GridSearchCV. Train scores are in-sample, so they
    are optimistic; a big gap between train and CV/test means the model is overfitting.
    """
    rows = []
    for name, search in models.items():
        train_score = search.predict_proba(X_train)[:, 1]
        test_score = search.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "train_roc_auc": roc_auc_score(y_train, train_score),
            "cv_roc_auc": search.best_score_,
            "test_roc_auc": roc_auc_score(y_test, test_score),
            "train_recall": recall_score(y_train, top_frac_flags(train_score, frac)),
            "test_recall": recall_score(y_test, top_frac_flags(test_score, frac)),
        })
    print(f"\nTrain vs test (recall = share of positives in the top {frac:.0%}; "
          f"train is in-sample, CV is cross-validation on the training years):")
    print(pd.DataFrame(rows).set_index("model").round(3).to_string())


def main():
    print("Loading data...")
    df = load_data()

    train = df[df["fiscal_year"].isin(TRAIN_YEARS)]
    test = df[df["fiscal_year"].isin(TEST_YEARS)]
    # Clip extreme ratios at the training 1st/99th percentiles (no peeking at the test set).
    lo, hi = train[FEATURES].quantile(0.01), train[FEATURES].quantile(0.99)
    X_train = train[FEATURES].clip(lo, hi, axis=1)
    X_test = test[FEATURES].clip(lo, hi, axis=1)
    y_train, y_test = train["red_flag"].astype(int), test["red_flag"].astype(int)
    print(f"Train {TRAIN_YEARS}: {len(train)} rows, {y_train.sum()} frauds")
    print(f"Test  {TEST_YEARS}: {len(test)} rows, {y_test.sum()} frauds")

    # Frauds often span several years, so some test companies were already flagged in training.
    pos_train = set(train.loc[train["red_flag"] == 1, "cik"])
    pos_test = set(test.loc[test["red_flag"] == 1, "cik"])
    print(f"{len(pos_test & pos_train)} of {len(pos_test)} flagged test companies "
          f"were also flagged in a training year")

    splits = make_splits(X_train, y_train, train["cik"])

    # ML1: logistic regression (L1 or L2 penalty, tuned C)
    lr_search = tune("ML1 (logistic regression)",
                     LogisticRegression(max_iter=5000, class_weight="balanced",
                                        solver="liblinear", random_state=0),
                     {"C": [0.001, 0.01, 0.1, 1], "penalty": ["l1", "l2"]},
                     X_train, y_train, splits)
    lr_score = lr_search.predict_proba(X_test)[:, 1]

    # ML2: random forest (trees don't need scaling)
    rf_search = tune("ML2 (random forest)",
                     RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                            n_jobs=-1, random_state=0),
                     {"min_samples_leaf": [5, 20, 50, 100], "max_features": ["sqrt", 0.5]},
                     X_train, y_train, splits, scale=False)
    rf_score = rf_search.predict_proba(X_test)[:, 1]

    def caught_report(name, flags):
        hit = test[flags & (y_test.to_numpy() == 1)]
        repeat = hit["cik"].isin(pos_train).sum()
        print(f"  {name}: caught {len(hit)} of {y_test.sum()} "
              f"({repeat} from companies already flagged in a training year, {len(hit) - repeat} new)")

    # Results on the test years
    # Missing M-Scores count as "not flagged" and rank as the lowest risk.
    m_score = test["m_score"].fillna(-99).to_numpy()
    results = [
        evaluate("Always 'not flagged'", y_test, np.zeros(len(y_test)),
                 np.zeros(len(y_test), dtype=bool)),
        evaluate(f"Beneish rule (M > {M_CUTOFF})", y_test, m_score, m_score > M_CUTOFF),
        evaluate("ML1: Logistic regression", y_test, lr_score, top_frac_flags(lr_score)),
        evaluate("ML2: Random forest", y_test, rf_score, top_frac_flags(rf_score)),
    ]
    print(f"\nResults on test years {TEST_YEARS} (ML models flag the top {TOP_FRAC:.0%}):")
    print(pd.DataFrame(results).set_index("model").round(3).to_string())
    caught_report("Beneish rule", m_score > M_CUTOFF)
    caught_report("ML1", top_frac_flags(lr_score))
    caught_report("ML2", top_frac_flags(rf_score))
    train_vs_test({"ML1: Logistic regression": lr_search, "ML2: Random forest": rf_search},
                  X_train, y_train, X_test, y_test)

    # Feature importance
    lr_coef = lr_search.best_estimator_.named_steps["logisticregression"].coef_[0]
    rf_imp = rf_search.best_estimator_.named_steps["randomforestclassifier"].feature_importances_
    print("\nTop 5 features, logistic regression (absolute coefficient):")
    print(pd.Series(np.abs(lr_coef), index=FEATURES).nlargest(5).round(3).to_string())
    print("\nTop 5 features, random forest (importance):")
    print(pd.Series(rf_imp, index=FEATURES).nlargest(5).round(3).to_string())

    # ML3: K-means performance groups (unsupervised)
    cluster_performance()

    # ML4: next-year financial distress (gradient boosting)
    predict_distress()


def cluster_performance(k=3):
    """ML3 (Tristain Le): group companies by performance with K-means, then compare red-flag rates.

    Uses all company-years (labels are not needed to cluster). Three fixes keep
    the clusters from being driven by outliers:
      1. drop shell / tiny companies (total assets < $10M or no revenue),
      2. clip each ratio at the 5th/95th percentile before scaling,
      3. compute the M-Score flag rate only over rows that have an M-Score.
    """
    with zipfile.ZipFile(DATA_PATH) as z:
        with z.open("company_year.csv") as f:
            df = pd.read_csv(f)
    df[PERF_COLS] = df[PERF_COLS].replace([np.inf, -np.inf], np.nan)


    sized = df[(df["total_assets"] >= MIN_ASSETS) & (df["revenue"] > 0)]
    d = sized.dropna(subset=PERF_COLS).copy()
    
    print(f"\nML3: K-means on {len(d)} of {len(df)} company-years "
          f"({int(d['red_flag'].notna().sum())} labeled, {int(d['red_flag'].sum())} of {int(df['red_flag'].sum())} frauds)")
    print(f"  Frauds dropped: {int(df['red_flag'].sum() - sized['red_flag'].sum())} under ${MIN_ASSETS / 1e6:.0f}M "
          f"in assets or no revenue, {int(sized['red_flag'].sum() - d['red_flag'].sum())} missing a clustering "
          f"feature (mostly revenue growth, which needs the prior year's 10-K)")

    X = d[PERF_COLS].clip(d[PERF_COLS].quantile(0.05), d[PERF_COLS].quantile(0.95), axis=1)
    Xs = StandardScaler().fit_transform(X)

    print("Silhouette score by number of clusters (higher = cleaner groups):")
    for n in range(2, 7):
        labels = KMeans(n_clusters=n, n_init=10, random_state=RANDOM_STATE).fit_predict(Xs)
        sil = silhouette_score(Xs, labels, sample_size=10000, random_state=RANDOM_STATE)
        print(f"  k={n}: {sil:.3f}")

    d["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(Xs)
    profile = d.groupby("cluster")[PERF_COLS].median()
    weak_c = profile["roa"].idxmin()
    cash_c = profile.drop(weak_c)["current_ratio"].idxmax()
    names = {c: "Weak" if c == weak_c else "Cash-rich" if c == cash_c else "Typical" for c in profile.index}
    d["performance"] = d["cluster"].map(names)
    profile = profile.rename(index=names)
    profile.insert(0, "share", d["performance"].value_counts(normalize=True))
    print(f"\nMedian ratios per group (k={k}):")
    print(profile.round(3).to_string())

    d["m_score_no_tata"] = d["m_score"] - 4.679 * (d["TATA"] - d["TATA"].median())

    def flag_rate(s):
        return (s.dropna() > M_CUTOFF).mean()

    summary = d.groupby("performance").agg(
        company_years=("cik", "size"),
        labeled=("red_flag", "count"),
        frauds=("red_flag", "sum"),
        aaer_fraud_rate=("red_flag", "mean"),
        mscore_flag_rate=("m_score", flag_rate),
        flag_rate_tata_at_median=("m_score_no_tata", flag_rate),
    )
    print("\nRed flags per group:")
    print(summary.round(4).to_string())
    weak = d[d["performance"] == "Weak"]
    print(f"Fisher's exact test, Weak vs other groups' fraud rate: "
          f"p = {fisher_p(weak, d[d['performance'] != 'Weak']):.3f}")

    typical = d[d["performance"] == "Typical"]
    high = typical["accruals_ratio"] > typical["accruals_ratio"].quantile(0.90)
    top, rest = typical[high], typical[~high]
    print(f"\nTypical companies in the top 10% of accruals: {len(top)} company-years")
    print(f"  AAER fraud rate: {top['red_flag'].mean():.2%} ({int(top['red_flag'].sum())} of "
          f"{int(top['red_flag'].notna().sum())} labeled) vs {rest['red_flag'].mean():.2%} for the rest "
          f"({int(rest['red_flag'].sum())} of {int(rest['red_flag'].notna().sum())}), "
          f"Fisher's exact p = {fisher_p(top, rest):.3f}")
    print(f"  M-Score flag rate: {flag_rate(top['m_score']):.1%} vs {flag_rate(rest['m_score']):.1%} "
          f"(partly built in: high accruals raise the M-Score through TATA)")
    print(f"  With TATA held at its median: {flag_rate(top['m_score_no_tata']):.1%} vs "
          f"{flag_rate(rest['m_score_no_tata']):.1%}")
    print("Top 15 by accruals ratio (high accruals can also be one-time gains, e.g. selling a business):")
    cols = ["name", "fiscal_year", "roa", "cfo_to_assets", "accruals_ratio", "m_score", "red_flag"]
    print(top[cols].sort_values("accruals_ratio", ascending=False).head(15).round(3).to_string())


def fisher_p(a, b):
    a, b = a["red_flag"].dropna(), b["red_flag"].dropna()
    _, p = fisher_exact([[int(a.sum()), int((a == 0).sum())], [int(b.sum()), int((b == 0).sum())]])
    return p



def is_distressed(df):
    """1 = negative equity or a net loss bigger than 20% of total assets; NaN if unknown."""
    loss = df["net_income"] / df["total_assets"]
    flag = (df["equity"] < 0) | (loss < DISTRESS_LOSS)
    return flag.astype(float).where(df["equity"].notna() & loss.notna())


def predict_distress():
    """ML4 (Kim Ngan Tran): predict which healthy companies fall into financial distress next year.

    Rows are company-years with at least $10M in assets that are NOT distressed
    this year; the label is whether the same company is distressed in its next
    fiscal year (rows without a next-year 10-K are dropped). Gradient boosting
    handles missing values and outliers itself, so no imputing or clipping.
    """
    with zipfile.ZipFile(DATA_PATH) as z:
        with z.open("company_year.csv") as f:
            df = pd.read_csv(f)
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    df["distressed"] = is_distressed(df)

    nxt = df[["cik", "fiscal_year", "distressed"]].rename(columns={"distressed": "distress_next"})
    nxt["fiscal_year"] -= 1
    d = df.merge(nxt, on=["cik", "fiscal_year"], how="inner")
    d = d[(d["distressed"] == 0) & d["distress_next"].notna() & (d["total_assets"] >= MIN_ASSETS)]

    train = d[d["fiscal_year"].isin(DISTRESS_TRAIN_YEARS)]
    test = d[d["fiscal_year"].isin(DISTRESS_TEST_YEARS)]
    X_train, y_train = train[FEATURES].to_numpy(), train["distress_next"].astype(int).to_numpy()
    X_test, y_test = test[FEATURES].to_numpy(), test["distress_next"].astype(int).to_numpy()
    print(f"\nML4: next-year distress (negative equity or loss > {-DISTRESS_LOSS:.0%} of assets), "
          f"healthy companies with at least ${MIN_ASSETS / 1e6:.0f}M in assets")
    print(f"Train {DISTRESS_TRAIN_YEARS[0]}-{DISTRESS_TRAIN_YEARS[-1]}: {len(train)} rows, "
          f"{y_train.sum()} fall into distress ({y_train.mean():.1%})")
    print(f"Test  {DISTRESS_TEST_YEARS[0]}-{DISTRESS_TEST_YEARS[-1]}: {len(test)} rows, "
          f"{y_test.sum()} fall into distress ({y_test.mean():.1%})")

    print("Tuning ML4 (gradient boosting)...")
    splits = make_splits(X_train, y_train, train["cik"].to_numpy(), n_splits=5, n_repeats=1)
    gb_search = GridSearchCV(
        HistGradientBoostingClassifier(max_iter=300, early_stopping=True,
                                       random_state=RANDOM_STATE),
        param_grid={"learning_rate": [0.03, 0.1],
                    "max_leaf_nodes": [15, 31],
                    "min_samples_leaf": [20, 100]},
        cv=splits, scoring="roc_auc", n_jobs=-1,
    )
    gb_search.fit(X_train, y_train)
    print(f"Best params: {gb_search.best_params_} (CV ROC-AUC {gb_search.best_score_:.3f})")
    gb_score = gb_search.predict_proba(X_test)[:, 1]

    # Baselines: the Beneish rule, and a one-ratio rule that ranks by lowest ROA.
    m_raw = test["m_score"].to_numpy()
    m_score = np.where(np.isnan(m_raw), np.nanmin(m_raw) - 1, m_raw)
    roa = test["roa"].to_numpy()
    low_roa = -np.where(np.isnan(roa), np.nanmax(roa), roa)
    results = [
        evaluate("Always 'not distressed'", y_test, np.zeros(len(y_test)),
                 np.zeros(len(y_test), dtype=bool)),
        evaluate(f"Beneish rule (M > {M_CUTOFF})", y_test, m_score, m_score > M_CUTOFF),
        evaluate("Lowest ROA", y_test, low_roa, top_frac_flags(low_roa, DISTRESS_TOP_FRAC)),
        evaluate("ML4: Gradient boosting", y_test, gb_score,
                 top_frac_flags(gb_score, DISTRESS_TOP_FRAC)),
    ]
    out = pd.DataFrame(results).set_index("model").rename(columns={"total_frauds": "total_distress"})
    print(f"\nResults on test years {DISTRESS_TEST_YEARS[0]}-{DISTRESS_TEST_YEARS[-1]} "
          f"(lowest ROA and ML4 flag the top {DISTRESS_TOP_FRAC:.0%}):")
    print(out.round(3).to_string())
    train_vs_test({"ML4: Gradient boosting": gb_search}, X_train, y_train, X_test, y_test,
                  DISTRESS_TOP_FRAC)

    # Permutation importance on the test years: drop in ROC-AUC when a feature is shuffled.
    imp = permutation_importance(gb_search.best_estimator_, X_test, y_test, scoring="roc_auc",
                                 n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    print("\nTop 5 features, gradient boosting (drop in test ROC-AUC when shuffled):")
    print(pd.Series(imp.importances_mean, index=FEATURES).nlargest(5).round(3).to_string())


if __name__ == "__main__":
    main()
