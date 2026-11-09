"""
Step 2: Extract, clean and reshape the SEC zip files into one row per company per year,
build the financial ratios (Beneish M-Score etc.), add the red flag label, and save a CSV.

The zip files don't need to be unzipped first, this script reads sub.txt and num.txt straight from them.

Usage:
    python data_prep/build_dataset.py
    python data_prep/build_dataset.py --raw-dir data/raw --out data/processed/company_year.csv
    python data_prep/build_dataset.py --out data/processed/company_year.csv.gz   # compressed output

Labels: uses data/aaer_labels.csv (real fraud cases) if it exists, otherwise the M-Score rule.
Output: data/processed/company_year.csv
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# Which XBRL tags we use. Companies use different tags for the same item, so each field has a
# list of tags in priority order and we take the first one the company reported.
# ----------------------------------------------------------------------------------------------
TAG_MAP = {
    "revenue":        ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                       "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                       "SalesRevenueGoodsNet", "SalesRevenueServicesNet"],
    "receivables":    ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent",
                       "AccountsNotesAndLoansReceivableNetCurrent"],
    "cogs":           ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold",
                       "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization", "CostOfServices"],
    "current_assets": ["AssetsCurrent"],
    "ppe":            ["PropertyPlantAndEquipmentNet",
                       "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"],
    "total_assets":   ["Assets"],
    "depreciation":   ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "Depreciation",
                       "DepreciationAmortizationAndAccretionNet"],
    "sga":            ["SellingGeneralAndAdministrativeExpense", "GeneralAndAdministrativeExpense"],
    "net_income":     ["NetIncomeLoss", "ProfitLoss"],
    "cfo":            ["NetCashProvidedByUsedInOperatingActivities",
                       "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "current_liab":   ["LiabilitiesCurrent"],
    "lt_debt":        ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"],
    "total_liab":     ["Liabilities"],
    "liab_and_equity": ["LiabilitiesAndStockholdersEquity"],  # helper: fills total_liab when missing
    "equity":         ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "equity_incl_nci": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "StockholdersEquity"],
    "cash":           ["CashAndCashEquivalentsAtCarryingValue", "Cash"],
    "gross_profit":   ["GrossProfit"],                       # helper: fills cogs when missing
}
ALL_TAGS = {t for tags in TAG_MAP.values() for t in tags}
SUB_COLS = ["adsh", "cik", "name", "sic", "form", "period", "fy", "fp", "filed"]
CSV_KW = dict(sep="\t", encoding="utf-8", encoding_errors="replace", low_memory=False)

BENEISH = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI", "TATA"]
M_CUTOFF = -1.78  # Beneish: M-Score above this = likely manipulator


# ----------------------------------------------------------------------------------------------
# 1. Extract + clean one quarter
# ----------------------------------------------------------------------------------------------
def clean_quarter(zip_path):
    """Return one row per 10-K filing in this quarter's zip, with one column per TAG_MAP field."""
    with zipfile.ZipFile(zip_path) as zf:
        # sub.txt: one row per filing. Keep annual reports only.
        with zf.open("sub.txt") as f:
            sub = pd.read_csv(f, usecols=lambda c: c in SUB_COLS, **CSV_KW)
        sub = sub[(sub["form"] == "10-K") & (sub["fp"] == "FY")]
        if sub.empty:
            return pd.DataFrame()

        # num.txt: every number in every filing (millions of rows), so read it in chunks.
        # Keep our tags, in USD, whole company only (no segments / co-registrants),
        # and only balance sheet (qtrs=0) or full-year (qtrs=4) values.
        keep = []
        with zf.open("num.txt") as f:
            for chunk in pd.read_csv(f, chunksize=1_000_000, **CSV_KW):
                m = chunk["tag"].isin(ALL_TAGS) & (chunk["uom"] == "USD") & chunk["qtrs"].isin([0, 4])
                if "coreg" in chunk:
                    m &= chunk["coreg"].isna()
                if "segments" in chunk:  # newer files have this column
                    m &= chunk["segments"].isna()
                keep.append(chunk.loc[m, ["adsh", "tag", "ddate", "value"]])
    num = pd.concat(keep, ignore_index=True)

    # each 10-K also repeats last year's numbers; keep only the current-year value
    num = num.merge(sub[["adsh", "period"]], on="adsh")
    num = num[num["ddate"].astype("int64") == num["period"].astype("int64")]

    # long -> wide: one row per filing, one column per tag
    wide = num.pivot_table(index="adsh", columns="tag", values="value", aggfunc="first")
    out = pd.DataFrame(index=wide.index)
    for field, tags in TAG_MAP.items():
        cols = [t for t in tags if t in wide.columns]
        out[field] = wide[cols].bfill(axis=1).iloc[:, 0] if cols else np.nan
    return sub.merge(out, left_on="adsh", right_index=True, how="inner")


def build_company_year(zip_files):
    """Clean every quarter and combine into one row per company per fiscal year."""
    frames = []
    for z in zip_files:
        f = clean_quarter(z)
        print(f"  {z.stem}: {len(f)} 10-K filings")
        frames.append(f)
    raw = pd.concat(frames, ignore_index=True).dropna(subset=["period"])

    # Fiscal year from the report date (same rule as Compustat and the AAER data):
    # year ends Jun-Dec -> that year, year ends Jan-May -> the year before.
    p = raw["period"].astype("int64")
    raw["fiscal_year"] = np.where((p // 100) % 100 >= 6, p // 10000, p // 10000 - 1)

    # more than one 10-K for the same company-year (amendments, re-filings): keep the latest
    df = (raw.sort_values("filed")
             .drop_duplicates(["cik", "fiscal_year"], keep="last")
             .sort_values(["cik", "fiscal_year"])
             .reset_index(drop=True))

    # fill gaps from other balance sheet / income statement items
    df["cogs"] = df["cogs"].fillna(df["revenue"] - df["gross_profit"])
    df["total_liab"] = df["total_liab"].fillna(df["liab_and_equity"] - df["equity_incl_nci"])
    print(f"Company-years: {len(df)} | companies: {df['cik'].nunique()} | duplicates dropped: {len(raw) - len(df)}")
    return df


# ----------------------------------------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------------------------------------
def safe_div(a, b):
    """a / b, with NaN instead of inf when b is 0 or missing."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def sic_division(s):
    if pd.isna(s):
        return "Unknown"
    s = int(s)
    for hi, name in [(999, "Agriculture"), (1499, "Mining"), (1799, "Construction"), (3999, "Manufacturing"),
                     (4999, "Transport & Utilities"), (5199, "Wholesale"), (5999, "Retail"),
                     (6799, "Finance & Real Estate"), (8999, "Services"), (9999, "Public Admin")]:
        if s <= hi:
            return name
    return "Unknown"


def add_features(df, drop_financials=True, fill_missing_indexes=True):
    # Banks/insurers (SIC 6000-6799) don't report COGS, current assets etc., so the M-Score doesn't apply.
    if drop_financials:
        n = len(df)
        df = df[~df["sic"].between(6000, 6799)].copy()
        print(f"Dropped {n - len(df)} financial-company rows")

    # last year's values, only if last year really is the previous fiscal year (no gaps)
    df = df.sort_values(["cik", "fiscal_year"]).reset_index(drop=True)
    g = df.groupby("cik")
    consecutive = (df["fiscal_year"] - g["fiscal_year"].shift(1)) == 1
    for c in ["revenue", "receivables", "cogs", "current_assets", "ppe", "total_assets",
              "depreciation", "sga", "current_liab", "lt_debt", "net_income"]:
        df[f"{c}_lag"] = g[c].shift(1).where(consecutive)

    # pieces of the Beneish ratios
    gm      = safe_div(df["revenue"] - df["cogs"], df["revenue"])
    gm_lag  = safe_div(df["revenue_lag"] - df["cogs_lag"], df["revenue_lag"])
    aq      = 1 - safe_div(df["current_assets"] + df["ppe"], df["total_assets"])
    aq_lag  = 1 - safe_div(df["current_assets_lag"] + df["ppe_lag"], df["total_assets_lag"])
    dep     = safe_div(df["depreciation"], df["depreciation"] + df["ppe"])
    dep_lag = safe_div(df["depreciation_lag"], df["depreciation_lag"] + df["ppe_lag"])
    lev     = safe_div(df["current_liab"] + df["lt_debt"].fillna(0), df["total_assets"])
    lev_lag = safe_div(df["current_liab_lag"] + df["lt_debt_lag"].fillna(0), df["total_assets_lag"])

    # Beneish (1999) 8 ratios
    df["DSRI"] = safe_div(safe_div(df["receivables"], df["revenue"]), safe_div(df["receivables_lag"], df["revenue_lag"]))
    df["GMI"]  = safe_div(gm_lag, gm)
    df["AQI"]  = safe_div(aq, aq_lag)
    df["SGI"]  = safe_div(df["revenue"], df["revenue_lag"])
    df["DEPI"] = safe_div(dep_lag, dep)
    df["SGAI"] = safe_div(safe_div(df["sga"], df["revenue"]), safe_div(df["sga_lag"], df["revenue_lag"]))
    df["LVGI"] = safe_div(lev, lev_lag)
    df["TATA"] = safe_div(df["net_income"] - df["cfo"], df["total_assets"])

    # GMI, DEPI and SGAI are often missing (no COGS / depreciation / SG&A reported).
    # Common practice: set a missing index to 1 = "no change from last year".
    if fill_missing_indexes:
        for c in ["GMI", "DEPI", "SGAI"]:
            df[c] = df[c].fillna(1)

    df["m_score"] = (-4.84 + 0.920 * df["DSRI"] + 0.528 * df["GMI"] + 0.404 * df["AQI"] + 0.892 * df["SGI"]
                     + 0.115 * df["DEPI"] - 0.172 * df["SGAI"] + 4.679 * df["TATA"] - 0.327 * df["LVGI"])

    # other ratios used in our hypotheses
    df["rev_growth"]     = safe_div(df["revenue"] - df["revenue_lag"], df["revenue_lag"].abs())
    df["rec_growth"]     = safe_div(df["receivables"] - df["receivables_lag"], df["receivables_lag"].abs())
    df["rec_minus_rev_growth"] = df["rec_growth"] - df["rev_growth"]                    # hypothesis 1
    df["roa"]            = safe_div(df["net_income"], df["total_assets"])
    df["cfo_to_assets"]  = safe_div(df["cfo"], df["total_assets"])
    df["accruals_ratio"] = df["roa"] - df["cfo_to_assets"]                              # hypothesis 2
    df["ni_up_cfo_down"] = ((df["net_income"] > df["net_income_lag"]) & (df["cfo"] < df["net_income"])).astype(float)
    df.loc[df[["net_income", "net_income_lag", "cfo"]].isna().any(axis=1), "ni_up_cfo_down"] = np.nan
    df["debt_to_equity"] = safe_div(df["total_liab"], df["equity"])                    # hypothesis 3
    df["current_ratio"]  = safe_div(df["current_assets"], df["current_liab"])
    df["log_assets"]     = np.log(df["total_assets"].where(df["total_assets"] > 0))
    df["industry"]       = df["sic"].apply(sic_division)

    df = df.replace([np.inf, -np.inf], np.nan)
    print(f"Rows with a full M-Score: {df['m_score'].notna().sum()} of {len(df)}")
    return df


# ----------------------------------------------------------------------------------------------
# 3. Label
# ----------------------------------------------------------------------------------------------
def add_labels(df, aaer_path=None, aaer_last_year=2013):
    """
    red_flag = 1 (red flag), 0 (not), NaN (can't label).
    - With an AAER file (columns cik, fiscal_year = misstated company-years): real fraud cases.
      Years after aaer_last_year are NaN. Our AAER data (Bao et al. 2020) covers AAERs announced
      through 2018, and fraud is usually caught years later, so there are almost no cases after 2013.
    - Without one: M-Score rule (M > -1.78).
    """
    df = df.drop(columns="red_flag", errors="ignore")
    if aaer_path and Path(aaer_path).exists():
        aaer = pd.read_csv(aaer_path)[["cik", "fiscal_year"]]
        aaer["cik"] = pd.to_numeric(aaer["cik"], errors="coerce")  # handles "0000320193" style CIKs
        aaer = aaer.dropna().astype(int).drop_duplicates()
        aaer["red_flag"] = 1
        df = df.merge(aaer, on=["cik", "fiscal_year"], how="left")
        df["red_flag"] = df["red_flag"].fillna(0)
        df.loc[df["fiscal_year"] > aaer_last_year, "red_flag"] = np.nan
        print(f"Label: AAER ({int(df['red_flag'].sum())} of {len(aaer)} misstated company-years matched)")
    else:
        if aaer_path:
            print(f"{aaer_path} not found, using the M-Score label instead")
        df["red_flag"] = (df["m_score"] > M_CUTOFF).astype(float)
        df.loc[df["m_score"].isna(), "red_flag"] = np.nan
        print("Label: M-Score > -1.78")
    print(df["red_flag"].value_counts(dropna=False).to_string())
    return df


SAVE_COLS = (["cik", "name", "sic", "industry", "fiscal_year", "period", "filed"] + list(TAG_MAP) + BENEISH
             + ["m_score", "rev_growth", "rec_growth", "rec_minus_rev_growth", "roa", "cfo_to_assets",
                "accruals_ratio", "ni_up_cfo_down", "debt_to_equity", "current_ratio", "log_assets", "red_flag"])


def main():
    ap = argparse.ArgumentParser(description="Build the company-year dataset from SEC zip files")
    ap.add_argument("--raw-dir", default="data/raw", help="folder with the SEC zip files (default data/raw)")
    ap.add_argument("--out", default="data/processed/company_year.csv",
                    help="output path; end it in .csv.gz to save it compressed")
    ap.add_argument("--aaer", default="data/aaer_labels.csv",
                    help="CSV of misstated company-years (columns cik, fiscal_year); M-Score label if missing")
    ap.add_argument("--aaer-last-year", type=int, default=2013, help="last fiscal year the AAER labels cover")
    ap.add_argument("--keep-financials", action="store_true", help="keep banks/insurers (SIC 6000-6799)")
    args = ap.parse_args()

    zip_files = sorted(Path(args.raw_dir).glob("*q*.zip"))
    if not zip_files:
        raise SystemExit(f"No zip files in {args.raw_dir}/. Run download_sec_data.py first.")
    print(f"Cleaning {len(zip_files)} quarters from {args.raw_dir}/")

    df = build_company_year(zip_files)
    df = add_features(df, drop_financials=not args.keep_financials)
    df = add_labels(df, args.aaer, args.aaer_last_year)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df[SAVE_COLS].to_csv(out, index=False)
    print(f"\nSaved {out} {df[SAVE_COLS].shape}")


if __name__ == "__main__":
    main()
