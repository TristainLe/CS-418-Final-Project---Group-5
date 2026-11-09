"""
Optional: turn the AAER dataset into data/aaer_labels.csv (one row per misstated company-year).

Source: AAER firm-year data from Bao, Ke, Li, Yu and Zhang (2020), "Detecting accounting fraud in publicly
traded U.S. firms using a machine learning approach", Journal of Accounting Research 58(1).
Data: https://github.com/JarFraud/FraudDetection (file AAER_firm_year.csv, columns P_AAER, CIK, YEARA, UNDERSTATEMENT).
Our data/aaer_raw.csv is that file grouped into year ranges.

Usage (input CSV with columns cik, first_year, last_year):
    python data_prep/make_aaer_labels.py --input data/aaer_raw.csv --out data/aaer_labels.csv
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/aaer_raw.csv")
    ap.add_argument("--out", default="data/aaer_labels.csv")
    args = ap.parse_args()

    raw = pd.read_csv(args.input).dropna(subset=["cik", "first_year", "last_year"])
    rows = [(int(r.cik), y) for r in raw.itertuples() for y in range(int(r.first_year), int(r.last_year) + 1)]
    labels = pd.DataFrame(rows, columns=["cik", "fiscal_year"]).drop_duplicates()
    labels.to_csv(args.out, index=False)
    print(f"Wrote {len(labels)} misstated company-years ({labels['cik'].nunique()} companies) to {args.out}")


if __name__ == "__main__":
    main()
