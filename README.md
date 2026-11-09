# Financial Statement Red Flag Detector
CS 418 Introduction to Data Science, Fall 2026, Team 5 (Tristain Le, Kim Ngan Tran, Saul Hernandez)

We use SEC financial statement data to flag companies that show signs of accounting manipulation or financial distress, using the Beneish M-Score ratios and other financial ratios.

## Repo structure
```
data_prep/
  download_sec_data.py   # step 1: download the SEC zip files
  build_dataset.py       # step 2: extract, clean, build features and labels -> company_year.csv
  make_aaer_labels.py    # rebuilds data/aaer_labels.csv from data/aaer_raw.csv
data/
  raw/                   # SEC zip files go here (not in the repo, too big)
  processed/
    company_year.csv  # the cleaned dataset (see "Main columns" below)
  aaer_raw.csv           # SEC fraud cases (AAERs) as year ranges, from Bao et al. (2020)
  aaer_labels.csv        # same, one row per misstated company-year (used as the label)
requirements.txt
```

## Just want the data?
Load the cleaned dataset directly, no download needed:
```python
import pandas as pd
df = pd.read_csv("data/processed/company_year.csv.gz")
```

## How to rebuild the data from scratch

### 0. Install the packages
```bash
pip install -r requirements.txt
```

### 1. Download the SEC Financial Statement Data Sets
Source: https://www.sec.gov/dera/data/financial-statement-data-sets

```bash
python data_prep/download_sec_data.py --user-agent "your_email@uic.edu"
```
- Downloads every quarter from 2011 Q1 to 2026 Q2 (62 zip files, about 5.6 GB) into `data/raw/`.
- The SEC blocks requests without contact info, so put your email in `--user-agent`.
- Files already downloaded are skipped, so you can stop and re-run it.
- Want a smaller test first? Add `--start 2018 --end 2019 --last-quarter 4`.

Each zip has 4 tab-separated files. We use 2 of them:

| File | What's in it |
|---|---|
| `sub.txt` | one row per filing: company (CIK, name, SIC industry code), form type (10-K, 10-Q...), report date |
| `num.txt` | every number in every filing: tag (e.g. `Revenues`), date, unit, value. Millions of rows per quarter |

You don't need to unzip anything, the next script reads the files straight from the zips.

### 2. Clean the data and build the dataset
```bash
python data_prep/build_dataset.py
```
This saves `data/processed/company_year.csv`. What it does:

1. **Filter:** keeps only annual reports (10-K, fiscal period FY), and only the numbers we need: in USD, for the whole company (no segments), current year only.
2. **Reshape:** one row per company per fiscal year. Companies use different XBRL tags for the same item, so each field has a list of tags in priority order (see `TAG_MAP` in the script). If a company filed more than one 10-K for a year, the latest one is kept.
3. **Fill gaps:** missing total liabilities = total liabilities and equity - equity; missing cost of goods sold = revenue - gross profit.
4. **Remove banks and insurers** (SIC 6000-6799), because the M-Score doesn't apply to them. Use `--keep-financials` to keep them.
5. **Features:** the 8 Beneish ratios (DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI, TATA), the M-Score, revenue and receivables growth, ROA, cash flow to assets, accruals, debt-to-equity, current ratio, company size and industry. Year-over-year ratios only use last year's data if the company filed the year before.
6. **Label** (`red_flag`): 1 = red flag, 0 = not, empty = can't label.
   - Uses real fraud cases from `data/aaer_labels.csv` (see step 3): 1 if the SEC later charged the company with misstating that year.
   - Only fiscal years up to 2013 are labeled, because fraud is usually caught years later and our AAER data covers cases announced through 2018.
   - If `data/aaer_labels.csv` is missing, it falls back to the M-Score rule (M > -1.78).

To save a compressed file (smaller, and GitHub-friendly), end the output name in `.gz`:
```bash
python data_prep/build_dataset.py --out data/processed/company_year.csv.gz
```

### 3. Fraud labels (AAER)
An AAER (Accounting and Auditing Enforcement Release) is the SEC's official notice when it takes action against a company for misstating its financial statements. We use the AAER firm-year data published by Bao, Ke, Li, Yu and Zhang (2020), *Journal of Accounting Research* 58(1): https://github.com/JarFraud/FraudDetection

`data/aaer_labels.csv` is already in this repo, so `build_dataset.py` uses it automatically. To rebuild it from the year ranges:
```bash
python data_prep/make_aaer_labels.py --input data/aaer_raw.csv --out data/aaer_labels.csv
```

### Running on Google Colab
```python
!git clone https://github.com/TristainLe/CS-418-Final-Project---Group-5.git
%cd CS-418-Final-Project---Group-5
!pip install -r requirements.txt
!python data_prep/download_sec_data.py --user-agent "your_email@uic.edu"
!python data_prep/build_dataset.py --out data/processed/company_year.csv.gz
```
Colab deletes files when the runtime restarts, so copy the output to Google Drive when it's done.

## Main columns in `company_year.csv`
| Column | Meaning |
|---|---|
| `cik`, `name`, `sic`, `industry` | company ID, name, SIC code, industry group |
| `fiscal_year` | fiscal year (years ending Jan-May count as the year before) |
| `revenue`, `receivables`, `total_assets`, `net_income`, `cfo`, ... | raw values from the 10-K, in USD |
| `DSRI` ... `TATA`, `m_score` | Beneish ratios and M-Score |
| `rec_minus_rev_growth` | receivables growth minus revenue growth (hypothesis 1) |
| `accruals_ratio` | (net income - operating cash flow) / total assets (hypothesis 2) |
| `debt_to_equity`, `current_ratio` | debt and liquidity (hypothesis 3) |
| `red_flag` | 1 = SEC later charged the company with misstating this year (AAER), 0 = not, empty = not labeled (after 2013 or no data) |
