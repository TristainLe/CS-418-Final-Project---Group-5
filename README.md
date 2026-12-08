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
    company_year.csv.zip # the cleaned dataset (see "Main columns" below)
  aaer_raw.csv           # SEC fraud cases (AAERs) as year ranges, from Bao et al. (2020)
  aaer_labels.csv        # same, one row per misstated company-year (used as the label)
figures/                 # the 9 charts made by eda_visualizations.py (used in the report)
docs/
  Progress_Report_Group5.ipynb   # mid-term progress report
eda_visualizations.py    # exploratory analysis and charts (Saul Hernandez)
ml_models.py             # machine learning models: fraud classifiers, K-means groups, distress model
requirements.txt
```

## Just want the data?
Load the cleaned dataset directly, no download needed:
```python
import zipfile
import pandas as pd
with zipfile.ZipFile("data/processed/company_year.csv.zip") as z, z.open("company_year.csv") as f:
    df = pd.read_csv(f)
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

The analysis scripts read the zipped copy, `data/processed/company_year.csv.zip`. After rebuilding, zip the new file so they pick it up:
```bash
cd data/processed && zip -X company_year.csv.zip company_year.csv && cd ../..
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
!python data_prep/build_dataset.py
!cd data/processed && zip -X company_year.csv.zip company_year.csv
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

## Analysis scripts
Run these from the repo root after installing the packages. Both read `data/processed/company_year.csv.zip` directly.

### Exploratory analysis and charts
```bash
python eda_visualizations.py
```
Prints summary statistics, missing values and the class balance, and saves 9 charts as PNG files in `figures/`:

| File | Chart |
|---|---|
| `0.EDA_Outliers.png` | outliers in the key ratios |
| `1.Receivables_vs_Revenue.png` | receivables growth vs revenue growth (hypothesis 1) |
| `2.Net_vs_Operating.png` | net income vs operating cash flow (hypothesis 2) |
| `3.Debt_vs_Liquidity.png` | debt vs liquidity (hypothesis 3) |
| `4.MScore_by_Industry.png` | M-Score by industry |
| `5.Red_Flags_Over_Time.png` | share of flagged companies by year |
| `6.Correlation_Heatmap.png` | correlation heatmap of the features |
| `7.Company_Size_Bias.png` | company size of flagged vs normal companies (SEC selection bias) |
| `8.Fraud_Signal_Ranks.png` | where fraud company-years rank on each warning signal: the frauds' median percentile rank among all labeled company-years, with a 95% bootstrap interval (50 = no difference). Only debt-to-equity clearly differs, which helps explain why the fraud models struggle |

### Machine learning
```bash
python ml_models.py
```
Runs four analyses in one go. It takes about a minute on a laptop.

| Analysis | Method | Question | Owner |
|---|---|---|---|
| ML1 | Logistic regression | Which companies will the SEC later charge with fraud? | Kim Ngan Tran |
| ML2 | Random forest | Same question, with a non-linear model | Kim Ngan Tran |
| ML3 | K-means clustering + Fisher's exact test | Do some performance groups show more red flags? | Tristain Le |
| ML4 | Gradient boosting | Which healthy companies fall into financial distress next year? | Kim Ngan Tran |

#### ML1 and ML2: fraud classifiers 
Trains two models to predict the fraud label (`red_flag`) and compares them with two baselines.

| Step | What the script does |
|---|---|
| Data | Labeled company-years only; train on 2010–2011, test on 2012–2013, so the model never sees the future |
| Features | 8 Beneish ratios + 10 hypothesis ratios (growth, ROA, cash flow, accruals, debt-to-equity, current ratio, size) |
| Preprocessing | Clip at the training 1st/99th percentiles; fill missing values with the median; standardize (logistic regression only) |
| Models | Logistic regression (liblinear, L1 or L2 penalty) and random forest (300 trees), both with balanced class weights (per bootstrap sample for the forest) |
| Tuning | Grid search on the training years, scored by ROC-AUC, using 3-fold cross-validation repeated 5 times, with each company kept in one fold. Logistic regression: C in 0.001–1, L1 or L2. Random forest: minimum leaf size 5–100, features per split sqrt or 50% |
| Baselines | Always predict "not flagged"; Beneish rule M-Score > −1.78 |
| Decision rule | Flag the riskiest 5% of test company-years (fraud is under 1% of rows, so a 0.5 probability cutoff doesn't work) |
| Output | Frauds caught (and how many are repeat companies already flagged in training), accuracy, precision, recall, F1, ROC-AUC and PR-AUC for each model; train vs cross-validation vs test scores; the top features of each model |

Fraud cases are rare (a few dozen labeled company-years), so results can change by a case or two between runs or random seeds. Read small differences between models as noise.

What we found (test years 2012–2013, 23 frauds, top 5% flagged):

| Model | Frauds caught | New companies | ROC-AUC |
|---|---|---|---|
| Beneish rule (M > −1.78) | 1 | 1 | 0.56 |
| ML1: Logistic regression | 2 | 2 | 0.57 |
| ML2: Random forest | 4 | 1 | 0.54 |

- **Both models catch more frauds than the M-Score rule, but the signal is weak.** All ROC-AUCs are only a little above random (0.5), and the differences are one to three cases.
- **The random forest overfits.** It ranks the 15 training frauds perfectly (train ROC-AUC 1.00) but scores 0.80 in cross-validation and 0.54 on the test years. 3 of its 4 hits are companies already flagged in a training year, because frauds often run for several years. On new companies it catches 1, the same as the M-Score.
- **Logistic regression barely overfits** (train 0.70, CV 0.67, test 0.57) and finds the most new fraud companies (2). Its largest coefficients are company size, a low current ratio, rising SG&A (`SGAI`) and shrinking gross margins (`GMI`).
- **The forest relies on debt-to-equity, size, cash flow to assets and ROA,** that is, on distress and earnings-quality signals (Hypotheses 2 and 3) rather than on receivables growth (Hypothesis 1).
- **Size matters partly because of who gets caught.** The SEC tends to pursue large, visible companies, so the label is biased toward them.
- **The main limit is the label:** 15 training frauds are too few to learn stable patterns. That is why ML4 uses a distress label instead.

#### ML3: performance groups (K-means clustering)
After ML1 and ML2, the script groups companies by financial performance and checks whether some groups show more red flags. It uses no labels to build the groups.

| Step | What the script does |
|---|---|
| Data | All years, but only companies with at least $10M in total assets and positive revenue (shell companies have near-zero assets, so their ratios explode), and only rows with all 6 features |
| Features | ROA, cash flow to assets, revenue growth, accruals ratio, debt-to-equity, current ratio |
| Preprocessing | Clip at the 5th/95th percentiles; standardize |
| Model | K-means with k = 3. The silhouette score is printed for k = 2 to 6; it is highest at k = 2, so k = 3 is chosen because the groups are easier to interpret |
| Group names | From each group's profile: **Weak** = lowest ROA; **Cash-rich** = highest current ratio and low debt; **Typical** = the rest, about 72% of rows |
| Output | Median ratios per group; AAER fraud rate and M-Score flag rate (M > −1.78, over rows with an M-Score) per group; Fisher's exact test for the fraud rates; and a "too good to be true" check on Typical companies in the top 10% of accruals |

Read ML3 with these caveats:
- **Different data from ML1/ML2.** ML3 covers 37,368 company-years and 18 of the 38 frauds. 3 frauds are under $10M in assets; 17 are missing a feature, mostly revenue growth, which needs the prior year's 10-K. Don't compare ML3's rates directly with ML1/ML2.
- **The fraud differences are not significant.** The Weak group's fraud rate is about twice the others' (p ≈ 0.21), and high-accrual Typical companies have about 3 times the rate of other Typical companies (p ≈ 0.11). Each result rests on 3 frauds.
- **The M-Score result for high-accrual companies is partly built in.** Accruals (TATA) are part of the M-Score with the largest weight (4.679), and TATA ranks companies the same way as the accruals ratio. So the script also prints the flag rate with TATA held at its median. That rate is the fairer comparison: 13% vs 5%, against 36% vs 5% with TATA.
- **High accruals are not always manipulation.** Many of the top names report a large one-time gain, such as selling a business or restructuring debt, while their operating cash flow is negative.

#### ML4: next-year financial distress (gradient boosting) 
The fraud label covers only 38 company-years, which is too few to tell models apart. Hypothesis 3 is about financial distress, and distress can be labeled for every year, so ML4 predicts which **healthy** companies fall into distress the next year.

| Step | What the script does |
|---|---|
| Label | Distress = negative equity, or a net loss bigger than 20% of total assets. A row is a company-year that is **not** distressed; the label is 1 if the same company is distressed in its next fiscal year. Rows without a next-year 10-K are dropped |
| Data | Companies with at least $10M in total assets. Train on fiscal years 2010–2020 (about 23,000 rows, 6.9% fall into distress), test on 2021–2024 (about 9,000 rows, 8.7%) |
| Features | Same 18 features as ML1/ML2 |
| Model | Histogram gradient boosting (scikit-learn), which handles missing values and outliers itself, so there is no imputing or clipping |
| Tuning | Grid search over learning rate, leaf count and minimum leaf size, scored by ROC-AUC, using 5-fold cross-validation with each company kept in one fold |
| Baselines | Always predict "not distressed"; Beneish rule M-Score > −1.78; rank by lowest ROA (one ratio, no model) |
| Decision rule | Flag the riskiest 10% of test company-years, close to the distress rate |
| Output | Same metrics as ML1/ML2, plus the top 5 features by permutation importance on the test years |

What we found on 2021–2024: gradient boosting catches 421 of 778 companies that fell into distress in its top 10% (recall 54%, precision 47%, ROC-AUC 0.89). Ranking by lowest ROA alone catches 341 (ROC-AUC 0.79). The M-Score rule does worse than random (ROC-AUC 0.42), so it is not a distress signal. The model relies most on ROA, then debt-to-equity, cash flow to assets and size. That supports Hypothesis 3: debt and weak cash flow add warning signs beyond current profitability. Unlike the random forest in ML2, it does not overfit: CV ROC-AUC 0.86, test 0.89. Distress is a different question from fraud, so don't compare these numbers with ML1/ML2.
