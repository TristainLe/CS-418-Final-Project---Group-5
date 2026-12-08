import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
import zipfile
import os

FIG_DIR = 'figures'   # all charts are saved here

def main():

    os.makedirs(FIG_DIR, exist_ok=True)
    print("Loading data...")
    
    with zipfile.ZipFile('data/processed/company_year.csv.zip', 'r') as z:
        with z.open('company_year.csv') as f:
            df = pd.read_csv(f)

    # SECTION 3: EDA
    
    print("\nSummary Statistics")
    print(f"Data Shape: {df.shape}")
    print("\nKey Financial Columns Summary:")
    print(df[['revenue', 'receivables', 'total_assets', 'net_income', 'cfo', 'm_score']].describe())
    print("\nCompanies per year:")
    print(df['fiscal_year'].value_counts().sort_index())
    print("\nCompanies by industry:")
    print(df['industry'].value_counts())

    print("\nMissing Values")
    missing_pct = (df.isnull().sum() / len(df)) * 100
    print(missing_pct[missing_pct > 0].sort_values(ascending=False))

    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df[['debt_to_equity', 'current_ratio', 'accruals_ratio']])
    plt.title('Outlier Check for Key Financial Ratios')
    plt.yscale('symlog') 
    plt.savefig(os.path.join(FIG_DIR, '0.EDA_Outliers.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print("\nClass Balance")
    print("Raw Counts:")
    print(df['red_flag'].value_counts(dropna=False))
    print("\nPercentage Breakdown:")
    print(df['red_flag'].value_counts(normalize=True, dropna=False) * 100)

    # SECTION 4: Visualizations

    # Receivables vs revenue growth
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df.dropna(subset=['red_flag']), x='red_flag', y='rec_minus_rev_growth')
    plt.axhline(0, color='red', linestyle='--', label='Equal Growth (0)')
    plt.title('Receivables Growth vs Revenue Growth (Difference)')
    plt.xlabel('Red Flag (1 = Fraud, 0 = Normal)')
    plt.ylabel('Receivables Growth Minus Revenue Growth')
    plt.ylim(-1, 1) 
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, '1.Receivables_vs_Revenue.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Net income vs operating cash flow
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df.dropna(subset=['red_flag']), x='red_flag', y='accruals_ratio')
    plt.title('Net Income VS. Operating Cash Flow')
    plt.xlabel('Red Flag (1 = Fraud, 0 = Normal)')
    plt.ylabel('Accruals Ratio ((NI - CFO) / Assets)')
    plt.ylim(-0.5, 0.5) 
    plt.savefig(os.path.join(FIG_DIR, '2.Net_vs_Operating.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Debt vs liquidity
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='current_ratio', y='debt_to_equity', hue='red_flag', alpha=0.6)
    plt.title('Debt vs Liquidity (Hypothesis 3)')
    plt.xlabel('Current Ratio (Liquidity)')
    plt.ylabel('Debt-to-Equity Ratio')
    plt.xscale('log') 
    plt.yscale('log')
    plt.savefig(os.path.join(FIG_DIR, '3.Debt_vs_Liquidity.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # M-Score by industry
    plt.figure(figsize=(14, 6))
    sns.boxplot(data=df, x='industry', y='m_score')
    plt.axhline(-1.78, color='red', linestyle='--', label='M-Score Threshold (-1.78)')
    plt.title('M-Score Distribution Across Industries')
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, '4.MScore_by_Industry.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Red flags over time
    yearly_flags = df.dropna(subset=['red_flag']).groupby('fiscal_year')['red_flag'].mean() * 100
    plt.figure(figsize=(10, 5))
    yearly_flags.plot(kind='bar', color='darkred')
    plt.title('Percentage of Flagged Companies by Year')
    plt.xlabel('Fiscal Year')
    plt.ylabel('% of Companies Flagged')
    plt.xticks(rotation=45)
    plt.savefig(os.path.join(FIG_DIR, '5.Red_Flags_Over_Time.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Correlation heatmap
    features = ['DSRI', 'GMI', 'AQI', 'SGI', 'DEPI', 'SGAI', 'LVGI', 'TATA', 
                'm_score', 'rec_minus_rev_growth', 'accruals_ratio', 'debt_to_equity', 'current_ratio']
    plt.figure(figsize=(12, 10))
    corr_matrix = df[features].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap of Engineered Features')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, '6.Correlation_Heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Company size distribution (SEC selection bias)
    labeledData = df.dropna(subset=['red_flag', 'log_assets'])
    plt.figure(figsize=(10, 6))
    sns.kdeplot(
        data=labeledData,
        x='log_assets',
        hue='red_flag',
        common_norm=False,
        fill=True,
        alpha=0.35,
        palette={0.0: 'steelblue', 1.0: 'crimson'}
    )
    medNormal = labeledData.loc[labeledData['red_flag'] == 0, 'log_assets'].median()
    medFraud = labeledData.loc[labeledData['red_flag'] == 1, 'log_assets'].median()
    plt.axvline(medNormal, color='steelblue', linestyle='--', label=f'Normal Median ({medNormal:.2f})')
    plt.axvline(medFraud, color='crimson', linestyle='--', label=f'Flagged Median ({medFraud:.2f})')
    plt.title('Company Size Distribution (Flagged vs. Normal)')
    plt.xlabel('Company Size')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, '7.Company_Size_Bias.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plot_fraud_signal_ranks(df)


SIGNALS = {
    'DSRI': 'Receivables vs sales (DSRI)',
    'GMI': 'Gross margin decline (GMI)',
    'AQI': 'Asset quality (AQI)',
    'SGI': 'Sales growth (SGI)',
    'DEPI': 'Depreciation slowdown (DEPI)',
    'SGAI': 'SG&A vs sales (SGAI)',
    'LVGI': 'Leverage growth (LVGI)',
    'TATA': 'Total accruals (TATA)',
    'm_score': 'Beneish M-Score',
    'rec_minus_rev_growth': 'Receivables minus revenue growth',
    'debt_to_equity': 'Debt-to-equity',
    'current_ratio': 'Current ratio',
    'roa': 'Return on assets',
    'log_assets': 'Company size (log assets)',
}
FILLED_WITH_ONE = ['GMI', 'DEPI', 'SGAI']


def plot_fraud_signal_ranks(df, n_boot=2000, seed=0):
    labeled = df[df['red_flag'].notna()].copy()
    rng = np.random.default_rng(seed)
    rows = []
    for col, label in SIGNALS.items():
        values = labeled[col].replace([np.inf, -np.inf], np.nan)
        if col in FILLED_WITH_ONE:
            values = values.mask(values == 1)
        pct = values.rank(pct=True) * 100
        fraud = pct[labeled['red_flag'] == 1].dropna().to_numpy()
        boots = np.median(rng.choice(fraud, size=(n_boot, len(fraud))), axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({'label': f'{label}  (n={len(fraud)})', 'median': np.median(fraud), 'lo': lo, 'hi': hi})
    ranks = pd.DataFrame(rows).sort_values('median').reset_index(drop=True)
    ranks['clear'] = (ranks['lo'] > 50) | (ranks['hi'] < 50)

    print('\nFraud company-years: median percentile rank per ratio (50 = no difference)')
    print(ranks.round(1).to_string(index=False))

    blue, gray, text, muted = '#257de0', '#9c9c9c', '#191919', '#666666'
    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(ranks))
    colors = np.where(ranks['clear'], blue, gray)
    ax.axvline(50, color=muted, lw=1, ls='--', zorder=1)
    ax.hlines(y, ranks['lo'], ranks['hi'], color=colors, lw=2, zorder=2)
    ax.scatter(ranks['median'], y, s=70, color=colors, edgecolor='white', linewidth=2, zorder=3)
    ax.set_yticks(y, ranks['label'], color=text)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Median percentile rank of fraud company-years among all labeled company-years', color=text)
    ax.set_title('Do fraud cases stand out on the warning signals?', color=text, loc='left', fontsize=13, pad=22)
    ax.set_ylim(-0.6, len(ranks) - 0.4)
    ax.text(50, len(ranks) - 0.3, 'no difference', color=muted, fontsize=9, ha='center', va='bottom')
    ax.grid(axis='x', color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(muted)
    ax.legend(handles=[
        Line2D([], [], color=blue, marker='o', markersize=8, lw=2, label='Interval excludes 50 (clear difference)'),
        Line2D([], [], color=gray, marker='o', markersize=8, lw=2, label='Interval includes 50 (no clear difference)'),
    ], loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
    fig.text(0.01, -0.08,'Dots: median rank. Lines: 95% bootstrap interval. n = fraud company-years with that ratio '
             '(38 in total, fiscal years up to 2013).\nGMI, DEPI and SGAI exclude rows where a missing input was '
             'filled with a neutral 1.', color=muted, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, '8.Fraud_Signal_Ranks.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    main()