"""
Data Exploration Script
Author: [Your name removed for anonymity]
Date: January 2025
Purpose: Initial exploration of UK Biodiversity datasets
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set up paths
DATA_DIR = Path('../data/raw')
RESULTS_DIR = Path('../results')
RESULTS_DIR.mkdir(exist_ok=True)

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 50)

print("=" * 80)
print("UK BIODIVERSITY DATA EXPLORATION")
print("=" * 80)

# Define datasets
datasets = {
    'Pollinating Insects': 'pollinating_insects.xlsx',
    'Insects Countryside': 'insects_countryside.xlsx',
    'Plants Countryside': 'plants_countryside.xlsx',
    'Agri Environment': 'agri_environment.xlsx',
    'Habitat Connectivity': 'habitat_connectivity.xlsx'
}

# Storage for all loaded data
loaded_data = {}
exploration_summary = []

# Load and explore each dataset
for name, filename in datasets.items():
    print(f"\n{'=' * 80}")
    print(f"DATASET: {name}")
    print(f"{'=' * 80}")

    try:
        # Load Excel file
        filepath = DATA_DIR / filename

        # Excel files might have multiple sheets - check
        excel_file = pd.ExcelFile(filepath)
        print(f"\nSheets available: {excel_file.sheet_names}")

        # Load the first sheet (usually the data sheet)
        df = pd.read_excel(filepath, sheet_name=0)
        loaded_data[name] = df

        # Basic info
        print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"\nColumn names:")
        for i, col in enumerate(df.columns, 1):
            print(f"  {i}. {col}")

        # Data types
        print(f"\nData types:")
        print(df.dtypes)

        # Check for year/date columns
        year_cols = [col for col in df.columns if 'year' in col.lower() or 'date' in col.lower()]
        if year_cols:
            print(f"\nTime-related columns found: {year_cols}")
            for col in year_cols:
                if df[col].dtype in ['int64', 'float64']:
                    print(f"  {col}: {df[col].min()} to {df[col].max()}")

        # Missing values
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        missing_summary = pd.DataFrame({
            'Missing Count': missing,
            'Missing %': missing_pct
        })
        missing_summary = missing_summary[missing_summary['Missing Count'] > 0]

        if len(missing_summary) > 0:
            print(f"\nMissing values:")
            print(missing_summary)
        else:
            print(f"\nNo missing values found!")

        # Sample data
        print(f"\nFirst 3 rows:")
        print(df.head(3))

        # Statistical summary for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print(f"\nNumeric columns summary:")
            print(df[numeric_cols].describe())

        # Store summary for later
        exploration_summary.append({
            'Dataset': name,
            'Rows': df.shape[0],
            'Columns': df.shape[1],
            'Missing %': missing_pct.mean(),
            'Year Cols': ', '.join(year_cols) if year_cols else 'None',
            'Numeric Cols': len(numeric_cols)
        })

    except Exception as e:
        print(f"\nERROR loading {filename}: {str(e)}")
        exploration_summary.append({
            'Dataset': name,
            'Rows': 'ERROR',
            'Columns': 'ERROR',
            'Missing %': 'ERROR',
            'Year Cols': 'ERROR',
            'Numeric Cols': 'ERROR'
        })

# Create summary table
print("\n" + "=" * 80)
print("SUMMARY OF ALL DATASETS")
print("=" * 80)
summary_df = pd.DataFrame(exploration_summary)
print(summary_df.to_string(index=False))

# Save summary to CSV
summary_df.to_csv(RESULTS_DIR / 'data_exploration_summary.csv', index=False)
print(f"\nSummary saved to: {RESULTS_DIR / 'data_exploration_summary.csv'}")

# Create visualization of data coverage
if len(loaded_data) > 0:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Plot 1: Number of rows per dataset
    ax1 = axes[0]
    rows = [df.shape[0] for df in loaded_data.values()]
    names = list(loaded_data.keys())
    ax1.barh(names, rows, color='steelblue')
    ax1.set_xlabel('Number of Rows')
    ax1.set_title('Dataset Sizes')
    ax1.grid(axis='x', alpha=0.3)

    # Plot 2: Missing data percentage
    ax2 = axes[1]
    missing_pcts = []
    for df in loaded_data.values():
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        missing_pcts.append((missing_cells / total_cells) * 100)

    ax2.barh(names, missing_pcts, color='coral')
    ax2.set_xlabel('Missing Data (%)')
    ax2.set_title('Missing Data by Dataset')
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'dataset_overview.png', dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {RESULTS_DIR / 'dataset_overview.png'}")
    plt.close()

# Identify potential target variable (for Pollinating Insects dataset)
if 'Pollinating Insects' in loaded_data:
    print("\n" + "=" * 80)
    print("POTENTIAL TARGET VARIABLE ANALYSIS")
    print("=" * 80)
    df_poll = loaded_data['Pollinating Insects']

    print("\nColumns in Pollinating Insects dataset:")
    for col in df_poll.columns:
        print(f"  - {col}")

    # Look for numeric trend columns
    numeric_cols = df_poll.select_dtypes(include=[np.number]).columns
    print(f"\nNumeric columns that could be used as target:")
    for col in numeric_cols:
        if df_poll[col].notna().sum() > 0:  # Has some data
            print(
                f"  - {col}: min={df_poll[col].min():.2f}, max={df_poll[col].max():.2f}, mean={df_poll[col].mean():.2f}")

print("\n" + "=" * 80)
print("EXPLORATION COMPLETE!")
print("=" * 80)
print("\nNext steps:")
print("1. Review the printed output above")
print("2. Check the saved files in results/ folder")
print("3. Identify which columns could be your target variable")
print("4. Note the year ranges for merging datasets")
print("5. Note columns with high missing data (>20%)")