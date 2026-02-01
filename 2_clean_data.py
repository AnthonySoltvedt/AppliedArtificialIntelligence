import pandas as pd
from pathlib import Path

processed_dir = Path('../data/processed')

print("=" * 80)
print("CLEANING AND EXPLORING MAIN DATA FILES")
print("=" * 80)

# Define the main data files we want to use
main_files = {
    'Pollinating Insects': 'UK-BDI-2025-pollinating-insects _1.csv',
    'Butterflies': 'UK-BDI-2025-insects-wider-countryside_1.csv',
    'Plants': 'UK-BDI-2025-plants-wider-countryside _1.csv',
    'Agri Schemes (Higher)': 'UK-BDI-2025-agri-environment-schemes_1.csv',
    'Habitat Connectivity (Butterflies)': 'UK-BDI-2025-habitat-connectivity_1.csv',
}

cleaned_data = {}

for name, filename in main_files.items():
    print(f"\n{'=' * 80}")
    print(f"DATASET: {name}")
    print(f"{'=' * 80}")

    filepath = processed_dir / filename

    if not filepath.exists():
        print(f"File not found: {filename}")
        continue

    # Load the CSV
    df = pd.read_csv(filepath)

    print(f"\nOriginal shape: {df.shape}")
    print(f"\nFirst 10 rows to identify where data starts:")
    print(df.head(10))

    # Find where actual data starts (skip header rows)
    data_start_row = None
    for i in range(min(10, len(df))):
        row = df.iloc[i]
        # Look for a row that looks like column headers (has "Year" or numbers)
        if 'Year' in str(row.values) or any(str(val).isdigit() for val in row.values if pd.notna(val)):
            data_start_row = i
            break

    if data_start_row is not None:
        print(f"\n>>> Data appears to start at row {data_start_row}")

        # Reload with proper header
        df_clean = pd.read_csv(filepath, skiprows=data_start_row)
        print(f"\nCleaned shape: {df_clean.shape}")
        print(f"\nColumn names: {list(df_clean.columns)}")
        print(f"\nFirst 5 data rows:")
        print(df_clean.head())

        # Check for missing values
        missing = df_clean.isnull().sum()
        if missing.sum() > 0:
            print(f"\nMissing values:")
            print(missing[missing > 0])

        cleaned_data[name] = df_clean
    else:
        print("Could not identify data start row")

print("\n" + "=" * 80)
print(f"Successfully cleaned {len(cleaned_data)} datasets!")
print("=" * 80)