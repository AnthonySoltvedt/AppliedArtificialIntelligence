import pandas as pd
from pathlib import Path

processed_dir = Path('../data/processed')
final_dir = Path('../data/final')
final_dir.mkdir(exist_ok=True)

print("=" * 80)
print("PROPERLY CLEANING DATASETS")
print("=" * 80)

# ============================================================================
# 1. POLLINATING INSECTS
# ============================================================================
print("\n1. Pollinating Insects...")
df = pd.read_csv(processed_dir / 'UK-BDI-2025-pollinating-insects _1.csv', skiprows=2)
# Get proper column names from first row
df.columns = df.iloc[0]
df = df[1:].reset_index(drop=True)
# Convert Year to int, keep numeric columns
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df = df.dropna(subset=['Year'])
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"  Year range: {df['Year'].min():.0f} to {df['Year'].max():.0f}")
df.to_csv(final_dir / 'pollinating_insects_clean.csv', index=False)
print("  ✓ Saved!")

# ============================================================================
# 2. BUTTERFLIES (Table 1 only - all species)
# ============================================================================
print("\n2. Butterflies...")
df_full = pd.read_csv(processed_dir / 'UK-BDI-2025-insects-wider-countryside_1.csv', skiprows=5)
# Extract just the first table (columns 0-4)
df = df_full.iloc[:, 0:5].copy()
df.columns = df.iloc[0]
df = df[1:].reset_index(drop=True)
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df = df.dropna(subset=['Year'])
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"  Year range: {df['Year'].min():.0f} to {df['Year'].max():.0f}")
df.to_csv(final_dir / 'butterflies_clean.csv', index=False)
print("  ✓ Saved!")

# ============================================================================
# 3. PLANTS
# ============================================================================
print("\n3. Plants...")
df = pd.read_csv(processed_dir / 'UK-BDI-2025-plants-wider-countryside _1.csv', skiprows=3)
df.columns = df.iloc[0]
df = df[1:].reset_index(drop=True)
# This has Habitat and Year columns
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"  Unique habitats: {df['Habitat'].unique()}")
df.to_csv(final_dir / 'plants_clean.csv', index=False)
print("  ✓ Saved!")

# ============================================================================
# 4. AGRICULTURE SCHEMES
# ============================================================================
print("\n4. Agriculture Schemes...")
df = pd.read_csv(processed_dir / 'UK-BDI-2025-agri-environment-schemes_1.csv', skiprows=3)
df.columns = df.iloc[0]
df = df[1:].reset_index(drop=True)
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df = df.dropna(subset=['Year'])
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"  Year range: {df['Year'].min():.0f} to {df['Year'].max():.0f}")
df.to_csv(final_dir / 'agriculture_schemes_clean.csv', index=False)
print("  ✓ Saved!")

# ============================================================================
# 5. HABITAT CONNECTIVITY
# ============================================================================
print("\n5. Habitat Connectivity...")
df = pd.read_csv(processed_dir / 'UK-BDI-2025-habitat-connectivity_1.csv', skiprows=2)
df.columns = df.iloc[0]
df = df[1:].reset_index(drop=True)
# Year column has [note 1] in it
df.columns = [col.replace('[note 1]', '').strip() for col in df.columns]
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df = df.dropna(subset=['Year'])
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"  Year range: {df['Year'].min():.0f} to {df['Year'].max():.0f}")
df.to_csv(final_dir / 'habitat_connectivity_clean.csv', index=False)
print("  ✓ Saved!")

print("\n" + "=" * 80)
print("ALL DATASETS CLEANED!")
print("=" * 80)
print("\nNow analyzing cleaned data...")
print("=" * 80)

# ============================================================================
# ANALYZE CLEANED DATA
# ============================================================================

print("\n\n" + "=" * 80)
print("CLEANED DATA SUMMARY")
print("=" * 80)

for filename in sorted(final_dir.glob('*_clean.csv')):
    print(f"\n{'=' * 80}")
    print(f"FILE: {filename.name}")
    print(f"{'=' * 80}")

    df = pd.read_csv(filename)

    print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())

    # Missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"\nMissing values:")
        print(missing[missing > 0])
    else:
        print(f"\n✓ No missing values!")

    # If there's a Year column, show range
    if 'Year' in df.columns:
        print(f"\nYear range: {df['Year'].min()} to {df['Year'].max()}")

print("\n" + "=" * 80)
print("COMPLETE! Check data/final/ folder for clean CSV files")
print("=" * 80)