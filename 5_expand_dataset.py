import pandas as pd
import numpy as np
from pathlib import Path

final_dir = Path('../data/final')

print("="*80)
print("EXPANDING DATASET TO MAXIMIZE DATA POINTS")
print("="*80)

# Load clean datasets
pollinators = pd.read_csv(final_dir / 'pollinating_insects_clean.csv')
butterflies = pd.read_csv(final_dir / 'butterflies_clean.csv')
plants = pd.read_csv(final_dir / 'plants_clean.csv')
agriculture = pd.read_csv(final_dir / 'agriculture_schemes_clean.csv')

# ============================================================================
# STRATEGY: Use maximum overlapping period
# Pollinators: 1980-2024
# Butterflies: 1976-2024
# Agriculture: 1992-2022
# Plants: 2015-2024
# ============================================================================

# Use 1992-2022 (where we have Pollinators, Butterflies, and Agriculture)
# For Plants (2015-2024), we'll use mean imputation for 1992-2014

START_YEAR = 1992
END_YEAR = 2022

print(f"\nExpanding to {START_YEAR}-{END_YEAR}")

# Filter datasets
pollinators_exp = pollinators[(pollinators['Year'] >= START_YEAR) &
                              (pollinators['Year'] <= END_YEAR)].copy()
butterflies_exp = butterflies[(butterflies['Year'] >= START_YEAR) &
                              (butterflies['Year'] <= END_YEAR)].copy()
agriculture_exp = agriculture[(agriculture['Year'] >= START_YEAR) &
                              (agriculture['Year'] <= END_YEAR)].copy()
plants_exp = plants.copy()

print(f"\nFiltered datasets:")
print(f"  Pollinators: {pollinators_exp.shape[0]} years")
print(f"  Butterflies: {butterflies_exp.shape[0]} years")
print(f"  Agriculture: {agriculture_exp.shape[0]} rows")
print(f"  Plants: {plants_exp.shape[0]} rows")

# ============================================================================
# CREATE TARGET VARIABLE
# ============================================================================

pollinators_exp = pollinators_exp.sort_values('Year').reset_index(drop=True)
pollinators_exp['Occupancy_Change'] = pollinators_exp['Indicator (mean occupancy)'].diff()
pollinators_exp['Target_Increased'] = (pollinators_exp['Occupancy_Change'] > 0).astype(int)
pollinators_exp = pollinators_exp.dropna(subset=['Occupancy_Change'])

print(f"\nTarget variable created:")
print(f"  Years with increase: {(pollinators_exp['Target_Increased'] == 1).sum()}")
print(f"  Years with decrease: {(pollinators_exp['Target_Increased'] == 0).sum()}")
print(f"  Total years: {len(pollinators_exp)}")

# ============================================================================
# AGGREGATE DATA
# ============================================================================

# Plants: Average across habitats per year
plants_agg = plants_exp.groupby('Year').agg({
    'Unsmoothed index': 'mean'
}).reset_index()
plants_agg.columns = ['Year', 'Plant_Index']

# Agriculture: Total area per year
agriculture_agg = agriculture_exp.groupby('Year').agg({
    'Area (Million Hectares)': 'sum'
}).reset_index()
agriculture_agg.columns = ['Year', 'Agri_Scheme_Area']

# ============================================================================
# PREPARE FOR MERGING
# ============================================================================

pollinators_simple = pollinators_exp[['Year', 'Indicator (mean occupancy)', 'Target_Increased']].copy()
pollinators_simple.columns = ['Year', 'Pollinator_Occupancy', 'Target']

butterflies_simple = butterflies_exp[['Year', 'Smoothed index']].copy()
butterflies_simple.columns = ['Year', 'Butterfly_Index']

# ============================================================================
# MERGE
# ============================================================================

merged = pollinators_simple.copy()
merged = merged.merge(butterflies_simple, on='Year', how='left')
merged = merged.merge(agriculture_agg, on='Year', how='left')
merged = merged.merge(plants_agg, on='Year', how='left')

print(f"\nMerged dataset:")
print(f"  Shape: {merged.shape}")
print(f"  Columns: {list(merged.columns)}")

# ============================================================================
# HANDLE MISSING PLANTS DATA (1992-2014)
# ============================================================================

# Plants data only exists from 2015 onwards
# For 1992-2014, we'll use forward-fill from 2015 value (conservative approach)
# OR we could use mean imputation

plants_mean = plants_agg['Plant_Index'].mean()
print(f"\nHandling missing Plants data:")
print(f"  Missing values before: {merged['Plant_Index'].isnull().sum()}")
print(f"  Mean Plant Index (2015-2022): {plants_mean:.2f}")

# Use mean imputation for missing years
merged['Plant_Index'] = merged['Plant_Index'].fillna(plants_mean)

print(f"  Missing values after imputation: {merged['Plant_Index'].isnull().sum()}")

# ============================================================================
# FINAL CHECK
# ============================================================================

print(f"\n{'='*80}")
print("FINAL EXPANDED DATASET")
print(f"{'='*80}")
print(f"\nShape: {merged.shape[0]} rows × {merged.shape[1]} columns")
print(f"\nMissing values:")
print(merged.isnull().sum())

print(f"\nTarget distribution:")
print(merged['Target'].value_counts().sort_index())

print(f"\nFirst 10 rows:")
print(merged.head(10))

print(f"\nLast 10 rows:")
print(merged.tail(10))

print(f"\nStatistical summary:")
print(merged.describe())

# Save
output_file = final_dir / 'merged_biodiversity_expanded.csv'
merged.to_csv(output_file, index=False)

print(f"\n{'='*80}")
print(f"✓ Saved to: {output_file}")
print(f"✓ Dataset now has {merged.shape[0]} observations!")
print(f"{'='*80}")