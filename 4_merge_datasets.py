import pandas as pd
import numpy as np
from pathlib import Path

final_dir = Path('../data/final')
output_file = final_dir / 'merged_biodiversity_data.csv'

print("="*80)
print("MERGING BIODIVERSITY DATASETS")
print("="*80)

# ============================================================================
# LOAD ALL CLEAN DATASETS
# ============================================================================

pollinators = pd.read_csv(final_dir / 'pollinating_insects_clean.csv')
butterflies = pd.read_csv(final_dir / 'butterflies_clean.csv')
plants = pd.read_csv(final_dir / 'plants_clean.csv')
agriculture = pd.read_csv(final_dir / 'agriculture_schemes_clean.csv')
habitat = pd.read_csv(final_dir / 'habitat_connectivity_clean.csv')

print("\n1. Loaded all datasets")
print(f"   Pollinators: {pollinators.shape}")
print(f"   Butterflies: {butterflies.shape}")
print(f"   Plants: {plants.shape}")
print(f"   Agriculture: {agriculture.shape}")
print(f"   Habitat: {habitat.shape}")

# ============================================================================
# FILTER TO COMMON TIME PERIOD: 2015-2022
# ============================================================================

# Common period where we have data from all sources
START_YEAR = 2015
END_YEAR = 2022

pollinators_filtered = pollinators[(pollinators['Year'] >= START_YEAR) &
                                   (pollinators['Year'] <= END_YEAR)].copy()
butterflies_filtered = butterflies[(butterflies['Year'] >= START_YEAR) &
                                   (butterflies['Year'] <= END_YEAR)].copy()
plants_filtered = plants[(plants['Year'] >= START_YEAR) &
                        (plants['Year'] <= END_YEAR)].copy()
agriculture_filtered = agriculture[(agriculture['Year'] >= START_YEAR) &
                                   (agriculture['Year'] <= END_YEAR)].copy()

print(f"\n2. Filtered to {START_YEAR}-{END_YEAR}:")
print(f"   Pollinators: {pollinators_filtered.shape}")
print(f"   Butterflies: {butterflies_filtered.shape}")
print(f"   Plants: {plants_filtered.shape}")
print(f"   Agriculture: {agriculture_filtered.shape}")

# ============================================================================
# CREATE TARGET VARIABLE: Year-over-year change in pollinator occupancy
# ============================================================================

pollinators_filtered = pollinators_filtered.sort_values('Year').reset_index(drop=True)

# Calculate year-over-year change
pollinators_filtered['Occupancy_Change'] = pollinators_filtered['Indicator (mean occupancy)'].diff()

# Create binary target: 1 = increased, 0 = decreased
pollinators_filtered['Target_Increased'] = (pollinators_filtered['Occupancy_Change'] > 0).astype(int)

# Remove first year (no previous year to compare)
pollinators_filtered = pollinators_filtered.dropna(subset=['Occupancy_Change'])

print(f"\n3. Created target variable:")
print(f"   Years with increase: {(pollinators_filtered['Target_Increased'] == 1).sum()}")
print(f"   Years with decrease: {(pollinators_filtered['Target_Increased'] == 0).sum()}")

# ============================================================================
# AGGREGATE MULTI-LEVEL DATA
# ============================================================================

# Plants: Average across all habitats per year
plants_agg = plants_filtered.groupby('Year').agg({
    'Unsmoothed index': 'mean',
    'Lower 95 CI': 'mean',
    'Upper 95 CI': 'mean'
}).reset_index()
plants_agg.columns = ['Year', 'Plant_Index_Mean', 'Plant_Index_Lower_CI', 'Plant_Index_Upper_CI']

print(f"\n4. Aggregated Plants data: {plants_agg.shape}")

# Agriculture: Total area across all countries per year
agriculture_agg = agriculture_filtered.groupby('Year').agg({
    'Area (Million Hectares)': 'sum'
}).reset_index()
agriculture_agg.columns = ['Year', 'Agri_Scheme_Total_Area']

print(f"   Aggregated Agriculture data: {agriculture_agg.shape}")

# ============================================================================
# SIMPLIFY COLUMN NAMES
# ============================================================================

pollinators_simple = pollinators_filtered[['Year', 'Indicator (mean occupancy)', 'Target_Increased']].copy()
pollinators_simple.columns = ['Year', 'Pollinator_Occupancy', 'Target_Increased']

butterflies_simple = butterflies_filtered[['Year', 'Smoothed index']].copy()
butterflies_simple.columns = ['Year', 'Butterfly_Index']

# ============================================================================
# MERGE ALL DATASETS
# ============================================================================

# Start with pollinators (has target variable)
merged = pollinators_simple.copy()

# Merge butterflies
merged = merged.merge(butterflies_simple, on='Year', how='left')

# Merge plants
merged = merged.merge(plants_agg, on='Year', how='left')

# Merge agriculture
merged = merged.merge(agriculture_agg, on='Year', how='left')

print(f"\n5. Merged dataset shape: {merged.shape}")
print(f"\n   Columns: {list(merged.columns)}")

# ============================================================================
# CHECK FOR MISSING VALUES
# ============================================================================

print(f"\n6. Missing values check:")
missing = merged.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("   ✓ No missing values!")

# ============================================================================
# DISPLAY FINAL DATASET
# ============================================================================

print(f"\n{'='*80}")
print("FINAL MERGED DATASET")
print(f"{'='*80}")
print(f"\nShape: {merged.shape[0]} rows × {merged.shape[1]} columns")
print(f"\nColumns:")
for col in merged.columns:
    print(f"  - {col}")

print(f"\nFull dataset:")
print(merged)

print(f"\nStatistical summary:")
print(merged.describe())

# ============================================================================
# SAVE MERGED DATASET
# ============================================================================

merged.to_csv(output_file, index=False)
print(f"\n{'='*80}")
print(f"✓ Saved merged dataset to: {output_file}")
print(f"{'='*80}")

# ============================================================================
# FEATURE CORRELATION ANALYSIS
# ============================================================================

print(f"\n{'='*80}")
print("CORRELATION WITH TARGET VARIABLE")
print(f"{'='*80}")

# Calculate correlations
features = ['Pollinator_Occupancy', 'Butterfly_Index', 'Plant_Index_Mean', 'Agri_Scheme_Total_Area']
for feature in features:
    if feature in merged.columns:
        corr = merged[['Target_Increased', feature]].corr().iloc[0, 1]
        print(f"{feature:40s}: {corr:7.4f}")

print(f"\n{'='*80}")
print("MERGE COMPLETE!")
print(f"{'='*80}")