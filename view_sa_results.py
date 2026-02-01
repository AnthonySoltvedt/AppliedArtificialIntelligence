import pandas as pd
from pathlib import Path

results_file = Path('../data/final/sa_results.csv')

if results_file.exists():
    print("=" * 80)
    print("SIMULATED ANNEALING RESULTS")
    print("=" * 80)

    df = pd.read_csv(results_file)
    print("\nAll trial results:")
    print(df)

    print(f"\nBest accuracy: {df['best_score'].max():.4f}")
    print(f"Mean accuracy: {df['best_score'].mean():.4f}")
    print(f"Average features selected: {df['n_features'].mean():.2f}")

else:
    print("Results file not found!")
    print("The script may not have completed the results saving step.")