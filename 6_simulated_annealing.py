import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

print("=" * 80)
print("SIMULATED ANNEALING FOR FEATURE SELECTION")
print("=" * 80)

# ============================================================================
# LOAD DATA
# ============================================================================

data_file = Path('../data/final/merged_biodiversity_expanded.csv')
df = pd.read_csv(data_file)

print(f"\nLoaded dataset: {df.shape}")

# Separate features and target
X = df.drop(['Year', 'Target'], axis=1)
y = df['Target']

feature_names = list(X.columns)
print(f"\nAvailable features: {feature_names}")
print(f"Target variable: Pollinator increase (1) or decrease (0)")
print(f"  Decreases: {(y == 0).sum()}")
print(f"  Increases: {(y == 1).sum()}")


# ============================================================================
# SIMULATED ANNEALING IMPLEMENTATION
# ============================================================================

class SimulatedAnnealing:
    """
    Simulated Annealing for feature selection.
    Uses 3-fold CV accuracy as fitness function.
    """

    def __init__(self, X, y, feature_names):
        self.X = X.values
        self.y = y.values
        self.feature_names = feature_names
        self.n_features = len(feature_names)

    def evaluate_solution(self, solution):
        """
        Evaluate a feature subset using Decision Tree with cross-validation.
        """
        selected_features = [i for i, use in enumerate(solution) if use == 1]

        if len(selected_features) == 0:
            return 0.0

        X_subset = self.X[:, selected_features]

        model = DecisionTreeClassifier(
            max_depth=3,
            random_state=42,
            min_samples_split=4
        )

        try:
            scores = cross_val_score(model, X_subset, self.y, cv=3, scoring='accuracy')
            return scores.mean()
        except:
            return 0.0

    def get_neighbor(self, solution):
        """Generate neighbor by flipping one random feature."""
        neighbor = solution.copy()
        flip_idx = np.random.randint(0, self.n_features)
        neighbor[flip_idx] = 1 - neighbor[flip_idx]
        return neighbor

    def acceptance_probability(self, old_score, new_score, temperature):
        """Calculate probability of accepting worse solution."""
        if new_score > old_score:
            return 1.0
        else:
            return np.exp((new_score - old_score) / temperature)

    def optimize(self, initial_temp=100, cooling_rate=0.95, max_iterations=100):
        """Run Simulated Annealing optimization."""

        print(f"\n{'=' * 80}")
        print("RUNNING SIMULATED ANNEALING")
        print(f"{'=' * 80}")
        print(f"Initial temperature: {initial_temp}")
        print(f"Cooling rate: {cooling_rate}")
        print(f"Max iterations: {max_iterations}")

        # Initialize with random solution
        current_solution = np.random.binomial(1, 0.5, self.n_features)
        current_score = self.evaluate_solution(current_solution)

        best_solution = current_solution.copy()
        best_score = current_score

        temperature = initial_temp
        history = []

        print(f"\nInitial solution:")
        print(f"  Features selected: {current_solution.sum()}/{self.n_features}")
        print(f"  CV Accuracy: {current_score:.4f}")

        for iteration in range(max_iterations):
            neighbor = self.get_neighbor(current_solution)
            neighbor_score = self.evaluate_solution(neighbor)

            accept_prob = self.acceptance_probability(current_score, neighbor_score, temperature)

            if np.random.random() < accept_prob:
                current_solution = neighbor
                current_score = neighbor_score

                if current_score > best_score:
                    best_solution = current_solution.copy()
                    best_score = current_score
                    print(
                        f"  Iteration {iteration + 1}: New best! Accuracy = {best_score:.4f}, Features = {best_solution.sum()}")

            temperature *= cooling_rate

            history.append({
                'iteration': iteration + 1,
                'temperature': temperature,
                'current_score': current_score,
                'best_score': best_score,
                'n_features': current_solution.sum()
            })

            if (iteration + 1) % 20 == 0:
                print(f"  Iteration {iteration + 1}: Best score = {best_score:.4f}, Temp = {temperature:.2f}")

        print(f"\n{'=' * 80}")
        print("OPTIMIZATION COMPLETE")
        print(f"{'=' * 80}")

        return best_solution, best_score, history


# ============================================================================
# RUN OPTIMIZATION - 10 TRIALS
# ============================================================================

sa = SimulatedAnnealing(X, y, feature_names)

print(f"\n{'=' * 80}")
print("RUNNING 10 TRIALS WITH DIFFERENT RANDOM SEEDS")
print(f"{'=' * 80}")

results = []

for trial in range(10):
    print(f"\n{'*' * 80}")
    print(f"TRIAL {trial + 1}/10")
    print(f"{'*' * 80}")

    np.random.seed(trial)

    best_solution, best_score, history = sa.optimize(
        initial_temp=100,
        cooling_rate=0.95,
        max_iterations=100
    )

    selected_features = [feature_names[i] for i, use in enumerate(best_solution) if use == 1]

    results.append({
        'trial': trial + 1,
        'best_score': best_score,
        'n_features': len(selected_features),
        'selected_features': ', '.join(selected_features)
    })

    print(f"\nTrial {trial + 1} Results:")
    print(f"  Best CV Accuracy: {best_score:.4f}")
    print(f"  Features selected ({len(selected_features)}): {', '.join(selected_features)}")

# ============================================================================
# ANALYZE RESULTS
# ============================================================================

print(f"\n{'=' * 80}")
print("SUMMARY ACROSS ALL TRIALS")
print(f"{'=' * 80}")

results_df = pd.DataFrame(results)
print("\n", results_df.to_string(index=False))

print(f"\n{'=' * 80}")
print("STATISTICS")
print(f"{'=' * 80}")
print(f"Mean accuracy: {results_df['best_score'].mean():.4f}")
print(f"Std accuracy: {results_df['best_score'].std():.4f}")
print(f"Best accuracy: {results_df['best_score'].max():.4f}")
print(f"Mean features selected: {results_df['n_features'].mean():.2f}")

# Feature frequency
print(f"\n{'=' * 80}")
print("FEATURE SELECTION FREQUENCY")
print(f"{'=' * 80}")

feature_counts = {feat: 0 for feat in feature_names}
for result in results:
    for feat in result['selected_features'].split(', '):
        if feat in feature_counts:
            feature_counts[feat] += 1

for feat, count in sorted(feature_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"{feat:30s}: {count}/10 trials ({count * 10:.0f}%)")

# Save
output_file = Path('../data/final/sa_results.csv')
results_df.to_csv(output_file, index=False)

print(f"\n{'=' * 80}")
print(f"✓ Saved to: {output_file}")
print(f"✓ SIMULATED ANNEALING COMPLETE!")
print(f"{'=' * 80}")