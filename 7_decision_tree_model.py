import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
from pathlib import Path

print("="*80)
print("DECISION TREE CLASSIFIER FOR POLLINATOR PREDICTION")
print("="*80)

# ============================================================================
# LOAD DATA
# ============================================================================

data_file = Path('../data/final/merged_biodiversity_expanded.csv')
df = pd.read_csv(data_file)

print(f"\nLoaded dataset: {df.shape}")
print(f"Time period: {df['Year'].min():.0f} - {df['Year'].max():.0f}")

# ============================================================================
# PREPARE FEATURES - Use SA Results
# ============================================================================

# Based on SA results: Use Agri_Scheme_Area and Plant_Index (best combination)
selected_features = ['Agri_Scheme_Area', 'Plant_Index']

X = df[selected_features]
y = df['Target']

print(f"\n{'='*80}")
print("FEATURES SELECTED (from Simulated Annealing)")
print(f"{'='*80}")
for feat in selected_features:
    print(f"  ✓ {feat}")

print(f"\nTarget distribution:")
print(f"  Decreases (0): {(y == 0).sum()} ({(y == 0).sum()/len(y)*100:.1f}%)")
print(f"  Increases (1): {(y == 1).sum()} ({(y == 1).sum()/len(y)*100:.1f}%)")

# ============================================================================
# TRAIN-TEST SPLIT
# ============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n{'='*80}")
print("DATA SPLIT")
print(f"{'='*80}")
print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# ============================================================================
# BUILD DECISION TREE MODEL
# ============================================================================

print(f"\n{'='*80}")
print("TRAINING DECISION TREE")
print(f"{'='*80}")

# Model parameters
dt_model = DecisionTreeClassifier(
    max_depth=3,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    criterion='gini'
)

# Train
dt_model.fit(X_train, y_train)

print(f"\nModel parameters:")
print(f"  Max depth: {dt_model.max_depth}")
print(f"  Min samples split: {dt_model.min_samples_split}")
print(f"  Min samples leaf: {dt_model.min_samples_leaf}")
print(f"  Criterion: {dt_model.criterion}")
print(f"  Actual tree depth: {dt_model.get_depth()}")
print(f"  Number of leaves: {dt_model.get_n_leaves()}")

# ============================================================================
# EVALUATE ON TRAINING DATA
# ============================================================================

y_train_pred = dt_model.predict(X_train)
train_accuracy = accuracy_score(y_train, y_train_pred)

print(f"\n{'='*80}")
print("TRAINING PERFORMANCE")
print(f"{'='*80}")
print(f"Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"\nClassification Report:")
print(classification_report(y_train, y_train_pred, target_names=['Decrease', 'Increase']))
print(f"Confusion Matrix:")
print(confusion_matrix(y_train, y_train_pred))

# ============================================================================
# EVALUATE ON TEST DATA
# ============================================================================

y_test_pred = dt_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\n{'='*80}")
print("TEST PERFORMANCE")
print(f"{'='*80}")
print(f"Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=['Decrease', 'Increase']))
print(f"Confusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

# ============================================================================
# CROSS-VALIDATION
# ============================================================================

print(f"\n{'='*80}")
print("CROSS-VALIDATION (5-FOLD)")
print(f"{'='*80}")

cv_scores = cross_val_score(dt_model, X, y, cv=5, scoring='accuracy')

print(f"CV Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
print(f"Min: {cv_scores.min():.4f}")
print(f"Max: {cv_scores.max():.4f}")

# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================

print(f"\n{'='*80}")
print("FEATURE IMPORTANCE")
print(f"{'='*80}")

importances = dt_model.feature_importances_
for feat, imp in zip(selected_features, importances):
    print(f"{feat:25s}: {imp:.4f} ({imp*100:.2f}%)")

# ============================================================================
# VISUALIZE DECISION TREE
# ============================================================================

print(f"\n{'='*80}")
print("CREATING VISUALIZATIONS")
print(f"{'='*80}")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Decision Tree
ax1 = axes[0, 0]
plot_tree(dt_model,
          feature_names=selected_features,
          class_names=['Decrease', 'Increase'],
          filled=True,
          rounded=True,
          ax=ax1,
          fontsize=10)
ax1.set_title('Decision Tree Structure', fontsize=14, fontweight='bold')

# Plot 2: Feature Importance
ax2 = axes[0, 1]
ax2.barh(selected_features, importances, color='steelblue')
ax2.set_xlabel('Importance', fontsize=12)
ax2.set_title('Feature Importance', fontsize=14, fontweight='bold')
ax2.grid(axis='x', alpha=0.3)

# Plot 3: Confusion Matrix (Test Set)
ax3 = axes[1, 0]
cm = confusion_matrix(y_test, y_test_pred)
im = ax3.imshow(cm, cmap='Blues')
ax3.set_xticks([0, 1])
ax3.set_yticks([0, 1])
ax3.set_xticklabels(['Decrease', 'Increase'])
ax3.set_yticklabels(['Decrease', 'Increase'])
ax3.set_xlabel('Predicted', fontsize=12)
ax3.set_ylabel('Actual', fontsize=12)
ax3.set_title('Confusion Matrix (Test Set)', fontsize=14, fontweight='bold')
# Add text annotations
for i in range(2):
    for j in range(2):
        text = ax3.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=16)
plt.colorbar(im, ax=ax3)

# Plot 4: Cross-validation scores
ax4 = axes[1, 1]
ax4.plot(range(1, 6), cv_scores, marker='o', linewidth=2, markersize=8, color='steelblue')
ax4.axhline(cv_scores.mean(), color='red', linestyle='--', label=f'Mean: {cv_scores.mean():.3f}')
ax4.set_xlabel('Fold', fontsize=12)
ax4.set_ylabel('Accuracy', fontsize=12)
ax4.set_title('Cross-Validation Accuracy by Fold', fontsize=14, fontweight='bold')
ax4.set_xticks(range(1, 6))
ax4.set_ylim(0, 1)
ax4.grid(alpha=0.3)
ax4.legend()

plt.tight_layout()
viz_file = Path('../results/decision_tree_results.png')
viz_file.parent.mkdir(exist_ok=True)
plt.savefig(viz_file, dpi=300, bbox_inches='tight')
print(f"\n✓ Saved visualization to: {viz_file}")

# ============================================================================
# SAVE MODEL RESULTS
# ============================================================================

results = {
    'Model': 'Decision Tree',
    'Features': ', '.join(selected_features),
    'Train_Accuracy': train_accuracy,
    'Test_Accuracy': test_accuracy,
    'CV_Mean': cv_scores.mean(),
    'CV_Std': cv_scores.std(),
    'Tree_Depth': dt_model.get_depth(),
    'Num_Leaves': dt_model.get_n_leaves()
}

results_df = pd.DataFrame([results])
results_file = Path('../data/final/decision_tree_results.csv')
results_df.to_csv(results_file, index=False)

print(f"✓ Saved results to: {results_file}")

print(f"\n{'='*80}")
print("✓ DECISION TREE MODELING COMPLETE!")
print(f"{'='*80}")
print(f"\nFinal Model Performance:")
print(f"  Training Accuracy: {train_accuracy:.2%}")
print(f"  Test Accuracy: {test_accuracy:.2%}")
print(f"  Cross-Validation: {cv_scores.mean():.2%} (±{cv_scores.std():.2%})")
print(f"\nKey Insight:")
print(f"  Agriculture scheme area is the strongest predictor")
print(f"  (importance: {importances[0]:.2%})")