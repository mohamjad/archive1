import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from scipy import stats
import matplotlib.pyplot as plt

def generate_dataset(n_samples=1000, n_features=20, n_classes=2):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=10,
        n_classes=n_classes,
        random_state=42
    )
    return X, y

def train_and_evaluate_models(X, y, n_splits=5):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    lr_scores = cross_val_score(lr_model, X, y, cv=cv, scoring='accuracy')
    rf_scores = cross_val_score(rf_model, X, y, cv=cv, scoring='accuracy')
    
    return lr_scores, rf_scores, lr_model, rf_model

def perform_t_test(scores1, scores2):
    t_stat, p_value = stats.ttest_rel(scores1, scores2)
    
    print("\nPaired t-test Results:")
    print(f"t-statistic: {t_stat:.4f}")
    print(f"p-value: {p_value:.4f}")
    
    alpha = 0.05
    if p_value < alpha:
        print(f"Reject null hypothesis (p < {alpha}). Models are significantly different.")
    else:
        print(f"Fail to reject null hypothesis (p >= {alpha}). No significant difference.")
    
    return t_stat, p_value

def calculate_confidence_intervals(scores, confidence=0.95):
    n = len(scores)
    mean = np.mean(scores)
    std_err = stats.sem(scores)
    
    h = std_err * stats.t.ppf((1 + confidence) / 2, n - 1)
    ci_lower = mean - h
    ci_upper = mean + h
    
    print(f"\nConfidence Interval ({confidence*100}%):")
    print(f"Mean: {mean:.4f}")
    print(f"CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
    print(f"Margin of error: {h:.4f}")
    
    return mean, ci_lower, ci_upper

def calculate_effect_size(scores1, scores2):
    pooled_std = np.sqrt((np.var(scores1) + np.var(scores2)) / 2)
    cohens_d = (np.mean(scores1) - np.mean(scores2)) / pooled_std
    
    print(f"\nEffect Size (Cohen's d): {cohens_d:.4f}")
    
    if abs(cohens_d) < 0.2:
        interpretation = "negligible"
    elif abs(cohens_d) < 0.5:
        interpretation = "small"
    elif abs(cohens_d) < 0.8:
        interpretation = "medium"
    else:
        interpretation = "large"
    
    print(f"Interpretation: {interpretation} effect")
    
    return cohens_d

def bootstrap_sampling(scores, n_bootstrap=1000, confidence=0.95):
    bootstrap_means = []
    n = len(scores)
    
    for _ in range(n_bootstrap):
        bootstrap_sample = np.random.choice(scores, size=n, replace=True)
        bootstrap_means.append(np.mean(bootstrap_sample))
    
    bootstrap_means = np.array(bootstrap_means)
    ci_lower = np.percentile(bootstrap_means, (1 - confidence) / 2 * 100)
    ci_upper = np.percentile(bootstrap_means, (1 + confidence) / 2 * 100)
    mean = np.mean(bootstrap_means)
    
    print(f"\nBootstrap Results ({n_bootstrap} iterations):")
    print(f"Mean: {mean:.4f}")
    print(f"CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    return bootstrap_means, mean, ci_lower, ci_upper

def perform_anova(scores_list, model_names):
    f_stat, p_value = stats.f_oneway(*scores_list)
    
    print(f"\nANOVA Results:")
    print(f"F-statistic: {f_stat:.4f}")
    print(f"p-value: {p_value:.4f}")
    
    alpha = 0.05
    if p_value < alpha:
        print(f"Reject null hypothesis (p < {alpha}). At least one model differs significantly.")
    else:
        print(f"Fail to reject null hypothesis (p >= {alpha}). No significant differences.")
    
    return f_stat, p_value

def visualize_statistical_analysis(lr_scores, rf_scores, bootstrap_means):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].boxplot([lr_scores, rf_scores], labels=['Logistic Regression', 'Random Forest'])
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_title('Model Performance Comparison')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].hist(lr_scores, bins=10, alpha=0.7, label='LR', edgecolor='black')
    axes[0, 1].hist(rf_scores, bins=10, alpha=0.7, label='RF', edgecolor='black')
    axes[0, 1].set_xlabel('Accuracy')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Score Distributions')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].hist(bootstrap_means, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 0].axvline(np.mean(bootstrap_means), color='r', linestyle='--', label='Mean')
    axes[1, 0].set_xlabel('Bootstrap Mean')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Bootstrap Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].bar(['LR Mean', 'RF Mean'], [np.mean(lr_scores), np.mean(rf_scores)], 
                   yerr=[stats.sem(lr_scores), stats.sem(rf_scores)], capsize=10)
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('Mean Performance with Standard Error')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/statistical_analysis.png')
    print("\nStatistical analysis plots saved to data/statistical_analysis.png")

def main():
    print("=" * 50)
    print("Statistical Analysis in ML")
    print("=" * 50)
    
    X, y = generate_dataset(n_samples=1000, n_features=20)
    print(f"\nDataset shape: {X.shape}")
    print(f"Classes: {np.unique(y)}")
    
    lr_scores, rf_scores, lr_model, rf_model = train_and_evaluate_models(X, y)
    
    print(f"\nLogistic Regression - Mean: {np.mean(lr_scores):.4f}, Std: {np.std(lr_scores):.4f}")
    print(f"Random Forest - Mean: {np.mean(rf_scores):.4f}, Std: {np.std(rf_scores):.4f}")
    
    perform_t_test(lr_scores, rf_scores)
    
    print("\n" + "="*50)
    print("Logistic Regression Statistics:")
    calculate_confidence_intervals(lr_scores)
    
    print("\n" + "="*50)
    print("Random Forest Statistics:")
    calculate_confidence_intervals(rf_scores)
    
    calculate_effect_size(lr_scores, rf_scores)
    
    bootstrap_means, _, _, _ = bootstrap_sampling(lr_scores)
    
    perform_anova([lr_scores, rf_scores], ['Logistic Regression', 'Random Forest'])
    
    visualize_statistical_analysis(lr_scores, rf_scores, bootstrap_means)
    
    print("\nStatistical analysis complete!")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()
