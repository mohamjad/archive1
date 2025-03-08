import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args
import matplotlib.pyplot as plt

def generate_dataset(n_samples=1000, n_features=20):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=10,
        n_classes=2,
        random_state=42
    )
    return X, y

def optimize_random_forest(X, y, n_calls=50):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    space = [
        Integer(10, 200, name='n_estimators'),
        Integer(2, 20, name='max_depth'),
        Integer(2, 10, name='min_samples_split'),
        Integer(1, 5, name='min_samples_leaf')
    ]
    
    @use_named_args(space=space)
    def objective(**params):
        model = RandomForestClassifier(
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            min_samples_split=params['min_samples_split'],
            min_samples_leaf=params['min_samples_leaf'],
            random_state=42
        )
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
        return -np.mean(scores)
    
    print("Optimizing Random Forest hyperparameters...")
    result = gp_minimize(
        func=objective,
        dimensions=space,
        n_calls=n_calls,
        random_state=42,
        acq_func='EI'
    )
    
    return result

def optimize_svm(X, y, n_calls=50):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    space = [
        Real(1e-4, 1e2, name='C', prior='log-uniform'),
        Real(1e-4, 1e2, name='gamma', prior='log-uniform')
    ]
    
    @use_named_args(space=space)
    def objective(**params):
        model = SVC(
            C=params['C'],
            gamma=params['gamma'],
            random_state=42
        )
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
        return -np.mean(scores)
    
    print("Optimizing SVM hyperparameters...")
    result = gp_minimize(
        func=objective,
        dimensions=space,
        n_calls=n_calls,
        random_state=42,
        acq_func='EI'
    )
    
    return result

def evaluate_optimized_model(X, y, model_type, result):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    if model_type == 'rf':
        best_params = {
            'n_estimators': result.x[0],
            'max_depth': result.x[1],
            'min_samples_split': result.x[2],
            'min_samples_leaf': result.x[3]
        }
        model = RandomForestClassifier(**best_params, random_state=42)
        print(f"\nBest Random Forest Parameters:")
        for key, value in best_params.items():
            print(f"  {key}: {value}")
    
    elif model_type == 'svm':
        best_params = {
            'C': result.x[0],
            'gamma': result.x[1]
        }
        model = SVC(**best_params, random_state=42)
        print(f"\nBest SVM Parameters:")
        for key, value in best_params.items():
            print(f"  {key}: {value:.6f}")
    
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"\nOptimized Model Performance:")
    print(f"  Mean Accuracy: {np.mean(scores):.4f}")
    print(f"  Std Accuracy: {np.std(scores):.4f}")
    print(f"  Best Objective Value: {-result.fun:.4f}")
    
    return model, scores

def visualize_optimization(result, model_name):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    axes[0].plot(result.func_vals)
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Objective Value (Negative Accuracy)')
    axes[0].set_title(f'{model_name} Optimization Progress')
    axes[0].grid(True, alpha=0.3)
    
    best_so_far = np.minimum.accumulate(result.func_vals)
    axes[1].plot(best_so_far)
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Best Objective Value')
    axes[1].set_title(f'{model_name} Best Value Over Time')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = f'data/{model_name.lower().replace(" ", "_")}_optimization.png'
    plt.savefig(filename)
    print(f"\nOptimization plots saved to {filename}")

def compare_with_default(X, y, optimized_model, model_type):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    if model_type == 'rf':
        default_model = RandomForestClassifier(random_state=42)
    elif model_type == 'svm':
        default_model = SVC(random_state=42)
    
    default_scores = cross_val_score(default_model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
    optimized_scores = cross_val_score(optimized_model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
    
    print(f"\nComparison with Default Model:")
    print(f"  Default Mean Accuracy: {np.mean(default_scores):.4f}")
    print(f"  Optimized Mean Accuracy: {np.mean(optimized_scores):.4f}")
    print(f"  Improvement: {np.mean(optimized_scores) - np.mean(default_scores):.4f}")
    
    return default_scores, optimized_scores

def main():
    print("=" * 50)
    print("Bayesian Optimization for Hyperparameter Tuning")
    print("=" * 50)
    
    X, y = generate_dataset(n_samples=1000, n_features=20)
    print(f"\nDataset shape: {X.shape}")
    
    rf_result = optimize_random_forest(X, y, n_calls=50)
    rf_model, rf_scores = evaluate_optimized_model(X, y, 'rf', rf_result)
    visualize_optimization(rf_result, 'Random Forest')
    compare_with_default(X, y, rf_model, 'rf')
    
    print("\n" + "="*50)
    
    svm_result = optimize_svm(X, y, n_calls=50)
    svm_model, svm_scores = evaluate_optimized_model(X, y, 'svm', svm_result)
    visualize_optimization(svm_result, 'SVM')
    compare_with_default(X, y, svm_model, 'svm')
    
    print("\nBayesian optimization complete!")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()
