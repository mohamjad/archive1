import numpy as np
import pandas as pd
from sklearn.datasets import load_boston
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_explore_data():
    boston = load_boston()
    df = pd.DataFrame(boston.data, columns=boston.feature_names)
    df['PRICE'] = boston.target
    
    print("Dataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    print("\nDataset info:")
    print(df.info())
    print("\nBasic statistics:")
    print(df.describe())
    
    return df

def visualize_data(df):
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.hist(df['PRICE'], bins=30, edgecolor='black')
    plt.xlabel('Price')
    plt.ylabel('Frequency')
    plt.title('Price Distribution')
    
    plt.subplot(2, 2, 2)
    plt.scatter(df['RM'], df['PRICE'], alpha=0.5)
    plt.xlabel('Average Rooms')
    plt.ylabel('Price')
    plt.title('Rooms vs Price')
    
    plt.subplot(2, 2, 3)
    plt.scatter(df['LSTAT'], df['PRICE'], alpha=0.5)
    plt.xlabel('Lower Status %')
    plt.ylabel('Price')
    plt.title('LSTAT vs Price')
    
    plt.subplot(2, 2, 4)
    correlation = df[['RM', 'LSTAT', 'PTRATIO', 'PRICE']].corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation')
    
    plt.tight_layout()
    plt.savefig('data/visualizations.png')
    print("\nVisualizations saved to data/visualizations.png")

def train_linear_regression(df):
    X = df.drop('PRICE', axis=1)
    y = df['PRICE']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse = mean_squared_error(y_test, y_pred_test)
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    
    print("\nModel Performance:")
    print(f"Training MSE: {train_mse:.2f}")
    print(f"Test MSE: {test_mse:.2f}")
    print(f"Training R²: {train_r2:.4f}")
    print(f"Test R²: {test_r2:.4f}")
    
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(y_train, y_pred_train, alpha=0.5)
    plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Training Set Predictions')
    
    plt.subplot(1, 2, 2)
    plt.scatter(y_test, y_pred_test, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Test Set Predictions')
    
    plt.tight_layout()
    plt.savefig('data/predictions.png')
    print("\nPrediction plots saved to data/predictions.png")
    
    return model

def main():
    print("=" * 50)
    print("Intro to Python ML - Boston Housing Analysis")
    print("=" * 50)
    
    df = load_and_explore_data()
    visualize_data(df)
    model = train_linear_regression(df)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()
