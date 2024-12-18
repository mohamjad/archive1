import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

def generate_mall_customers_data(n_samples=200):
    np.random.seed(42)
    age = np.random.randint(18, 70, n_samples)
    annual_income = np.random.randint(15, 150, n_samples) * 1000
    spending_score = np.random.randint(1, 100, n_samples)
    
    df = pd.DataFrame({
        'Age': age,
        'Annual Income': annual_income,
        'Spending Score': spending_score
    })
    return df

def find_optimal_clusters(X, max_k=10):
    inertias = []
    silhouette_scores = []
    k_range = range(2, max_k + 1)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))
    
    return k_range, inertias, silhouette_scores

def visualize_elbow_method(k_range, inertias, silhouette_scores):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(k_range, inertias, 'bo-')
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia')
    ax1.set_title('Elbow Method')
    ax1.grid(True)
    
    ax2.plot(k_range, silhouette_scores, 'ro-')
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Score vs k')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('data/elbow_method.png')
    print("Elbow method plot saved to data/elbow_method.png")

def perform_kmeans_clustering(X, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    silhouette_avg = silhouette_score(X, labels)
    print(f"\nK-Means Clustering Results:")
    print(f"Number of clusters: {n_clusters}")
    print(f"Silhouette Score: {silhouette_avg:.4f}")
    print(f"Inertia: {kmeans.inertia_:.2f}")
    
    return kmeans, labels

def visualize_clusters_2d(X, labels, centroids, title="K-Means Clustering"):
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6, s=50)
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=200, linewidths=3, label='Centroids')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.colorbar(scatter)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'data/{title.lower().replace(" ", "_")}.png')
    print(f"Cluster visualization saved to data/{title.lower().replace(' ', '_')}.png")

def perform_pca_reduction(X, n_components=2):
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    
    explained_variance = pca.explained_variance_ratio_
    print(f"\nPCA Results:")
    print(f"Explained variance ratio: {explained_variance}")
    print(f"Total explained variance: {sum(explained_variance):.4f}")
    
    return X_pca, pca

def compare_dbscan(X):
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    labels_dbscan = dbscan.fit_predict(X)
    
    n_clusters_dbscan = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
    n_noise = list(labels_dbscan).count(-1)
    
    print(f"\nDBSCAN Results:")
    print(f"Number of clusters: {n_clusters_dbscan}")
    print(f"Number of noise points: {n_noise}")
    
    if n_clusters_dbscan > 0:
        silhouette_avg = silhouette_score(X, labels_dbscan)
        print(f"Silhouette Score: {silhouette_avg:.4f}")
    
    return dbscan, labels_dbscan

def main():
    print("=" * 50)
    print("Basic Clustering with k-Means")
    print("=" * 50)
    
    df = generate_mall_customers_data()
    print(f"\nDataset shape: {df.shape}")
    print(df.head())
    
    X = df.values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    k_range, inertias, silhouette_scores = find_optimal_clusters(X_scaled)
    visualize_elbow_method(k_range, inertias, silhouette_scores)
    
    optimal_k = k_range[np.argmax(silhouette_scores)]
    print(f"\nOptimal number of clusters (based on silhouette score): {optimal_k}")
    
    kmeans, labels = perform_kmeans_clustering(X_scaled, n_clusters=optimal_k)
    
    X_pca, pca = perform_pca_reduction(X_scaled, n_components=2)
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    visualize_clusters_2d(X_pca, labels, centroids_pca, "K-Means Clustering (PCA)")
    
    compare_dbscan(X_scaled)
    
    print("\nClustering analysis complete!")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()
