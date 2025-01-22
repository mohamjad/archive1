import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from collections import Counter, defaultdict
import matplotlib.pyplot as plt

def generate_social_media_posts(n_posts=500):
    np.random.seed(42)
    
    hashtags_pool = [
        'ai', 'machinelearning', 'python', 'datascience', 'tech', 'coding',
        'deeplearning', 'neuralnetworks', 'nlp', 'computervision',
        'blockchain', 'crypto', 'web3', 'defi', 'nft',
        'fitness', 'health', 'workout', 'nutrition', 'wellness',
        'travel', 'photography', 'nature', 'adventure', 'explore',
        'food', 'cooking', 'recipe', 'restaurant', 'foodie',
        'music', 'art', 'design', 'creativity', 'inspiration'
    ]
    
    posts = []
    for i in range(n_posts):
        n_hashtags = np.random.randint(2, 8)
        selected_hashtags = np.random.choice(hashtags_pool, n_hashtags, replace=False)
        hashtag_string = ' '.join(['#' + tag for tag in selected_hashtags])
        
        likes = np.random.randint(10, 10000)
        shares = np.random.randint(0, likes // 10)
        comments = np.random.randint(0, likes // 20)
        
        posts.append({
            'post_id': i,
            'hashtags': hashtag_string,
            'hashtag_list': selected_hashtags.tolist(),
            'likes': likes,
            'shares': shares,
            'comments': comments,
            'engagement': likes + shares * 2 + comments * 3
        })
    
    return pd.DataFrame(posts)

def build_hashtag_cooccurrence_matrix(df):
    hashtag_list = []
    for hashtags in df['hashtag_list']:
        hashtag_list.extend(hashtags)
    
    unique_hashtags = list(set(hashtag_list))
    cooccurrence = defaultdict(lambda: defaultdict(int))
    
    for hashtags in df['hashtag_list']:
        for i, h1 in enumerate(hashtags):
            for h2 in hashtags[i+1:]:
                cooccurrence[h1][h2] += 1
                cooccurrence[h2][h1] += 1
    
    cooccurrence_df = pd.DataFrame(index=unique_hashtags, columns=unique_hashtags, dtype=int).fillna(0)
    for h1 in cooccurrence:
        for h2 in cooccurrence[h1]:
            cooccurrence_df.loc[h1, h2] = cooccurrence[h1][h2]
    
    return cooccurrence_df

def calculate_cosine_similarity_clusters(df, n_clusters=5):
    vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r'#\w+')
    hashtag_vectors = vectorizer.fit_transform(df['hashtags'])
    
    similarity_matrix = cosine_similarity(hashtag_vectors)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(hashtag_vectors)
    
    df['cluster'] = clusters
    
    return similarity_matrix, clusters, vectorizer

def identify_trending_topics(df, top_n=10):
    cluster_trends = []
    
    for cluster_id in df['cluster'].unique():
        cluster_posts = df[df['cluster'] == cluster_id]
        total_engagement = cluster_posts['engagement'].sum()
        avg_engagement = cluster_posts['engagement'].mean()
        post_count = len(cluster_posts)
        
        hashtag_counter = Counter()
        for hashtags in cluster_posts['hashtag_list']:
            hashtag_counter.update(hashtags)
        
        top_hashtags = [tag for tag, count in hashtag_counter.most_common(5)]
        
        cluster_trends.append({
            'cluster_id': cluster_id,
            'total_engagement': total_engagement,
            'avg_engagement': avg_engagement,
            'post_count': post_count,
            'top_hashtags': top_hashtags
        })
    
    trends_df = pd.DataFrame(cluster_trends)
    trends_df = trends_df.sort_values('total_engagement', ascending=False)
    
    return trends_df.head(top_n)

def visualize_trends(trends_df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].barh(range(len(trends_df)), trends_df['total_engagement'])
    axes[0, 0].set_yticks(range(len(trends_df)))
    axes[0, 0].set_yticklabels([f"Cluster {i}" for i in trends_df['cluster_id']])
    axes[0, 0].set_xlabel('Total Engagement')
    axes[0, 0].set_title('Total Engagement by Cluster')
    axes[0, 0].invert_yaxis()
    
    axes[0, 1].barh(range(len(trends_df)), trends_df['avg_engagement'])
    axes[0, 1].set_yticks(range(len(trends_df)))
    axes[0, 1].set_yticklabels([f"Cluster {i}" for i in trends_df['cluster_id']])
    axes[0, 1].set_xlabel('Average Engagement')
    axes[0, 1].set_title('Average Engagement by Cluster')
    axes[0, 1].invert_yaxis()
    
    axes[1, 0].bar(range(len(trends_df)), trends_df['post_count'])
    axes[1, 0].set_xticks(range(len(trends_df)))
    axes[1, 0].set_xticklabels([f"C{i}" for i in trends_df['cluster_id']], rotation=45)
    axes[1, 0].set_ylabel('Post Count')
    axes[1, 0].set_title('Number of Posts per Cluster')
    
    top_hashtags_all = []
    for hashtags in trends_df['top_hashtags']:
        top_hashtags_all.extend(hashtags)
    
    hashtag_counts = Counter(top_hashtags_all)
    top_10_hashtags = hashtag_counts.most_common(10)
    
    axes[1, 1].barh(range(len(top_10_hashtags)), [count for _, count in top_10_hashtags])
    axes[1, 1].set_yticks(range(len(top_10_hashtags)))
    axes[1, 1].set_yticklabels([tag for tag, _ in top_10_hashtags])
    axes[1, 1].set_xlabel('Frequency')
    axes[1, 1].set_title('Top 10 Hashtags Across All Trends')
    axes[1, 1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('data/trend_analysis.png')
    print("\nTrend analysis visualization saved to data/trend_analysis.png")

def main():
    print("=" * 50)
    print("Hashtag Analysis for Trend Detection")
    print("=" * 50)
    
    df = generate_social_media_posts(n_posts=500)
    print(f"\nGenerated {len(df)} social media posts")
    print(df.head())
    
    cooccurrence_matrix = build_hashtag_cooccurrence_matrix(df)
    print(f"\nHashtag co-occurrence matrix shape: {cooccurrence_matrix.shape}")
    
    similarity_matrix, clusters, vectorizer = calculate_cosine_similarity_clusters(df, n_clusters=8)
    print(f"\nClustered posts into {len(set(clusters))} groups")
    
    trends = identify_trending_topics(df, top_n=8)
    print("\nTop Trending Topics:")
    print(trends[['cluster_id', 'total_engagement', 'avg_engagement', 'post_count', 'top_hashtags']])
    
    visualize_trends(trends)
    
    print("\nTrend detection analysis complete!")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()
