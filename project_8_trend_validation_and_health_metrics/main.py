import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime, timedelta

def generate_trend_data(n_trends=10, n_posts_per_trend=100):
    np.random.seed(42)
    trends = []
    
    for trend_id in range(n_trends):
        base_time = datetime.now() - timedelta(days=30)
        
        posts = []
        for i in range(n_posts_per_trend):
            post_time = base_time + timedelta(hours=np.random.randint(0, 720))
            
            n_creators = np.random.randint(5, 50)
            creators = [f"creator_{np.random.randint(1, n_creators+1)}" for _ in range(n_posts_per_trend)]
            
            regions = ['US', 'UK', 'CA', 'AU', 'DE', 'FR', 'JP', 'BR', 'IN', 'MX']
            
            posts.append({
                'trend_id': trend_id,
                'post_id': i,
                'timestamp': post_time,
                'creator_id': creators[i],
                'region': np.random.choice(regions),
                'likes': np.random.randint(100, 50000),
                'shares': np.random.randint(0, 5000),
                'comments': np.random.randint(0, 2000),
                'views': np.random.randint(1000, 100000)
            })
        
        trends.extend(posts)
    
    return pd.DataFrame(trends)

def calculate_engagement_rate(df):
    df['engagement'] = df['likes'] + df['shares'] * 2 + df['comments'] * 3
    df['engagement_rate'] = df['engagement'] / df['views']
    return df

def calculate_velocity(df):
    df = df.sort_values('timestamp')
    df['time_diff'] = df.groupby('trend_id')['timestamp'].diff().dt.total_seconds() / 3600
    df['velocity'] = 1 / (df['time_diff'] + 1)
    return df

def calculate_creator_diversity(df):
    trend_metrics = []
    
    for trend_id in df['trend_id'].unique():
        trend_posts = df[df['trend_id'] == trend_id]
        
        unique_creators = trend_posts['creator_id'].nunique()
        total_posts = len(trend_posts)
        creator_diversity = unique_creators / total_posts if total_posts > 0 else 0
        
        creator_counts = trend_posts['creator_id'].value_counts()
        gini_coefficient = calculate_gini(creator_counts.values)
        
        trend_metrics.append({
            'trend_id': trend_id,
            'creator_diversity': creator_diversity,
            'unique_creators': unique_creators,
            'gini_coefficient': gini_coefficient
        })
    
    return pd.DataFrame(trend_metrics)

def calculate_gini(values):
    sorted_values = np.sort(values)
    n = len(sorted_values)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * sorted_values)) / (n * np.sum(sorted_values)) - (n + 1) / n

def calculate_regional_spread(df):
    trend_metrics = []
    
    for trend_id in df['trend_id'].unique():
        trend_posts = df[df['trend_id'] == trend_id]
        
        unique_regions = trend_posts['region'].nunique()
        total_regions = df['region'].nunique()
        regional_spread = unique_regions / total_regions
        
        region_counts = trend_posts['region'].value_counts()
        top_region_share = region_counts.iloc[0] / len(trend_posts) if len(trend_posts) > 0 else 0
        
        trend_metrics.append({
            'trend_id': trend_id,
            'regional_spread': regional_spread,
            'unique_regions': unique_regions,
            'top_region_share': top_region_share
        })
    
    return pd.DataFrame(trend_metrics)

def calculate_trend_health(df):
    df = calculate_engagement_rate(df)
    df = calculate_velocity(df)
    
    creator_metrics = calculate_creator_diversity(df)
    regional_metrics = calculate_regional_spread(df)
    
    trend_health = []
    
    for trend_id in df['trend_id'].unique():
        trend_posts = df[df['trend_id'] == trend_id]
        
        avg_engagement_rate = trend_posts['engagement_rate'].mean()
        avg_velocity = trend_posts['velocity'].mean()
        total_engagement = trend_posts['engagement'].sum()
        
        creator_info = creator_metrics[creator_metrics['trend_id'] == trend_id].iloc[0]
        regional_info = regional_metrics[regional_metrics['trend_id'] == trend_id].iloc[0]
        
        health_score = (
            avg_engagement_rate * 0.3 +
            avg_velocity * 0.2 +
            creator_info['creator_diversity'] * 0.25 +
            regional_info['regional_spread'] * 0.25
        )
        
        trend_health.append({
            'trend_id': trend_id,
            'health_score': health_score,
            'avg_engagement_rate': avg_engagement_rate,
            'avg_velocity': avg_velocity,
            'total_engagement': total_engagement,
            'creator_diversity': creator_info['creator_diversity'],
            'unique_creators': creator_info['unique_creators'],
            'regional_spread': regional_info['regional_spread'],
            'unique_regions': regional_info['unique_regions']
        })
    
    return pd.DataFrame(trend_health)

def validate_trends(health_df, thresholds):
    health_df['is_valid'] = (
        (health_df['health_score'] >= thresholds['min_health_score']) &
        (health_df['avg_engagement_rate'] >= thresholds['min_engagement_rate']) &
        (health_df['creator_diversity'] >= thresholds['min_creator_diversity']) &
        (health_df['regional_spread'] >= thresholds['min_regional_spread'])
    )
    
    return health_df

def visualize_trend_health(health_df):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    axes[0, 0].bar(range(len(health_df)), health_df['health_score'].sort_values(ascending=False))
    axes[0, 0].set_xlabel('Trend (sorted)')
    axes[0, 0].set_ylabel('Health Score')
    axes[0, 0].set_title('Trend Health Scores')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].scatter(health_df['avg_engagement_rate'], health_df['health_score'], 
                      c=health_df['is_valid'], cmap='RdYlGn', alpha=0.6)
    axes[0, 1].set_xlabel('Avg Engagement Rate')
    axes[0, 1].set_ylabel('Health Score')
    axes[0, 1].set_title('Engagement Rate vs Health Score')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[0, 2].scatter(health_df['creator_diversity'], health_df['regional_spread'],
                      c=health_df['health_score'], cmap='viridis', alpha=0.6)
    axes[0, 2].set_xlabel('Creator Diversity')
    axes[0, 2].set_ylabel('Regional Spread')
    axes[0, 2].set_title('Diversity vs Spread')
    axes[0, 2].grid(True, alpha=0.3)
    plt.colorbar(axes[0, 2].collections[0], ax=axes[0, 2], label='Health Score')
    
    axes[1, 0].hist(health_df['health_score'], bins=20, edgecolor='black', alpha=0.7)
    axes[1, 0].axvline(health_df['health_score'].mean(), color='r', linestyle='--', label='Mean')
    axes[1, 0].set_xlabel('Health Score')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Health Score Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    valid_counts = health_df['is_valid'].value_counts()
    axes[1, 1].bar(['Invalid', 'Valid'], [valid_counts.get(False, 0), valid_counts.get(True, 0)])
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Trend Validation Results')
    axes[1, 1].grid(True, alpha=0.3)
    
    top_trends = health_df.nlargest(5, 'health_score')
    axes[1, 2].barh(range(len(top_trends)), top_trends['health_score'])
    axes[1, 2].set_yticks(range(len(top_trends)))
    axes[1, 2].set_yticklabels([f"Trend {tid}" for tid in top_trends['trend_id']])
    axes[1, 2].set_xlabel('Health Score')
    axes[1, 2].set_title('Top 5 Trends by Health Score')
    axes[1, 2].invert_yaxis()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/trend_health_dashboard.png')
    print("\nTrend health dashboard saved to data/trend_health_dashboard.png")

def main():
    print("=" * 50)
    print("Trend Validation and Health Metrics")
    print("=" * 50)
    
    df = generate_trend_data(n_trends=10, n_posts_per_trend=100)
    print(f"\nGenerated {len(df)} posts across {df['trend_id'].nunique()} trends")
    
    health_df = calculate_trend_health(df)
    
    thresholds = {
        'min_health_score': 0.3,
        'min_engagement_rate': 0.05,
        'min_creator_diversity': 0.2,
        'min_regional_spread': 0.3
    }
    
    health_df = validate_trends(health_df, thresholds)
    
    print("\nTrend Health Metrics:")
    print(health_df[['trend_id', 'health_score', 'avg_engagement_rate', 'creator_diversity', 
                     'regional_spread', 'is_valid']])
    
    print(f"\nValidation Summary:")
    print(f"  Valid trends: {health_df['is_valid'].sum()}")
    print(f"  Invalid trends: {(~health_df['is_valid']).sum()}")
    print(f"  Average health score: {health_df['health_score'].mean():.4f}")
    
    visualize_trend_health(health_df)
    
    print("\nTrend validation complete!")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()
