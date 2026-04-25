import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

def calculate_momentum_slope(prices):
    """
    Uses Linear Regression to find the intraday trend (slope) of an asset.
    Shows "AI Trend Prediction".
    """
    if len(prices) < 2: return 0
    X = np.arange(len(prices)).reshape(-1, 1)
    y = prices.values.reshape(-1, 1)
    model = LinearRegression()
    model.fit(X, y)
    return model.coef_[0][0]

def run_realtime_ai_pipeline(df):
    """
    Real-Time AI Terminal Engine:
    - Analyzes Intraday Momentum Slopes
    - Performs Dynamic K-Means Clustering
    - Detects Live Market Anomalies (Isolation Forest)
    - Projects to Latent Space (PCA)
    """
    if df.empty or len(df) < 5:
        return df, 0
        
    # We use Intraday Momentum and Intraday Volatility as features
    features = ['Intraday_Volatility', 'Trend_Slope']
    X = df[features]
    
    # 1. AI Processing Pipeline
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    X_processed = pipeline.fit_transform(X)
    
    # 2. Dynamic Clustering
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_processed)
    
    # 3. Evaluation
    score = silhouette_score(X_processed, df['Cluster'])
    
    # 4. Anomaly Detection (Catching "Flash Crashes" or "Pump & Dumps")
    iso = IsolationForest(contamination=0.1, random_state=42)
    df['Is_Anomaly'] = np.where(iso.fit_predict(X_processed) == -1, 'Anomaly', 'Normal')
    
    # 5. Latent Space Mapping
    pca = PCA(n_components=2)
    pca_coords = pca.fit_transform(X_processed)
    df['PCA1'] = pca_coords[:, 0]
    df['PCA2'] = pca_coords[:, 1]
    
    # 6. Risk Labeling based on Intraday Volatility
    cluster_vols = df.groupby('Cluster')['Intraday_Volatility'].mean().sort_values()
    label_map = {
        cluster_vols.index[0]: 'Low Vol (Stable)',
        cluster_vols.index[1]: 'Mid Vol (Active)',
        cluster_vols.index[2]: 'High Vol (Volatile)'
    }
    df['Market_Sentiment'] = df['Cluster'].map(label_map)
    
    return df, score
