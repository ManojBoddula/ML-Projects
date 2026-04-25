# NSE AI Intelligence: Real-Time Market Discovery

A cutting-edge **AI & ML Engineering** project that performs high-frequency statistical inference on the Indian Stock Market (NSE). This terminal analyzes live 1-minute market intervals to identify intraday clusters and anomalies using Unsupervised Learning.

## 🚀 Key AI Features
- **Real-Time 1m Analysis**: Ingests live tick-level data (1-minute intervals) for high-frequency insights.
- **Dynamic Intraday Clustering**: Uses **K-Means** to segment assets based on their current session's volatility and trend momentum.
- **Trend Prediction (Linear Regression)**: Calculates the **Trend Slope** of price action in real-time to determine Bullish or Bearish sentiment using AI regression.
- **Flash Anomaly Detection**: Employs **Isolation Forests** to identify sudden intraday spikes or crashes that deviate from normal market behavior.
- **Latent Space Visualization**: Projects high-dimensional intraday metrics into a 2D **PCA Space** for a "Market Map" view.

## 🧠 AI Stack
- **K-Means**: For dynamic market segmentation.
- **Linear Regression**: For momentum slope quantification.
- **Isolation Forest**: For real-time outlier detection.
- **PCA**: For manifold learning and visualization.

## 📊 Dashboard Metrics
- **LTP (Last Traded Price)**: Live price tracking.
- **Intraday Volatility**: Sigma calculated over the current session.
- **Model Confidence**: Real-time Silhouette score evaluation.

## 🛠️ Setup Instructions

1. **Activate Environment**:
   ```bash
   .venv\Scripts\activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Terminal**:
   ```bash
   streamlit run app.py
   ```

---
*Developed by an AI & ML Engineer. Optimized for high-frequency statistical analysis.*
