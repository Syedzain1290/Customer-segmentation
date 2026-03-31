# 👥 Customer Segmentation System

> Groups customers into actionable segments using K-Means clustering and PCA — enabling targeted marketing and personalized experiences.

!\[Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square\&logo=python)
!\[scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square)
!\[Plotly](https://img.shields.io/badge/Plotly-Visualization-blue?style=flat-square)
!\[Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=flat-square)
!\[Unsupervised](https://img.shields.io/badge/ML-Unsupervised-green?style=flat-square)

\---

## 📌 Overview

An unsupervised machine learning system that automatically groups customers into meaningful segments based on their behavior and demographics. Uses K-Means clustering with the Elbow Method to find the optimal number of segments, PCA for 2D visualization, and Silhouette Scoring to validate cluster quality. Includes RFM (Recency, Frequency, Monetary) analysis support for e-commerce datasets.

\---

## ✨ Features

* **K-Means Clustering** — Automatically groups customers by behavioral similarity
* **Elbow Method** — Finds the optimal number of customer segments
* **Silhouette Scoring** — Validates how well-separated the clusters are
* **PCA Visualization** — Compresses multi-dimensional data to 2D scatter plot
* **Radar Chart** — Side-by-side profile comparison for all segments
* **Feature Correlation Heatmap** — Shows relationships between customer variables
* **City Breakdown** — Segment distribution across geographic regions
* **Revenue Analysis** — Total revenue contribution per segment
* **RFM Support** — Automatically builds Recency/Frequency/Monetary features from transaction data
* **Business Recommendations** — Marketing action per segment

\---

## 🧠 Key Concepts

|Concept|Explanation|
|-|-|
|**K-Means**|Assigns each customer to the nearest cluster center, iterates until stable|
|**Elbow Method**|Plots inertia vs k — the "elbow" point is the optimal number of clusters|
|**Silhouette Score**|Measures how similar a customer is to its own cluster vs other clusters (0-1, higher = better)|
|**PCA**|Compresses 6 features → 2 dimensions for human-readable visualization|
|**RFM**|Recency (how recently), Frequency (how often), Monetary (how much) — classic segmentation framework|
|**Inertia**|Sum of squared distances from each point to its cluster center — lower = tighter clusters|

\---

## 🎯 Typical Segments Discovered

|Segment|Profile|Recommended Action|
|-|-|-|
|🟢 High Value|Heavy users, high spend, loyal|Reward with premium offers|
|🔴 At Risk|Declining engagement|Win-back campaigns|
|🔵 Occasional|Low frequency, low spend|Affordable starter packages|
|🟡 Growing|Young, increasing usage|Nurture with targeted offers|

\---

## 🛠️ Tech Stack

|Tool|Purpose|
|-|-|
|`Python`|Core programming language|
|`scikit-learn`|K-Means, PCA, Silhouette Score|
|`Pandas`|Data manipulation|
|`Plotly`|Interactive scatter plots, radar charts|
|`Streamlit`|Web dashboard|
|`NumPy`|Numerical operations|

\---

## 🚀 Getting Started

### 1\. Clone the Repository

```bash
git clone https://github.com/YOUR\_USERNAME/customer-segmentation.git
cd customer-segmentation
```

### 2\. Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn plotly matplotlib seaborn
```

### 3\. Run the App

```bash
streamlit run customer\_segmentation.py
```

> ✅ Works immediately with built-in simulated data — no dataset needed!

\---

## 📂 Compatible Datasets

Works with any customer dataset. Tested with:

* 👉 [Customer Segmentation Dataset](https://www.kaggle.com/datasets/yasserh/customer-segmentation-dataset)
* 👉 [Online Retail Dataset](https://www.kaggle.com/datasets/vijayuv/onlineretail) — auto-builds RFM features

\---

## 📁 Project Structure

```
customer-segmentation/
├── customer\_segmentation.py    # Main Streamlit app
├── preview.png                 # Dashboard screenshot
└── README.md                   # This file
```

\---

## 🔮 Future Improvements

* \[ ] Add DBSCAN clustering for non-spherical clusters
* \[ ] Add hierarchical clustering comparison
* \[ ] Integrate with CRM for live customer data
* \[ ] Add segment transition tracking over time
* \[ ] Build automated email campaign trigger per segment

\---

## 👤 Author

**Syed Abideen** · [GitHub](https://github.com/your-username)

