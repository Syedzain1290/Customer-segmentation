# ============================================================
# 👥 Customer Segmentation
# ============================================================
# Groups customers into meaningful segments using
# K-Means clustering — so Jazz can target the right offer
# to the right customer.
#
# Segments discovered:
#   🟢 High Value    — heavy users, high income, loyal
#   🟡 At Risk       — declining usage, potential churners
#   🔵 Occasional    — low frequency, low spend
#   🟠 Growing       — young, increasing usage trend
#
# ── DATASET ────────────────────────────────────────────────
# Download from Kaggle (pick ONE):
#
#   Option A — Customer Segmentation Dataset:
#     https://www.kaggle.com/datasets/yasserh/customer-segmentation-dataset
#     → File: Mall_Customers.csv
#
#   Option B — Telecom Customer Dataset:
#     https://www.kaggle.com/datasets/abhinav89/telecom-customer
#     → File: telecom_customer.csv
#
# ── SETUP ──────────────────────────────────────────────────
# pip install streamlit pandas numpy scikit-learn plotly matplotlib seaborn
#
# Run:
#   streamlit run customer_segmentation.py
# ─────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Mono:wght@700&display=swap');

    .stApp { background-color: #f8fafc; color: #1e293b; }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e2e8f0; }
    #MainMenu, footer, header { visibility: hidden; }

    .main-header {
        background: linear-gradient(135deg, #ffffff 0%, #fff7ed 100%);
        border: 1px solid #fed7aa;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 8px rgba(234,88,12,0.08);
    }

    .header-title {
        font-family: 'Space Mono', monospace;
        font-size: 1.4rem;
        font-weight: 700;
        color: #ea580c;
    }

    .header-subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        color: #64748b;
        margin-top: 0.3rem;
    }

    .section-title {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #ea580c;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
    }

    [data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }

    [data-testid="metric-container"] label {
        color: #64748b !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.8rem !important;
        letter-spacing: 1px !important;
        text-transform: uppercase !important;
    }

    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #1e293b !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 1.5rem !important;
    }

    .segment-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.2rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
        margin-bottom: 1rem;
        text-align: center;
    }

    .segment-emoji {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }

    .segment-name {
        font-family: 'Space Mono', monospace;
        font-size: 0.9rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }

    .segment-count {
        font-family: 'Inter', sans-serif;
        font-size: 0.8rem;
        color: #64748b;
    }

    .insight-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #ea580c;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        color: #475569;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# SEGMENT CONFIG — labels and colors for each cluster
# ============================================================

SEGMENT_CONFIG = [
    {"name": "High Value",  "emoji": "🟢", "color": "#16a34a",
     "description": "Heavy users, high income, loyal customers",
     "jazz_action": "Reward with loyalty bonuses & premium bundles"},
    {"name": "At Risk",     "emoji": "🔴", "color": "#dc2626",
     "description": "Declining usage, potential churners",
     "jazz_action": "Send win-back offers and retention campaigns"},
    {"name": "Occasional",  "emoji": "🔵", "color": "#2563eb",
     "description": "Low frequency, low spend customers",
     "jazz_action": "Engage with affordable starter packages"},
    {"name": "Growing",     "emoji": "🟡", "color": "#d97706",
     "description": "Young users with increasing usage trend",
     "jazz_action": "Nurture with data bundles and student offers"},
    {"name": "Segment 5",   "emoji": "🟣", "color": "#7c3aed",
     "description": "Mixed usage patterns",
     "jazz_action": "Analyze further for targeted campaigns"},
    {"name": "Segment 6",   "emoji": "⚫", "color": "#475569",
     "description": "Low engagement customers",
     "jazz_action": "Re-engage with promotional offers"},
]

# ============================================================
# GENERATE SAMPLE DATA
# ============================================================

def generate_sample_data(n=2000):
    """
    Generate realistic JazzCash customer data with 4 natural segments:
    - High Value customers
    - At Risk customers
    - Occasional users
    - Growing users
    """
    np.random.seed(42)

    segments = {
        "High Value": {
            "n": 400,
            "age": (35, 50, 8),
            "income": (80000, 150000, 20000),
            "monthly_spend": (5000, 10000, 1500),
            "transactions": (40, 80, 10),
            "tenure_months": (24, 60, 12),
            "data_usage_gb": (15, 30, 5),
        },
        "At Risk": {
            "n": 350,
            "age": (40, 55, 10),
            "income": (40000, 80000, 15000),
            "monthly_spend": (1000, 3000, 500),
            "transactions": (5, 20, 5),
            "tenure_months": (12, 36, 8),
            "data_usage_gb": (2, 8, 2),
        },
        "Occasional": {
            "n": 800,
            "age": (25, 45, 12),
            "income": (25000, 60000, 10000),
            "monthly_spend": (200, 1500, 300),
            "transactions": (2, 10, 3),
            "tenure_months": (1, 12, 4),
            "data_usage_gb": (1, 5, 1.5),
        },
        "Growing": {
            "n": 450,
            "age": (18, 30, 5),
            "income": (20000, 50000, 8000),
            "monthly_spend": (800, 3000, 600),
            "transactions": (15, 35, 8),
            "tenure_months": (3, 18, 5),
            "data_usage_gb": (8, 20, 4),
        },
    }

    dfs = []
    for seg_name, params in segments.items():
        n_seg = params["n"]
        df_seg = pd.DataFrame({
            "age":             np.random.normal(params["age"][0],    params["age"][2],    n_seg).clip(18, 70).astype(int),
            "income":          np.random.normal(params["income"][0], params["income"][2], n_seg).clip(10000, 200000).astype(int),
            "monthly_spend":   np.random.normal(params["monthly_spend"][0], params["monthly_spend"][2], n_seg).clip(100, 15000).astype(int),
            "transactions":    np.random.normal(params["transactions"][0],  params["transactions"][2],  n_seg).clip(1, 100).astype(int),
            "tenure_months":   np.random.normal(params["tenure_months"][0], params["tenure_months"][2], n_seg).clip(1, 72).astype(int),
            "data_usage_gb":   np.random.normal(params["data_usage_gb"][0], params["data_usage_gb"][2], n_seg).clip(0.1, 50).round(1),
            "true_segment":    seg_name
        })
        dfs.append(df_seg)

    df = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    df["customer_id"] = [f"JC-{str(i).zfill(5)}" for i in range(len(df))]
    df["gender"]      = np.random.choice(["Male", "Female"], len(df), p=[0.6, 0.4])
    df["city"]        = np.random.choice(
        ["Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Peshawar"],
        len(df), p=[0.25, 0.22, 0.15, 0.12, 0.1, 0.09, 0.07]
    )
    return df

# ============================================================
# CORE ML FUNCTIONS
# ============================================================

def preprocess_data(df, feature_cols):
    """
    Scale features to same range.
    KMeans uses distance — features on different scales
    (e.g. income=80000 vs age=35) would bias the clustering.
    StandardScaler fixes this by making mean=0, std=1.
    """
    scaler       = StandardScaler()
    scaled_data  = scaler.fit_transform(df[feature_cols])
    scaled_df    = pd.DataFrame(scaled_data, columns=feature_cols)
    return scaled_df, scaler

def find_optimal_clusters(scaled_data, max_k=10):
    """
    Elbow Method — finds the best number of clusters.

    For each k (2 to max_k):
    - Train KMeans with k clusters
    - Calculate inertia (sum of squared distances to cluster centers)

    Plot inertia vs k — the "elbow" point is optimal k.
    At the elbow, adding more clusters gives diminishing returns.
    """
    inertias    = []
    silhouettes = []
    k_range     = range(2, max_k + 1)

    for k in k_range:
        kmeans    = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels    = kmeans.fit_predict(scaled_data)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(scaled_data, labels))

    return list(k_range), inertias, silhouettes

def run_kmeans(scaled_data, n_clusters):
    """
    Train KMeans clustering model.

    KMeans algorithm:
    1. Randomly place k cluster centers
    2. Assign each customer to nearest center
    3. Move centers to mean of their assigned customers
    4. Repeat steps 2-3 until centers stop moving

    Result: every customer gets a cluster label (0, 1, 2...)
    """
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,        # run 10 times with different starting points
        max_iter=300      # maximum iterations to converge
    )
    labels = kmeans.fit_predict(scaled_data)
    return labels, kmeans

def run_pca(scaled_data, n_components=2):
    """
    PCA — Principal Component Analysis.

    We might have 6 features but can only plot 2D.
    PCA compresses 6 dimensions → 2 dimensions
    while keeping as much information as possible.

    This lets us VISUALIZE the clusters on a 2D scatter plot!
    """
    pca        = PCA(n_components=n_components, random_state=42)
    components = pca.fit_transform(scaled_data)
    explained  = pca.explained_variance_ratio_
    return components, explained, pca

def assign_segment_names(df, labels, feature_cols, n_clusters):
    """
    Automatically assign meaningful names to clusters
    based on their feature averages.
    """
    df = df.copy()
    df["cluster"] = labels

    # Calculate mean of each feature per cluster
    cluster_means = df.groupby("cluster")[feature_cols].mean()

    # Rank clusters by monthly_spend (or first feature)
    rank_col  = "monthly_spend" if "monthly_spend" in feature_cols else feature_cols[0]
    spend_rank = cluster_means[rank_col].rank(ascending=False).astype(int)

    segment_map = {}
    for cluster_id in range(n_clusters):
        if cluster_id < len(SEGMENT_CONFIG):
            segment_map[cluster_id] = SEGMENT_CONFIG[spend_rank[cluster_id] - 1]["name"]
        else:
            segment_map[cluster_id] = f"Segment {cluster_id + 1}"

    df["segment"] = df["cluster"].map(segment_map)
    return df, segment_map

# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="main-header">
    <div class="header-title">👥Customer Segmentation</div>
    <div class="header-subtitle">
        K-Means clustering to group customers into actionable segments ·
        Enables targeted marketing & retention campaigns
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("### 👥 Customer Segmentation")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload customer dataset (.csv)",
        type=["csv"]
    )

    st.markdown("---")
    st.markdown("### ⚙️ Model Settings")

    n_clusters = st.slider(
        "Number of Segments (k)",
        min_value=2, max_value=8, value=4,
        help="How many customer groups to create"
    )

    st.markdown("---")
    run_btn = st.button("🚀 RUN SEGMENTATION", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-family:Inter;font-size:0.75rem;color:#94a3b8'>
    Built for Jazz AI Associate Programme 2026
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================

FEATURE_COLS = ["age", "income", "monthly_spend", "transactions",
                "tenure_months", "data_usage_gb"]

if uploaded:
    df_raw = pd.read_csv(uploaded, encoding="latin-1")
    df_raw.columns = df_raw.columns.str.lower().str.strip().str.replace(" ", "_")
    st.sidebar.success(f"✅ Loaded {len(df_raw):,} rows!")

    if "quantity" in df_raw.columns and "unitprice" in df_raw.columns:
        st.sidebar.info("📦 Online Retail dataset detected! Building RFM features...")
        if "invoicedate" in df_raw.columns:
            df_raw["invoicedate"] = pd.to_datetime(df_raw["invoicedate"], errors="coerce")
        df_raw = df_raw[(df_raw["quantity"] > 0) & (df_raw["unitprice"] > 0)]
        df_raw.dropna(subset=["customerid"], inplace=True)
        df_raw["total_spend"] = df_raw["quantity"] * df_raw["unitprice"]
        snapshot = df_raw["invoicedate"].max() + pd.Timedelta(days=1)
        df_raw = df_raw.groupby("customerid").agg(
            recency         = ("invoicedate", lambda x: (snapshot - x.max()).days),
            transactions    = ("invoiceno",   "nunique"),
            monthly_spend   = ("total_spend", "sum"),
            items_bought    = ("quantity",    "sum"),
            unique_products = ("stockcode",   "nunique"),
        ).reset_index()
        df_raw["avg_order_value"] = (df_raw["monthly_spend"] / df_raw["transactions"]).round(2)
        df_raw["income"]          = df_raw["monthly_spend"]
        df_raw["age"]             = 35
        df_raw["tenure_months"]   = (df_raw["recency"] / 30).round(0)
        df_raw["data_usage_gb"]   = df_raw["unique_products"]
        FEATURE_COLS = ["recency", "transactions", "monthly_spend",
                        "avg_order_value", "unique_products", "items_bought"]
    else:
        rename_map = {
            "totalcharges": "monthly_spend", "monthlycharges": "monthly_spend",
            "tenure": "tenure_months", "annualincome": "income",
            "spendingscore": "transactions",
        }
        df_raw.rename(columns=rename_map, inplace=True)
        numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
        FEATURE_COLS = numeric_cols[:6]

    if len(df_raw) > 10000:
        df_raw = df_raw.sample(10000, random_state=42).reset_index(drop=True)
        st.sidebar.warning("⚠️ Sampled to 10,000 rows for speed.")
    st.sidebar.write(f"Features: {FEATURE_COLS}")
else:
    df_raw = generate_sample_data()
    st.sidebar.info("📊 Using simulated data. Upload your CSV to use real data!")

# ============================================================
# ROW 1 — DATA OVERVIEW
# ============================================================

st.markdown('<div class="section-title">📊 Dataset Overview</div>', unsafe_allow_html=True)

col1, col2, col3, col4, col5 = st.columns(5)
with col1: st.metric("Total Customers", f"{len(df_raw):,}")
with col2:
    val = df_raw["monthly_spend"].mean() if "monthly_spend" in df_raw.columns else 0
    st.metric("Avg Monthly Spend", f"PKR {val:,.0f}")
with col3:
    val = df_raw["age"].mean() if "age" in df_raw.columns else 0
    st.metric("Avg Age", f"{val:.0f} yrs")
with col4:
    val = df_raw["transactions"].mean() if "transactions" in df_raw.columns else 0
    st.metric("Avg Transactions", f"{val:.0f}/mo")
with col5:
    val = df_raw["tenure_months"].mean() if "tenure_months" in df_raw.columns else 0
    st.metric("Avg Tenure", f"{val:.0f} mo")

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# ROW 2 — DATA DISTRIBUTION
# ============================================================

st.markdown('<div class="section-title">📈 Customer Data Distribution</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
numeric_preview = df_raw[FEATURE_COLS].select_dtypes(include=["number"]).columns.tolist()
chart_cols = numeric_preview[:3] if len(numeric_preview) >= 3 else numeric_preview

for col, chart_col, color in zip([col1, col2, col3], chart_cols, ["#ea580c","#2563eb","#16a34a"]):
    with col:
        fig = px.histogram(df_raw, x=chart_col, nbins=40,
                           title=f"{chart_col.replace('_',' ').title()} Distribution",
                           color_discrete_sequence=[color])
        fig.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
                          font=dict(color="#64748b", family="Inter"),
                          margin=dict(t=40,b=20,l=10,r=10), height=250, showlegend=False)
        fig.update_xaxes(gridcolor="#e2e8f0")
        fig.update_yaxes(gridcolor="#e2e8f0")
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# ROW 3 — CORRELATION HEATMAP
# ============================================================

st.markdown('<div class="section-title">🔗 Feature Correlations</div>', unsafe_allow_html=True)

corr = df_raw[FEATURE_COLS].corr().round(2)
fig_corr = px.imshow(
    corr,
    color_continuous_scale="RdBu_r",
    title="Feature Correlation Matrix",
    text_auto=True,
    aspect="auto"
)
fig_corr.update_layout(
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    font=dict(color="#64748b", family="Inter"),
    margin=dict(t=40, b=20, l=10, r=10), height=300
)
st.plotly_chart(fig_corr, use_container_width=True)

# ============================================================
# RUN SEGMENTATION
# ============================================================

if run_btn:
    st.markdown('<div class="section-title">🔬 Finding Optimal Number of Segments</div>', unsafe_allow_html=True)

    with st.spinner("Preprocessing data..."):
        scaled_df, scaler = preprocess_data(df_raw, FEATURE_COLS)

    # ── ELBOW METHOD ─────────────────────────────────────────
    with st.spinner("Running Elbow Method..."):
        k_range, inertias, silhouettes = find_optimal_clusters(scaled_df.values, max_k=8)

    col1, col2 = st.columns(2)

    with col1:
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(
            x=k_range, y=inertias,
            mode="lines+markers",
            line=dict(color="#ea580c", width=2),
            marker=dict(size=8, color="#ea580c"),
            name="Inertia"
        ))
        fig_elbow.add_vline(
            x=n_clusters, line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Selected k={n_clusters}"
        )
        fig_elbow.update_layout(
            title="Elbow Method — Finding Optimal k",
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            font=dict(color="#64748b", family="Inter"),
            margin=dict(t=40, b=20, l=10, r=10), height=280
        )
        fig_elbow.update_xaxes(gridcolor="#e2e8f0", title="Number of Clusters (k)")
        fig_elbow.update_yaxes(gridcolor="#e2e8f0", title="Inertia")
        st.plotly_chart(fig_elbow, use_container_width=True)

    with col2:
        fig_sil = go.Figure()
        fig_sil.add_trace(go.Scatter(
            x=k_range, y=silhouettes,
            mode="lines+markers",
            line=dict(color="#2563eb", width=2),
            marker=dict(size=8, color="#2563eb"),
            name="Silhouette Score"
        ))
        fig_sil.add_vline(
            x=n_clusters, line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Selected k={n_clusters}"
        )
        fig_sil.update_layout(
            title="Silhouette Score — Cluster Quality",
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            font=dict(color="#64748b", family="Inter"),
            margin=dict(t=40, b=20, l=10, r=10), height=280
        )
        fig_sil.update_xaxes(gridcolor="#e2e8f0", title="Number of Clusters (k)")
        fig_sil.update_yaxes(gridcolor="#e2e8f0", title="Silhouette Score (higher=better)")
        st.plotly_chart(fig_sil, use_container_width=True)

    # ── TRAIN KMEANS ──────────────────────────────────────────
    with st.spinner(f"Training K-Means with k={n_clusters}..."):
        labels, kmeans_model = run_kmeans(scaled_df.values, n_clusters)

    # ── PCA FOR VISUALIZATION ─────────────────────────────────
    with st.spinner("Running PCA for visualization..."):
        components, explained, pca_model = run_pca(scaled_df.values)

    # ── ASSIGN SEGMENT NAMES ──────────────────────────────────
    df_segmented, segment_map = assign_segment_names(
        df_raw, labels, FEATURE_COLS, n_clusters
    )
    df_segmented["pca_x"] = components[:, 0]
    df_segmented["pca_y"] = components[:, 1]

    silhouette = silhouette_score(scaled_df.values, labels)

    # Store in session state
    st.session_state["df_segmented"] = df_segmented
    st.session_state["segment_map"]  = segment_map
    st.session_state["silhouette"]   = silhouette
    st.session_state["explained"]    = explained
    st.session_state["kmeans"]       = kmeans_model
    st.session_state["n_clusters"]   = n_clusters

    st.success(f"✅ Segmentation complete! Silhouette Score: {silhouette:.3f}")

# ============================================================
# SHOW RESULTS
# ============================================================

if "df_segmented" in st.session_state:
    df_seg      = st.session_state["df_segmented"]
    segment_map = st.session_state["segment_map"]
    silhouette  = st.session_state["silhouette"]
    explained   = st.session_state["explained"]
    n_clusters  = st.session_state["n_clusters"]

    # ── SEGMENT SUMMARY CARDS ─────────────────────────────────
    st.markdown('<div class="section-title">🎯 Customer Segments Found</div>', unsafe_allow_html=True)

    seg_counts = df_seg["segment"].value_counts()
    cols       = st.columns(min(n_clusters, 4))

    for i, (seg_name, count) in enumerate(seg_counts.items()):
        config = next((c for c in SEGMENT_CONFIG if c["name"] == seg_name),
                      SEGMENT_CONFIG[i % len(SEGMENT_CONFIG)])
        pct = count / len(df_seg) * 100

        with cols[i % len(cols)]:
            st.markdown(f"""
            <div class="segment-card">
                <div class="segment-emoji">{config['emoji']}</div>
                <div class="segment-name" style="color:{config['color']}">{seg_name}</div>
                <div style="font-family:'Space Mono',monospace;font-size:1.3rem;color:#1e293b;margin:0.3rem 0">
                    {count:,}
                </div>
                <div class="segment-count">{pct:.1f}% of customers</div>
                <div style="font-family:'Inter',sans-serif;font-size:0.8rem;color:#64748b;margin-top:0.5rem">
                    {config['description']}
                </div>
                <div style="background:{config['color']}15;border:1px solid {config['color']}30;border-radius:8px;padding:0.4rem;margin-top:0.5rem;font-family:'Inter',sans-serif;font-size:0.75rem;color:{config['color']}">
                    💼 {config['jazz_action']}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── PCA SCATTER PLOT ──────────────────────────────────────
    st.markdown('<div class="section-title">🔬 Customer Clusters Visualization (PCA)</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        color_map = {
            seg: next((c["color"] for c in SEGMENT_CONFIG if c["name"] == seg),
                      "#64748b")
            for seg in df_seg["segment"].unique()
        }

        fig_pca = px.scatter(
            df_seg, x="pca_x", y="pca_y",
            color="segment",
            color_discrete_map=color_map,
            title=f"Customer Segments in 2D (PCA) — {explained[0]*100:.1f}% + {explained[1]*100:.1f}% variance explained",
            opacity=0.6,
            hover_data=["monthly_spend", "age", "transactions"]
        )
        fig_pca.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            font=dict(color="#64748b", family="Inter"),
            legend=dict(bgcolor="#ffffff"),
            margin=dict(t=40, b=20, l=10, r=10), height=400
        )
        fig_pca.update_xaxes(gridcolor="#e2e8f0", title="Principal Component 1")
        fig_pca.update_yaxes(gridcolor="#e2e8f0", title="Principal Component 2")
        st.plotly_chart(fig_pca, use_container_width=True)

    with col2:
        # Segment size donut
        fig_donut = px.pie(
            values=seg_counts.values,
            names=seg_counts.index,
            hole=0.55,
            title="Segment Distribution",
            color=seg_counts.index,
            color_discrete_map=color_map
        )
        fig_donut.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            font=dict(color="#64748b", family="Inter"),
            margin=dict(t=40, b=10, l=10, r=10), height=400,
            legend=dict(bgcolor="#ffffff", font=dict(size=10))
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    # ── SEGMENT FEATURE COMPARISON ────────────────────────────
    st.markdown('<div class="section-title">📊 Segment Feature Comparison</div>', unsafe_allow_html=True)

    seg_means = df_seg.groupby("segment")[FEATURE_COLS].mean().round(1).reset_index()

    col1, col2 = st.columns(2)

    with col1:
        fig_spend = px.bar(
            seg_means.sort_values("monthly_spend", ascending=False),
            x="segment", y="monthly_spend",
            title="Average Monthly Spend by Segment",
            color="segment", color_discrete_map=color_map
        )
        fig_spend.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            font=dict(color="#64748b", family="Inter"),
            margin=dict(t=40, b=20, l=10, r=10),
            height=300, showlegend=False
        )
        fig_spend.update_xaxes(gridcolor="#e2e8f0")
        fig_spend.update_yaxes(gridcolor="#e2e8f0", title="Avg Spend (PKR)")
        st.plotly_chart(fig_spend, use_container_width=True)

    with col2:
        fig_txn = px.bar(
            seg_means.sort_values("transactions", ascending=False),
            x="segment", y="transactions",
            title="Average Monthly Transactions by Segment",
            color="segment", color_discrete_map=color_map
        )
        fig_txn.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            font=dict(color="#64748b", family="Inter"),
            margin=dict(t=40, b=20, l=10, r=10),
            height=300, showlegend=False
        )
        fig_txn.update_xaxes(gridcolor="#e2e8f0")
        fig_txn.update_yaxes(gridcolor="#e2e8f0", title="Avg Transactions/month")
        st.plotly_chart(fig_txn, use_container_width=True)

    # Radar chart — segment profiles
    st.markdown('<div class="section-title">🕸️ Segment Radar Profiles</div>', unsafe_allow_html=True)

    # Normalize for radar
    seg_norm = seg_means.copy()
    for col in FEATURE_COLS:
        seg_norm[col] = (seg_norm[col] - seg_norm[col].min()) / \
                        (seg_norm[col].max() - seg_norm[col].min() + 1e-9)

    fig_radar = go.Figure()
    for _, row in seg_norm.iterrows():
        seg  = row["segment"]
        vals = [row[c] for c in FEATURE_COLS]
        vals.append(vals[0])  # close the polygon
        cols_closed = FEATURE_COLS + [FEATURE_COLS[0]]
        color = color_map.get(seg, "#64748b")

        # Convert hex color to rgba for fill
        h = color.lstrip("#")
        r_val, g_val, b_val = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
        fill_color = f"rgba({r_val},{g_val},{b_val},0.15)"

        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=cols_closed,
            fill="toself", name=seg,
            line=dict(color=color),
            fillcolor=fill_color
        ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1],
                            gridcolor="#e2e8f0"),
            angularaxis=dict(gridcolor="#e2e8f0")
        ),
        paper_bgcolor="#ffffff",
        font=dict(color="#64748b", family="Inter"),
        title="Normalized Segment Profiles",
        legend=dict(bgcolor="#ffffff"),
        margin=dict(t=60, b=20, l=20, r=20),
        height=400
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # ── SEGMENT STATS TABLE ───────────────────────────────────
    st.markdown('<div class="section-title">📋 Detailed Segment Statistics</div>', unsafe_allow_html=True)

    display_stats = df_seg.groupby("segment")[FEATURE_COLS].agg(["mean","min","max"]).round(1)
    display_stats.columns = [f"{col}_{stat}" for col, stat in display_stats.columns]
    st.dataframe(display_stats, use_container_width=True)

    # ── CITY BREAKDOWN ────────────────────────────────────────
    if "city" in df_seg.columns:
        st.markdown('<div class="section-title">🏙️ Segment Distribution by City</div>', unsafe_allow_html=True)

        city_seg = df_seg.groupby(["city", "segment"]).size().reset_index(name="count")
        fig_city = px.bar(
            city_seg, x="city", y="count",
            color="segment", color_discrete_map=color_map,
            title="Customer Segments by City",
            barmode="stack"
        )
        fig_city.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            font=dict(color="#64748b", family="Inter"),
            legend=dict(bgcolor="#ffffff"),
            margin=dict(t=40, b=20, l=10, r=10), height=320
        )
        fig_city.update_xaxes(gridcolor="#e2e8f0")
        fig_city.update_yaxes(gridcolor="#e2e8f0", title="Number of Customers")
        st.plotly_chart(fig_city, use_container_width=True)

    # ── INSIGHTS ──────────────────────────────────────────────
    st.markdown('<div class="section-title">💡 Business Insights</div>', unsafe_allow_html=True)

    top_seg     = seg_counts.idxmax()
    top_seg_pct = seg_counts.max() / len(df_seg) * 100
    high_val    = seg_means[seg_means["monthly_spend"] == seg_means["monthly_spend"].max()]["segment"].values[0]
    low_val     = seg_means[seg_means["monthly_spend"] == seg_means["monthly_spend"].min()]["segment"].values[0]
    high_val_count = seg_counts.get(high_val, 0)

    col1, col2 = st.columns(2)
    with col1:
        insights = [
            f"👥 Largest segment: <b>{top_seg}</b> ({top_seg_pct:.1f}% of customers)",
            f"💰 Highest spending segment: <b>{high_val}</b>",
            f"📉 Lowest spending segment: <b>{low_val}</b>",
            f"🏆 High value customers: <b>{high_val_count:,}</b> ({high_val_count/len(df_seg)*100:.1f}%)",
            f"📊 Silhouette score: <b>{silhouette:.3f}</b> (closer to 1 = better clusters)",
        ]
        for insight in insights:
            st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)

    with col2:
        revenue_by_seg = df_seg.groupby("segment")["monthly_spend"].sum().sort_values(ascending=False)
        fig_rev = px.bar(
            x=revenue_by_seg.index,
            y=revenue_by_seg.values,
            title="Total Monthly Revenue by Segment",
            color=revenue_by_seg.index,
            color_discrete_map=color_map
        )
        fig_rev.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            font=dict(color="#64748b", family="Inter"),
            margin=dict(t=40, b=20, l=10, r=10),
            height=280, showlegend=False
        )
        fig_rev.update_xaxes(gridcolor="#e2e8f0")
        fig_rev.update_yaxes(gridcolor="#e2e8f0", title="Total Spend (PKR)")
        st.plotly_chart(fig_rev, use_container_width=True)

else:
    st.info("👈 Click **RUN SEGMENTATION** in the sidebar to start clustering!")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown('<div class="section-title">💼 What This Project Demonstrates</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
skills = [
    ("🔵", "K-Means Clustering",  "Unsupervised ML that groups customers by similarity"),
    ("📉", "Elbow Method",        "Finds optimal number of clusters automatically"),
    ("🔬", "PCA Visualization",   "Compresses 6D data to 2D for human-readable plots"),
    ("💼", "Business Insights",   "Maps each segment to a marketing action"),
]
for col, (emoji, title, desc) in zip([col1, col2, col3, col4], skills):
    with col:
        st.markdown(f"""
        <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:1rem;text-align:center;box-shadow:0 1px 3px rgba(0,0,0,0.06)">
            <div style="font-size:1.8rem">{emoji}</div>
            <div style="font-family:'Space Mono',monospace;font-size:0.75rem;color:#ea580c;margin:0.5rem 0">{title}</div>
            <div style="font-family:'Inter',sans-serif;font-size:0.8rem;color:#64748b">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;font-family:'Inter',sans-serif;font-size:0.75rem;color:#cbd5e1">
    Customer Segmentation · K-Means + PCA ·
</div>
""", unsafe_allow_html=True)
