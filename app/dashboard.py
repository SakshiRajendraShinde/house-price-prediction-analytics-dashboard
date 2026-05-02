import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys, os

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_data
from src.utils import load_model

# --------------------------
# PAGE CONFIG
# --------------------------
st.set_page_config(page_title="House Price Dashboard", layout="wide")

# Dark Theme CSS
st.markdown("""
    <style>
    body {
        background-color: #0E1117;
        color: white;
    }
    .stMetric {
        background-color: #111827;
        padding: 10px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --------------------------
# LOAD DATA & MODEL
# --------------------------
df = load_data()
model = load_model()

st.title("🏠 House Price Analytics Dashboard")

# --------------------------
# KPI SECTION
# --------------------------
col1, col2, col3 = st.columns(3)

col1.metric("Average Price", f"₹ {int(df['price'].mean()):,}")
col2.metric("Max Price", f"₹ {int(df['price'].max()):,}")
col3.metric("Min Price", f"₹ {int(df['price'].min()):,}")

# --------------------------
# FILTERS
# --------------------------
st.sidebar.header("🔍 Filters")

bedrooms = st.sidebar.slider("Bedrooms", 1, 5, (1, 5))
area = st.sidebar.slider("Area", 500, 5000, (500, 5000))

filtered_df = df[
    (df["bedrooms"] >= bedrooms[0]) &
    (df["bedrooms"] <= bedrooms[1]) &
    (df["area"] >= area[0]) &
    (df["area"] <= area[1])
]

# --------------------------
# CHARTS
# --------------------------

# 1. Price Distribution
fig1 = px.histogram(
    filtered_df,
    x="price",
    nbins=30,
    title="Price Distribution",
    color_discrete_sequence=["cyan"]
)

# 2. Area vs Price
fig2 = px.scatter(
    filtered_df,
    x="area",
    y="price",
    color="bedrooms",
    title="Area vs Price",
    color_continuous_scale="viridis"
)

# 3. Correlation Heatmap
fig3 = px.imshow(
    filtered_df.corr(),
    text_auto=True,
    title="Feature Correlation",
    color_continuous_scale="RdBu"
)

col1, col2 = st.columns(2)
col1.plotly_chart(fig1, use_container_width=True)
col2.plotly_chart(fig2, use_container_width=True)

st.plotly_chart(fig3, use_container_width=True)

# --------------------------
# FEATURE ANALYSIS
# --------------------------
st.subheader("Feature Impact")

feature = st.selectbox("Select Feature", ["area", "bedrooms", "bathrooms", "age"])

fig4 = px.scatter(
    filtered_df,
    x=feature,
    y="price",
    color="price",
    title=f"{feature} vs Price",
    color_continuous_scale="plasma"
)

st.plotly_chart(fig4, use_container_width=True)

# --------------------------
# PREDICTION PANEL
# --------------------------
st.subheader("🔮 Predict House Price")

col1, col2, col3 = st.columns(3)

area = col1.number_input("Area", 500, 5000, 2000)
bedrooms = col2.slider("Bedrooms", 1, 5, 3)
bathrooms = col3.slider("Bathrooms", 1, 4, 2)

age = st.slider("Age", 0, 30, 10)
parking = st.selectbox("Parking", [0, 1])

if st.button("Predict Price"):
    input_data = np.array([[area, bedrooms, bathrooms, age, parking]])
    price = model.predict(input_data)[0]

    st.success(f"💰 Estimated Price: ₹ {int(price):,}")