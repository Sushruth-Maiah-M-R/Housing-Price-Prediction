# pages/1_dashboard.py

import streamlit as st
import pandas as pd
from utils.visualizations import (
    price_distribution,
    correlation_heatmap,
    income_vs_price
)

# --------------------------------
# Page Config
# --------------------------------
st.set_page_config(
    page_title="Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# Load Dataset
# --------------------------------
df = pd.read_csv("data/USA_Housing.csv")

# --------------------------------
# Title
# --------------------------------
st.title("📊 Housing Analytics Dashboard")
st.write("Visual insights from the USA Housing dataset.")

# --------------------------------
# KPI Metrics
# --------------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Houses", f"{df.shape[0]}")
col2.metric("Columns", f"{df.shape[1]}")
col3.metric("Average Price", f"${df['Price'].mean():,.0f}")
col4.metric("Max Price", f"${df['Price'].max():,.0f}")

# --------------------------------
# Charts
# --------------------------------
st.subheader("Price Distribution")
price_distribution(df)

st.subheader("Feature Correlation")
correlation_heatmap(df)

st.subheader("Income vs House Price")
income_vs_price(df)

# --------------------------------
# Footer Insight
# --------------------------------
st.info("Higher area income generally shows positive relation with house prices.")