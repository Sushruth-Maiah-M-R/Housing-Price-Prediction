# app.py

import streamlit as st

# --------------------------------
# Page Config
# --------------------------------
st.set_page_config(
    page_title="Smart Housing Valuation System",
    page_icon="🏠",
    layout="wide"
)

# --------------------------------
# Main Home Page
# --------------------------------
st.title("🏠 Smart Housing Valuation System")
st.subheader("AI Powered House Price Prediction Platform")

st.write("""
Welcome to the Smart Housing Valuation System.

This application predicts housing prices in the USA using Machine Learning models
based on economic and housing area features.
Use the sidebar to navigate through pages.
""")

# --------------------------------
# Features Section
# --------------------------------
st.subheader("Platform Modules")

col1, col2 = st.columns(2)

with col1:
    st.info("""
    📊 Dashboard  
    Visual analytics and housing trends.
    """)

    st.info("""
    🗂️ Dataset Explorer  
    View rows, columns, statistics, missing values.
    """)

with col2:
    st.info("""
    🏠 Predictor  
    Enter house details and estimate market price.
    """)

    st.info("""
    📈 Model Comparison  
    Compare ML model performance.
    """)

# --------------------------------
# KPI Section
# --------------------------------
st.subheader("Quick Stats")

c1, c2, c3 = st.columns(3)

c1.metric("Models Used", "3")
c2.metric("Dataset Rows", "5000")
c3.metric("Prediction Type", "Regression")

# --------------------------------
# Footer
# --------------------------------
st.success("Use the left sidebar to open project pages.")