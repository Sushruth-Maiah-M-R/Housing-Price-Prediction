# pages/4_model_comparison.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------
# Page Config
# --------------------------------
st.set_page_config(
    page_title="Model Comparison",
    page_icon="📈",
    layout="wide"
)

# --------------------------------
# Title
# --------------------------------
st.title("📈 Machine Learning Model Comparison")
st.write("Compare regression models used for house price prediction.")

# --------------------------------
# Load Results from CSV
# --------------------------------
results = pd.read_csv("models/results.csv")

# --------------------------------
# Best Model
# --------------------------------
best_model = results.loc[results["R2 Score"].idxmax()]
lowest_rmse = results.loc[results["RMSE"].idxmin()]

col1, col2, col3 = st.columns(3)

col1.metric("Best Model", best_model["Model"])
col2.metric("Best R² Score", f"{best_model['R2 Score']:.3f}")
col3.metric("Lowest RMSE", f"{lowest_rmse['RMSE']:,.0f}")

# --------------------------------
# Results Table
# --------------------------------
st.subheader("Performance Table")
st.dataframe(results, use_container_width=True)

# --------------------------------
# Accuracy Percentage
# --------------------------------
results["Accuracy %"] = results["R2 Score"] * 100

# --------------------------------
# R² Chart
# --------------------------------
st.subheader("R² Score Comparison")

fig1, ax1 = plt.subplots(figsize=(10, 5))
bars1 = ax1.bar(results["Model"], results["R2 Score"])

for bar in bars1:
    y = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width()/2,
        y + 0.005,
        f"{y:.3f}",
        ha="center"
    )

ax1.set_ylabel("R² Score")
ax1.set_title("Model Accuracy Comparison")

st.pyplot(fig1)

# --------------------------------
# RMSE Chart
# --------------------------------
st.subheader("RMSE Comparison")

fig2, ax2 = plt.subplots(figsize=(10, 5))
bars2 = ax2.bar(results["Model"], results["RMSE"])

for bar in bars2:
    y = bar.get_height()
    ax2.text(
        bar.get_x() + bar.get_width()/2,
        y + 1000,
        f"{y:,.0f}",
        ha="center"
    )

ax2.set_ylabel("RMSE")
ax2.set_title("Prediction Error Comparison")

st.pyplot(fig2)

# --------------------------------
# Accuracy Table
# --------------------------------
st.subheader("Accuracy (%)")

st.dataframe(
    results[["Model", "Accuracy %"]],
    use_container_width=True
)

# --------------------------------
# Final Insight
# --------------------------------
st.success(
    f"Best Performing Model: {best_model['Model']} "
    f"with R² Score = {best_model['R2 Score']:.3f}"
)