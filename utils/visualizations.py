# utils/visualizations.py

import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


# --------------------------------
# Price Distribution
# --------------------------------
def price_distribution(df):

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(df["Price"], kde=True, ax=ax)

    ax.set_title("Price Distribution")
    ax.set_xlabel("House Price")
    ax.set_ylabel("Count")

    st.pyplot(fig)


# --------------------------------
# Correlation Heatmap
# --------------------------------
def correlation_heatmap(df):

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        df.drop("Address", axis=1).corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    ax.set_title("Feature Correlation Heatmap")

    st.pyplot(fig)


# --------------------------------
# Income vs Price
# --------------------------------
def income_vs_price(df):

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        x=df["Avg. Area Income"],
        y=df["Price"],
        ax=ax
    )

    ax.set_title("Income vs Price")
    ax.set_xlabel("Avg. Area Income")
    ax.set_ylabel("Price")

    st.pyplot(fig)


# --------------------------------
# Actual vs Predicted
# --------------------------------
def actual_vs_predicted(y_test, predictions):

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(y_test, predictions)

    ax.set_title("Actual vs Predicted Prices")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")

    st.pyplot(fig)


# --------------------------------
# Residual Errors
# --------------------------------
def residual_plot(y_test, predictions):

    errors = y_test - predictions

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(errors, kde=True, bins=40, ax=ax)

    ax.set_title("Residual Error Distribution")
    ax.set_xlabel("Prediction Error")

    st.pyplot(fig)