# pages/3_predictor.py

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# --------------------------------
# Page Config
# --------------------------------
st.set_page_config(
    page_title="Predict House Price",
    page_icon="🏠",
    layout="wide"
)

# --------------------------------
# Load Model
# --------------------------------
model = pickle.load(open("saved_models/house_model.pkl", "rb"))

# --------------------------------
# Title
# --------------------------------
st.title("🏠 House Price Predictor")
st.write("Enter property details to estimate house price.")

# --------------------------------
# Input Layout
# --------------------------------
col1, col2 = st.columns(2)

with col1:
    income = st.number_input(
        "Avg. Area Income",
        min_value=10000.0,
        max_value=120000.0,
        value=70000.0,
        step=500.0
    )

    age = st.number_input(
        "Avg. Area House Age",
        min_value=1.0,
        max_value=10.0,
        value=6.0,
        step=0.1
    )

    rooms = st.number_input(
        "Avg. Area Number of Rooms",
        min_value=1.0,
        max_value=15.0,
        value=7.0,
        step=0.1
    )

with col2:
    bedrooms = st.number_input(
        "Avg. Area Number of Bedrooms",
        min_value=1.0,
        max_value=10.0,
        value=4.0,
        step=0.1
    )

    population = st.number_input(
        "Area Population",
        min_value=1000.0,
        max_value=80000.0,
        value=35000.0,
        step=500.0
    )

# --------------------------------
# Predict Button
# --------------------------------
if st.button("Predict Price"):

    features = np.array([
        [income, age, rooms, bedrooms, population]
    ])

    prediction = model.predict(features)[0]

    st.success(f"Estimated House Price: ${prediction:,.2f}")

    st.subheader("Input Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Income",
            "House Age",
            "Rooms",
            "Bedrooms",
            "Population"
        ],
        "Value": [
            income,
            age,
            rooms,
            bedrooms,
            population
        ]
    })

    st.dataframe(summary, use_container_width=True)

# --------------------------------
# Sidebar Tips
# --------------------------------
st.sidebar.header("Prediction Tips")
st.sidebar.info(
    """
    Higher income, more rooms, and newer houses
    generally increase predicted price.
    """
)