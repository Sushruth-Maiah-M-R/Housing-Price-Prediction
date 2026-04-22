# pages/2_dataset.py

import streamlit as st
import pandas as pd

# --------------------------------
# Page Config
# --------------------------------
st.set_page_config(
    page_title="Dataset Insights",
    page_icon="🗂️",
    layout="wide"
)

# --------------------------------
# Load Data
# --------------------------------
df = pd.read_csv("data/USA_Housing.csv")

# --------------------------------
# Title
# --------------------------------
st.title("🗂️ Dataset Explorer")
st.write("Explore the USA Housing dataset with interactive insights.")

# --------------------------------
# Top Metrics
# --------------------------------
col1, col2, col3 = st.columns(3)

col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric("Missing Values", int(df.isnull().sum().sum()))

# --------------------------------
# Column Selector
# --------------------------------
st.subheader("Select Columns to View")

selected_cols = st.multiselect(
    "Choose columns:",
    df.columns.tolist(),
    default=df.columns.tolist()
)

# --------------------------------
# Row Control
# --------------------------------
rows = st.slider("Number of rows to preview", 5, 50, 10)

# --------------------------------
# Data Preview
# --------------------------------
st.subheader("Dataset Preview")

st.dataframe(df[selected_cols].head(rows), use_container_width=True)

# --------------------------------
# Random Sample
# --------------------------------
if st.button("Show Random Sample"):
    st.subheader("Random Sample Rows")
    st.dataframe(df[selected_cols].sample(10), use_container_width=True)

# --------------------------------
# Data Types
# --------------------------------
st.subheader("Column Data Types")

dtype_df = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values
})

st.dataframe(dtype_df, use_container_width=True)

# --------------------------------
# Missing Values
# --------------------------------
st.subheader("Missing Values by Column")

missing_df = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values
})

st.dataframe(missing_df, use_container_width=True)

# --------------------------------
# Statistical Summary
# --------------------------------
st.subheader("Statistical Summary")

st.dataframe(df.describe(), use_container_width=True)

# --------------------------------
# Download Dataset
# --------------------------------
csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Dataset CSV",
    data=csv,
    file_name="USA_Housing.csv",
    mime="text/csv"
)