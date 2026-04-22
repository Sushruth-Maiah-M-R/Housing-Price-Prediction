# README.md

# Smart Housing Valuation System

A Machine Learning based web application that predicts house prices in the USA using multiple regression models.

## Project Overview

This project estimates housing prices based on:

- Avg. Area Income
- Avg. Area House Age
- Avg. Area Number of Rooms
- Avg. Area Number of Bedrooms
- Area Population

The system compares multiple machine learning models and selects the best one automatically.

## Features

- Modern Streamlit UI
- Predict house prices instantly
- Dataset insights dashboard
- Model comparison section
- Automatic best model saving
- Charts and visual analytics
- Clean modular folder structure

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Project Structure

```text
Housing_Price_Prediction/
│── app.py
│── requirements.txt
│── README.md
│── data/
│   └── USA_Housing.csv
│── models/
│   └── train_model.py
│── utils/
│   ├── preprocess.py
│   ├── evaluate.py
│   └── visualizations.py
│── saved_models/
│   └── house_model.pkl