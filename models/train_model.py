# models/train_model.py

import pandas as pd
import pickle
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("data/USA_Housing.csv")

# ----------------------------
# Features and Target
# ----------------------------
X = df[
    [
        "Avg. Area Income",
        "Avg. Area House Age",
        "Avg. Area Number of Rooms",
        "Avg. Area Number of Bedrooms",
        "Area Population"
    ]
]

y = df["Price"]

# ----------------------------
# Train Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# Models
# ----------------------------
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    )
}

# ----------------------------
# Train and Evaluate
# ----------------------------
best_score = 0
best_model = None
best_name = ""

results = []

print("\nModel Results:\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)

    results.append({
        "Model": name,
        "R2 Score": round(r2, 4),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2)
    })

    print(f"{name}")
    print(f"R2 Score : {r2:.4f}")
    print(f"Accuracy : {r2 * 100:.2f}%")
    print(f"RMSE     : {rmse:.2f}")
    print(f"MAE      : {mae:.2f}")
    print("-" * 35)

    if r2 > best_score:
        best_score = r2
        best_model = model
        best_name = name

# ----------------------------
# Save Best Model
# ----------------------------
pickle.dump(
    best_model,
    open("saved_models/house_model.pkl", "wb")
)

# ----------------------------
# Save Results CSV
# ----------------------------
results_df = pd.DataFrame(results)
results_df.to_csv("models/results.csv", index=False)

# ----------------------------
# Final Output
# ----------------------------
print(f"\nBest Model Saved : {best_name}")
print(f"Best R2 Score    : {best_score:.4f}")
print(f"Best Accuracy    : {best_score * 100:.2f}%")
print("Results CSV Saved: models/results.csv")