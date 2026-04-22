# utils/evaluate.py

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------
# Evaluate Regression Model
# --------------------------------
def evaluate_model(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    results = {
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4),
        "Accuracy %": round(r2 * 100, 2)
    }

    return results


# --------------------------------
# Print Metrics Nicely
# --------------------------------
def print_results(results):

    print("\nModel Evaluation Results:\n")

    for key, value in results.items():
        print(f"{key}: {value}")


# --------------------------------
# Compare Two Models
# --------------------------------
def compare_models(model1_name, score1, model2_name, score2):

    print("\nModel Comparison:\n")

    print(f"{model1_name}: {score1}")
    print(f"{model2_name}: {score2}")

    if score1 > score2:
        print(f"\nBest Model: {model1_name}")

    elif score2 > score1:
        print(f"\nBest Model: {model2_name}")

    else:
        print("\nBoth models performed equally.")