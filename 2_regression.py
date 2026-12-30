
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Input and output directories
DATA_DIR = "."
RESULT_DIR = "results"

os.makedirs(RESULT_DIR, exist_ok=True)

# Reproducibility
np.random.seed(81235)

# Datasets
adsorbates = ["OH", "O"]

# Training ratio
train_ratio = 0.8

# Store results for both datasets
all_metrics = []

# Create parity plot
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for index, ads in enumerate(adsorbates):

    print("\n" + "=" * 55)
    print(f"TRAINING MODEL FOR {ads} ADSORPTION")
    print("=" * 55)

    # Load dataset
    file_path = os.path.join(DATA_DIR, f"{ads}.csv")

    data = np.loadtxt(
        file_path,
        delimiter=",",
        skiprows=1
    )

    # Separate features and target
    X = data[:, :-3]
    y = data[:, -3]

    print("Total samples:", len(X))
    print("Number of features:", X.shape[1])

    # Generate training and testing indices
    n_samples = len(data)

    ids_train = np.random.choice(
        range(n_samples),
        size=int(train_ratio * n_samples),
        replace=False
    )

    ids_test = np.array([
        idx for idx in range(n_samples)
        if idx not in ids_train
    ])

    # Split data
    X_train = X[ids_train]
    X_test = X[ids_test]

    y_train = y[ids_train]
    y_test = y[ids_test]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Create and train regression model
    model = LinearRegression()

    model.fit(X_train, y_train)

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Evaluation metrics
    train_mae = mean_absolute_error(
        y_train, y_train_pred
    )

    test_mae = mean_absolute_error(
        y_test, y_test_pred
    )

    train_rmse = np.sqrt(
        mean_squared_error(y_train, y_train_pred)
    )

    test_rmse = np.sqrt(
        mean_squared_error(y_test, y_test_pred)
    )

    train_r2 = r2_score(
        y_train, y_train_pred
    )

    test_r2 = r2_score(
        y_test, y_test_pred
    )

    # Print results
    print("\nMODEL PERFORMANCE")

    print(f"Training MAE : {train_mae:.6f} eV")
    print(f"Testing MAE  : {test_mae:.6f} eV")

    print(f"Training RMSE: {train_rmse:.6f} eV")
    print(f"Testing RMSE : {test_rmse:.6f} eV")

    print(f"Training R2  : {train_r2:.6f}")
    print(f"Testing R2   : {test_r2:.6f}")

    # Store metrics
    all_metrics.append({
        "Adsorbate": ads,
        "Training MAE": train_mae,
        "Testing MAE": test_mae,
        "Training RMSE": train_rmse,
        "Testing RMSE": test_rmse,
        "Training R2": train_r2,
        "Testing R2": test_r2
    })

    # Save predictions
    predictions = pd.DataFrame({
        "Actual Energy (eV)": y_test,
        "Predicted Energy (eV)": y_test_pred,
        "Error (eV)": y_test_pred - y_test
    })

    predictions.to_csv(
        f"{RESULT_DIR}/{ads}_predictions.csv",
        index=False
    )

    # Generate parity plot
    ax = axes[index]

    ax.scatter(
        y_train,
        y_train_pred,
        alpha=0.5,
        label="Training"
    )

    ax.scatter(
        y_test,
        y_test_pred,
        alpha=0.5,
        marker="x",
        label="Testing"
    )

    # Reference diagonal
    minimum = min(y.min(), y_train_pred.min(), y_test_pred.min())
    maximum = max(y.max(), y_train_pred.max(), y_test_pred.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        "k--",
        label="Perfect prediction"
    )

    ax.set_xlabel("Actual DFT Energy (eV)")
    ax.set_ylabel("Predicted Energy (eV)")
    ax.set_title(f"{ads} Adsorption")

    ax.legend()
    ax.grid(alpha=0.3)

# Save comparison metrics
metrics_df = pd.DataFrame(all_metrics)

metrics_df.to_csv(
    f"{RESULT_DIR}/model_metrics.csv",
    index=False
)

# Save parity plot
plt.tight_layout()

plt.savefig(
    f"{RESULT_DIR}/my_parity_plot.png",
    dpi=300
)

plt.show()

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(metrics_df.to_string(index=False))

print("\nML BASELINE COMPLETED!")
