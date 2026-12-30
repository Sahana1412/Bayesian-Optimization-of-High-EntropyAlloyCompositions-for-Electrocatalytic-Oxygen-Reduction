
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Folder containing the DFT CSV files
DATA_DIR = "."
RESULT_DIR = "results"

os.makedirs(RESULT_DIR, exist_ok=True)

# Datasets to analyse
datasets = ["OH", "O"]

for ads in datasets:

    print("\n" + "=" * 55)
    print(f"ANALYSING {ads} ADSORPTION DATASET")
    print("=" * 55)

    # Load CSV file
    file_path = os.path.join(DATA_DIR, f"{ads}.csv")

    # Ignore the descriptive comment in the first line
    df = pd.read_csv(
        file_path,
        comment="#",
        header=None
    )

    # Separate input features and output columns
    X = df.iloc[:, :-3]
    energy = df.iloc[:, -3]
    ads_id = df.iloc[:, -2]
    slab_id = df.iloc[:, -1]

    # Dataset information
    print("\nDATASET INFORMATION")
    print("Number of samples:", len(df))
    print("Total columns:", df.shape[1])
    print("Number of input features:", X.shape[1])

    print("\nFIRST FIVE ROWS")
    print(df.head())

    # Missing values
    print("\nMISSING VALUES")
    print("Total missing values:", df.isnull().sum().sum())

    # Duplicate records
    print("\nDUPLICATE RECORDS")
    print("Duplicate rows:", df.duplicated().sum())

    # Adsorption energy statistics
    print("\nADSORPTION ENERGY STATISTICS")
    print("Minimum:", energy.min(), "eV")
    print("Maximum:", energy.max(), "eV")
    print("Mean:", energy.mean(), "eV")
    print("Standard deviation:", energy.std(), "eV")

    # Store statistics
    stats = pd.DataFrame({
        "Metric": [
            "Samples",
            "Input features",
            "Missing values",
            "Duplicate rows",
            "Minimum energy (eV)",
            "Maximum energy (eV)",
            "Mean energy (eV)",
            "Standard deviation (eV)"
        ],
        "Value": [
            len(df),
            X.shape[1],
            df.isnull().sum().sum(),
            df.duplicated().sum(),
            energy.min(),
            energy.max(),
            energy.mean(),
            energy.std()
        ]
    })

    stats.to_csv(
        f"{RESULT_DIR}/{ads}_dataset_summary.csv",
        index=False
    )

    # Plot adsorption energy distribution
    plt.figure(figsize=(8, 5))

    plt.hist(
        energy,
        bins=30,
        edgecolor="black"
    )

    plt.xlabel("Adsorption Energy (eV)")
    plt.ylabel("Number of Samples")
    plt.title(f"{ads} Adsorption Energy Distribution")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"{RESULT_DIR}/{ads}_energy_distribution.png",
        dpi=300
    )

    plt.close()

    print("\nResults saved successfully.")

print("\nDATASET ANALYSIS COMPLETED!")
