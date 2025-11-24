"""Training script for airline customer satisfaction prediction.

This script loads and processes the airline dataset, trains a model,
evaluates its performance, and saves both the model and metrics.
Uses scikit-learn pipelines for reproducibility and modularity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
import skops.io as sio

# Paths
ROOT_DIR: Final[Path] = Path(__file__).resolve().parent
DATA_DIR: Final[Path] = ROOT_DIR / "Data"
MODELS_DIR: Final[Path] = ROOT_DIR / "Models"
RESULTS_DIR: Final[Path] = ROOT_DIR / "Results"

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Dataset path
DATASET_PATH: Final[Path] = DATA_DIR / "Invistico_Airline.csv"


def load_data() -> pd.DataFrame:
    """Load and shuffle the airline dataset."""
    print(f"Loading data from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns")
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=125).reset_index(drop=True)
    print("Dataset shuffled")
    
    return df


def identify_column_types(df: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Identify categorical and numerical column indices."""
    # Drop target column for feature identification
    feature_df = df.drop(columns=["satisfaction"])
    
    # Get categorical and numerical columns
    categorical_cols = feature_df.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Get column indices
    cat_indices = [feature_df.columns.get_loc(col) for col in categorical_cols]
    num_indices = [feature_df.columns.get_loc(col) for col in numerical_cols]
    
    print(f"\nCategorical columns (indices {cat_indices}): {categorical_cols}")
    print(f"Numerical columns (indices {num_indices}): {numerical_cols}")
    
    return cat_indices, num_indices


def create_pipeline(cat_col: list[int], num_col: list[int]) -> Pipeline:
    """Create a preprocessing and training pipeline."""
    print("\nCreating preprocessing and training pipeline...")
    
    # Create numerical preprocessing pipeline (imputation + scaling)
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    
    # Create ColumnTransformer for preprocessing
    transform = ColumnTransformer(
        [
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_col),
            ("num_pipeline", numerical_pipeline, num_col),
        ],
        remainder="passthrough"
    )
    
    # Create full pipeline with preprocessing and model
    pipe = Pipeline(
        steps=[
            ("preprocessing", transform),
            ("model", RandomForestClassifier(n_estimators=100, random_state=125)),
        ]
    )
    
    return pipe


def evaluate_model(
    pipe: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Evaluate the model and return accuracy, F1 score, and predictions."""
    print("\nEvaluating model...")
    
    # Predictions
    predictions = pipe.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")
    
    # Print formatted results
    print("Accuracy:", str(round(accuracy, 2) * 100) + "%", "F1:", round(f1, 2))
    
    return accuracy, f1, predictions


def save_model(pipe: Pipeline, filename: str = "airline_pipeline.skops") -> None:
    """Save the trained pipeline using skops."""
    model_path = MODELS_DIR / filename
    print(f"\nSaving model to {model_path}...")
    sio.dump(pipe, model_path)
    print("Model saved successfully!")


def save_metrics(accuracy: float, f1: float, filename: str = "metrics.txt") -> None:
    """Save evaluation metrics to text file."""
    metrics_path = RESULTS_DIR / filename
    print(f"\nSaving metrics to {metrics_path}...")
    with open(metrics_path, "w") as outfile:
        outfile.write(f"\nAccuracy = {accuracy.round(2)}, F1 Score = {f1.round(2)}.")
    print("Metrics saved successfully!")


def save_confusion_matrix(
    pipe: Pipeline,
    y_test: np.ndarray,
    predictions: np.ndarray,
    filename: str = "model_results.png"
) -> None:
    """Create and save confusion matrix visualization."""
    print(f"\nCreating confusion matrix...")
    # Get classes from the model step in the pipeline
    classes = pipe.named_steps["model"].classes_
    cm = confusion_matrix(y_test, predictions, labels=classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot()
    
    results_path = RESULTS_DIR / filename
    plt.savefig(results_path, dpi=120)
    print(f"Confusion matrix saved to {results_path}")


def main() -> None:
    """Main training pipeline."""
    print("=" * 60)
    print("Airline Customer Satisfaction Model Training")
    print("=" * 60)
    
    # Load and shuffle data
    df = load_data()
    print("\nFirst 3 rows of shuffled dataset:")
    print(df.head(3))
    
    # Create dependent and independent variables
    X = df.drop("satisfaction", axis=1).values
    y = df["satisfaction"].values
    
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Identify column types
    cat_col, num_col = identify_column_types(df)
    
    # Split data into training and testing sets
    print("\nSplitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=125
    )
    print(f"Training set: {X_train.shape[0]:,} samples")
    print(f"Test set: {X_test.shape[0]:,} samples")
    
    # Create pipeline
    pipe = create_pipeline(cat_col, num_col)
    
    # Train the model
    print("\nTraining model...")
    pipe.fit(X_train, y_train)
    print("Model training completed!")
    
    # Evaluate model
    accuracy, f1, predictions = evaluate_model(pipe, X_test, y_test)
    
    # Save model, metrics, and confusion matrix
    save_model(pipe)
    save_metrics(accuracy, f1)
    save_confusion_matrix(pipe, y_test, predictions)
    
    print("\n" + "=" * 60)
    print("Training pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
