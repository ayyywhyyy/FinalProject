import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


DATA_PATH = "data/ecommerce_sales_data.csv"
MODEL_PATH = "models/profit_model.pkl"


def clean_column_names(df):
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    return df


def prepare_data(df):
    df = clean_column_names(df)

    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")

    df["Order_Year"] = df["Order_Date"].dt.year
    df["Order_Month"] = df["Order_Date"].dt.month
    df["Order_Day"] = df["Order_Date"].dt.day

    df = df.drop(columns=["Order_Date"])
    df = df.dropna()

    X = df.drop(columns=["Profit"])
    y = df["Profit"]

    return X, y


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return mae, rmse, r2


def main():
    os.makedirs("models", exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X, y = prepare_data(df)

    categorical_features = ["Product_Name", "Category", "Region"]
    numeric_features = ["Quantity", "Sales", "Order_Year", "Order_Month", "Order_Day"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features)
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            random_state=42
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    mlflow.set_experiment("E-Commerce Profit Prediction")

    best_model = None
    best_rmse = float("inf")
    best_model_name = None

    for model_name, regressor in models.items():
        with mlflow.start_run(run_name=model_name):
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", regressor)
                ]
            )

            pipeline.fit(X_train, y_train)

            mae, rmse, r2 = evaluate_model(pipeline, X_test, y_test)

            mlflow.log_param("model_name", model_name)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2_score", r2)

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model"
            )

            print(f"\nModel: {model_name}")
            print(f"MAE: {mae:.2f}")
            print(f"RMSE: {rmse:.2f}")
            print(f"R2 Score: {r2:.4f}")

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline
                best_model_name = model_name

    joblib.dump(best_model, MODEL_PATH)

    print("\nBest Model Saved")
    print(f"Best Model: {best_model_name}")
    print(f"Best RMSE: {best_rmse:.2f}")
    print(f"Saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()

