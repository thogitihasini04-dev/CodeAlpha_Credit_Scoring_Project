import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(filepath):
    """Loads the dataset from CSV and applies preprocessing & feature engineering."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. Please download it from Kaggle."
        )

    df = pd.read_csv(filepath)

    # --- Handle Missing Values ---
    # Fill numeric columns with median, categorical with mode (adjust column names based on your Kaggle file)
    for col in df.select_dtypes(include=["float64", "int64"]).columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    # --- Feature Engineering ---
    # Adjust these keys if your Kaggle dataset uses different naming conventions
    if "loan_amnt" in df.columns and "person_income" in df.columns:
        df["Debt_to_Income_Ratio"] = df["loan_amnt"] / (
            df["person_income"] + 1
        )  # +1 avoids division by zero

    if "person_income" in df.columns and "person_age" in df.columns:
        df["Income_per_Year_Age"] = df["person_income"] / df["person_age"]

    # --- Categorical Encoding ---
    # Convert text columns (like Home Ownership or Default History) into numerical dummy variables
    df = pd.get_dummies(df, drop_first=True)

    return df


def prepare_datasets(df, target_column="loan_status"):
    """Splits the data into train/test splits and scales numerical features."""
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # 80-20 Train-Test Split (Stratified to maintain class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns