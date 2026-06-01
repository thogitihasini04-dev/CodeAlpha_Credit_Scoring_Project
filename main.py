import sys
from src.model import display_feature_importance, evaluate_model, train_random_forest
from src.preprocessing import load_and_preprocess_data, prepare_datasets

# Define path to dataset
DATASET_PATH = "data/credit_risk_dataset.csv"
# Change this string to match the exact label name of the target column in your Kaggle file
TARGET_COLUMN = "loan_status"


def main():
    print("Step 1: Starting Data Preprocessing and Feature Engineering...")
    try:
        processed_df = load_and_preprocess_data(DATASET_PATH)
    except FileNotFoundError as e:
        print(f"\n[ERROR]: {e}")
        print(
            "Please ensure you place your Kaggle CSV file inside the 'data/' directory."
        )
        sys.exit(1)

    print("Step 2: Splitting Data and Normalizing Features...")
    X_train, X_test, y_train, y_test, feature_names = prepare_datasets(
        processed_df, target_column=TARGET_COLUMN
    )

    print("Step 3: Training Random Forest Model...")
    rf_model = train_random_forest(X_train, y_train)

    print("Step 4: Running Diagnostic Model Evaluations...")
    evaluate_model(rf_model, X_test, y_test)

    print("Step 5: Analyzing Feature Weights...")
    display_feature_importance(rf_model, feature_names)

    print("\nPipeline execution finished successfully!")


if __name__ == "__main__":
    main()