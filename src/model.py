import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


def train_random_forest(X_train, y_train):
    """Initializes and trains a Random Forest Classifier."""
    # class_weight='balanced' handles imbalanced datasets common in credit risk profiling
    model = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluates the model performance and prints classification metrics."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n================ MODEL PERFORMANCE ================")
    print(classification_report(y_test, predictions))

    auc = roc_auc_score(y_test, probabilities)
    print(f"ROC-AUC Score: {auc:.4f}")

    cm = confusion_matrix(y_test, predictions)
    print("\n--- Confusion Matrix ---")
    print(f"True Negatives (Correctly identified safe loans): {cm[0][0]}")
    print(f"False Positives (Safe loans flagged as high risk): {cm[0][1]}")
    print(f"False Negatives (High risk loans missed!): {cm[1][0]}")
    print(f"True Positives (Correctly identified high risk): {cm[1][1]}")
    print("===================================================\n")


def display_feature_importance(model, feature_names):
    """Prints out which features heavily influenced the model's decisions."""
    importances = model.feature_importances_
    importance_df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values(by="Importance", ascending=False)

    print("--- Top 10 Feature Importances ---")
    print(importance_df.head(10).to_string(index=False))