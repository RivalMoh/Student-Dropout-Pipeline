import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import xgboost as xgb
import shap


def run_modeling(input_path):
    master_df = pd.read_csv(input_path)

    print("Filtering out incomplete Enrolled records...")
    model_df = master_df[master_df["current_status"] != "Enrolled"].copy()

    # binary encoding
    model_df["target"] = model_df["current_status"].apply(
        lambda x: 1 if x == "Dropout" else 0
    )

    X = model_df.drop(columns=["student_id", "current_status", "target"])
    y = model_df["target"]

    # handle categorical variables (one-hot encoding)
    print("Encoding on categorical features...")
    X_encoded = pd.get_dummies(X, drop_first=True)

    # Train-test split
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")

    print("Training Random Forest Classifier Baseline...")
    rf_baseline = RandomForestClassifier(random_state=42)
    rf_baseline.fit(X_train, y_train)

    y_pred_baseline = rf_baseline.predict(X_test)

    print("\nBaseline Model Performance:")
    print(
        classification_report(
            y_test, y_pred_baseline, target_names=["Graduate (0)", "Dropout (1)"]
        )
    )

    # print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_baseline)

    # plotting the matrix
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Graduate", "Predicted Dropout"],
        yticklabels=["Actual Graduate", "Actual Dropout"],
    )
    plt.title("Confusion Matrix - Baseline Random Forest")
    plt.ylabel("True Outcome")
    plt.xlabel("Predicted Outcome")
    plt.show()

    # check feature importance
    importances = rf_baseline.feature_importances_
    features = X_train.columns

    importance_df = pd.DataFrame({"feature": features, "importance": importances})
    importance_df = importance_df.sort_values(by="importance", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["feature"], importance_df["importance"], color="steelblue")
    plt.gca().invert_yaxis()
    plt.title("Feature Importances - Baseline Random Forest")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.show()

    # purge data leakege features
    cols_to_drop = [col for col in X_encoded.columns if "sem_2" in col]
    cols_to_drop.extend(["grade_delta", "approved_units_delta"])
    X_honest = X_encoded.drop(columns=cols_to_drop)

    print(f"Removed {len(cols_to_drop)} leaking features.")
    print(f"Recent Feature count: {X_honest.shape[1]} features")

    X_train_honest, X_test_honest, y_train_honest, y_test_honest = train_test_split(
        X_honest, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Re-training Random Forest Classifier Honest...")
    rf_honest = RandomForestClassifier(random_state=42)
    rf_honest.fit(X_train_honest, y_train_honest)

    y_pred_honest = rf_honest.predict(X_test_honest)

    print("\nHonest Model Performance:")
    print(
        classification_report(
            y_test_honest, y_pred_honest, target_names=["Graduate (0)", "Dropout (1)"]
        )
    )

    # XGBoost Classifier
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss",
    )

    print("\nTraining XGBoost Classifier...")
    xgb_model.fit(X_train_honest, y_train_honest)

    y_pred_xgb = xgb_model.predict(X_test_honest)

    print("\nXGBoost Model Performance:")
    print(
        classification_report(
            y_test_honest, y_pred_xgb, target_names=["Graduate (0)", "Dropout (1)"]
        )
    )

    print("\nXGBoost confusion matrix:")
    cm_xgb = confusion_matrix(y_test_honest, y_pred_xgb)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm_xgb,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Predicted Graduate", "Predicted Dropout"],
        yticklabels=["Actual Graduate", "Actual Dropout"],
    )
    plt.title("Confusion Matrix - XGBoost Classifier")
    plt.ylabel("True Outcome")
    plt.xlabel("Predicted Outcome")
    plt.show()

    print("\nInitilizing SHAP analysis for XGBoost model...")
    explainer = shap.TreeExplainer(xgb_model)
    print("Calculating SHAP values...")
    shap_values = explainer.shap_values(X_test_honest)

    print("Global SHAP Summary Plot:")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_honest, show=False)
    plt.title("Global feature Impact on Dropout Risk (Semester 1 Data)")
    plt.tight_layout()
    plt.show()

    print("\nGenerating Local SHAP Waterfall for student #0...")
    explainer_waterfall = shap.Explainer(xgb_model, X_train_honest)
    shap_values_waterfall = explainer_waterfall(X_test_honest)

    student_index = 0
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values_waterfall[student_index], show=False)
    plt.title(f"Individual Dropout Risk Explanation for Student #{student_index}")
    plt.tight_layout()
    plt.show()

    print(f"\nReal Data for Student #{student_index}:")
    print(X_test_honest.iloc[student_index].to_frame().T)


if __name__ == "__main__":
    run_modeling("outputs/master_modeling_table.csv")
