import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

os.makedirs("models", exist_ok=True)
os.makedirs("database", exist_ok=True)

# 1. Load Data
df = pd.read_csv("database/crop_recommendation.csv")
X = df.drop(columns=["label"])
y = df["label"]

# 2. Held-out Train/Test Split (80% Train, 20% Held-out Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Preprocessing Pipeline (ColumnTransformer)
numeric_features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
categorical_features = ["soil_texture"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# 4. Full End-to-End Pipeline (Preprocessing + Model)
full_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

# 5. Cross-Validated Hyperparameter Search (GridSearchCV)
param_grid = [
    {
        "classifier": [RandomForestClassifier(random_state=42)],
        "classifier__n_estimators": [50, 100],
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_split": [2, 5]
    },
    {
        "classifier": [GradientBoostingClassifier(random_state=42)],
        "classifier__n_estimators": [50, 100],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 5]
    }
]

grid_search = GridSearchCV(
    full_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1_weighted",
    n_jobs=-1
)

print("Running 5-Fold Cross-Validated GridSearchCV...")
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

# 6. Evaluate on Held-Out Test Set
y_pred = best_model.predict(X_test)
test_acc = round(accuracy_score(y_test, y_pred) * 100, 2)
test_f1 = round(f1_score(y_test, y_pred, average="weighted") * 100, 2)
cm = confusion_matrix(y_test, y_pred, labels=best_model.classes_).tolist()

print(f"Best Params: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")
print(f"Held-Out Test Accuracy: {test_acc}%")
print(f"Held-Out Test Weighted F1-Score: {test_f1}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Save Pipeline & Evaluation Metrics
joblib.dump(best_model, "models/crop_sklearn_pipeline.joblib")

metrics_summary = {
    "best_params": {k: str(v) for k, v in grid_search.best_params_.items()},
    "cv_f1_score": round(grid_search.best_score_ * 100, 2),
    "held_out_accuracy": test_acc,
    "held_out_f1": test_f1,
    "classes": best_model.classes_.tolist(),
    "confusion_matrix": cm
}

with open("database/sklearn_metrics.json", "w") as f:
    json.dump(metrics_summary, f, indent=4)

print("Saved model to models/crop_sklearn_pipeline.joblib & metrics to database/sklearn_metrics.json")