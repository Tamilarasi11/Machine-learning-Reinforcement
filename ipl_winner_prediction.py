
# IPL Match Winner Prediction - End-to-end Pipeline
# -------------------------------------------------
# Usage from terminal:
#   python ipl_winner_prediction.py --csv_path /path/to/ipl_matches.csv --test_size 0.2 --random_state 42
#
# What this script does:
# 1) Loads data
# 2) Cleans and preprocesses
# 3) EDA (optional quick plots saved to /outputs)
# 4) Trains multiple models (LogReg, SVM, KNN, DecisionTree, RandomForest, XGBoost*)
# 5) Evaluates each with Accuracy/Precision/Recall/F1 + Confusion Matrix
# 6) Selects best baseline model
# 7) Hyperparameter tuning on best model (GridSearchCV)
# 8) Saves final tuned model to 'final_model.pkl'
#
# *XGBoost is optional; the script will skip if xgboost is unavailable.

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Try importing XGBoost; proceed if unavailable
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded data shape: {df.shape}")
    return df

def basic_info(df: pd.DataFrame):
    print("\\n[INFO] Columns and dtypes:")
    print(df.dtypes)
    print("\\n[INFO] First 5 rows:")
    print(df.head())
    print("\\n[INFO] Missing values per column:")
    print(df.isna().sum())

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Standardize column names
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Ensure essential columns exist
    required_cols = [
        "season","city","date","team1","team2","toss_winner","toss_decision","result",
        "dl_applied","winner","win_by_runs","win_by_wickets","player_of_match","venue"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"[WARN] Missing required columns: {missing}")

    # Parse date if present
    if "date" in df.columns:
        try:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        except Exception:
            pass

    # Handle missing target rows (drop)
    if "winner" in df.columns:
        before = len(df)
        df = df[~df["winner"].isna()]
        after = len(df)
        if before != after:
            print(f"[INFO] Dropped {before-after} rows with missing target 'winner'.")

    # Fill simple numeric NAs with 0 (for margins)
    for col in ["win_by_runs","win_by_wickets","dl_applied"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Drop obvious duplicates
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    if before != after:
        print(f"[INFO] Dropped {before-after} duplicate rows.")

    # Optional: remove outliers if margins are unrealistically high
    for col, max_cap in [("win_by_runs", 250), ("win_by_wickets", 10)]:
        if col in df.columns:
            cap_before = len(df)
            df = df[df[col] <= max_cap]
            cap_after = len(df)
            if cap_before != cap_after:
                print(f"[INFO] Removed {cap_before-cap_after} outliers from {col}.")

    return df

def quick_eda(df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    # Bar chart: wins by team
    if "winner" in df.columns:
        ax = df["winner"].value_counts().sort_values(ascending=False).plot(kind="bar", figsize=(8,4), title="Wins by Team")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "wins_by_team.png"))
        plt.close()

    # Toss decision counts
    if "toss_decision" in df.columns:
        ax = df["toss_decision"].value_counts().plot(kind="bar", figsize=(6,4), title="Toss Decision Counts")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "toss_decisions.png"))
        plt.close()

    # Toss winner vs Match winner (pivot heatmap-like counts)
    if {"toss_winner","winner"} <= set(df.columns):
        ct = pd.crosstab(df["toss_winner"], df["winner"])
        plt.figure(figsize=(6,5))
        plt.imshow(ct, aspect="auto")
        plt.title("Toss Winner vs Match Winner (counts)")
        plt.xlabel("Match Winner")
        plt.ylabel("Toss Winner")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "toss_vs_match_winner.png"))
        plt.close()

def build_preprocessor(df: pd.DataFrame):
    # Identify categorical vs numeric features
    target = "winner"
    features = [c for c in df.columns if c != target]

    # Drop leakage-like features: result can directly reveal outcome in some datasets
    for leak_col in ["result"]:
        if leak_col in features:
            features.remove(leak_col)

    cat_cols = []
    num_cols = []
    for c in features:
        if pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=False))  # with_mean=False safe for sparse
    ])
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse=True)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )

    return preprocessor, features, cat_cols, num_cols

def get_models(random_state: int = 42):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=200, n_jobs=None),
        "SVM": SVC(probability=True, kernel="rbf"),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=random_state),
    }
    if XGB_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=random_state,
            tree_method="hist"
        )
    return models

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    return {"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "cm": cm}

def hyperparameter_grid(model_name: str):
    if model_name == "RandomForest":
        return {
            "clf__n_estimators": [100, 200, 400],
            "clf__max_depth": [None, 10, 20, 40],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4]
        }
    if model_name == "LogisticRegression":
        return {
            "clf__C": [0.1, 1.0, 3.0, 10.0],
            "clf__penalty": ["l2"],
            "clf__solver": ["lbfgs", "saga"]
        }
    if model_name == "SVM":
        return {
            "clf__C": [0.5, 1, 3, 10],
            "clf__gamma": ["scale", "auto"]
        }
    if model_name == "KNN":
        return {
            "clf__n_neighbors": [5, 7, 11, 15],
            "clf__weights": ["uniform", "distance"]
        }
    if model_name == "DecisionTree":
        return {
            "clf__max_depth": [None, 10, 20, 40],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4]
        }
    if model_name == "XGBoost":
        return {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [4, 6, 8],
            "clf__learning_rate": [0.05, 0.1, 0.2],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.8, 1.0]
        }
    return {}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, required=True, help="Path to IPL matches CSV")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--skip_eda", action="store_true", help="Skip saving EDA plots")
    args = parser.parse_args()

    df = load_data(args.csv_path)
    basic_info(df)
    df = clean_data(df)

    if not args.skip_eda:
        quick_eda(df, out_dir="outputs")

    # Prepare features/target
    target_col = "winner"
    if target_col not in df.columns:
        raise ValueError("Target column 'winner' not found after cleaning.")

    y = df[target_col].astype(str)
    preprocessor, features, cat_cols, num_cols = build_preprocessor(df)
    X = df[features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    # Train baseline models
    results = []
    models = get_models(random_state=args.random_state)
    fitted = {}
    for name, clf in models.items():
        pipe = Pipeline(steps=[
            ("pre", preprocessor),
            ("clf", clf)
        ])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        res = evaluate_model(name, pipe, X_test, y_test)
        results.append(res)

    # Pick best by F1
    results_df = pd.DataFrame(results).sort_values(by="f1", ascending=False)
    print("\\n[SUMMARY] Baseline model ranking by F1:")
    print(results_df[["model","accuracy","precision","recall","f1"]])

    best_name = results_df.iloc[0]["model"]
    print(f"\\n[INFO] Best baseline model: {best_name}")

    # Hyperparameter tuning for the best model
    param_grid = hyperparameter_grid(best_name)
    if param_grid:
        print(f"[INFO] Starting GridSearchCV for {best_name} ...")
        grid = GridSearchCV(
            estimator=fitted[best_name],
            param_grid=param_grid,
            scoring="f1_weighted",
            cv=5,
            n_jobs=-1,
            verbose=1
        )
        grid.fit(X_train, y_train)
        print(f"[INFO] Best params: {grid.best_params_}")
        tuned_model = grid.best_estimator_
    else:
        print(f"[WARN] No param grid defined for {best_name}. Skipping tuning.")
        tuned_model = fitted[best_name]

    # Final evaluation
    print("\\n[FINAL EVALUATION] Tuned model on Test set:")
    final_metrics = evaluate_model(f"Tuned-{best_name}", tuned_model, X_test, y_test)
    print("\\nClassification Report:")
    print(classification_report(y_test, tuned_model.predict(X_test), zero_division=0))

    # Save final model
    import joblib
    joblib.dump(tuned_model, "final_model.pkl")
    print("\\n[SAVED] final_model.pkl")

    # Save metrics table
    results_df.to_csv("baseline_results.csv", index=False)
    print("[SAVED] baseline_results.csv")

if __name__ == "__main__":
    main()
