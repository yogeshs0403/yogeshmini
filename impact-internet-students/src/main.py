"""
Impact of Internet Access on Student Academic Outcomes
Compatibility fix: works with old and new scikit-learn versions (handles mean_squared_error API differences).
"""

import os
import math
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from joblib import dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
MODEL_DIR = os.path.join(OUT_DIR, "models")
for d in (OUT_DIR, FIG_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "students_internet_data.csv")

def load_data():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Dataset not found at {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"✅ Loaded dataset: {df.shape}")
    return df

def safe_rmse(y_true, y_pred):
    """
    Compute RMSE in a way compatible with older and newer sklearn:
    - Newer sklearn: mean_squared_error(..., squared=False)
    - Older sklearn: mean_squared_error(...) -> take sqrt manually
    """
    try:
        # try newer API
        rmse = mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        # fallback: compute MSE then sqrt
        mse = mean_squared_error(y_true, y_pred)
        rmse = math.sqrt(mse)
    return rmse

def eda_and_plots(df):
    stats = df.describe().T
    stats.to_csv(os.path.join(OUT_DIR, "summary_stats.csv"))
    print("📊 Saved summary statistics to outputs/summary_stats.csv")

    if "region_id" in df.columns:
        corr = df.drop(columns=["region_id"]).corr()
    else:
        corr = df.corr()
    corr.to_csv(os.path.join(OUT_DIR, "correlation_matrix.csv"))
    print("📈 Saved correlation matrix to outputs/correlation_matrix.csv")

    # Internet vs Test Score
    if "internet_access_pct" in df.columns and "avg_test_score" in df.columns:
        plt.figure(figsize=(6,5))
        plt.scatter(df["internet_access_pct"], df["avg_test_score"], alpha=0.7)
        plt.xlabel("Internet Access (%)")
        plt.ylabel("Average Test Score")
        plt.title("Internet Access vs Academic Outcomes")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "internet_vs_score.png"), dpi=150)
        plt.close()
        print("🖼️ Saved plot: outputs/figures/internet_vs_score.png")

    # Infrastructure vs Test Score
    if "school_infra_index" in df.columns and "avg_test_score" in df.columns:
        plt.figure(figsize=(6,5))
        plt.scatter(df["school_infra_index"], df["avg_test_score"], alpha=0.7)
        plt.xlabel("School Infrastructure Index")
        plt.ylabel("Average Test Score")
        plt.title("Infrastructure vs Academic Outcomes")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "infra_vs_score.png"), dpi=150)
        plt.close()
        print("🖼️ Saved plot: outputs/figures/infra_vs_score.png")

    # Histogram of Internet Access
    if "internet_access_pct" in df.columns:
        plt.figure(figsize=(6,4))
        plt.hist(df["internet_access_pct"], bins=10)
        plt.xlabel("Internet Access (%)")
        plt.title("Distribution of Internet Access")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "internet_distribution.png"), dpi=150)
        plt.close()
        print("🖼️ Saved plot: outputs/figures/internet_distribution.png")

def run_models(df):
    features = ["internet_access_pct", "school_infra_index", "gdp_per_capita", 
                "student_teacher_ratio", "gross_enrollment_pct", "urban_pct"]
    # verify features exist
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing columns required for modeling: {missing}")

    X = df[features]
    y = df["avg_test_score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    rmse_lr = safe_rmse(y_test, y_pred_lr)
    r2_lr = r2_score(y_test, y_pred_lr)

    # Random Forest
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    rmse_rf = safe_rmse(y_test, y_pred_rf)
    r2_rf = r2_score(y_test, y_pred_rf)

    eval_df = pd.DataFrame({
        "Model": ["LinearRegression", "RandomForest"],
        "RMSE": [rmse_lr, rmse_rf],
        "R2": [r2_lr, r2_rf]
    })
    eval_df.to_csv(os.path.join(OUT_DIR, "model_evaluation.csv"), index=False)
    print("📁 Saved model evaluation to outputs/model_evaluation.csv")
    print(eval_df.to_string(index=False))

    # Feature importances (Random Forest)
    importances = pd.Series(rf.feature_importances_, index=features).sort_values()
    plt.figure(figsize=(6,4))
    importances.plot(kind='barh')
    plt.xlabel("Importance")
    plt.title("Random Forest Feature Importances")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_importances.png"), dpi=150)
    plt.close()
    print("🖼️ Saved plot: outputs/figures/feature_importances.png")

    # Save models
    dump(lr, os.path.join(MODEL_DIR, "linear_model.joblib"))
    dump(rf, os.path.join(MODEL_DIR, "rf_model.joblib"))
    print("💾 Saved models to outputs/models/")

def main():
    df = load_data()
    eda_and_plots(df)
    run_models(df)
    print("\n✅ All tasks completed — check the 'outputs' folder for results.")

if __name__ == "__main__":
    main()
