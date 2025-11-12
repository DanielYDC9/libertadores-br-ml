import os, joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

CSV = Path("data/br_libertadores_2019_2025.csv")
MODEL = Path("models/top8_model.joblib")

FEATURES = ['wins','goals_for','goals_against','goal_diff','points_group','games']
TARGET = 'reached_top8'

def main():
    df = pd.read_csv(CSV)

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    # Pipeline: escalado + regresión logística
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])

    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)

    acc = accuracy_score(y_te, y_pred)
    print(f"Accuracy (test): {acc:.3f}")
    print("\nClassification report:\n", classification_report(y_te, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_te, y_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, MODEL)
    print(f"\n[OK] Modelo guardado en {MODEL}")

if __name__ == "__main__":
    main()
