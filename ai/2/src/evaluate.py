from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import mlflow

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

fish = pd.read_csv(ROOT / "data/fish_participant.csv")
split = pd.read_csv(ROOT / "data/split.csv", index_col="index")

test = fish.loc[split["split"] == "test"].copy()

X_test = test.drop(columns="Weight")
y_test = test["Weight"]

model = joblib.load(ROOT / "models/best_model.joblib")

predictions = model.predict(X_test)

assert len(predictions) == len(y_test)
assert np.isfinite(predictions).all()

metrics = {
    "test_mse": mean_squared_error(y_test, predictions),
    "test_mae": mean_absolute_error(y_test, predictions),
    "test_r2": r2_score(y_test, predictions)
}

print("Количество тестовых наблюдений:", len(test))

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

results = test.copy()

results["Prediction"] = predictions
results["Residual"] = y_test - predictions
results["AbsoluteError"] = results["Residual"].abs()

predictions_dir = ROOT / "reports" / "predictions"
predictions_dir.mkdir(parents=True, exist_ok=True)

predictions_path = predictions_dir / "E2_test.csv"

results.to_csv(predictions_path, index_label="index")

print("\nПять крупнейших тестовых ошибок:")
print(results.nlargest(5, "AbsoluteError").to_string())

print("\nКоличество неположительных прогнозов:")
print((results["Prediction"] <= 0).sum())

mlflow.set_tracking_uri(
    "sqlite:///" + (ROOT / "mlflow.db").as_posix()
)

run_id = "e5b448d1d7464d4c965528bd88a5d89e"

with mlflow.start_run(run_id=run_id):
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(predictions_path))