from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import mlflow
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

mlflow.set_tracking_uri(
    "sqlite:///" + (ROOT / "mlflow.db").as_posix()
)

fish = pd.read_csv(ROOT / "data/fish_participant.csv")
split = pd.read_csv(ROOT / "data/split.csv", index_col="index")

test = fish.loc[split["split"] == "test"].copy()

X_test = test.drop(columns="Weight")
y_test = test["Weight"]

predictions_dir = ROOT / "reports" / "predictions"
figures_dir = ROOT / "reports" / "figures"

predictions_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

experiments = ["E0", "E1", "E1_log1p", "E2", "E3", "E4"]

summary = []

for experiment in experiments:

    filename = "best_model" if experiment == "E2" else experiment

    model_path = ROOT / "models" / f"{filename}.joblib"
    run_id = model_path.with_suffix(".run_id").read_text(
        encoding="utf-8"
    ).strip()

    model = joblib.load(model_path)
    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)
    assert np.isfinite(predictions).all()

    metrics = {
        "test_mse": mean_squared_error(y_test, predictions),
        "test_mae": mean_absolute_error(y_test, predictions),
        "test_r2": r2_score(y_test, predictions)
    }

    results = test.copy()
    results["Prediction"] = predictions
    results["Residual"] = y_test - predictions
    results["AbsoluteError"] = results["Residual"].abs()

    predictions_path = predictions_dir / f"{experiment}_test.csv"
    results.to_csv(predictions_path, index_label="index")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    limit = max(y_test.max(), predictions.max()) * 1.05

    axes[0].scatter(y_test, predictions, alpha=0.8)
    axes[0].plot([0, limit], [0, limit], "r--")
    axes[0].set_title(f"{experiment}. Тестовые прогнозы")
    axes[0].set_xlabel("Фактическая масса, г")
    axes[0].set_ylabel("Предсказанная масса, г")
    axes[0].set_aspect("equal")

    axes[1].scatter(predictions, results["Residual"], alpha=0.8)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_title(f"{experiment}. Остатки")
    axes[1].set_xlabel("Предсказанная масса, г")
    axes[1].set_ylabel("Остаток, г")

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()

    figure_path = figures_dir / f"{experiment}_test.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(predictions_path))
        mlflow.log_artifact(str(figure_path))

    summary.append({
        "Experiment": experiment,
        "RunID": run_id,
        **metrics,
        "InvalidPredictions": int((predictions <= 0).sum())
    })

summary = pd.DataFrame(summary)
summary.to_csv(ROOT / "reports" / "test_metrics.csv", index=False)

print("\nИтоговые тестовые метрики:")
print(summary.drop(columns="RunID").round(4).to_string(index=False))