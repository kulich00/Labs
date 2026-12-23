from pathlib import Path
import numpy as np
import sys
import pandas as pd
import hashlib
import platform
import subprocess
import mlflow
import sklearn
import matplotlib.pyplot as plt

from sklearn.model_selection import cross_val_predict
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
 
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]

mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
mlflow.set_experiment("FishGrow")
fish = pd.read_csv(ROOT / "data/fish_participant.csv")
split = pd.read_csv(ROOT / "data/split.csv", index_col="index")

train = fish.loc[split["split"] == "train"]

X_train = train.drop(columns="Weight")
y_train = train["Weight"]
groups = split.loc[train.index, "group"]

experiment = sys.argv[1] if len(sys.argv) > 1 else "E0"

if experiment == "E0":
    model = DummyRegressor(strategy="mean")
    model_name = "DummyRegressor"
    features = "none"
    strategy = "mean"

elif experiment in ["E1", "E1_log1p"]:
    numeric = ["Length3", "Height", "Width"]

    preprocess = ColumnTransformer([
        ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
        ("sizes", FunctionTransformer(np.log), numeric)
    ])

    if experiment == "E1":
        transform = np.log
        inverse = np.exp
        strategy = "log-log"
    else:
        transform = np.log1p
        inverse = np.expm1
        strategy = "log-log1p"

    model = make_pipeline(
        preprocess,
        TransformedTargetRegressor(
            regressor=LinearRegression(),
            func=transform,
            inverse_func=inverse
        )
    )

    model_name = "LinearRegression"
    features = "Species, Length3, Height, Width"

elif experiment == "E2":
    numeric = ["Length3", "Height", "Width"]

    sizes = make_pipeline(
        FunctionTransformer(np.log),
        StandardScaler()
    )

    preprocess = ColumnTransformer([
        ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
        ("sizes", sizes, numeric)
    ])

    model = Pipeline([
        ("prep", preprocess),
        ("target", TransformedTargetRegressor(
            regressor=Ridge(),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

    param_grid = {
        "target__regressor__alpha": [
            0.001, 0.01, 0.1, 1, 10, 100
        ]
    }

    search = GridSearchCV(
        model,
        param_grid,
        cv=GroupKFold(n_splits=5),
        scoring="neg_mean_absolute_error"
    )

    search.fit(X_train, y_train, groups=groups)

    model = search.best_estimator_
    best_alpha = search.best_params_["target__regressor__alpha"]

    print("Лучший alpha:", best_alpha)

    model_name = "Ridge"
    features = "Species, Length3, Height, Width"
    strategy = "log-log-ridge"

elif experiment == "E3":
    numeric = ["Length3", "Height", "Width"]

    sizes = make_pipeline(
        FunctionTransformer(np.log),
        StandardScaler()
    )

    preprocess = ColumnTransformer([
        ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
        ("sizes", sizes, numeric)
    ])

    model = Pipeline([
        ("prep", preprocess),
        ("target", TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

    param_grid = {
        "target__regressor__max_depth": [4, 8, None],
        "target__regressor__min_samples_leaf": [1, 2]
    }

    search = GridSearchCV(
        model,
        param_grid,
        cv=GroupKFold(n_splits=5),
        scoring="neg_mean_absolute_error"
    )

    search.fit(X_train, y_train, groups=groups)

    model = search.best_estimator_

    print("Лучшие параметры:", search.best_params_)

    model_name = "RandomForestRegressor"
    features = "Species, Length3, Height, Width"
    strategy = "random-forest"

else:
    raise ValueError("Неизвестный эксперимент")

cv = GroupKFold(n_splits=5)

scores = cross_validate(
    model,
    X_train,
    y_train,
    groups=groups,
    cv=cv,
    scoring=["neg_mean_squared_error", "neg_mean_absolute_error", "r2"]
)

metrics = {
    "mse": -scores["test_neg_mean_squared_error"],
    "mae": -scores["test_neg_mean_absolute_error"],
    "r2": scores["test_r2"]
}

with mlflow.start_run(run_name=f"{experiment}-{strategy}-{uuid4().hex[:8]}") as run:
    mlflow.log_params({
        "model": model_name,
        "strategy": strategy,
        "cv": "GroupKFold",
        "folds": cv.n_splits,
        "split_seed": 42,
        "test_group_fraction": 0.2,
        "features": features,
        "data_sha256": hashlib.sha256(
            (ROOT / "data/fish_participant.csv").read_bytes()
        ).hexdigest()
    })

    if experiment == "E2":
        mlflow.log_param("alpha", best_alpha)
        mlflow.log_param("alpha_grid", param_grid["target__regressor__alpha"])
        mlflow.log_param("scaler", "StandardScaler")
        mlflow.log_param("selection_metric", "MAE")

    mlflow.set_tags({
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip(),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "mlflow": mlflow.__version__
    })

    mlflow.log_artifact(str(ROOT / "data/split.csv"))

    for name, values in metrics.items():
        mlflow.log_metric(f"cv_{name}_mean", values.mean())
        mlflow.log_metric(f"cv_{name}_std", values.std())

        print(f"{name}: {values.mean():.4f} ± {values.std():.4f}")
    predictions = cross_val_predict(
        model,
        X_train,
        y_train,
        groups=groups,
        cv=cv
    )

    residuals = y_train - predictions

    results = train.copy()
    results["Prediction"] = predictions
    results["Residual"] = residuals
    results["AbsoluteError"] = residuals.abs()

    print("\nСтатистика остатков:")
    print(residuals.describe())

    print("\nПять крупнейших ошибок:")
    print(results.nlargest(5, "AbsoluteError").to_string())
    figures_dir = ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(predictions, residuals, alpha=0.7)

    ax.axhline(0, color="red", linestyle="--")

    ax.set_title(f"{experiment}. Анализ остатков модели")
    ax.set_xlabel("Предсказанная масса, г")
    ax.set_ylabel("Остаток, г")
    ax.grid(alpha=0.3)

    plt.tight_layout()

    path = figures_dir / f"{experiment}_residuals.png"

    fig.savefig(path, dpi=180)

    mlflow.log_artifact(str(path))

    plt.show()
    plt.close(fig)

    print("Run ID:", run.info.run_id)