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
import joblib
import json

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
from features import add_volume 
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "config.json"

with CONFIG_PATH.open(encoding="utf-8") as file:
    config = json.load(file)

mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
mlflow.set_experiment(config["experiment_name"])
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
        "target__regressor__alpha": config["ridge"]["alpha_grid"]
    }

    search = GridSearchCV(
        model,
        param_grid,
        cv=GroupKFold(n_splits=config["cv_folds"]),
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
                n_estimators=config["random_forest"]["n_estimators"],
                random_state=config["random_state"]
            ),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

    param_grid = {
        "target__regressor__max_depth":config["random_forest"]["max_depth"],
        "target__regressor__min_samples_leaf":config["random_forest"]["min_samples_leaf"]
    }

    search = GridSearchCV(
        model,
        param_grid,
        cv=GroupKFold(n_splits=config["cv_folds"]),
        scoring="neg_mean_absolute_error"
    )

    search.fit(X_train, y_train, groups=groups)

    model = search.best_estimator_

    print("Лучшие параметры:", search.best_params_)

    model_name = "RandomForestRegressor"
    features = "Species, Length3, Height, Width"
    strategy = "random-forest"

elif experiment == "E4":
    numeric = ["Length3", "Height", "Width", "Volume"]

    sizes = make_pipeline(
        FunctionTransformer(np.log),
        StandardScaler()
    )

    preprocess = ColumnTransformer([
        ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
        ("sizes", sizes, numeric)
    ])

    model = Pipeline([
        ("volume", FunctionTransformer(add_volume)),
        ("prep", preprocess),
        ("target", TransformedTargetRegressor(
            regressor=Ridge(alpha=config["ridge"]["volume_alpha"]),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

    model_name = "Ridge"
    features = "Species, Length3, Height, Width, Volume"
    strategy = "ridge-volume"

else:
    raise ValueError("Неизвестный эксперимент")

cv = GroupKFold(n_splits=config["cv_folds"])

scores = cross_validate(
    model,
    X_train,
    y_train,
    groups=groups,
    cv=cv,
    scoring=["neg_mean_squared_error", "neg_mean_absolute_error", "r2"],
    return_estimator=True
)
if experiment in ["E2", "E4"]:
    coefficients = []

    for fitted in scores["estimator"]:
        regressor = fitted["target"].regressor_

        scaler = fitted["prep"].named_transformers_["sizes"][-1]

        coef = regressor.coef_[-len(numeric):]

        beta = pd.Series(
            coef / scaler.scale_,
            index=numeric
        )

        effective = beta.iloc[:3] + beta.get("Volume", 0)

        coefficients.append(effective)

    coef_table = pd.DataFrame(coefficients)

    print("\nУстойчивость коэффициентов:")
    print(coef_table.agg(["mean", "std"]).round(4))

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
        "split_seed": config["split"]["seed"],
        "test_group_fraction": config["split"]["test_group_fraction"],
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
        grid_results = pd.DataFrame({
            "alpha": search.cv_results_["param_target__regressor__alpha"],
            "MAE_mean": -search.cv_results_["mean_test_score"],
            "MAE_std": search.cv_results_["std_test_score"]
        })

        print("\nРезультаты подбора alpha:")
        print(grid_results.to_string(index=False))

        grid_dir = ROOT / "reports" / "grid_search"
        grid_dir.mkdir(parents=True, exist_ok=True)

        grid_path = grid_dir / "E2_alpha.csv"

        grid_results.to_csv(grid_path, index=False)

        mlflow.log_artifact(str(grid_path))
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
    
    if experiment == "E3":
        mlflow.log_params(search.best_params_)
        mlflow.log_param("n_estimators", config["random_forest"]["n_estimators"])
        mlflow.log_param("random_state", config["random_state"])
        mlflow.log_param("selection_metric", "MAE")
        mlflow.log_param("scaler", "StandardScaler")
        mlflow.log_param("target_transform", "log")
        mlflow.log_param("param_grid", str(param_grid))
        mlflow.log_param("search_budget",len(search.cv_results_["params"]) * search.n_splits_)
        grid_results = pd.DataFrame({
            "max_depth": [
                p["target__regressor__max_depth"]
                if p["target__regressor__max_depth"] is not None
                else "Без ограничения"
                for p in search.cv_results_["params"]
            ],
            "min_samples_leaf": search.cv_results_[
                "param_target__regressor__min_samples_leaf"
            ],
            "MAE_mean": -search.cv_results_["mean_test_score"],
            "MAE_std": search.cv_results_["std_test_score"]
        })

        print("\nРезультаты подбора гиперпараметров E3:")
        print(grid_results.to_string(index=False))

        grid_dir = ROOT / "reports" / "grid_search"
        grid_dir.mkdir(parents=True, exist_ok=True)

        grid_path = grid_dir / "E3_grid.csv"

        grid_results.to_csv(grid_path, index=False)

        mlflow.log_artifact(str(grid_path))

    if experiment == "E4":
        mlflow.log_param("alpha", config["ridge"]["volume_alpha"])
        mlflow.log_param("scaler", "StandardScaler")
        mlflow.log_param("target_transform", "log")
        mlflow.log_param("volume_feature", True)
        mlflow.log_param(
            "volume_formula",
            "Length3 * Height * Width"
        )

    if experiment in ["E2", "E4"]:
        for column in coef_table.columns:
            mlflow.log_metric(
                f"coef_{column}_std",
                coef_table[column].std()
            )

        mlflow.log_text(
            coef_table.to_csv(index=False),
            "coefficients.csv"
        )
    mlflow.log_artifact(str(ROOT / "data/split.csv"))
    mlflow.log_artifact(str(CONFIG_PATH))
    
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
    predictions_dir = ROOT / "reports" / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = predictions_dir / f"{experiment}_cv.csv"

    results.to_csv(predictions_path, index_label="index")

    mlflow.log_artifact(str(predictions_path))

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

    plt.close(fig)

    model.fit(X_train, y_train)

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    filename = "best_model" if experiment == "E2" else experiment

    model_path = models_dir / f"{filename}.joblib"

    joblib.dump(model, model_path)

    mlflow.log_artifact(str(model_path), artifact_path="model")

    loaded_model = joblib.load(model_path)

    np.testing.assert_allclose(
        model.predict(X_train),
        loaded_model.predict(X_train),
        rtol=1e-10,
        atol=1e-10
    )

    model_path.with_suffix(".run_id").write_text(
        run.info.run_id,
        encoding="utf-8"
    )

    print("Модель сохранена:", model_path)
    print("Проверка загрузки модели успешно пройдена")
    print("Run ID:", run.info.run_id)