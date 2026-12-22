from pathlib import Path
import numpy as np
import sys
import pandas as pd
import hashlib
import platform
import subprocess
import mlflow
import sklearn

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold, cross_validate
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

elif experiment == "E1":
    numeric = ["Length3", "Height", "Width"]

    preprocess = ColumnTransformer([
        ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
        ("sizes", FunctionTransformer(np.log), numeric)
    ])

    model = make_pipeline(
        preprocess,
        TransformedTargetRegressor(
            regressor=LinearRegression(),
            func=np.log,
            inverse_func=np.exp
        )
    )

    model_name = "LinearRegression"
    features = "Species, Length3, Height, Width"
    strategy = "log-log"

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

    print("Run ID:", run.info.run_id)