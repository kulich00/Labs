from pathlib import Path
import sys
import yaml

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():

    experiment = sys.argv[1] if len(sys.argv) > 1 else "E1"

    config_path = ROOT / "configs" / f"{experiment.lower()}.yaml"

    with config_path.open(encoding="utf-8") as file:
        settings = yaml.safe_load(file)

    weights = ROOT / settings.pop("weights")
    data = ROOT / settings.pop("data")

    model = YOLO(str(weights))

    model.train(
        data=str(data),
        project=str(ROOT / "runs/ppe"),
        name=experiment,
        **settings
    )


if __name__ == "__main__":
    main()