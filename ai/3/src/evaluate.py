from pathlib import Path
import sys

import pandas as pd
import torch

from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {"E1": 640, "E2": 960}


def evaluate_sizes(model, image_dir, imgsz):
    records = []

    results = model.predict(
        source=str(image_dir),
        imgsz=imgsz,
        conf=0.25,
        iou=0.7,
        device=0,
        batch=4,
        stream=True,
        verbose=False
    )

    for result in results:
        label_path = (
            image_dir.parent / "labels"
            / Path(result.path).with_suffix(".txt").name
        )

        targets = torch.tensor([
            list(map(float, line.split()))
            for line in label_path.read_text().splitlines()
            if line.strip()
        ]).reshape(-1, 5)

        target_boxes = xywh2xyxy(targets[:, 1:])
        predicted_boxes = result.boxes.xyxyn.cpu()
        predicted_classes = result.boxes.cls.cpu()
        confidence = result.boxes.conf.cpu()

        overlaps = box_iou(predicted_boxes, target_boxes)
        matched = torch.zeros(len(targets), dtype=torch.bool)

        for i in confidence.argsort(descending=True):
            available = (
                (targets[:, 0] == predicted_classes[i])
                & ~matched
            )

            if available.any():
                scores = overlaps[i].masked_fill(~available, -1)
                best = scores.argmax()

                if scores[best] >= 0.5:
                    matched[best] = True

        for target, detected in zip(targets, matched):
            area = float(target[3] * target[4])

            records.append({
                "Class": model.names[int(target[0])],
                "Size": "Small" if area <= (32 / 640)**2 else "Other",
                "Detected": int(detected)
            })

    return pd.DataFrame(records)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    directory = "valid" if split == "val" else split

    image_dir = ROOT / "data/prepared" / directory / "images"
    report_dir = ROOT / "reports/evaluation"
    report_dir.mkdir(parents=True, exist_ok=True)

    summary = []

    for experiment, imgsz in EXPERIMENTS.items():
        model = YOLO(
            str(ROOT / f"runs/ppe/{experiment}/weights/best.pt")
        )

        metrics = model.val(
            data=str(ROOT / "configs/ppe.yaml"),
            split=split,
            imgsz=imgsz,
            batch=4,
            device=0,
            workers=0,
            plots=True,
            project=str(report_dir),
            name=f"{experiment}_{split}",
            exist_ok=True
        )

        precision, recall, map50, map_all = metrics.box.mean_results()

        summary.append({
            "Experiment": experiment,
            "Precision": precision,
            "Recall": recall,
            "mAP50": map50,
            "mAP50-95": map_all
        })

        objects = evaluate_sizes(model, image_dir, imgsz)

        class_results = []

        for i, cls in enumerate(metrics.box.ap_class_index):
            p, r, ap50, ap = metrics.box.class_result(i)
            name = model.names[int(cls)]

            class_results.append({
                "Class": name,
                "Objects": (objects["Class"] == name).sum(),
                "Precision": p,
                "Recall": r,
                "AP50": ap50,
                "AP50-95": ap
            })

        classes = pd.DataFrame(class_results)

        sizes = objects.groupby("Size")["Detected"].agg(
            Objects="count",
            Detected="sum",
            Recall="mean"
        )

        classes.to_csv(
            report_dir / f"{experiment}_{split}_classes.csv",
            index=False
        )

        sizes.to_csv(
            report_dir / f"{experiment}_{split}_sizes.csv"
        )

        print(f"\n{experiment}")
        print(sizes.round(4))

    comparison = pd.DataFrame(summary)
    comparison.to_csv(
        report_dir / f"comparison_{split}.csv",
        index=False
    )

    print("\nСравнение моделей")
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()