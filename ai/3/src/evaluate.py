
import sys
import yaml
import pandas as pd
import torch

from pathlib import Path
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

def match_predictions(result, label_path, thresholds, matching_iou):

    targets = torch.tensor([
        list(map(float, line.split()))
        for line in label_path.read_text().splitlines()
        if line.strip()
    ]).reshape(-1, 5)

    target_boxes = xywh2xyxy(targets[:, 1:])

    boxes = result.boxes.cpu()

    predicted_boxes = boxes.xyxyn
    predicted_classes = boxes.cls
    confidence = boxes.conf

    overlaps = box_iou(predicted_boxes, target_boxes)

    matched = torch.zeros(
        len(targets),
        dtype=torch.bool
    )

    records = []

    for i in confidence.argsort(descending=True):

        class_id = int(predicted_classes[i])
        class_name = result.names[class_id]

        # Применяем порог соответствующего класса
        if confidence[i].item() < thresholds[class_name]:
            continue

        available = (
            (targets[:, 0] == class_id)
            & ~matched
        )

        status = "FP"
        matched_iou = 0.0
        target_id = None

        if available.any():

            scores = overlaps[i].masked_fill(
                ~available,
                -1
            )

            best = scores.argmax()

            matched_iou = float(scores[best])

            if matched_iou >= matching_iou:

                matched[best] = True
                status = "TP"
                target_id = int(best)

        x1, y1, x2, y2 = predicted_boxes[i].tolist()

        records.append({
            "Image": Path(result.path).name,
            "Class": class_name,
            "ClassID": class_id,
            "Status": status,
            "Confidence": float(confidence[i]),
            "IoU": matched_iou,
            "TargetID": target_id,
            "X1": x1,
            "Y1": y1,
            "X2": x2,
            "Y2": y2
        })

    # Сохраняем пропущенные объекты
    for i in range(len(targets)):

        if matched[i]:
            continue

        class_id = int(targets[i, 0])

        x1, y1, x2, y2 = target_boxes[i].tolist()

        records.append({
            "Image": Path(result.path).name,
            "Class": result.names[class_id],
            "ClassID": class_id,
            "Status": "FN",
            "Confidence": None,
            "IoU": None,
            "TargetID": i,
            "X1": x1,
            "Y1": y1,
            "X2": x2,
            "Y2": y2
        })

    return records

def calculate_metrics(records):

    counts = records["Status"].value_counts()

    tp = int(counts.get("TP", 0))
    fp = int(counts.get("FP", 0))
    fn = int(counts.get("FN", 0))

    precision = tp / (tp + fp) if tp + fp else float("nan")

    recall = tp / (tp + fn) if tp + fn else float("nan")

    denominator = 2 * tp + fp + fn

    f1 = (
        2 * tp / denominator
        if denominator
        else float("nan")
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }

def evaluate_thresholds(model, image_dir, split, report_dir, config):

    default_thresholds = {
        name: 0.25
        for name in model.names.values()
    }

    strategies = {
        "Default": default_thresholds,
        "Individual": config["thresholds"]
    }

    records = {
        name: []
        for name in strategies
    }

    results = model.predict(
        source=str(image_dir),
        imgsz=config["imgsz"],
        conf=0.01,
        iou=config["nms_iou"],
        device=0,
        batch=4,
        stream=True,
        verbose=False,
        save=False
    )

    for result in results:

        label_path = (
            image_dir.parent
            / "labels"
            / Path(result.path).with_suffix(".txt").name
        )

        for strategy, thresholds in strategies.items():

            image_records = match_predictions(
                result=result,
                label_path=label_path,
                thresholds=thresholds,
                matching_iou=config["matching_iou"]
            )

            records[strategy].extend(image_records)

    comparison = []

    for strategy, strategy_records in records.items():

        data = pd.DataFrame(strategy_records)

        metrics = calculate_metrics(data)

        comparison.append({
            "Strategy": strategy,
            **metrics
        })

        # Сохранение всех обнаружений и пропусков
        data.to_csv(
            report_dir / f"{split}_{strategy}_detections.csv",
            index=False
        )

        # Расчёт метрик каждого класса
        class_metrics = []

        for class_name in model.names.values():

            class_data = data[
                data["Class"] == class_name
            ]

            class_metrics.append({
                "Class": class_name,
                "Threshold": strategies[strategy][class_name],
                **calculate_metrics(class_data)
            })

        pd.DataFrame(class_metrics).to_csv(
            report_dir / f"{split}_{strategy}_metrics.csv",
            index=False
        )

    comparison = pd.DataFrame(comparison)

    comparison.to_csv(
        report_dir / f"{split}_threshold_comparison.csv",
        index=False
    )

    print("\nСравнение стратегий Confidence")
    print(comparison.round(4).to_string(index=False))


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    directory = "valid" if split == "val" else split

    image_dir = ROOT / "data/prepared" / directory / "images"
    report_dir = ROOT / "reports/evaluation"
    report_dir.mkdir(parents=True, exist_ok=True)

    with (ROOT / "configs/thresholds.yaml").open(encoding="utf-8") as file:
        threshold_config = yaml.safe_load(file)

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
        if experiment == threshold_config["model"]:

            evaluate_thresholds(
                model=model,
                image_dir=image_dir,
                split=split,
                report_dir=report_dir,
                config=threshold_config
            )
    comparison = pd.DataFrame(summary)
    comparison.to_csv(
        report_dir / f"comparison_{split}.csv",
        index=False
    )

    print("\nСравнение моделей")
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
