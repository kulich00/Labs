"""Инференс E1 и просмотр ошибок на одном кадре Test."""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data/prepared/test/images"


def predict(image):
    config = yaml.safe_load((ROOT / "configs/thresholds.yaml").read_text())
    model = YOLO(str(ROOT / "runs/ppe/E1/weights/best.pt"))
    result = model.predict(image, imgsz=config["imgsz"], conf=0.01,
                           iou=config["nms_iou"], device="cpu", verbose=False)[0]
    objects = []
    for x1, y1, x2, y2, score, idx in result.boxes.data.tolist():
        name = result.names[int(idx)]
        if score >= config["thresholds"][name]:
            objects.append(dict(label=name, confidence=score, xyxy=[x1, y1, x2, y2]))
    return objects


def draw_errors(image):
    with Image.open(image) as source:
        canvas = source.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    with (ROOT / "reports/evaluation/test_Individual_detections.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["Image"] != image.name or row["Status"] == "TP":
                continue
            color = "crimson" if row["Status"] == "FP" else "darkorange"
            box = [float(row[k]) * size for k, size in
                   zip(("X1", "Y1", "X2", "Y2"), canvas.size * 2)]
            draw.rectangle(box, outline=color, width=2)
            draw.text(box[:2], row["Status"] + " " + row["Class"], fill=color,
                      stroke_width=1, stroke_fill="black")
    return canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", choices=[p.name for p in IMAGES.glob("*.jpg")],
                        default=next(IMAGES.glob("-3766-*.jpg")).name)
    args = parser.parse_args()
    image = IMAGES / args.image
    print(json.dumps(predict(image), indent=2))
    draw_errors(image).save(ROOT / "reports/errors" / (image.stem + "-errors.png"))
