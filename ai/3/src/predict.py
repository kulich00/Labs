from pathlib import Path

import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

manifest = pd.read_csv(ROOT / "data/split.csv")

samples = manifest[
    manifest["Split"] == "train"
].sample(10, random_state=42)

sources = [
    str(ROOT / "data/prepared/train/images" / name)
    for name in samples["Image"]
]

model = YOLO(str(ROOT / "models/yolov8n.pt"))

results = model.predict(
    source=sources,
    imgsz=640,
    conf=0.25,
    device=0,
    save=True,
    project=str(ROOT / "reports"),
    name="E0",
    exist_ok=True
)

detections = []

for result in results:
    for box in result.boxes:

        detections.append({
            "Image": Path(result.path).name,
            "Class": result.names[int(box.cls.item())],
            "Confidence": box.conf.item()
        })

detections = pd.DataFrame(
    detections,
    columns=["Image", "Class", "Confidence"]
)

detections.to_csv(
    ROOT / "reports/E0/detections.csv",
    index=False
)

print("\nОбнаруженные классы:")
print(detections["Class"].value_counts())