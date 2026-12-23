"""Экспорт E1 и парное сравнение выходов до NMS на CPU."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/onnx"


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    model = YOLO(str(ROOT / "runs/ppe/E1/weights/best.pt"))
    net = model.model.cpu().float().eval().fuse()
    # Экспорт вне каталога обучения. Сохраняем исходные веса и имя best.pt.
    model.ckpt_path = str(OUT / "E1.pt")
    net.pt_path = model.ckpt_path
    path = model.export(format="onnx", device="cpu", imgsz=640, batch=1,
                        dynamic=False, simplify=False, opset=17, nms=False)
    onnx.checker.check_model(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def pytorch(x):
        return net(torch.from_numpy(x))[0].numpy()

    def runtime(x):
        return session.run(None, {input_name: x})[0]

    def read(file):
        frame = cv2.imread(str(file))
        assert frame.shape == (640, 640, 3)
        return np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1)[None],
                                    dtype=np.float32) / 255

    files = sorted((ROOT / "data/prepared/test/images").glob("*.jpg"))
    assert len(files) == 32
    backends = [("PyTorch", pytorch), ("ONNX", runtime)]
    x = read(files[0])
    for _ in range(10):
        for _, fn in backends:
            fn(x)

    rows = []
    for repeat in range(3):
        for i, file in enumerate(files):
            x = read(file)
            row = {"Pass": repeat + 1, "Image": file.name}
            outputs = {}
            for key, fn in backends[::1 if (i + repeat) % 2 == 0 else -1]:
                start = perf_counter()
                outputs[key] = fn(x)
                row[key] = (perf_counter() - start) * 1000
            a, b = outputs["PyTorch"], outputs["ONNX"]
            assert a.shape == b.shape == (1, 14, 8400)
            delta = np.abs(a - b)
            assert np.isfinite(delta).all()
            for key, part in [("BoxPx", delta[:, :4]), ("Score", delta[:, 4:])]:
                row[key + "MAE"] = float(part.mean())
                row[key + "Max"] = float(part.max())
            rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "comparison.csv", index=False)
    print(path, data.drop(columns=["Image", "Pass"]).agg(["mean", "median", "max"]).T)


if __name__ == "__main__":
    main()
