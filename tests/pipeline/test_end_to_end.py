"""Tiny synthetic VisA-style dataset -> train -> export. Checks the whole wiring in ~1 minute on CPU."""
import numpy as np
import pandas as pd
from PIL import Image

from pcb_ae.config import Config
from pcb_ae.pipeline import run_all


def _make_dataset(root):
    rng = np.random.default_rng(0)
    rows = []

    def img(defect):
        a = np.full((120, 160), 120, np.uint8); a[30:90, 40:120] = 180
        a = (a + rng.normal(0, 3, a.shape)).clip(0, 255).astype(np.uint8)
        if defect:
            a[50:56, 60:70] = 20
        return Image.fromarray(a)

    for split, label, n in [("train", "normal", 40), ("test", "normal", 10), ("test", "anomaly", 10)]:
        sub = "Normal" if label == "normal" else "Anomaly"
        d = root / "pcb1" / "Data" / "Images" / sub
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            name = f"{split}_{label}_{i:03d}.JPG"
            img(label == "anomaly").save(d / name)
            rows.append(dict(object="pcb1", split=split, label=label, image=f"pcb1/Data/Images/{sub}/{name}"))
    (root / "split_csv").mkdir()
    pd.DataFrame(rows).to_csv(root / "split_csv" / "1cls.csv", index=False)


def test_run_all(tmp_path):
    _make_dataset(tmp_path / "visa")
    cfg = Config(pcb_name="pcb1", img_size=32, epochs=2, n_calib=10, data_source="local",
                 local_path=str(tmp_path / "visa"), work_dir=str(tmp_path / "work"),
                 output_dir=str(tmp_path / "out"))
    zip_path = run_all(cfg)
    export = tmp_path / "out" / "pcb1" / "stm32_export"
    assert zip_path.exists()
    for name in ("model_int8.tflite", "model_data.cc", "model_config.h", "test_samples.h", "summary.json"):
        assert (export / name).exists(), name
    assert (tmp_path / "out" / "pcb1" / "model.keras").exists()
