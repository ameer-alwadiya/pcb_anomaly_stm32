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


def test_run_all_writes_complete_run_folder(tmp_path):
    _make_dataset(tmp_path / "visa")
    cfg = Config(pcb_name="pcb1", img_size=32, epochs=2, n_calib=10, data_source="local",
                 local_path=str(tmp_path / "visa"), work_dir=str(tmp_path / "work"),
                 output_dir=str(tmp_path / "out"), normalise_errors=True)
    run = run_all(cfg)
    assert run.parent == tmp_path / "out" / "pcb1"

    for rel in ("config.json", "insights.md", "report.html", "models/model.keras",
                "plots/training_curve.png", "plots/roc_float_vs_int8.png", "plots/confusion_matrix.png",
                "plots/threshold_sweep.png", "plots/layer_cost.png", "plots/auroc_by_method.png",
                "tables/model_summary.txt", "tables/model_layers.csv", "tables/training_history.csv",
                "tables/train_info.json", "tables/auroc_by_method.csv", "tables/operating_point.csv",
                "tables/threshold_sweep.csv", "tables/test_scores.csv", "tables/mcu_budget.csv",
                "tables/insights.json", "stm32_export/model_int8.tflite", "stm32_export/model_config.h",
                "stm32_export/error_weights.h", "stm32_export/error_weights.cc", "plots/error_weights.png"):
        assert (run / rel).exists(), rel
    # one image per test image, sorted into outcome folders
    assert len(list((run / "images").glob("*/*.png"))) == 20
    assert (run.parent / f"{run.name}.zip").exists()
    assert "Insights" in (run / "insights.md").read_text()
    assert "data:image/png;base64" in (run / "report.html").read_text()


def test_export_reuses_latest_run(tmp_path):
    from pcb_ae.pipeline import export_stage
    _make_dataset(tmp_path / "visa")
    cfg = Config(pcb_name="pcb1", img_size=32, epochs=2, n_calib=10, data_source="local",
                 local_path=str(tmp_path / "visa"), work_dir=str(tmp_path / "work"),
                 output_dir=str(tmp_path / "out"), save_images=False,
                 synthetic_defects=0.8, test_subset="dev")
    run = run_all(cfg)
    assert len(pd.read_csv(run / "tables/test_scores.csv")) == 10       # half of the 20 test boards
    assert export_stage(cfg) == run          # no run_name: picks the latest trained run
