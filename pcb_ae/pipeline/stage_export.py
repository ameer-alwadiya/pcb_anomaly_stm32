"""Stage 2: quantise, evaluate INT8, pick the threshold, report MCU budgets, export."""
from __future__ import annotations

from pathlib import Path

from sklearn.metrics import roc_auc_score
from tensorflow import keras

from ..config import Config
from ..data import Splits, build_splits
from ..deployment import mcu_report, write_export
from ..evaluation import choose_threshold, confusion, evaluate_float
from ..quantization import Int8Runner, convert_float, convert_int8
from ..scoring import make_scorer
from ..visualization import plots
from .common import output_dir, seed_everything


def export_stage(cfg: Config, splits: Splits | None = None, model: keras.Model | None = None) -> Path:
    """Quantise to INT8, evaluate the INT8 pipeline, pick the threshold, report MCU budgets, export."""
    seed_everything(cfg.seed)
    out = output_dir(cfg)
    splits = splits or build_splits(cfg)
    if model is None:
        model = keras.models.load_model(out / "model.keras")
    score = make_scorer(cfg)

    # float reference
    recon, scores_f, _ = evaluate_float(model, splits, cfg)
    auc_f = float(roc_auc_score(splits.y_test, scores_f))

    # TFLite float + full INT8
    tflite_float = convert_float(model)
    tflite_int8 = convert_int8(model, splits, cfg)
    print(f"float32 model: {len(tflite_float) / 1024:7.1f} KB")
    print(f"int8 model   : {len(tflite_int8) / 1024:7.1f} KB  ({len(tflite_float) / len(tflite_int8):.1f}x smaller)")

    # INT8 evaluation + threshold from validation
    runner = Int8Runner(tflite_int8)
    xq_test, rq_test = runner.run(splits.X_test)
    scores_q = score(xq_test, rq_test)
    auc_q = float(roc_auc_score(splits.y_test, scores_q))
    print(f"\nAUROC float: {auc_f:.3f} | INT8: {auc_q:.3f} | drop: {auc_f - auc_q:+.3f}")

    xq_val, rq_val = runner.run(splits.X_val)
    scores_val = score(xq_val, rq_val)
    threshold = choose_threshold(scores_val, cfg.thresh_percentile)
    c = confusion(scores_q, splits.y_test, threshold)
    print(f"\nThreshold ({cfg.thresh_percentile:g}th pct of {len(scores_val)} val scores): {threshold:.6g}")
    print(f"Defects caught: {c['tp']}/{c['tp'] + c['fn']}  ({c['tp'] / max(1, c['tp'] + c['fn']):.0%}) | "
          f"good flagged as defective: {c['fp']}/{c['fp'] + c['tn']}  ({c['fp'] / max(1, c['fp'] + c['tn']):.0%})")
    plots.int8_histogram(scores_q, splits.y_test, threshold, cfg, out, cfg.show_plots)

    # MCU budgets
    report = mcu_report(runner.interp, runner.inp["index"], len(tflite_int8))

    # export
    metrics = {"auroc_float": auc_f, "auroc_int8": auc_q,
               "defects_caught": f"{c['tp']}/{c['tp'] + c['fn']}", "false_alarms": f"{c['fp']}/{c['fp'] + c['tn']}"}
    zip_path = write_export(cfg, out, tflite_int8=tflite_int8, tflite_float=tflite_float, runner=runner,
                            threshold=threshold, arena_est=report["arena_est"], X_test=splits.X_test,
                            y_test=splits.y_test, scores_q=scores_q, metrics=metrics)
    print("\nExport zip:", zip_path)

    if cfg.download_zip:
        try:
            from google.colab import files
            files.download(str(zip_path))
        except ImportError:
            print("Not running in Colab; skipping browser download.")
    return zip_path
