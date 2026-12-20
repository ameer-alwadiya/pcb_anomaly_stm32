"""Tables saved as CSV / text: model summary, layer costs, training history, metrics, per-image scores."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd


def model_summary_text(model) -> str:
    lines = []
    model.summary(print_fn=lines.append)
    return "\n".join(lines)


def layer_table(model) -> pd.DataFrame:
    """One row per layer: output shape, parameters, multiply-accumulates and INT8 activation size."""
    rows = []
    for layer in model.layers:
        try:
            shape = tuple(int(d) for d in layer.output.shape[1:])
        except Exception:
            shape = ()
        macs = 0
        if layer.__class__.__name__ == "Conv2D" and len(shape) == 3:
            h, w, c = shape
            kh, kw = layer.kernel_size
            cin = int(layer.input.shape[-1])
            macs = h * w * c * kh * kw * cin
        rows.append({
            "layer": layer.name, "type": layer.__class__.__name__,
            "output_shape": "x".join(map(str, shape)), "params": int(layer.count_params()),
            "kernel": "x".join(map(str, getattr(layer, "kernel_size", ()) or ())),
            "stride": "x".join(map(str, getattr(layer, "strides", ()) or ())),
            "macs": int(macs), "activation_kb_int8": round(float(np.prod(shape)) / 1024, 2) if shape else 0.0})
    return pd.DataFrame(rows)


def write_model_tables(model, run) -> dict:
    (run.tables / "model_summary.txt").write_text(model_summary_text(model))
    df = layer_table(model)
    df.to_csv(run.tables / "model_layers.csv", index=False)
    return {"params": int(model.count_params()), "macs": int(df["macs"].sum()),
            "largest_activation_kb": float(df["activation_kb_int8"].max())}


def write_history(history, cfg, run, train_seconds: float) -> dict:
    h = pd.DataFrame(history.history)
    h.insert(0, "epoch", range(1, len(h) + 1))
    h.to_csv(run.tables / "training_history.csv", index=False)
    best = int(h["val_loss"].idxmin())
    lr_col = next((c for c in ("learning_rate", "lr") if c in h.columns), None)
    info = {"epochs_run": len(h), "max_epochs": cfg.epochs, "best_epoch": best + 1,
            "best_val_loss": float(h["val_loss"].iloc[best]), "train_loss_at_best": float(h["loss"].iloc[best]),
            "final_lr": float(h[lr_col].iloc[-1]) if lr_col else None,
            "train_seconds": round(train_seconds, 1)}
    (run.tables / "train_info.json").write_text(json.dumps(info, indent=2))
    return info


def read_train_info(run) -> dict | None:
    p = run.tables / "train_info.json"
    return json.loads(p.read_text()) if p.exists() else None


def write_test_scores(run, names, y, scores_f, scores_q, threshold) -> pd.DataFrame:
    pred = (scores_q > threshold).astype(int)
    outcome = np.where(y == 1, np.where(pred == 1, "true_positive", "false_negative"),
                       np.where(pred == 1, "false_positive", "true_negative"))
    df = pd.DataFrame({"index": range(len(y)), "image": names or [""] * len(y), "label": np.where(y == 1, "defective", "good"),
                       "score_float": scores_f, "score_int8": scores_q, "threshold": threshold,
                       "predicted": np.where(pred == 1, "defective", "good"), "outcome": outcome})
    df.to_csv(run.tables / "test_scores.csv", index=False)
    return df


def write_metrics(run, aucs_f: dict, aucs_q: dict, op: dict, sweep: pd.DataFrame, quant: dict, mcu: dict) -> pd.DataFrame:
    auroc = pd.DataFrame([{"score_method": m, "auroc_float": aucs_f[m], "auroc_int8": aucs_q[m],
                           "drop": aucs_f[m] - aucs_q[m]} for m in aucs_f])
    auroc.to_csv(run.tables / "auroc_by_method.csv", index=False)
    pd.DataFrame([op]).to_csv(run.tables / "operating_point.csv", index=False)
    sweep.to_csv(run.tables / "threshold_sweep.csv", index=False)
    pd.DataFrame([quant]).to_csv(run.tables / "quantization.csv", index=False)
    pd.DataFrame([{"arena_lower_bound_kb": mcu["arena_est"] / 1024, "peak_op": mcu["peak_op"],
                   "ops": " ".join(mcu["ops"])}]).to_csv(run.tables / "mcu_budget.csv", index=False)
    return auroc
