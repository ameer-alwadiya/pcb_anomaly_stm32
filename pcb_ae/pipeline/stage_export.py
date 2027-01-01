"""Stage 2: quantise, evaluate INT8, choose the threshold, then write tables, plots, images, insights and the export."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

from ..config import Config
from ..data import Splits, build_splits
from ..deployment import mcu_report, write_export
from ..evaluation import (auroc_by_method, by_orientation, choose_threshold, confusion, evaluate_float,
                          localisation_table, operating_point, pin_cutoff, pin_scores, pin_table, threshold_sweep, worst_patch_on_defect)
from ..quantization import Int8Runner, convert_float, convert_int8
from ..reporting import RunDir, images, insights, report, tables
from ..scoring import fit_error_weights, make_scorer
from ..visualization import plots
from .common import seed_everything


def export_stage(cfg: Config, splits: Splits | None = None, model: keras.Model | None = None,
                 run: RunDir | None = None) -> Path:
    """Returns the run folder. Reuses `run`, else cfg.run_name, else the latest trained run."""
    seed_everything(cfg.seed)
    splits = splits or build_splits(cfg)
    run = run or RunDir.open(cfg)
    run.save_config(cfg)
    if model is None:
        model = keras.models.load_model(run.models / "model.keras")
    y, show = splits.y_test, cfg.show_plots
    model_stats = tables.write_model_tables(model, run)
    layer_df = tables.layer_table(model)

    # ---- TFLite float + full INT8
    tflite_float = convert_float(model)
    tflite_int8 = convert_int8(model, splits, cfg)
    float_kb, int8_kb = len(tflite_float) / 1024, len(tflite_int8) / 1024
    print(f"float32 model: {float_kb:7.1f} KB")
    print(f"int8 model   : {int8_kb:7.1f} KB  ({float_kb / int8_kb:.1f}x smaller)")

    runner = Int8Runner(tflite_int8)

    # ---- error normalisation, fitted on good TRAINING images through the INT8 pipeline.
    # Not on validation: those images set the threshold and must not have shaped the weights.
    norm = None
    if cfg.normalise_errors:
        xq_train, rq_train = runner.run(splits.X_train)
        norm = fit_error_weights(xq_train, rq_train, cfg.patch_size, cfg.norm_floor)
        del xq_train, rq_train
        plots.error_weights(norm.values, run.plots, show)
    weights = norm.values if norm else None
    score = make_scorer(cfg, weights)

    # ---- float reference
    recon_f, scores_f, aucs_f = evaluate_float(model, splits, cfg, weights)

    # ---- INT8 evaluation + threshold from validation
    xq_test, rq_test = runner.run(splits.X_test)
    scores_q = score(xq_test, rq_test)
    aucs_q = auroc_by_method(xq_test, rq_test, y, cfg, weights)
    auc_raw = auroc_by_method(xq_test, rq_test, y, cfg)[cfg.score_method] if norm else None
    auc_f, auc_q = aucs_f[cfg.score_method], aucs_q[cfg.score_method]
    print(f"\nAUROC float: {auc_f:.3f} | INT8: {auc_q:.3f} | drop: {auc_f - auc_q:+.3f}")
    if norm:
        print(f"INT8 AUROC without error normalisation: {auc_raw:.3f} | with: {auc_q:.3f}")

    xq_val, rq_val = runner.run(splits.X_val)
    scores_val = score(xq_val, rq_val)
    threshold = choose_threshold(scores_val, cfg.thresh_percentile)
    c = confusion(scores_q, y, threshold)
    op = operating_point(c)
    print(f"\nThreshold ({cfg.thresh_percentile:g}th pct of {len(scores_val)} val scores): {threshold:.6g}")
    print(f"Defects caught: {c['tp']}/{c['tp'] + c['fn']}  ({op['recall']:.0%}) | "
          f"good flagged as defective: {c['fp']}/{c['fp'] + c['tn']}  ({op['false_positive_rate']:.0%})")
    sweep = threshold_sweep(scores_val, scores_q, y)
    orient = by_orientation(scores_q, y, splits.pins_up_test, threshold)
    if orient is not None:
        orient.to_csv(run.tables / "by_orientation.csv", index=False)
        print("\nBy orientation:\n" + orient.round(3).to_string(index=False))

    local = None
    if splits.masks_test is not None and cfg.score_method == "patchmax":
        hit = worst_patch_on_defect(xq_test, rq_test, splits.masks_test, cfg.patch_size, weights)
        local = localisation_table(scores_q, y, hit, threshold)
        local.to_csv(run.tables / "localisation.csv", index=False)
        print("\nWorst patch on the marked defect:\n" + local.to_string(index=False))

    pin_cut = None
    if cfg.pin_check:
        pin_cut = pin_cutoff(splits.X_train)
        pins = pin_scores(splits.X_test)
        pin_df = pin_table(scores_q > threshold, pins < pin_cut, y)
        pin_df.to_csv(run.tables / "pin_check.csv", index=False)
        pd.DataFrame({"image": splits.test_names, "is_defective": y, "pin_contrast": pins,
                      "flagged": pins < pin_cut}).to_csv(run.tables / "pin_scores.csv", index=False)
        print(f"\nPin check (cut-off {pin_cut:.4f}, good validation boards flagged: "
              f"{int((pin_scores(splits.X_val) < pin_cut).sum())}/{len(splits.X_val)}):\n" + pin_df.to_string(index=False))

    # ---- MCU budgets
    mcu = mcu_report(runner.interp, runner.inp["index"], len(tflite_int8))

    # ---- plots
    plots.score_distributions(scores_f, y, cfg, run.plots, show, tag="float")
    plots.reconstructions(splits, recon_f, run.plots, show, weights)
    plots.int8_histogram(scores_q, y, threshold, cfg, run.plots, show)
    plots.roc_compare(y, scores_f, scores_q, run.plots, show)
    plots.confusion_matrix(op, threshold, run.plots, show)
    plots.threshold_sweep_plot(sweep, run.plots, show)
    plots.float_vs_int8_scatter(y, scores_f, scores_q, run.plots, show)
    plots.method_auroc_bars(aucs_f, aucs_q, run.plots, show)
    plots.layer_cost(layer_df, run.plots, show)

    # ---- tables and per-image results
    quant = {"float_kb": float_kb, "int8_kb": int8_kb, "compression": float_kb / int8_kb,
             "input_scale": runner.s_in, "input_zero_point": int(runner.zp_in),
             "output_scale": runner.s_out, "output_zero_point": int(runner.zp_out)}
    auroc_df = tables.write_metrics(run, aucs_f, aucs_q, op, sweep, quant, mcu)
    scores_df = tables.write_test_scores(run, splits.test_names, y, scores_f, scores_q, threshold)
    image_files = {}
    if cfg.save_images:
        counts, image_files = images.save_test_images(run, cfg, xq_test, rq_test, y, scores_q, threshold, splits.test_names,
                                                      weights)
        print("Saved test images:", counts)

    # ---- insights + report
    fn = scores_df[scores_df.outcome == "false_negative"].nsmallest(3, "score_int8")
    fp = scores_df[scores_df.outcome == "false_positive"].nlargest(3, "score_int8")
    results = {
        "method": cfg.score_method, "img_size": cfg.img_size, "thresh_percentile": cfg.thresh_percentile,
        "auc_f": aucs_f, "auc_q": aucs_q, "auc_raw": auc_raw, "threshold": threshold, "op": op,
        "float_kb": float_kb, "int8_kb": int8_kb, "arena_est": mcu["arena_est"], **model_stats,
        "median_good": float(np.median(scores_q[y == 0])), "median_bad": float(np.median(scores_q[y == 1])),
        "worst_fn": list(zip(fn["image"], fn["score_int8"])), "worst_fp": list(zip(fp["image"], fp["score_int8"])),
        "n_train": len(splits.X_train), "n_val": len(splits.X_val), "n_test": len(splits.X_test),
        "n_defective": int(y.sum()), "localisation": None if local is None else local.to_dict("records"), "orientation": None if orient is None else orient.to_dict("records"), "train_info": tables.read_train_info(run)}
    found = insights.generate(results)
    md = report.write_insights_md(run, cfg, results, found, auroc_df, layer_df)
    html = report.write_report_html(run, cfg, results, found, auroc_df, layer_df, image_files)
    (run.tables / "insights.json").write_text(
        json.dumps([i.__dict__ for i in found], indent=2))

    # ---- STM32 export
    metrics = {"auroc_float": auc_f, "auroc_int8": auc_q, "auroc_int8_without_normalisation": auc_raw,
               "defects_caught": f"{c['tp']}/{c['tp'] + c['fn']}", "false_alarms": f"{c['fp']}/{c['fp'] + c['tn']}"}
    if orient is not None:
        metrics["auroc_int8_by_orientation"] = {r["orientation"]: None if np.isnan(r["auroc_int8"]) else r["auroc_int8"]
                                                for r in orient.to_dict("records")}
    write_export(cfg, run.root, tflite_int8=tflite_int8, tflite_float=tflite_float, runner=runner,
                 threshold=threshold, arena_est=mcu["arena_est"], X_test=splits.X_test, y_test=y,
                 scores_q=scores_q, metrics=metrics, norm=norm, pin_cut=pin_cut)

    zip_path = report.zip_run(run)
    print(f"\nRun folder : {run.root}\nReport     : {html}\nInsights   : {md}\nRun zip    : {zip_path}")
    if show:
        try:
            from IPython.display import HTML, display
            display(HTML(html.read_text()))
        except ImportError:
            pass
    if cfg.download_zip:
        report.maybe_download(zip_path)
    return run.root
