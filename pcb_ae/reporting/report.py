"""Human-readable outputs: insights.md, a self-contained report.html, and a zip of the whole run."""
from __future__ import annotations

import base64
import html
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from .insights import Insight

LABEL = {"good": "OK", "info": "Info", "warn": "Warning", "bad": "Problem"}
FIGURES = [("samples", "Dataset samples"), ("training_curve", "Training curve"),
           ("scores_float", "Score distributions and ROC (float)"), ("roc_float_vs_int8", "ROC: float vs INT8"),
           ("scores_int8", "INT8 score distributions with threshold"), ("confusion_matrix", "Confusion matrix"),
           ("threshold_sweep", "Threshold trade-off"), ("float_vs_int8_scores", "Float vs INT8 scores"),
           ("auroc_by_method", "AUROC by score method"), ("layer_cost", "Parameters and compute per layer"),
           ("error_weights", "Error normalisation weights"), ("reconstructions", "Reconstructions and error maps")]


def key_table(r: dict) -> pd.DataFrame:
    m = r["method"]
    return pd.DataFrame([
        ["AUROC (" + m + " score)", f"{r['auc_f'][m]:.3f}", f"{r['auc_q'][m]:.3f}"],
        ["Model size (KB)", f"{r['float_kb']:.1f}", f"{r['int8_kb']:.1f}"],
        ["Defects caught at threshold", "", f"{r['op']['recall']:.1%}  ({r['op']['tp']}/{r['op']['tp'] + r['op']['fn']})"],
        ["Good boards flagged", "", f"{r['op']['false_positive_rate']:.1%}  ({r['op']['fp']}/{r['op']['fp'] + r['op']['tn']})"],
        ["Precision / F1", "", f"{r['op']['precision']:.3f} / {r['op']['f1']:.3f}"],
        ["Threshold", "", f"{r['threshold']:.6g}"],
        ["Parameters / MACs", "", f"{r['params']:,} / {r['macs'] / 1e6:.1f} M"],
        ["Tensor arena lower bound (KB)", "", f"{r['arena_est'] / 1024:.1f}"]], columns=["", "float", "INT8"])


def _config_table(cfg) -> pd.DataFrame:
    keys = ("pcb_name", "img_size", "latent_ch", "epochs", "batch_size", "learning_rate", "align_boards", "synthetic_defects", "test_subset", "score_method",
            "normalise_errors", "norm_floor",
            "thresh_percentile", "n_calib", "seed")
    return pd.DataFrame([(k, getattr(cfg, k)) for k in keys], columns=["setting", "value"])


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def write_insights_md(run, cfg, r, insights: list[Insight], auroc_df, layer_df) -> Path:
    md = [f"# PCB anomaly detection run: {cfg.pcb_name}", "",
          f"Run folder: `{run.root.name}`  |  generated {datetime.now():%Y-%m-%d %H:%M}", "",
          "## Key results", "", _md_table(key_table(r)), "", "## Insights", ""]
    md += [f"- **[{LABEL[i.level]}] {i.title}.** {i.text}" for i in insights]
    md += ["", "## AUROC by score method", "", _md_table(auroc_df.round(4)), "",
           "## Settings", "", _md_table(_config_table(cfg)), "",
           "## Model layers", "", _md_table(layer_df[["layer", "type", "output_shape", "params", "macs"]]), "",
           "## Figures", ""]
    for stem, title in FIGURES:
        if (run.plots / f"{stem}.png").exists():
            md += [f"### {title}", f"![{title}](plots/{stem}.png)", ""]
    md += ["## Files", "",
           "- `plots/` all figures (PNG)", "- `tables/` CSV tables: model layers, training history, AUROC, threshold sweep, per-image scores",
           "- `images/<outcome>/` input | reconstruction | error | overlay for every test image",
           "- `models/model.keras` trained model", "- `stm32_export/` files for the STM32 project (+ `stm32_export.zip`)",
           "- `config.json` exact settings of this run", "- `report.html` the same report with figures embedded", ""]
    p = run.root / "insights.md"
    p.write_text("\n".join(md))
    return p


def _b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def write_report_html(run, cfg, r, insights: list[Insight], auroc_df, layer_df, image_files: dict) -> Path:
    tbl = lambda df: df.to_html(index=False, border=0, classes="t", escape=True)
    parts = [f"<h1>PCB anomaly detection run: {html.escape(cfg.pcb_name)}</h1>",
             f"<p class='muted'>Run folder <code>{html.escape(run.root.name)}</code> &middot; generated {datetime.now():%Y-%m-%d %H:%M}</p>",
             "<h2>Key results</h2>", tbl(key_table(r)), "<h2>Insights</h2><ul>"]
    parts += [f"<li class='{i.level}'><b>{LABEL[i.level]}: {html.escape(i.title)}.</b> {html.escape(i.text)}</li>" for i in insights]
    parts += ["</ul>", "<h2>AUROC by score method</h2>", tbl(auroc_df.round(4)), "<h2>Settings</h2>", tbl(_config_table(cfg)),
              "<h2>Model layers</h2>", tbl(layer_df[["layer", "type", "output_shape", "params", "macs"]]), "<h2>Figures</h2>"]
    for stem, title in FIGURES:
        f = run.plots / f"{stem}.png"
        if f.exists():
            parts.append(f"<h3>{title}</h3><img src='{_b64(f)}' alt='{title}'>")
    for oc, label in (("false_negative", "Missed defects (hardest first)"), ("false_positive", "False alarms (hardest first)")):
        files = image_files.get(oc, [])[:3]
        if files:
            parts.append(f"<h3>{label}</h3>" + "".join(f"<img src='{_b64(f)}' alt='{f.name}'>" for f in files))
    css = ("body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;line-height:1.5;"
           "color:#1a1a1a;background:#fff}img{max-width:100%;height:auto;display:block;margin:.5rem 0}"
           ".muted{color:#666}table.t{border-collapse:collapse;margin:.5rem 0}.t th,.t td{padding:.25rem .8rem;"
           "border-bottom:1px solid #ddd;text-align:left}li.warn{color:#8a5a00}li.bad{color:#b00020}li.good{color:#1b6e2d}"
           "@media(prefers-color-scheme:dark){body{color:#e6e6e6;background:#161616}.muted{color:#999}"
           ".t th,.t td{border-color:#333}li.warn{color:#e0a64a}li.bad{color:#ff6b7a}li.good{color:#6fd08a}}")
    p = run.root / "report.html"
    p.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>PCB run {html.escape(run.root.name)}</title>"
                 f"<style>{css}</style></head><body>{''.join(parts)}</body></html>")
    return p


def zip_run(run) -> Path:
    return Path(shutil.make_archive(str(run.root), "zip", run.root.parent, run.root.name))


def maybe_download(zip_path: Path) -> None:
    try:
        from google.colab import files
        files.download(str(zip_path))
    except ImportError:
        print("Not running in Colab; skipping browser download.")
