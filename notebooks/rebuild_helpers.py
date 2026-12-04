"""
Small helpers shared by the rebuild notebooks (notebooks/rebuild_*.ipynb).

They only READ saved results (outputs/runs/<run>/*.csv and *.txt): nothing here trains a model or
uses the GPU, so every notebook runs in seconds on a laptop.

Names used in the notebooks
  25/25            rotation < 25 deg AND translation < 25 mm (Markova's initial-pose metric)
  single frame     one pose per US frame
  multi frame      one pose per kidney from all 11 frames together (a tracked sweep)
  best cell <=10mm share of kidney rows whose top-scoring CT cell is within 10 mm of the truth
  held out         5 kidneys of 4 patients never seen in training (610L 517R 517L 398R 711L)
  training ref     2 training kidneys evaluated the same way (510L 755L)
"""

import csv
from pathlib import Path

import numpy as np
from IPython.display import Markdown, display

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "runs"


def _value(text):
    """CSV text -> bool, float or the text itself."""
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text


def read_csv(path):
    """A CSV file as a list of dicts, numbers converted to float."""
    with open(path, newline="") as handle:
        return [{key: _value(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def show_text(path, start=None, stop=None):
    """Print a text file (optionally only the lines from the first one containing `start`
    up to, not including, the first later one containing `stop`)."""
    lines = Path(path).read_text().splitlines()
    if start is not None:
        first = next(i for i, line in enumerate(lines) if start in line)
        lines = lines[first:]
        if stop is not None:
            end = next((i for i, line in enumerate(lines[1:], 1) if stop in line), len(lines))
            lines = lines[:end]
    print("\n".join(lines))


def table(rows, headers):
    """Show a list of row lists as a Markdown table."""
    text = "| " + " | ".join(headers) + " |\n|" + "---|" * len(headers) + "\n"
    for row in rows:
        text += "| " + " | ".join(str(cell) for cell in row) + " |\n"
    display(Markdown(text))


def frame_summary(rows):
    """
    Single-frame summary of evaluation rows (one row per US frame; frames without kidney are
    skipped): share within 25/25 (a failed pose counts as a miss), median rotation and
    translation, 'best cell within 10 mm' (mean over frames, as scripts/pilot_v2.py logs it) and
    the median accepted-match error.
    """
    kidney = [r for r in rows if r["eligible"] > 0]
    rotation = np.array([r["rotation_deg"] for r in kidney], float)
    translation = np.array([r["displacement_mm"] for r in kidney], float)
    good = np.nan_to_num(rotation, nan=999) < 25
    good &= np.nan_to_num(translation, nan=999) < 25
    return {"frames": len(kidney),
            "within_25_25": good.mean() if len(kidney) else np.nan,
            "rotation_median": np.nanmedian(rotation),
            "translation_median": np.nanmedian(translation),
            "translation_mean": np.nanmean(translation),
            "best_cell_10mm": np.mean([r["raw_best_within_10mm"] for r in kidney]),
            "match_error_median": np.nanmedian([r["accepted_median_mm"] for r in kidney])}


def select(rows, **conditions):
    """Rows whose fields equal all `conditions` (e.g. step=30000.0, group='held out')."""
    return [r for r in rows if all(r.get(key) == value for key, value in conditions.items())]


def loss_curve(axis, log_rows, label, window=1000, x_scale=1):
    """Running median of the training loss (window in updates)."""
    steps = np.array([r["step"] for r in log_rows], float)
    loss = np.array([r["loss"] for r in log_rows], float)
    centres, medians = [], []
    for end in range(window, len(loss) + 1, window // 4):
        centres.append(steps[end - 1] * x_scale)
        medians.append(np.median(loss[end - window:end]))
    axis.plot(centres, medians, label=label)
    axis.set_xlabel("training update")
    axis.set_ylabel(f"loss (running median of {window})")
    axis.grid(alpha=0.3)


def percent(value):
    return "-" if value is None or np.isnan(value) else f"{100 * value:.0f}%"


def degrees(value):
    return "-" if np.isnan(value) else f"{value:.0f}°"


def millimetres(value):
    return "-" if np.isnan(value) else f"{value:.0f} mm"
