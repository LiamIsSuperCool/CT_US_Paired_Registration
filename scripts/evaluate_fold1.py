"""
Fold 1 test: the outer test fold, evaluated ONCE.

The pilots (scripts/pilot.py, pilot_v2.py) trained on 28 patients of folds 2-5 and were judged on 5
held-out kidneys of those folds. Fold 1 (12 kidneys of 7 patients) was never used for training,
for choosing a recipe or for looking at results. This script evaluates two finished checkpoints
on it, once:
    pilot v2   outputs/runs/pilot_fold1_v2/model_30k.pt        (local network, 85 mm view)
    wide       outputs/runs/pilot_fold1_v2_wide/model_20k.pt   (wide network, 215 mm view)

Same evaluation as scripts/pilot_v2.py, nothing tuned: all 11 frames of every kidney, frozen match
rule, RANSAC, whole CT and side prior, single frame and multi frame, the paper's metrics, rotation
modulo flip, best cell within 10 mm. Next to it the constant-orientation baseline of the same
kidneys (scripts/constant_baseline.py: same-side mean rotation of the other patients).

To keep "evaluated once" honest the script refuses to run when its output already exists.

Run from the project root (GPU, a few minutes; at most 80% of the GPU memory):
    .venv/bin/python -W ignore scripts/evaluate_fold1.py
Rehearsal (checks that the script runs, WITHOUT touching fold 1: it uses the pilot's 5 held-out
kidneys, whose results are already known, and writes to outputs/runs/fold1_test_rehearsal):
    .venv/bin/python -W ignore scripts/evaluate_fold1.py --rehearsal
Output: outputs/runs/fold1_test/{summary.txt, eval.csv, sweep.csv}

A later model (added 2026-12-03 for scripts/pilot_v3_varied.py) gets its OWN one-time test, in its
own folder, so the results above are never overwritten and the "once" rule holds per model:
    .venv/bin/python -W ignore scripts/evaluate_fold1.py --model "pilot v3 varied 20k" \
        --checkpoint outputs/runs/pilot_fold1_v3_varied/model_20000.pt --output-name fold1_test_v3_varied
(add --rehearsal to try it on the pilot's held-out kidneys first; that writes to <output-name>_rehearsal)
The script refuses when that folder already holds a test, and refuses the name fold1_test.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import constant_baseline
import overfit_one_kidney as o
import pilot
import pilot_v2
from ctus.markova import geometry as g
from ctus.markova import networks as n

CHECKPOINTS = {"pilot v2 30k": g.PROJECT_ROOT / "outputs" / "runs" / "pilot_fold1_v2" / "model_30k.pt",
               "wide 20k": g.PROJECT_ROOT / "outputs" / "runs" / "pilot_fold1_v2_wide" / "model_20k.pt"}
OUTPUT = g.PROJECT_ROOT / "outputs" / "runs" / "fold1_test"


def load_model(path):
    checkpoint = torch.load(path)
    wide = checkpoint.get("network", "local") == "wide"
    model = (n.WideDescriptorModel() if wide else n.DescriptorModel()).cuda()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def main():
    global OUTPUT, CHECKPOINTS
    parser = argparse.ArgumentParser(description="Fold 1 test, once per model (see the text at the top of the file)")
    parser.add_argument("--rehearsal", action="store_true", help="use the pilot's held-out kidneys, not fold 1")
    parser.add_argument("--model", help="label of a later model (needs --checkpoint and --output-name)")
    parser.add_argument("--checkpoint", type=Path, help="checkpoint of that model")
    parser.add_argument("--output-name", help="its own folder under outputs/runs (not fold1_test)")
    arguments = parser.parse_args()
    rehearsal = arguments.rehearsal
    later_model = [arguments.model, arguments.checkpoint, arguments.output_name]
    if any(later_model):                 # a later model: its own checkpoint and its own output folder
        if not all(later_model):
            sys.exit("--model, --checkpoint and --output-name go together")
        if arguments.output_name in ("fold1_test", "fold1_test_rehearsal"):
            sys.exit("fold1_test holds the first test (pilot v2 and wide); choose another --output-name")
        CHECKPOINTS = {arguments.model: arguments.checkpoint.resolve()}
        OUTPUT = OUTPUT.with_name(arguments.output_name)
    if rehearsal:
        OUTPUT = OUTPUT.with_name(OUTPUT.name + "_rehearsal")
    if (OUTPUT / "summary.txt").exists() and not rehearsal:
        sys.exit(f"{OUTPUT} already holds the fold 1 test; it is evaluated once and not repeated")
    for path in CHECKPOINTS.values():
        if not path.exists():
            sys.exit(f"missing checkpoint {path}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(pilot_v2.GPU_MEMORY_SHARE)
    n.deterministic()
    lines = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)
        (OUTPUT / "summary.txt").write_text("\n".join(lines) + "\n")

    training, held_out, _ = pilot.split()
    kidneys = held_out if rehearsal else g.read_folds()[pilot.OUTER_TEST_FOLD]
    assert not {k[:3] for k in kidneys} & {k[:3] for k in training}, "a fold 1 patient is in the training set"

    # constant-orientation baseline of the same kidneys (the mean never contains the kidney's own patient)
    rotations = {kidney: constant_baseline.frame_rotation(kidney) for kidney in g.all_kidneys()}
    baseline = {kidney: error for kidney, (error, _) in constant_baseline.baseline_errors(rotations).items()}
    fold_baseline = np.array([baseline[k] for k in kidneys])

    if rehearsal:
        say("REHEARSAL on the pilot's held-out kidneys (not fold 1); the lines below say 'fold 1' only as a label")
    say(f"Fold 1 test (outer test fold, evaluated once): {len(kidneys)} kidneys of "
        f"{len({k[:3] for k in kidneys})} patients, none seen in training")
    say(f"  kidneys: {' '.join(kidneys)}")
    say(f"  constant-orientation baseline on these kidneys: rotation median {np.median(fold_baseline):.1f} deg, "
        f"within 25 deg {np.mean(fold_baseline < 25):.0%} ({int(np.sum(fold_baseline < 25))}/{len(kidneys)})")
    say("")

    evaluations, sweep_rows = [], []
    for model_name, path in CHECKPOINTS.items():
        model, checkpoint = load_model(path)
        assert sorted(checkpoint["training_kidneys"]) == sorted(training), "checkpoint is from another split"
        say(f"{model_name}: {path.relative_to(g.PROJECT_ROOT)} (update {checkpoint['step']})")
        for with_side_prior in (False, True):
            label = "side prior" if with_side_prior else "whole CT"
            rows, sweeps = [], []
            for name in kidneys:
                kidney_rows, sweep = pilot_v2.evaluate_kidney(model, name, checkpoint["step"], with_side_prior)
                rows += kidney_rows
                sweeps.append({"kidney": name, **sweep})
                evaluations += [{"model": model_name, "candidates": label, "kidney": name, **r} for r in kidney_rows]
                sweep_rows.append({"model": model_name, "candidates": label, "kidney": name,
                                   "baseline_rotation_deg": round(baseline[name], 2), **sweep})
            say(f" candidates: {label}")
            say(pilot.summarise(rows, "fold 1"))
            say(pilot.sweep_line(sweeps, "fold 1"))
            say(pilot_v2.extra_line(rows, sweeps))
            better = sum(r["rotation_deg"] < baseline[r["kidney"]] for r in sweeps)      # NaN (no pose) is not better
            say(f"  {'':22} multi frame rotation below the kidney's constant baseline: {better}/{len(sweeps)} kidneys")
            for r in sweeps:
                say(f"    {r['kidney']:6} multi frame {r['rotation_deg']:6.1f} deg {r['displacement_mm']:6.1f} mm "
                    f"({r['ransac_inliers']} inliers of {r['matches']} matches) | constant baseline "
                    f"{baseline[r['kidney']]:6.1f} deg")
        say("")
        del model
        torch.cuda.empty_cache()
    o.write_csv(OUTPUT / "eval.csv", evaluations)
    o.write_csv(OUTPUT / "sweep.csv", sweep_rows)
    say("Done. Rehearsal only; fold 1 was not touched." if rehearsal else "Done. This was the one evaluation of fold 1.")


if __name__ == "__main__":
    main()
