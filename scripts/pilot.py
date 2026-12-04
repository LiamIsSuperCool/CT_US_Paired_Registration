"""
Build step 7: inner-patient pilot. Does the training recipe work on kidneys the model has never seen?

Split (fixed before training): the training patients of outer fold 1 (folds 2-5, 32 patients),
minus 4 held-out patients drawn with seed 0 (701 excluded: it was the step-6 development kidney).
Fold 1 itself stays untouched. Train on the other 28 patients: Markova Eq. 3-4 loss over every
in-fan US cell (loss.py), PolyCrop + Gaussian noise + random crops (sampler.py), FP32, AdamW 3e-4,
weight decay 0.01, one frame + one 224^3 crop per step, 30,000 steps, seed 0 (optimiser, steps and
batch are not in the paper). Nothing is tuned on the held-out patients.

Evaluation at 5k, 10k, 20k and 30k steps, whole CT, frozen match rule and RANSAC, on all 11 frames
of every held-out kidney and of 2 training kidneys as a reference:
    the paper's initial-pose metrics (Markova Tables 1-2): rotation and translation error
    mean +- std (median), < 25 deg & < 25 mm, > 50 deg or > 50 mm; single frame (each frame with
    a kidney) and multi frame (all 11 frames in one RANSAC, one pose per kidney)
    secondary: 10 deg / 10 mm and 15 deg / 20 mm on the initial pose (stricter than the paper,
    whose 10/10 and 15/20 rows are after a local refinement we do not have)
    match diagnostics: kidney rows accepted, their match error, far rows accepted, false accepts
    on frames without kidney
No pass bar: this is a pilot. The perfect-match oracle on the same frames is the upper limit.

Run from the project root (about 4 h):
    .venv/bin/python -W ignore scripts/pilot.py --run-name pilot_fold1_paper
Continue a finished run (same split and sampler stream; steps after the checkpoint's step, evaluated
every 10k; checkpoints without optimiser state restart AdamW fresh at the same learning rate):
    .venv/bin/python -W ignore scripts/pilot.py --run-name pilot_fold1_paper_60k \
        --resume outputs/runs/pilot_fold1_paper/model_30k.pt --steps 60000
Output: outputs/runs/<run-name>/{split.txt, oracle.csv, log.csv, eval.csv, sweep.csv, summary.txt,
        model_<step>.pt}
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import overfit_one_kidney as o
from ctus.markova import geometry as g
from ctus.markova import networks as n
from ctus.markova import pose as p
from ctus.markova import sampler as s
from train import training_step

OUTER_TEST_FOLD = 1
HELD_OUT_PATIENTS = 4
STEPS = 30000
EVALUATE_AT = (5000, 10000, 20000, 30000)
SEED = 0


def split():
    folds = g.read_folds()
    kidneys = [k for fold, ks in folds.items() if fold != OUTER_TEST_FOLD for k in ks]
    patients = sorted({k[:3] for k in kidneys} - {o.KIDNEY[:3]})
    held = sorted(str(p) for p in np.random.default_rng(SEED).choice(patients, HELD_OUT_PATIENTS, replace=False))
    held_out = [k for k in kidneys if k[:3] in held]
    training = [k for k in kidneys if k[:3] not in held]
    reference = sorted(str(k) for k in np.random.default_rng(SEED + 1).choice(training, 2, replace=False))
    return training, held_out, reference


def summarise(rows, label):
    """One line per group of frames: paper metrics (single frame) and match quality."""
    kidney = [r for r in rows if r["eligible"] > 0]
    empty = [r for r in rows if r["eligible"] == 0]
    pose10 = sum(r["rotation_deg"] <= 10 and r["displacement_mm"] <= 10 for r in kidney)
    pose15 = sum(r["rotation_deg"] <= 15 and r["displacement_mm"] <= 20 for r in kidney)
    accepted = sum(r["accepted_eligible"] for r in kidney) / max(sum(r["eligible"] for r in kidney), 1)
    far = sum(r["accepted_ineligible_in_fan"] for r in kidney) / max(sum(r["far_rows"] for r in kidney), 1)
    error = np.nanmedian([r["accepted_median_mm"] for r in kidney]) if kidney else np.nan
    line = (f"  {label:22} single frame: "
            f"{p.paper_metrics_line([r['rotation_deg'] for r in kidney], [r['displacement_mm'] for r in kidney])}\n"
            f"  {'':22} secondary 10/10 {pose10}/{len(kidney)}, 15/20 {pose15}/{len(kidney)} | kidney rows "
            f"accepted {accepted:.0%} | accepted error median {error:.1f} mm | far rows accepted {far:.1%}, their "
            f"error median {np.nanmedian([r['far_accepted_median_mm'] for r in kidney]) if kidney else np.nan:.1f} mm")
    if empty:
        false = [r["accepted_ineligible_in_fan"] for r in empty]
        line += f" | empty frames {len(empty)}: accepted rows median {np.median(false):.0f}, max {max(false)}"
    return line


def sweep_line(sweeps, label):
    """Multi frame (one pose per kidney): paper metrics plus the secondary 10/10 and 15/20 counts."""
    return (f"  {label:22} multi frame:  "
            f"{p.paper_metrics_line([r['rotation_deg'] for r in sweeps], [r['displacement_mm'] for r in sweeps])} | "
            f"10/10 {sum(r['pose_10_10'] for r in sweeps)}/{len(sweeps)}, 15/20 {sum(r['pose_15_20'] for r in sweeps)}/{len(sweeps)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default="pilot_fold1_paper")
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from")
    parser.add_argument("--steps", type=int, default=STEPS)
    arguments = parser.parse_args()
    output = g.PROJECT_ROOT / "outputs" / "runs" / arguments.run_name
    output.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)
        (output / "summary.txt").write_text("\n".join(lines) + "\n")

    training, held_out, reference = split()
    (output / "split.txt").write_text(f"training ({len(training)}): {' '.join(training)}\n"
                                      f"held out ({len(held_out)}): {' '.join(held_out)}\n"
                                      f"training reference ({len(reference)}): {' '.join(reference)}\n")
    say(f"Step 7, inner-patient pilot (outer test fold {OUTER_TEST_FOLD} untouched)")
    say(f"  training: {len(training)} kidneys, {len({k[:3] for k in training})} patients")
    say(f"  held out: {' '.join(held_out)}  |  training reference: {' '.join(reference)}")

    # Oracle on the evaluation kidneys: the best pose possible with perfect 10 mm cell matches
    oracle_rows = []
    for name in held_out + reference:
        for r in o.oracle(o.Kidney(name)):
            oracle_rows.append({"kidney": name, "held_out": name in held_out, **r})
    o.write_csv(output / "oracle.csv", oracle_rows)
    usable = [r for r in oracle_rows if r["held_out"] and r["eligible"] >= 3]
    say(f"  oracle, held-out kidney frames: {sum(r['pass'] for r in usable)}/{len(usable)} within 10 deg / 10 mm")
    say("")

    n.deterministic()
    torch.manual_seed(SEED)
    model = n.DescriptorModel().cuda()
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    first_step, evaluate_at = 1, EVALUATE_AT
    if arguments.resume is not None:
        checkpoint = torch.load(arguments.resume)
        assert sorted(checkpoint["training_kidneys"]) == sorted(training), "checkpoint is from another split"
        model.load_state_dict(checkpoint["model"])
        if "optimiser" in checkpoint:
            optimiser.load_state_dict(checkpoint["optimiser"])
        first_step = checkpoint["step"] + 1
        evaluate_at = tuple(range(checkpoint["step"] + 10000, arguments.steps + 1, 10000))
        say(f"Resumed from {arguments.resume} (step {checkpoint['step']}, optimiser state "
            f"{'restored' if 'optimiser' in checkpoint else 'not saved: AdamW restarted'}); "
            f"training to {arguments.steps}, evaluation at {evaluate_at}")
        say("")
    sampler = s.TrainingSampler(training, SEED)
    log, evaluations, sweep_rows, skipped, start = [], [], [], 0, time.time()
    for step in range(first_step, arguments.steps + 1):
        example = sampler(step)
        loss = training_step(model, optimiser, example)
        if loss is None:
            skipped += 1
        else:
            log.append(o.log_row(step, loss.item(), model, example))
            optimiser.step()
        if step % 1000 == 0:
            recent = np.median([r["loss"] for r in log[-1000:]])
            print(f"  step {step} loss median (last 1000) {recent:.3f} alpha {model.alpha.item():.3f} "
                  f"{time.time() - start:.0f} s", flush=True)
        if step in evaluate_at:
            # The largest whole CT (398) needs 9.3 GB of the 12 GB card: release training memory first
            del example, loss
            optimiser.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            o.write_csv(output / "log.csv", log)
            torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "step": step,
                        "training_kidneys": training},
                       output / f"model_{step // 1000}k.pt")
            rows = {"held out": [], "training reference": []}
            sweeps = {"held out": [], "training reference": []}
            for name in held_out + reference:
                kidney, matches = o.Kidney(name), []
                group = "held out" if name in held_out else "training reference"
                for r in o.evaluate(model, kidney, step, matches):
                    rows[group].append(r)
                    evaluations.append({"kidney": name, "group": group, **r})
                sweep = o.sweep_pose(kidney, matches)
                sweeps[group].append(sweep)
                sweep_rows.append({"step": step, "kidney": name, "group": group, **sweep})
                del kidney
                torch.cuda.empty_cache()
            o.write_csv(output / "eval.csv", evaluations)
            o.write_csv(output / "sweep.csv", sweep_rows)
            say(f"step {step} ({time.time() - start:.0f} s, {skipped} steps skipped so far)")
            for group, group_rows in rows.items():
                say(summarise(group_rows, group))
                say(sweep_line(sweeps[group], group))
            for row in sweep_rows:
                if row["step"] == step:
                    say(f"    {row['kidney']:6} {row['group']:18} multi frame {row['rotation_deg']:6.1f} deg "
                        f"{row['displacement_mm']:6.1f} mm ({row['ransac_inliers']} inliers of {row['matches']} matches)")
    say("")
    say(f"Done. Skipped steps (no supervised rows): {skipped}; distractor fallbacks {sampler.fallbacks}")


if __name__ == "__main__":
    main()
