"""
Inner-patient pilot, recipe v2: the pilot of scripts/pilot.py with three changes to the training.

Why (review of 2026-11-30, outputs/pilot_fold1_paper.log):
  - the matches were vague even on TRAINING kidneys (best cell within 10 mm for ~5% of kidney rows)
  - the US image's left-right direction is arbitrary in TRUSTED (lateral axis head-ward in 36
    kidneys, foot-ward in 23), and the kidney looks almost the same both ways
  - one frame per update with a constant learning rate was noisy (30k -> 60k got worse)

What changes (everything else is pilot.py: same split, same evaluation kidneys, same match rule,
same RANSAC, same network, AdamW 3e-4, weight decay 0.01, FP32, seed 0):
  1. Sharper soft target: beta = 2 per 10 mm cell, no weight beyond 2 cells (20 mm).
     The true cell then holds ~35% of the weight and the cells within 10 mm ~63% (before: 2.4% and
     ~13%, half the weight further than 27 mm). Neighbours keep weight because the ground truth is
     only good to ~5 mm and a 10 mm cell adds up to 8.7 mm; nothing beyond 20 mm is rewarded
     because RANSAC counts a match as right only within 10 mm.
  2. Left-right flip of the US frame in half of the training examples (sampler.FLIP_ABOUT_BEAM:
     exactly a 180 degree turn of the frame about its beam axis; targets move with it).
  3. Four frames per update and a learning-rate schedule: linear warm-up over 500 updates, then a
     cosine from 3e-4 down to 1.5e-5. The four frames are run one after the other and their
     gradients added (the networks have no batch statistics, so this is the same as a batch of 4
     and needs no more memory than one frame).
Speed (no change to the method): the sampler runs in 8 background workers, and the two encoders
run in mixed precision (float16 on the GPU) during training; descriptors are converted to float32
before the matching, so the dual softmax and the loss are float32 as before, and all evaluation is
float32. Measured: 0.32 s -> 0.11 s of GPU time per frame, first losses equal to 4 digits.
--full-precision switches this off. The process may use at most 80% of the GPU memory.

Evaluation at 5k, 10k, 20k, 30k updates, on the 5 held-out kidneys and 2 training kidneys:
  - everything pilot.py reports (paper metrics, single frame and multi frame)
  - the same again with the side prior of scripts/side_prior_eval.py (CT cells on the scanned
    kidney's side of the body only)
  - rotation error "modulo flip": the smaller of the error against the true pose and against the
    true pose turned 180 degrees about the beam axis (the same plane, seen from the other side).
    If raw is bad and modulo flip is good, the model finds the plane but not the probe direction.
  - "best cell within 10 mm": share of kidney rows whose highest-scoring whole-CT cell is within
    10 mm of the truth (no sink, no RANSAC): how sharp the matching is.

Success criteria (fixed before the run):
  - training kidneys: best cell within 10 mm above 40% (was ~5%)
  - held-out kidneys: rotation error clearly below the constant-orientation baseline
    (median 43 deg for right kidneys, 69 deg for left kidneys)

Note: the loss values are not comparable with the earlier runs (a sharper target has a lower floor).

--network wide (added after the 10k results of pilot_fold1_v2: sharp target and flip did not help
held-out kidneys, and the model still confused the two kidneys): the same recipe with
networks.WideDescriptorModel. One CT descriptor then sees 215 mm instead of 85 mm, the US descriptors
the whole frame. To keep "crop = whole CT" exact it trains on 288^3 crops with origins on multiples
of 16 voxels and drops 11 cells at crop faces inside the CT (see networks.py). A distractor crop
must leave at least 16 in-fan US cells outside the crop, so the sink is still trained. The default,
--network local, is the run described above, unchanged.
    nohup .venv/bin/python -W ignore scripts/pilot_v2.py --network wide --run-name pilot_fold1_v2_wide > outputs/pilot_fold1_v2_wide.log 2>&1 &
(In the per-frame CSV the "rank ... crop" and "outside 224 window" columns still refer to a 224^3
window; they are diagnostics only.)

Run from the project root (about 4.5 h on the 12 GB card):
    nohup .venv/bin/python -W ignore scripts/pilot_v2.py --run-name pilot_fold1_v2 > outputs/pilot_fold1_v2.log 2>&1 &
Quick check that it trains (no evaluation):
    .venv/bin/python -W ignore scripts/pilot_v2.py --run-name pilot_v2_sanity --steps 200 --no-evaluation
Continue an interrupted run from its last checkpoint:
    ... scripts/pilot_v2.py --run-name pilot_fold1_v2 --resume outputs/runs/pilot_fold1_v2/model_10k.pt
Output: outputs/runs/<run-name>/{split.txt, recipe.txt, log.csv, eval.csv, sweep.csv, summary.txt,
        model_<step>.pt}
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import overfit_one_kidney as o
import pilot
import side_prior_eval as side_prior     # on import it wraps matching.log_probabilities; no effect until cells are set
from ctus.markova import geometry as g
from ctus.markova import loss as L
from ctus.markova import networks as n
from ctus.markova import pose as p
from ctus.markova import sampler as s

# The recipe
BETA_PER_CELL = 2.0
CUTOFF_CELLS = 2
FLIP_SHARE = 0.5
FRAMES_PER_UPDATE = 4
LEARNING_RATE, FINAL_LEARNING_RATE, WARM_UP = 3e-4, 1.5e-5, 500
WEIGHT_DECAY = 0.01
STEPS = 30000
EVALUATE_AT = (5000, 10000, 20000, 30000)
SEED = 0
DATA_WORKERS = 8                     # the sampler needs ~0.3 s of CPU per frame; 8 workers keep the GPU busy
GPU_MEMORY_SHARE = 0.8               # hard cap for this process, the rest of the card stays free


def learning_rate(step, steps):
    """Linear warm-up over WARM_UP updates, then a cosine from LEARNING_RATE to FINAL_LEARNING_RATE."""
    if step <= WARM_UP:
        return LEARNING_RATE * step / WARM_UP
    progress = (step - WARM_UP) / max(steps - WARM_UP, 1)
    return FINAL_LEARNING_RATE + (LEARNING_RATE - FINAL_LEARNING_RATE) * (1 + math.cos(math.pi * progress)) / 2


class Updates(Dataset):
    """Update number -> its FRAMES_PER_UPDATE training examples. Example k of update u is sampler
    draw (u - 1) * FRAMES_PER_UPDATE + k, so a run replays exactly whatever the number of workers."""

    def __init__(self, sampler, first_step, last_step):
        self.sampler, self.first_step, self.count = sampler, first_step, last_step - first_step + 1

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        step = self.first_step + index
        examples = [self.sampler((step - 1) * FRAMES_PER_UPDATE + k) for k in range(FRAMES_PER_UPDATE)]
        for example in examples:         # tensors travel from the workers in shared memory (45 MB per crop)
            example["us"], example["ct"] = torch.from_numpy(example["us"]), torch.from_numpy(example["ct"])
        return examples


def update(model, optimiser, scaler, examples):
    """One update: the mean Eq. 3 loss of the examples that have a target (gradients added up).
    The encoders run in mixed precision when `scaler` is enabled; matching and loss are float32.
    Returns the mean loss, or None when no example had a supervised row (no optimiser step)."""
    optimiser.zero_grad()
    losses = []
    supervised = [e for e in examples if e["matched"].any() or e["sink"].any()]
    for example in supervised:
        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            us = model.us(example["us"][None, None].cuda())[0].flatten(1).T
            ct = s.crop_descriptors(model.ct(example["ct"][None, None].cuda())[0], example)
        loss = L.matching_loss(us.float(), ct.float(), model.alpha, example["in_fan"], example["weights"],
                               example["matched"], example["sink"])
        scaler.scale(loss / len(supervised)).backward()
        losses.append(loss.item())
    if not losses:
        return None
    scaler.unscale_(optimiser)           # true gradients again (also for the logged gradient norms)
    scaler.step(optimiser)
    scaler.update()
    return float(np.mean(losses))


# ----------------------------------------------------------------------------------------
# Evaluation: pilot.py's, plus the side prior, plus rotation error modulo the flip
# ----------------------------------------------------------------------------------------

_flip_errors = []                      # filled by the wrapper below, one entry per pose check
_plain_pose_check = o.pose_check


def pose_check_with_flip(result, truth):
    """o.pose_check, also noting the rotation error modulo flip (see the module text). Wrapping
    keeps scripts/overfit_one_kidney.py, which other scripts share, untouched."""
    angle, distance, ok = _plain_pose_check(result, truth)
    if result is None:
        _flip_errors.append(np.nan)
    else:
        estimated = p.as_matrix(result["rotation"], result["translation"])
        turned, _ = p.pose_error(estimated, truth @ s.FLIP_ABOUT_BEAM, np.zeros(3))
        _flip_errors.append(float(min(angle, turned)))
    return angle, distance, ok


o.pose_check = pose_check_with_flip


def evaluate_kidney(model, name, step, with_side_prior):
    """Frame rows and the multi-frame row of one kidney, each with `rotation_mod_flip_deg` added."""
    kidney, matches = o.Kidney(name), []
    if with_side_prior:
        side_prior._allowed_cells, _ = side_prior.own_side_cells(kidney)
    try:
        _flip_errors.clear()
        rows = o.evaluate(model, kidney, step, matches)
        for row, flip_error in zip(rows, list(_flip_errors)):
            row["rotation_mod_flip_deg"] = flip_error
        _flip_errors.clear()
        sweep = o.sweep_pose(kidney, matches)
        sweep["rotation_mod_flip_deg"] = _flip_errors[0]
    finally:
        side_prior._allowed_cells = None
    del kidney
    torch.cuda.empty_cache()
    return rows, sweep


def extra_line(rows, sweeps):
    """The two numbers the success criteria are about, for one group of kidneys."""
    kidney = [r for r in rows if r["eligible"] > 0]
    raw = np.array([r["rotation_deg"] for r in kidney], float)
    flip = np.array([r["rotation_mod_flip_deg"] for r in kidney], float)
    shift = np.array([r["displacement_mm"] for r in kidney], float)
    good = np.mean((flip < 25) & (shift < 25)) if len(kidney) else np.nan          # NaN (no pose) counts as bad
    sharp = np.mean([r["raw_best_within_10mm"] for r in kidney]) if kidney else np.nan
    sweep_raw = ", ".join(f"{r['rotation_deg']:.0f}" for r in sweeps)
    sweep_flip = ", ".join(f"{r['rotation_mod_flip_deg']:.0f}" for r in sweeps)
    return (f"  {'':22} rotation median: raw {np.nanmedian(raw):.1f} deg, modulo flip {np.nanmedian(flip):.1f} deg | "
            f"<25&<25 modulo flip {good:.0%} | best cell within 10 mm {sharp:.0%} of kidney rows\n"
            f"  {'':22} multi frame rotation per kidney: raw [{sweep_raw}] deg, modulo flip [{sweep_flip}] deg")


def earlier_rows(path, resumed):
    """Rows of a CSV written before a resume (empty for a new run)."""
    if resumed is None or not path.exists():
        return []
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default="pilot_fold1_v2")
    parser.add_argument("--steps", type=int, default=STEPS, help="updates (4 frames each)")
    parser.add_argument("--resume", type=Path, help="checkpoint of this run to continue from")
    parser.add_argument("--no-evaluation", action="store_true", help="train only (quick check)")
    parser.add_argument("--full-precision", action="store_true", help="float32 encoders in training (3x slower)")
    parser.add_argument("--network", choices=["local", "wide"], default="local",
                        help="local: networks.DescriptorModel (85 mm view); wide: WideDescriptorModel (215 mm view)")
    arguments = parser.parse_args()
    output = g.PROJECT_ROOT / "outputs" / "runs" / arguments.run_name
    if (output / "summary.txt").exists() and arguments.resume is None:
        sys.exit(f"{output} already holds a run; choose another --run-name or --resume a checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    lines = (output / "summary.txt").read_text().splitlines() if arguments.resume else []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)
        (output / "summary.txt").write_text("\n".join(lines) + "\n")

    training, held_out, reference = pilot.split()
    recipe = (f"target beta {BETA_PER_CELL:g} per cell, cut-off {CUTOFF_CELLS} cells | flip share {FLIP_SHARE:g} | "
              f"{FRAMES_PER_UPDATE} frames per update | lr warm-up {WARM_UP} to {LEARNING_RATE:g}, cosine to "
              f"{FINAL_LEARNING_RATE:g} | AdamW weight decay {WEIGHT_DECAY:g} | {arguments.steps} updates | seed {SEED} | "
              f"encoders {'float32' if arguments.full_precision else 'mixed precision'} in training, matching and loss float32")
    crop_settings = {}
    if arguments.network == "wide":
        crop_settings = {"crop": n.WIDE_CROP, "band_cells": n.WIDE_BAND_CELLS, "origin_step": n.WIDE_ORIGIN_STEP,
                         "distractor_min_sink_rows": n.WIDE_DISTRACTOR_MIN_SINK_ROWS}
        recipe += (f" | wide network (CT view 215 mm, {n.WIDE_CROP}^3 crops, {n.WIDE_BAND_CELLS} cells dropped at "
                   f"inner crop faces, origins on multiples of {n.WIDE_ORIGIN_STEP}, distractor crops need >= "
                   f"{n.WIDE_DISTRACTOR_MIN_SINK_ROWS} sink rows)")
    (output / "split.txt").write_text(f"training ({len(training)}): {' '.join(training)}\n"
                                      f"held out ({len(held_out)}): {' '.join(held_out)}\n"
                                      f"training reference ({len(reference)}): {' '.join(reference)}\n")
    (output / "recipe.txt").write_text(recipe + "\n")

    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_SHARE)
    n.deterministic()
    torch.manual_seed(SEED)
    model = (n.WideDescriptorModel() if arguments.network == "wide" else n.DescriptorModel()).cuda()
    scaler = torch.amp.GradScaler("cuda", enabled=not arguments.full_precision)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    first_step = 1
    if arguments.resume is not None:
        checkpoint = torch.load(arguments.resume)
        assert checkpoint["recipe"] == recipe, "the checkpoint is from another recipe or number of updates"
        model.load_state_dict(checkpoint["model"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        scaler.load_state_dict(checkpoint["scaler"])
        first_step = checkpoint["step"] + 1
        say(f"Resumed from {arguments.resume} (update {checkpoint['step']})")
    else:
        say(f"Pilot v2 (outer test fold {pilot.OUTER_TEST_FOLD} untouched; split and evaluation as scripts/pilot.py)")
        say(f"  recipe: {recipe}")
        say(f"  network: {arguments.network}, {sum(q.numel() for q in model.parameters()):,} parameters")
        say(f"  training: {len(training)} kidneys, {len({k[:3] for k in training})} patients")
        say(f"  held out: {' '.join(held_out)}  |  training reference: {' '.join(reference)}")
        say("  constant-orientation baseline to beat on held-out kidneys: rotation median 43 deg (right), 69 deg (left)")
        say("")

    sampler = s.TrainingSampler(training, SEED, flip_share=FLIP_SHARE, beta=BETA_PER_CELL, cutoff_cells=CUTOFF_CELLS,
                                **crop_settings)
    loader = DataLoader(Updates(sampler, first_step, arguments.steps), batch_size=None, shuffle=False,
                        num_workers=DATA_WORKERS, collate_fn=lambda examples: examples, prefetch_factor=2)
    # a resumed run keeps the rows already written (log, evaluations) and adds to them
    log = [row for row in earlier_rows(output / "log.csv", arguments.resume) if int(row["step"]) < first_step]
    evaluations = earlier_rows(output / "eval.csv", arguments.resume)
    sweep_rows = earlier_rows(output / "sweep.csv", arguments.resume)
    skipped, start = 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for step, examples in zip(range(first_step, arguments.steps + 1), loader):
        rate = learning_rate(step, arguments.steps)
        for group in optimiser.param_groups:
            group["lr"] = rate
        loss = update(model, optimiser, scaler, examples)
        if loss is None:
            skipped += 1
        else:
            log.append({"step": step, "loss": loss, "learning_rate": rate, "alpha": float(model.alpha.detach()),
                        "grad_us": o.gradient_norm(model.us), "grad_ct": o.gradient_norm(model.ct),
                        "positives": sum(e["kind"] == "positive" for e in examples),
                        "flipped": sum(e["flip"] for e in examples)})
        if step % 100 == 0 and (step % 1000 == 0 or step <= 1000):
            recent = [float(r["loss"]) for r in log[-min(len(log), 1000 if step > 1000 else 100):]]
            elapsed = time.time() - start
            remaining = elapsed / (step - first_step + 1) * (arguments.steps - step)
            print(f"  update {step:6d} | loss median (last {len(recent)}) {np.median(recent):.3f} | lr {rate:.2e} | "
                  f"alpha {model.alpha.item():.3f} | {elapsed / 3600:.2f} h, training left about {remaining / 3600:.1f} h | "
                  f"GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
        if step in EVALUATE_AT or step == arguments.steps:
            o.write_csv(output / "log.csv", log)
            torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "step": step,
                        "training_kidneys": training, "recipe": recipe, "scaler": scaler.state_dict(),
                        "network": arguments.network}, output / f"model_{step // 1000}k.pt")
            if arguments.no_evaluation:
                continue
            # The largest whole CT (398) needs 9.3 GB of the 12 GB card: release training memory first
            del examples
            optimiser.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            say(f"update {step} ({(time.time() - start) / 3600:.2f} h, {skipped} updates skipped so far)")
            for with_side_prior in (False, True):
                label = "side prior" if with_side_prior else "whole CT"
                rows = {"held out": [], "training reference": []}
                sweeps = {"held out": [], "training reference": []}
                for name in held_out + reference:
                    group = "held out" if name in held_out else "training reference"
                    kidney_rows, sweep = evaluate_kidney(model, name, step, with_side_prior)
                    rows[group] += kidney_rows
                    sweeps[group].append(sweep)
                    evaluations += [{"kidney": name, "group": group, "candidates": label, **r} for r in kidney_rows]
                    sweep_rows.append({"step": step, "kidney": name, "group": group, "candidates": label, **sweep})
                say(f" candidates: {label}")
                for group in rows:
                    say(pilot.summarise(rows[group], group))
                    say(pilot.sweep_line(sweeps[group], group))
                    say(extra_line(rows[group], sweeps[group]))
            o.write_csv(output / "eval.csv", evaluations)
            o.write_csv(output / "sweep.csv", sweep_rows)
            say("")
    say(f"Done. Updates skipped (no supervised rows in any of the {FRAMES_PER_UPDATE} frames): {skipped}")


if __name__ == "__main__":
    main()
