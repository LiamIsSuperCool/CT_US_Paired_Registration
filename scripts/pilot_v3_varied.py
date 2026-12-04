"""
Pilot v3: the pilot v2 recipe trained on VARIED US frames, with a batch that fills the GPU.

Why: pilot v2 (scripts/pilot_v2.py) reached 100% on its training kidneys but 11% on the 5 held-out
kidneys: it memorised. Its only views were 11 parallel planes per kidney. Markova et al. trained
on thousands of freehand frames from many probe angles.

What changes against pilot v2 (everything else is the same: split, network, paper Eq. 3-4 loss
with the sharp target (beta 2, 2-cell cut-off), PolyCrop + noise, left-right flip in half of the
examples, AdamW 3e-4 with warm-up and cosine, match rule, RANSAC, evaluation, seed 0):
  1. Training frames come from Data/frames_varied (scripts/build_frames_varied.py): 200 random
     planes per kidney, tilted up to 35 deg, rolled up to 30 deg, shifted up to 25 mm, instead of
     the 11 parallel planes of Data/frames_v1. Closer to the paper's freehand frames; still cut
     from one 3D US volume per kidney (TRUSTED has no freehand sweeps): labelled deviation.
  2. A real batch: FRAMES_PER_UPDATE frames go through the networks together and one backward
     pass covers them all, so the GPU memory grows with the batch (pilot v2 ran its 4 frames one
     after the other and used about 1 GB). The loss is the same mean over the frames of the
     update. The networks have no batch statistics (CT branch: no normalisation; US branch:
     instance norm), so batching does not change what one frame computes.
     Not in the paper: the batch size (the paper does not give one).

Evaluation (same code as pilot v2, so the numbers are comparable): at 4 points of the run, on the
5 held-out kidneys and 2 training kidneys, using the ORIGINAL fixed sweep (Data/frames_v1): single
frame and multi frame, whole CT and side prior. In addition, as a second number, single frames of
the first VARIED_EVALUATION_FRAMES varied frames of each of these kidneys (for the training
reference kidneys these exact frames were trained on; for held-out kidneys they are new).
Fold 1 (the outer test fold) is not touched here.

GPU: every log line shows the memory in use on the whole card and the mean utilisation since the
previous line (read from nvidia-smi every 5 s).

Run from the project root (survives a closed terminal):
    setsid nohup .venv/bin/python3 -W ignore scripts/pilot_v3_varied.py --run-name pilot_fold1_v3_varied > outputs/pilot_fold1_v3_varied.log 2>&1 &
Quick check that it trains, and how much GPU memory a batch size needs (no evaluation):
    .venv/bin/python3 -W ignore scripts/pilot_v3_varied.py --run-name v3_probe --steps 40 --frames-per-update 8 --no-evaluation
Continue an interrupted run (a checkpoint is written every 500 updates):
    ... scripts/pilot_v3_varied.py --run-name pilot_fold1_v3_varied --resume outputs/runs/pilot_fold1_v3_varied/model_latest.pt
Output: outputs/runs/<run-name>/{split.txt, recipe.txt, log.csv, eval.csv, sweep.csv, eval_varied.csv,
        summary.txt, model_<step>.pt, model_latest.pt}
"""

import argparse
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import overfit_one_kidney as o
import pilot
import pilot_v2 as v2
import side_prior_eval as side_prior
from ctus.markova import ct_cache
from ctus.markova import geometry as g
from ctus.markova import loss as L
from ctus.markova import networks as n
from ctus.markova import sampler as s

# The recipe: pilot v2's, except the frames and the batch
FRAMES_PER_UPDATE = 8                # set from the memory probe: see paper/rebuild_experiment_log.md
STEPS = 15000
DATA_WORKERS = 10                    # each makes one training example in ~0.3 s; kept modest for the RAM
CHECKPOINT_EVERY = 500
VARIED_EVALUATION_FRAMES = 22        # per kidney: twice the fixed sweep
GPU_MEMORY_SHARE = 0.8               # hard cap of this process (the whole-CT evaluation needs it), as pilot v2


# ----------------------------------------------------------------------------------------
# GPU use, measured on the whole card
# ----------------------------------------------------------------------------------------

class GpuMonitor(threading.Thread):
    """Reads nvidia-smi every 5 s. report() gives the readings since the previous report."""

    def __init__(self):
        super().__init__(daemon=True)
        self.readings, self.total_mb = [], 1.0

    def run(self):
        while True:
            try:
                used, total, busy = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10).stdout.strip().split(",")
                self.total_mb = float(total)
                self.readings.append((float(used), float(busy)))
            except Exception:
                pass
            time.sleep(5)

    def report(self):
        readings, self.readings = self.readings, []
        if not readings:
            return "GPU: no reading yet"
        used = np.array([r[0] for r in readings])
        busy = np.array([r[1] for r in readings])
        return (f"GPU card memory mean {used.mean() / 1024:.1f} GB, peak {used.max() / 1024:.1f} GB of "
                f"{self.total_mb / 1024:.1f} GB ({used.max() / self.total_mb:.0%}) | GPU busy mean {busy.mean():.0f}%")


# ----------------------------------------------------------------------------------------
# Training data and the batched update
# ----------------------------------------------------------------------------------------

class Examples(Dataset):
    """Example number -> one training example. Update u uses examples (u - 1) * frames_per_update ...
    u * frames_per_update - 1, so a run replays exactly whatever the number of workers."""

    def __init__(self, sampler, first_example, last_example):
        self.sampler, self.first, self.count = sampler, first_example, last_example - first_example + 1

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        example = self.sampler(self.first + index)
        example["us"], example["ct"] = torch.from_numpy(example["us"]), torch.from_numpy(example["ct"])
        return example


def update(model, optimiser, scaler, examples):
    """One update on a real batch: all frames through the US encoder together, all CT crops of the
    same shape through the CT encoder together, the mean Eq. 3 loss over the frames that have a
    target, one backward pass. Encoders in mixed precision when `scaler` is enabled; matching and
    loss in float32 (as pilot v2). Returns the mean loss, or None when no frame had a target."""
    optimiser.zero_grad(set_to_none=True)
    supervised = [e for e in examples if e["matched"].any() or e["sink"].any()]
    if not supervised:
        return None
    by_shape = defaultdict(list)             # a few CTs are shorter than the crop: their crops have another shape
    for number, example in enumerate(supervised):
        by_shape[tuple(example["ct"].shape)].append(number)
    ct = [None] * len(supervised)
    with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
        us = model.us(torch.stack([e["us"] for e in supervised])[:, None].cuda())
        for numbers in by_shape.values():
            descriptors = model.ct(torch.stack([supervised[k]["ct"] for k in numbers])[:, None].cuda())
            for k, one in zip(numbers, descriptors):
                ct[k] = s.crop_descriptors(one, supervised[k])
    losses = [L.matching_loss(us[k].flatten(1).T.float(), ct[k].float(), model.alpha, e["in_fan"], e["weights"],
                              e["matched"], e["sink"])
              for k, e in enumerate(supervised)]
    loss = torch.stack(losses).mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimiser)
    scaler.step(optimiser)
    scaler.update()
    return float(loss)


# ----------------------------------------------------------------------------------------
# Second evaluation: single frames of the varied set
# ----------------------------------------------------------------------------------------

class VariedKidney(o.Kidney):
    """o.Kidney (what the whole-CT evaluation needs), holding the first `count` VARIED frames of a
    kidney instead of its fixed sweep. Single frames only: no multi-frame pose for these."""

    def __init__(self, name, count=VARIED_EVALUATION_FRAMES):
        self.name = name
        self.volume, self.affine = ct_cache.load(name[:3])
        self.shape = np.array(self.volume.shape)
        self.cells = self.shape // s.CELL
        grid = np.stack(np.unravel_index(np.arange(np.prod(self.cells)), self.cells), axis=1)
        self.centres = g.apply(self.affine, grid * s.CELL + (s.CELL - 1) / 2)
        self.frame_xyz = s.us_cell_frame_coordinates()
        sampler = s.TrainingSampler([name], seed=v2.SEED, frames_dir=s.VARIED_FRAMES)
        self.frames = [sampler.example(name, plane, "positive", np.random.default_rng(plane), jitter_mm=0.0,
                                      augment=False) for plane in range(count)]
        for frame in self.frames:
            frame["truth"] = g.apply(frame["frame_to_ct"], self.frame_xyz)
            voxel = g.apply(np.linalg.inv(self.affine), frame["truth"])
            cell = np.clip(np.floor((voxel + 0.5) / s.CELL).astype(int), 0, self.cells - 1)
            frame["oracle_id"] = np.ravel_multi_index(cell.T, self.cells)
            frame["oracle_error"] = np.linalg.norm(self.centres[frame["oracle_id"]] - frame["truth"], axis=1)
            low, high = frame["cell_low"], frame["cell_low"] + frame["crop_cells"]
            frame["crop_window"] = torch.from_numpy(np.all((grid >= low) & (grid < high), axis=1)).cuda()


def evaluate_varied_frames(model, name, step, with_side_prior):
    """Single-frame rows of a kidney's varied frames, with `rotation_mod_flip_deg` (as v2.evaluate_kidney)."""
    kidney = VariedKidney(name)
    if with_side_prior:
        side_prior._allowed_cells, _ = side_prior.own_side_cells(kidney)
    try:
        v2._flip_errors.clear()
        rows = o.evaluate(model, kidney, step)
        for row, flip_error in zip(rows, list(v2._flip_errors)):
            row["rotation_mod_flip_deg"] = flip_error
    finally:
        side_prior._allowed_cells = None
    del kidney
    torch.cuda.empty_cache()
    return rows


def short_line(rows, label):
    """25/25 share and median errors of the frames that show kidney."""
    kidney = [r for r in rows if r["eligible"] > 0]
    rotation = np.array([r["rotation_deg"] for r in kidney], float)
    shift = np.array([r["displacement_mm"] for r in kidney], float)
    good = np.mean((rotation < 25) & (shift < 25))                     # NaN (no pose found) counts as bad
    return (f"  {label:22} VARIED frames, single frame: < 25 deg & < 25 mm {good:.0%} of {len(kidney)} frames | "
            f"median {np.nanmedian(rotation):.1f} deg / {np.nanmedian(shift):.1f} mm | "
            f"best cell within 10 mm {np.mean([r['raw_best_within_10mm'] for r in kidney]):.0%} of kidney rows")


def evaluation(model, step, held_out, reference, say, tables):
    """The pilot v2 evaluation on the fixed sweep, then the varied frames; whole CT and side prior."""
    for with_side_prior in (False, True):
        label = "side prior" if with_side_prior else "whole CT"
        rows, sweeps, varied = defaultdict(list), defaultdict(list), defaultdict(list)
        for name in held_out + reference:
            group = "held out" if name in held_out else "training reference"
            kidney_rows, sweep = v2.evaluate_kidney(model, name, step, with_side_prior)
            rows[group] += kidney_rows
            sweeps[group].append(sweep)
            tables["eval"] += [{"kidney": name, "group": group, "candidates": label, **r} for r in kidney_rows]
            tables["sweep"].append({"step": step, "kidney": name, "group": group, "candidates": label, **sweep})
            varied_rows = evaluate_varied_frames(model, name, step, with_side_prior)
            varied[group] += varied_rows
            tables["eval_varied"] += [{"kidney": name, "group": group, "candidates": label, **r} for r in varied_rows]
        say(f" candidates: {label}")
        for group in ("held out", "training reference"):
            say(pilot.summarise(rows[group], group))
            say(pilot.sweep_line(sweeps[group], group))
            say(v2.extra_line(rows[group], sweeps[group]))
            say(short_line(varied[group], group))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default="pilot_fold1_v3_varied")
    parser.add_argument("--steps", type=int, default=STEPS, help="updates")
    parser.add_argument("--frames-per-update", type=int, default=FRAMES_PER_UPDATE, help="batch size")
    parser.add_argument("--data-workers", type=int, default=DATA_WORKERS)
    parser.add_argument("--gpu-memory-share", type=float, default=GPU_MEMORY_SHARE,
                        help="hard cap of this process, as a share of the card's memory")
    parser.add_argument("--resume", type=Path, help="checkpoint of this run to continue from")
    parser.add_argument("--no-evaluation", action="store_true", help="train only (quick check, memory probe)")
    arguments = parser.parse_args()
    batch, steps = arguments.frames_per_update, arguments.steps
    evaluate_at = sorted({round(steps * share) for share in (1 / 6, 1 / 3, 2 / 3, 1)})     # as 5k/10k/20k/30k of 30k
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
    fold1 = set(g.read_folds()[pilot.OUTER_TEST_FOLD])
    assert not fold1 & set(training + held_out + reference), "a fold 1 kidney is in the pilot split"
    recipe = (f"VARIED frames ({s.VARIED_FRAMES.name}) | target beta {v2.BETA_PER_CELL:g} per cell, cut-off "
              f"{v2.CUTOFF_CELLS} cells | flip share {v2.FLIP_SHARE:g} | {batch} frames per update (one batch) | "
              f"lr warm-up {v2.WARM_UP} to {v2.LEARNING_RATE:g}, cosine to {v2.FINAL_LEARNING_RATE:g} | AdamW weight "
              f"decay {v2.WEIGHT_DECAY:g} | {steps} updates | seed {v2.SEED} | encoders mixed precision in training, "
              f"matching and loss float32")
    (output / "split.txt").write_text(f"training ({len(training)}): {' '.join(training)}\n"
                                      f"held out ({len(held_out)}): {' '.join(held_out)}\n"
                                      f"training reference ({len(reference)}): {' '.join(reference)}\n")
    (output / "recipe.txt").write_text(recipe + "\n")

    torch.cuda.set_per_process_memory_fraction(arguments.gpu_memory_share)
    n.deterministic()
    torch.manual_seed(v2.SEED)
    model = n.DescriptorModel().cuda()
    scaler = torch.amp.GradScaler("cuda")
    optimiser = torch.optim.AdamW(model.parameters(), lr=v2.LEARNING_RATE, weight_decay=v2.WEIGHT_DECAY)
    first_step = 1
    if arguments.resume is not None:
        checkpoint = torch.load(arguments.resume)
        assert checkpoint["recipe"] == recipe, "the checkpoint is from another recipe, batch or number of updates"
        model.load_state_dict(checkpoint["model"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        scaler.load_state_dict(checkpoint["scaler"])
        first_step = checkpoint["step"] + 1
        say(f"Resumed from {arguments.resume} (update {checkpoint['step']})")
    else:
        say(f"Pilot v3, varied frames (outer test fold {pilot.OUTER_TEST_FOLD} untouched; split and evaluation as pilot v2)")
        say(f"  recipe: {recipe}")
        say(f"  training: {len(training)} kidneys, {len({k[:3] for k in training})} patients, "
            f"{steps * batch:,} frames in total (pilot v2: 120,000)")
        say(f"  held out: {' '.join(held_out)}  |  training reference: {' '.join(reference)}")
        say(f"  evaluation at updates {evaluate_at}; pilot v2 to beat on held-out kidneys (side prior, 30k): "
            f"single frame < 25 deg & < 25 mm 11%, median rotation 46 deg")
        say("")

    sampler = s.TrainingSampler(training, v2.SEED, flip_share=v2.FLIP_SHARE, beta=v2.BETA_PER_CELL,
                                cutoff_cells=v2.CUTOFF_CELLS, frames_dir=s.VARIED_FRAMES)
    frame_count = 0
    for kidney in training:                  # loaded once here, so the workers share the memory instead of copying it
        frame_count += len(s._kidney_data(kidney, s.VARIED_FRAMES)[0]["images"])
    print(f"  {frame_count:,} varied training frames loaded ({frame_count // len(training)} per kidney)", flush=True)
    loader = DataLoader(Examples(sampler, (first_step - 1) * batch, steps * batch - 1), batch_size=None,
                        shuffle=False, num_workers=arguments.data_workers, prefetch_factor=2)
    examples_in_order = iter(loader)

    log = [row for row in v2.earlier_rows(output / "log.csv", arguments.resume) if int(row["step"]) < first_step]
    tables = {name: v2.earlier_rows(output / f"{name}.csv", arguments.resume) for name in ("eval", "sweep", "eval_varied")}
    monitor = GpuMonitor()
    monitor.start()
    skipped, start = 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(first_step, steps + 1):
        examples = [next(examples_in_order) for _ in range(batch)]
        rate = v2.learning_rate(step, steps)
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
        done = step - first_step + 1
        if step % 250 == 0 or done in (10, 20, 40, 100):
            recent = [float(r["loss"]) for r in log[-250:]]
            elapsed = time.time() - start
            print(f"  update {step:6d} | loss median (last {len(recent)}) {np.median(recent):.3f} | lr {rate:.2e} | "
                  f"alpha {model.alpha.item():.3f} | {elapsed / 3600:.2f} h, {done * batch / elapsed:.1f} frames/s, "
                  f"training left about {elapsed / done * (steps - step) / 3600:.1f} h | "
                  f"this process peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB | {monitor.report()}", flush=True)
        if step % CHECKPOINT_EVERY == 0 or step in evaluate_at:
            o.write_csv(output / "log.csv", log)
            state = {"model": model.state_dict(), "optimiser": optimiser.state_dict(), "step": step,
                     "training_kidneys": training, "recipe": recipe, "scaler": scaler.state_dict(), "network": "local"}
            torch.save(state, output / "model_latest.pt")
            if step in evaluate_at:
                torch.save(state, output / f"model_{step}.pt")
        if step in evaluate_at and not arguments.no_evaluation:
            # the largest whole CT (398) needs about 9 GB: release the training memory first
            del examples
            optimiser.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            say(f"update {step} ({(time.time() - start) / 3600:.2f} h, {skipped} updates skipped so far)")
            evaluation(model, step, held_out, reference, say, tables)
            for name, rows in tables.items():
                o.write_csv(output / f"{name}.csv", rows)
            say("")
            monitor.report()                 # start the next training reading after the evaluation
    say(f"Done. Updates skipped (no frame with a target): {skipped}")


if __name__ == "__main__":
    main()
