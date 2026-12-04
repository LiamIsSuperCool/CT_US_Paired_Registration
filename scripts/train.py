"""
Train the descriptor networks (Markova et al. 2022, rebuilt) on the TRUSTED training kidneys of
one outer fold.

Settings fixed in advance (.ai_duo/20261125_100347, 20261125_121316): FP32, AdamW lr 3e-4,
weight decay 0.01, one frame + one 224^3 CT crop per step (kept cells only), 30,000 steps, fixed seed.
Steps whose pair has no supervised US row are skipped entirely (no optimiser step).

Run from the project root:
    .venv/bin/python scripts/train.py --test-fold 1 --steps 30000 --seed 0 --run-name baseline
    .venv/bin/python scripts/train.py --smoke        # build step 4f: 50 steps twice, same seed

Output: outputs/runs/<run-name>/fold_<k>/model.pt and log.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import geometry as g
from ctus.markova import loss as L
from ctus.markova import networks as n
from ctus.markova import sampler as s


def gradient_norm(module):
    norms = [p.grad.norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def training_step(model, optimiser, example):
    """Forward and backward for one pair (optimiser.step() is left to the caller). None if unsupervised."""
    us = model.us(torch.from_numpy(example["us"])[None, None].cuda())[0].flatten(1).T
    ct = s.crop_descriptors(model.ct(torch.from_numpy(example["ct"])[None, None].cuda())[0], example)
    loss = L.matching_loss(us, ct, model.alpha, example["in_fan"], example["weights"], example["matched"],
                           example["sink"])
    if loss is None:
        return None
    optimiser.zero_grad()
    loss.backward()
    return loss


def train(kidneys, steps, seed, log_every=50, log_path=None, quiet=False):
    torch.manual_seed(seed)
    n.deterministic()
    model = n.DescriptorModel().cuda()
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sampler = s.TrainingSampler(kidneys, seed)
    rows, skipped, start = [], 0, time.time()
    for step in range(steps):
        example = sampler(step)
        loss = training_step(model, optimiser, example)
        if loss is None:
            skipped += 1
            continue
        row = {"step": step, "loss": loss.item(), "kind": example["kind"], "kidney": example["kidney"],
               "plane": example["plane"], "supervised_rows": int(example["matched"].sum() + example["sink"].sum()),
               "sink_target_share": float(example["sink"].sum() / max(example["matched"].sum() + example["sink"].sum(), 1)),
               "grad_us": gradient_norm(model.us), "grad_ct": gradient_norm(model.ct),
               "grad_alpha": float(model.alpha.grad.abs()), "alpha": float(model.alpha.detach())}
        optimiser.step()
        rows.append(row)
        if not quiet and (step % log_every == 0 or step == steps - 1):
            print(f"step {step:6d} | loss {row['loss']:.4f} | {row['kind']:10} | alpha {row['alpha']:.3f} | "
                  f"{time.time() - start:6.0f} s", flush=True)
    if log_path is not None:
        with open(log_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return model, rows, skipped, sampler.fallbacks


def smoke():
    """Build step 4f: 50 steps, finite loss, gradients in both encoders and alpha, exact replay."""
    kidneys = [k for fold, ks in g.read_folds().items() if fold != 1 for k in ks]
    _, first, skipped, fallbacks = train(kidneys, 50, seed=0, quiet=True)
    _, second, _, _ = train(kidneys, 50, seed=0, quiet=True)
    losses = np.array([r["loss"] for r in first])
    replay = np.abs(losses - np.array([r["loss"] for r in second])).max()
    checks = {
        "loss finite in every step": bool(np.isfinite(losses).all()),
        "gradient reaches the US encoder in every step": all(r["grad_us"] > 0 for r in first),
        "gradient reaches the CT encoder in every step": all(r["grad_ct"] > 0 for r in first),
        "gradient reaches alpha in every step": all(r["grad_alpha"] > 0 for r in first),
        "same seed replays the same losses (max difference < 1e-4)": bool(replay < 1e-4),
    }
    print(f"50 steps: {len(first)} trained, {skipped} skipped (no supervised rows), distractor fallbacks {fallbacks}")
    print(f"loss first 10 steps {losses[:10].mean():.3f}, last 10 steps {losses[-10:].mean():.3f}; "
          f"replay max difference {replay:.2e}")
    print(f"positives {np.mean([r['kind'] == 'positive' for r in first]):.0%}; "
          f"share of supervised rows with a sink target: median {np.median([r['sink_target_share'] for r in first]):.2f}, "
          f"in positives {np.mean([r['sink_target_share'] for r in first if r['kind'] == 'positive']):.2f}")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-fold", type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        sys.exit(0 if smoke() else 1)
    if arguments.test_fold is None:
        parser.error("--test-fold is required")
    folds = g.read_folds()
    kidneys = [k for fold, ks in folds.items() if fold != arguments.test_fold for k in ks]
    output = g.PROJECT_ROOT / "outputs" / "runs" / arguments.run_name / f"fold_{arguments.test_fold}"
    output.mkdir(parents=True, exist_ok=True)
    model, _, skipped, fallbacks = train(kidneys, arguments.steps, arguments.seed, log_path=output / "log.csv")
    torch.save({"model": model.state_dict(), "arguments": vars(arguments), "training_kidneys": kidneys}, output / "model.pt")
    print(f"Done. {skipped} steps skipped, {fallbacks} distractor fallbacks. Saved {output / 'model.pt'}")


if __name__ == "__main__":
    main()
