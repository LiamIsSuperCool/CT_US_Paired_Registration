"""
Build step 6: can the model learn the matching at all?

Re-run 2026-11-26 with the paper's loss (Markova Eq. 3-4 over every in-fan US cell, loss.py) and
augmentation (PolyCrop + Gaussian noise in 6b; 6a uses the plain frame). The far-row sink is gone;
the gates below are unchanged. Overfit one training kidney (701R; it is in
fold 4, so a training kidney when fold 1 is the test fold). Protocol frozen in .ai_duo/20261125_135249.

Stage 0, oracle (no training): every eligible US cell is mapped through the reference pose to the
    whole-CT cell containing it; the same RANSAC is run on these correspondences. All 11 frames
    must recover the pose within 10 deg and 10 mm (see POSE_DEG) (displacement at the frame centre).
Stage 6a, one fixed pair, 2,000 updates: the plane with most eligible rows and its kidney-centred
    crop (no jitter). PASS: >= 90% of the matched eligible rows have their best crop cell (raw
    score) within 10 mm of the true point, and the median loss of the last 100 steps is below the
    first 100.
Stage 6b, all 11 frames, standard sampler (701R only), 10,000 updates, starting again from the
    same saved initial weights with a fresh optimiser. Evaluated on the WHOLE CT at 1k, 2k, 5k,
    10k. PASS if at 10k at least 9 of 11 frames meet all of:
        accepted eligible rows / eligible rows >= 50%           (frozen match rule, sink included)
        accepted-match median error <= oracle median (same rows) + 5 mm
        accepted-match p90 error    <= oracle p90 (same rows) + 10 mm
        RANSAC pose (all accepted in-fan rows, no GT culling) within 10 deg and 10 mm
    and (added with the far-row sink, .ai_duo/20261125_162034) EVERY frame keeps >= 90% of its
    eligible rows accepted (guards against the sink swallowing kidney rows).
    Earlier checkpoints are only the learning curve. Expected before the far-sink rerun: frame 10
    may fail even with perfect rejection (13 kidney rows; 13.9 deg from kidney-only matches).
Diagnostics: rank of the true cell among whole-CT candidates and among the kidney crop's kept
cells (the candidate-pool gap between training and test), and the share of wrong winners (> 32 mm
off) that lie outside a 224^3 window around the true point.

Run from the project root (about 1.5 h):
    .venv/bin/python -W ignore scripts/overfit_one_kidney.py --run-name overfit_701R_paper
    (the first run, overfit_701R, had no far-row sink: loss.FAR_SINK_WEIGHT was effectively 0)
Output: outputs/runs/<run-name>/{model_init.pt, model_6a.pt, model_6b.pt, oracle.csv, log_6a.csv,
        log_6b.csv, eval_6b.csv, summary.txt}
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctus.markova import ct_cache, matching
from ctus.markova import geometry as g
from ctus.markova import networks as n
from ctus.markova import pose as p
from ctus.markova import sampler as s
from train import training_step

KIDNEY = "701R"
OUTPUT = g.PROJECT_ROOT / "outputs" / "runs" / "overfit_701R"
STEPS_6A, STEPS_6B = 2000, 10000
EVALUATE_AT = (1000, 2000, 5000, 10000)
# The agreed 5 deg was changed to the project's primary 10 deg after the oracle (before any training):
# with perfect kidney-only matches, frames 5 and 10 (30 and 13 eligible rows) give 5.3 and 8.6 deg,
# because 10 mm cells on a small kidney patch cannot fix the rotation to 5 deg. Displacement <= 2.1 mm.
POSE_DEG, POSE_MM = 10.0, 10.0
SEED = 0
CENTRAL_PLANE = 5          # elevation offset 0 mm (frames.OFFSETS_MM = -25 ... 25 in 5 mm steps)


class Kidney:
    """Everything evaluation needs for one kidney (701R by default): whole-CT cell centres, frames,
    GT points, oracle cells. Also used by scripts/pilot.py for held-out kidneys."""

    def __init__(self, name=KIDNEY):
        self.name = name
        self.volume, self.affine = ct_cache.load(name[:3])
        self.shape = np.array(self.volume.shape)
        self.cells = self.shape // s.CELL
        grid = np.stack(np.unravel_index(np.arange(np.prod(self.cells)), self.cells), axis=1)
        self.centres = g.apply(self.affine, grid * s.CELL + (s.CELL - 1) / 2)
        self.frame_xyz = s.us_cell_frame_coordinates()
        sampler = s.TrainingSampler([name], seed=SEED)
        self.frames = [sampler.example(name, plane, "positive", np.random.default_rng(plane), jitter_mm=0.0,
                                      augment=False)
                       for plane in range(11)]
        pixel_to_world = s._kidney_data(name)[0]["pixel_to_world"]
        for plane, frame in enumerate(self.frames):
            frame["frame_to_us"] = s.frame_to_us(pixel_to_world[plane])                  # the US "tracking"
        for frame in self.frames:
            frame["truth"] = g.apply(frame["frame_to_ct"], self.frame_xyz)           # (256, 3) world
            voxel = g.apply(np.linalg.inv(self.affine), frame["truth"])
            cell = np.clip(np.floor((voxel + 0.5) / s.CELL).astype(int), 0, self.cells - 1)
            frame["oracle_id"] = np.ravel_multi_index(cell.T, self.cells)
            frame["oracle_error"] = np.linalg.norm(self.centres[frame["oracle_id"]] - frame["truth"], axis=1)
            low, high = frame["cell_low"], frame["cell_low"] + frame["crop_cells"]
            box = np.all((grid >= low) & (grid < high), axis=1)
            frame["crop_window"] = torch.from_numpy(box).cuda()

    def ct_descriptors(self, model):
        with torch.inference_mode():
            return model.ct(torch.from_numpy(n.normalise_ct(self.volume))[None, None].cuda())[0].flatten(1).T

    def in_central_frame(self, plane, points):
        """Frame points of `plane` in central-frame coordinates (US tracking only, no ground truth)."""
        return p.to_central_frame(points, self.frames[plane]["frame_to_us"],
                                  self.frames[CENTRAL_PLANE]["frame_to_us"])


def ransac(source, target, ids, seed):
    if len(source) < 3:
        return None
    result = p.ransac_pose(source, target, np.random.default_rng(seed), target_ids=ids)
    return result if result["success"] else None


def pose_check(result, truth):
    if result is None:
        return np.nan, np.nan, False
    angle, distance = p.pose_error(p.as_matrix(result["rotation"], result["translation"]), truth, np.zeros(3))
    return angle, distance, bool(angle <= POSE_DEG and distance <= POSE_MM)


def oracle(kidney):
    rows = []
    for plane, frame in enumerate(kidney.frames):
        eligible = frame["eligible"]
        ids = frame["oracle_id"][eligible]
        result = ransac(kidney.frame_xyz[eligible], kidney.centres[ids], ids, plane)
        angle, distance, ok = pose_check(result, frame["frame_to_ct"])
        error = frame["oracle_error"][eligible]
        rows.append({"plane": plane, "eligible": int(eligible.sum()), "oracle_median_mm": percentile(error, 50),
                     "oracle_p90_mm": percentile(error, 90), "rotation_deg": angle, "displacement_mm": distance,
                     "pass": ok})
    return rows


def sweep_pose(kidney, matches, seed=0):
    """
    Multi-frame variant (paper section 2.3): one RANSAC on the matches of all 11 frames, moved into
    central-frame coordinates with the US tracking. `matches` holds one (plane, frame points, CT
    points, CT cell ids) tuple per frame. Errors are against the central frame's reference pose,
    displacement at the central frame's centre. A failed RANSAC gives NaN errors and no pass.
    """
    source = np.vstack([kidney.in_central_frame(plane, points) for plane, points, _, _ in matches])
    target = np.vstack([t for _, _, t, _ in matches])
    ids = np.concatenate([i for _, _, _, i in matches])
    result = ransac(source, target, ids, seed)
    angle, distance, _ = pose_check(result, kidney.frames[CENTRAL_PLANE]["frame_to_ct"])
    return {"frames_with_matches": sum(len(i) > 0 for _, _, _, i in matches), "matches": len(ids),
            "ransac_inliers": int(np.sum(result["inliers"])) if result is not None else 0,
            "rotation_deg": angle, "displacement_mm": distance,
            "pose_10_10": bool(angle <= 10 and distance <= 10), "pose_15_20": bool(angle <= 15 and distance <= 20)}


def oracle_sweep(kidney):
    """Upper limit of the multi-frame variant: perfect cell matches for every eligible row of every frame."""
    matches = []
    for plane, frame in enumerate(kidney.frames):
        ids = frame["oracle_id"][frame["eligible"]]
        matches.append((plane, kidney.frame_xyz[frame["eligible"]], kidney.centres[ids], ids))
    return sweep_pose(kidney, matches)


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else np.nan


def evaluate(model, kidney, step, matches=None):
    """Whole-CT evaluation of all 11 frames with the frozen match rule. If `matches` is a list, the
    accepted in-fan matches of each frame are appended to it for sweep_pose (multi-frame variant)."""
    model.eval()
    ct = kidney.ct_descriptors(model)
    rows = []
    with torch.inference_mode():
        for plane, frame in enumerate(kidney.frames):
            in_fan, eligible = frame["in_fan"], frame["eligible"]
            us = model.us(torch.from_numpy(frame["us"])[None, None].cuda())[0].flatten(1).T[torch.from_numpy(in_fan).cuda()]
            best, accepted, _ = matching.match(us, ct, model.alpha)
            row_log, sink_row_log, _ = matching.log_probabilities(us, ct, model.alpha)
            margin = (row_log.gather(1, best[:, None])[:, 0] - sink_row_log).cpu().numpy()
            scores = us @ ct.T
            best, accepted = best.cpu().numpy(), accepted.cpu().numpy()
            truth = frame["truth"][in_fan]
            error = np.linalg.norm(kidney.centres[best] - truth, axis=1)
            elig = eligible[in_fan]
            oracle_error = frame["oracle_error"][in_fan]
            chosen = elig & accepted
            # ranks of the true (oracle) cell, eligible rows only
            oracle_ids = torch.from_numpy(frame["oracle_id"][in_fan]).cuda()
            true_score = scores.gather(1, oracle_ids[:, None])
            rank_whole = (scores > true_score).sum(dim=1).cpu().numpy()[elig]
            rank_crop = ((scores > true_score) & frame["crop_window"][None]).sum(dim=1).cpu().numpy()[elig]
            raw_best = scores.argmax(dim=1).cpu().numpy()
            raw_error = np.linalg.norm(kidney.centres[raw_best] - truth, axis=1)[elig]
            wrong = elig & accepted & (error > 32)
            outside = np.any(np.abs(kidney.centres[best] - truth) > s.CROP * g.CT_SPACING_MM / 2, axis=1)
            # pose from every accepted in-fan row (no ground-truth culling)
            result = ransac(kidney.frame_xyz[in_fan][accepted], kidney.centres[best[accepted]], best[accepted], plane)
            if matches is not None:
                matches.append((plane, kidney.frame_xyz[in_fan][accepted], kidney.centres[best[accepted]],
                                best[accepted]))
            angle, distance, pose_ok = pose_check(result, frame["frame_to_ct"])
            acceptance = chosen.sum() / max(elig.sum(), 1)
            median, p90 = percentile(error[chosen], 50), percentile(error[chosen], 90)
            oracle_median, oracle_p90 = percentile(oracle_error[chosen], 50), percentile(oracle_error[chosen], 90)
            ok = bool(acceptance >= 0.5 and median <= oracle_median + 5 and p90 <= oracle_p90 + 10 and pose_ok)
            rows.append({
                "step": step, "plane": plane, "eligible": int(elig.sum()), "accepted_eligible": int(chosen.sum()),
                "accepted_ineligible_in_fan": int((accepted & ~elig).sum()), "acceptance": float(acceptance),
                "far_rows": int((~elig).sum()), "margin_eligible_median": float(np.median(margin[elig])),
                "margin_far_median": float(np.median(margin[~elig])) if (~elig).any() else np.nan,
                "accepted_median_mm": median, "accepted_p90_mm": p90,
                "far_accepted_median_mm": percentile(error[~elig & accepted], 50),
                "far_accepted_within_20mm": float(np.mean(error[~elig & accepted] <= 20)) if (~elig & accepted).any() else np.nan,
                "oracle_median_same_rows_mm": oracle_median, "oracle_p90_same_rows_mm": oracle_p90,
                "oracle_median_all_eligible_mm": percentile(oracle_error[elig], 50),
                "raw_best_median_mm": percentile(raw_error, 50), "raw_best_within_10mm": float(np.mean(raw_error <= 10)),
                "rank_true_cell_whole_median": float(np.median(rank_whole)),
                "rank_true_cell_crop_median": float(np.median(rank_crop)),
                "wrong_winners": int(wrong.sum()), "wrong_winners_outside_224_window": int((wrong & outside).sum()),
                "ransac_inliers": int(np.sum(result["inliers"])) if result is not None else 0,
                "rotation_deg": angle, "displacement_mm": distance, "pose_pass": pose_ok, "frame_pass": ok,
                "alpha": model.alpha.item()})
    model.train()
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gradient_norm(module):
    norms = [q.grad.norm() for q in module.parameters() if q.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def log_row(step, loss, model, example):
    return {"step": step, "loss": float(loss), "plane": example["plane"], "kind": example["kind"],
            "grad_us": gradient_norm(model.us), "grad_ct": gradient_norm(model.ct),
            "grad_alpha": float(model.alpha.grad.abs()), "alpha": float(model.alpha.detach())}


def initial_scale(model, example):
    """Descriptor norms and real scores against the sink at initialisation (no-norm CT encoder)."""
    with torch.inference_mode():
        us = model.us(torch.from_numpy(example["us"])[None, None].cuda())[0].flatten(1).T[torch.from_numpy(example["in_fan"]).cuda()]
        ct = s.crop_descriptors(model.ct(torch.from_numpy(example["ct"])[None, None].cuda())[0], example)
        scores = (us @ ct.T).flatten()
    q = torch.quantile(scores[torch.randperm(len(scores), device=scores.device)[:1_000_000]],
                       torch.tensor([0.01, 0.5, 0.99], device=scores.device)).tolist()
    return (f"US descriptor norm median {us.norm(dim=1).median():.3f}, CT descriptor norm median "
            f"{ct.norm(dim=1).median():.3f}; raw scores 1/50/99% {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f} vs alpha "
            f"{model.alpha.item():.3f}")


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default="overfit_701R")
    OUTPUT = g.PROJECT_ROOT / "outputs" / "runs" / parser.parse_args().run_name
    OUTPUT.mkdir(parents=True, exist_ok=True)
    n.deterministic()
    torch.manual_seed(SEED)
    lines = [f"Step 6: overfit {KIDNEY} (protocol .ai_duo/20261125_135249)", ""]

    def say(text=""):
        lines.append(text)
        print(text, flush=True)
        (OUTPUT / "summary.txt").write_text("\n".join(lines) + "\n")

    kidney = Kidney()

    # Stage 0: oracle
    oracle_rows = oracle(kidney)
    write_csv(OUTPUT / "oracle.csv", oracle_rows)
    passed = sum(r["pass"] for r in oracle_rows)
    say(f"Stage 0, oracle: {passed}/11 frames within {POSE_DEG:g} deg / {POSE_MM:g} mm; quantisation error median "
        f"{np.median([r['oracle_median_mm'] for r in oracle_rows]):.1f} mm (expected 3-5), worst pose "
        f"{np.nanmax([r['rotation_deg'] for r in oracle_rows]):.2f} deg / {np.nanmax([r['displacement_mm'] for r in oracle_rows]):.2f} mm")
    if passed < 11:
        say("STOP: oracle failed; fix geometry before training.")
        return

    model = n.DescriptorModel().cuda()
    torch.save({"model": model.state_dict()}, OUTPUT / "model_init.pt")

    # Stage 6a: one fixed pair
    plane = int(np.argmax([f["eligible"].sum() for f in kidney.frames]))
    example = kidney.frames[plane]
    say("")
    say(f"Stage 6a: plane {plane} ({int(example['eligible'].sum())} eligible rows), fixed kidney crop, {STEPS_6A} updates")
    say(f"  at init: {initial_scale(model, example)}")
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    log = []
    start = time.time()
    for step in range(STEPS_6A):
        loss = training_step(model, optimiser, example)
        log.append(log_row(step, loss.item(), model, example))
        optimiser.step()
        if step % 500 == 0:
            print(f"  6a step {step} loss {loss.item():.3f} alpha {model.alpha.item():.3f} {time.time() - start:.0f} s", flush=True)
    write_csv(OUTPUT / "log_6a.csv", log)
    torch.save({"model": model.state_dict()}, OUTPUT / "model_6a.pt")
    model.eval()
    with torch.inference_mode():
        us = model.us(torch.from_numpy(example["us"])[None, None].cuda())[0].flatten(1).T
        ct = s.crop_descriptors(model.ct(torch.from_numpy(example["ct"])[None, None].cuda())[0], example)
        rows = np.flatnonzero(example["in_fan"])[example["matched"] & example["eligible"][example["in_fan"]]]
        best = (us[torch.from_numpy(rows).cuda()] @ ct.T).argmax(dim=1).cpu().numpy()
        _, accepted, _ = matching.match(us[torch.from_numpy(example["in_fan"]).cuda()], ct, model.alpha)
    model.train()
    grid = np.stack(np.unravel_index(best, example["crop_cells"]), axis=1)
    chosen = g.apply(kidney.affine, (grid + example["cell_low"]) * s.CELL + (s.CELL - 1) / 2)
    error = np.linalg.norm(chosen - example["truth"][rows], axis=1)
    losses = np.array([r["loss"] for r in log])
    within = float(np.mean(error <= 10))
    acc = accepted.cpu().numpy()[example["eligible"][example["in_fan"]]].mean()
    ok_6a = within >= 0.9 and np.median(losses[-100:]) < np.median(losses[:100])
    say(f"  loss median first 100 {np.median(losses[:100]):.3f} -> last 100 {np.median(losses[-100:]):.3f}; "
        f"best crop cell within 10 mm for {within:.0%} of {len(rows)} matched rows (median {np.median(error):.1f} mm); "
        f"accepted {acc:.0%} of eligible; alpha {model.alpha.item():.3f}; {time.time() - start:.0f} s")
    say(f"  6a: {'PASS' if ok_6a else 'FAIL'}")

    # Stage 6b: all 11 frames from the same initial weights, fresh optimiser
    model.load_state_dict(torch.load(OUTPUT / "model_init.pt")["model"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sampler = s.TrainingSampler([KIDNEY], seed=SEED)
    say("")
    say(f"Stage 6b: 11 frames, standard sampler, {STEPS_6B} updates, whole-CT evaluation at {EVALUATE_AT}")
    log, evaluations, skipped, start = [], [], 0, time.time()
    for step in range(1, STEPS_6B + 1):
        example = sampler(step)
        loss = training_step(model, optimiser, example)
        if loss is None:
            skipped += 1
        else:
            log.append(log_row(step, loss.item(), model, example))
            optimiser.step()
        if step % 500 == 0:
            recent = np.median([r["loss"] for r in log[-500:]])
            print(f"  6b step {step} loss median (last 500) {recent:.3f} alpha {model.alpha.item():.3f} "
                  f"{time.time() - start:.0f} s", flush=True)
        if step in EVALUATE_AT:
            rows = evaluate(model, kidney, step)
            evaluations += rows
            write_csv(OUTPUT / "eval_6b.csv", evaluations)
            write_csv(OUTPUT / "log_6b.csv", log)
            say(f"  step {step:5}: frames passing {sum(r['frame_pass'] for r in rows)}/11 | acceptance median "
                f"{np.median([r['acceptance'] for r in rows]):.0%} | accepted error median "
                f"{np.nanmedian([r['accepted_median_mm'] for r in rows]):.1f} mm | pose pass "
                f"{sum(r['pose_pass'] for r in rows)}/11 | rank of true cell whole/crop "
                f"{np.median([r['rank_true_cell_whole_median'] for r in rows]):.0f}/"
                f"{np.median([r['rank_true_cell_crop_median'] for r in rows]):.0f} | "
                f"min acceptance {min(r['acceptance'] for r in rows):.0%} | far rows accepted "
                f"{sum(r['accepted_ineligible_in_fan'] for r in rows)}/{sum(r['far_rows'] for r in rows)} | "
                f"{time.time() - start:.0f} s")
    torch.save({"model": model.state_dict(), "kidney": KIDNEY, "steps": STEPS_6B}, OUTPUT / "model_6b.pt")
    final = [r for r in evaluations if r["step"] == STEPS_6B]
    passing = sum(r["frame_pass"] for r in final)
    guard = all(r["acceptance"] >= 0.9 for r in final)
    say(f"  skipped steps (no supervised rows): {skipped}; distractor fallbacks {sampler.fallbacks}")
    say(f"  6b: {passing}/11 frames pass all four gates at {STEPS_6B}; every frame keeps >= 90% of eligible rows: "
        f"{'yes' if guard else 'NO'} -> {'PASS' if passing >= 9 and guard else 'FAIL'}")
    say("")
    say(f"Next: scripts/parity_check.py --checkpoint {OUTPUT.relative_to(g.PROJECT_ROOT)}/model_6b.pt")


if __name__ == "__main__":
    main()
