# Experiment log: Markova rebuild on TRUSTED (from 25 Nov 2026)

Notes for the report. Numbers are copied from the logs named in each section.
`paper/results.txt` and `paper/main.tex` describe the **old** pipeline (before the reset on 25 Nov);
everything below is the rebuild.

Metric names used below:
- **25/25**: rotation < 25 deg and translation < 25 mm (the paper's initial-pose metric).
- **Single frame**: one pose per US frame. **Multi frame**: one pose per kidney from all 11 frames (tracked sweep).
- **Best cell within 10 mm**: share of kidney rows whose top CT cell is within 10 mm of the truth.
- **Side prior**: CT candidates restricted to the scanned kidney's side of the body midline (see section 4).
- **Held out**: 5 kidneys of 4 patients never seen in training (610L 517R 517L 398R 711L).
  **Training reference**: 2 training kidneys (510L 755L). Split in `scripts/pilot.py` (`split()`).

---

## 1. Checks that the pipeline is correct (25-26 Nov)

| Check | Result | Log |
|---|---|---|
| Pose oracle (perfect 10 mm cell matches + RANSAC) | 11/11 frames within 10 deg / 10 mm; cell quantisation error median 4.9 mm | `outputs/overfit_701R_paper.log` |
| Overfit one kidney (701R), one plane, 2k updates | PASS: best crop cell within 10 mm for 100% of rows (median 5.0 mm) | same |
| Overfit one kidney (701R), 11 frames, 10k updates | PASS: 11/11 frames, accepted-match median 5.2 mm, true cell ranked first | same |

Conclusion: geometry, network, loss, sampler and matching can learn the task; no silent bug blocks learning.

## 2. First pilot: 28 training patients, 30k updates (26 Nov)

Recipe: paper Eq. 3-4 loss (beta 1 per cell, no cut-off), PolyCrop + noise, 1 frame per update,
AdamW 3e-4 constant, 224^3 crops. Log: `outputs/pilot_fold1_paper.log`.

| Whole CT, at 30k | Training reference | Held out |
|---|---|---|
| Single frame 25/25 | 79% | 4% |
| Single frame median | 15 deg / 14 mm | 74 deg / 28 mm |
| Multi frame 25/25 | 2/2 | 0/5 |
| Accepted-match median error | 30 mm | 55 mm |

Continuing to 60k (`outputs/pilot_fold1_paper_60k.log`) made everything worse, training kidneys too
(510L: 10 deg -> 112 deg). More updates is not the fix.

## 3. Diagnosis: the other kidney (26 Nov)

Side check (`scripts/side_check.py`; `outputs/side_40k.log`, `outputs/side_60k.log`): many wrong poses
sit on the patient's **other** kidney. At 40k, 517R's pose put its pelvis 14 mm from the other
kidney's pelvis and 150 mm from its own; 28-41% of held-out kidney-row matches landed on the other
kidney. Cause: training crops (280 mm) are centred on the scanned kidney, so the other kidney is
almost never a negative in training, but it competes in whole-CT evaluation.

## 4. Fix at match time: the side prior (30 Nov)

`scripts/side_prior_eval.py`. Midline = mean world x of CT voxels above -500 HU (no landmarks).
Keep only CT cells on the scanned kidney's side. On all 39 patients the left pelvis is 46-92 mm on
one side of this midline and the right pelvis 47-97 mm on the other. The side (L/R) is known at scan
time. Log: `outputs/side_prior_30k.log` (old 30k model).

| Held out, 30k model | Whole CT | Side prior |
|---|---|---|
| Single frame median | 74 deg / 28 mm | 60 deg / 26 mm |
| Single frame mean translation | 61 mm | 30 mm |
| Accepted-match median error | 55 mm | 30 mm |
| Single frame 25/25 | 4% | 0% |
| 517R multi frame | 98 deg / 157 mm (other kidney) | 73 deg / 28 mm |

Conclusion: removes the other-kidney jumps, but rotation stays bad. The other kidney was one
problem, not the main one.

## 5. Independent review (Claude Fable, 30 Nov)

- **Fixed-orientation baseline** (mean same-side orientation, leave one patient out): median rotation
  error 43 deg (right kidneys), 69 deg (left) over all kidneys. **Correction (30 Nov, 17:00):** on
  the 5 held-out kidneys of this pilot the same baseline is off by 121, 159, 144, 96 and 33 deg
  (median 121 deg, against 51 deg over all 59 kidneys; a random orientation is 132 deg in the median). So the held-out model (74 deg, 60 with
  the side prior) is clearly **better** than the constant, not "no better" as first written: some
  orientation knowledge transfers, but far too little to register (4% and 0% within 25/25).
  Per-kidney values: `outputs/constant_baseline.csv` (`scripts/constant_baseline.py`).
- Training target too blurry: with beta 1 per cell and no cut-off the true cell gets 2.4% of the
  weight; about 60% lies up to 30 mm away (`outputs/training_targets/summary.txt`).
- US image left-right direction is arbitrary across kidneys (probe lateral axis head-ward in 36,
  foot-ward in 23); 16 of 52 held-out frames had errors > 120 deg.
- Few views: 11 parallel planes 5 mm apart per kidney (vs 3,957 freehand frames in the paper).
- Network view is 85 mm per descriptor (paper: U-Net with wider context).
- Batch size 1 with a constant learning rate: noisy optimisation.

## 6. Pilot v2: sharp target + flip + batch 4 + cosine (30 Nov, running)

`scripts/pilot_v2.py`, run `pilot_fold1_v2`, log `outputs/pilot_fold1_v2.log`. Changes:
- target beta 2 per cell with a 2-cell (20 mm) cut-off: true cell about 35% of the weight
- half of the US frames mirrored left-right (= 180 deg turn about the beam; target geometry updated)
- 4 frames per update, warm-up 500 then cosine 3e-4 -> 1.5e-5, 30k updates
- speed: mixed-precision encoders (matching and loss float32), 8 data workers: 3x faster than before
- every evaluation runs twice: whole CT and with the side prior

Success criteria (set before the run): training best cell within 10 mm > 40% (was about 5%);
held-out rotation clearly below the 43/69 deg constant baseline.

Results with the side prior:

| | 5k | 10k | 20k | 30k |
|---|---|---|---|---|
| Training ref, single frame 25/25 | 42% | 74% | 89% | 100% |
| Training ref, multi frame | 30 deg / 10 mm | 11 deg / 6 mm | 7 deg / 3 mm | 7 deg / 2 mm |
| Held out, single frame 25/25 | 13% | 4% | 7% | 11% |
| Held out, median rotation | 48 deg | 45 deg | 47 deg | 46 deg |
| Held out, multi frame 25/25 | 1/5 | 0/5 | 1/5 | 1/5 |
| Best cell within 10 mm, training | 7% | 8% | 14% | 15% |
| Best cell within 10 mm, held out | 3% | 3% | 3% | 3% |

Whole CT at 10k: held-out mean translation 75 mm (vs 24 mm with the side prior): the model itself
still confuses the two kidneys. Rotation modulo the flip equals the raw rotation, so the flip is not
the limit. At 10k the sharp target had not sharpened matches (8% vs 40% goal).

Reading the final numbers (corrected 30 Nov, 17:00):
- The sharp target **helped a little**: training sharpness 5% -> 15%, far short of the 40% goal.
- The rotation criterion was written with the population baseline (43/69 deg). For these 5 held-out
  kidneys the constant baseline is 121 deg, so 46 deg is clearly better than guessing; but only
  11% of held-out frames are within 25/25.
- "Training 100%" is 2 kidneys, 19 frames. Held-out 11% is 6 of 55 correlated frames from
  5 kidneys: differences between checkpoints (13% / 4% / 7% / 11%) are noise.
- The side prior uses the L/R label, which the paper does not use. Whole-CT numbers at 30k:
  held out 7% within 25/25, median rotation 87 deg, mean translation 77 mm.
- Modulo flip equals raw for 4 of 5 held-out kidneys (610L: 127 -> 76 deg).
- Paper comparison: Markova's 80.6% within 25/25 is multi frame; ours is 1/5 kidneys multi frame.

## 7. Wide-context network (30 Nov, built; run planned)

`src/ctus/markova/networks.py` (`WideDescriptorModel`), option `--network wide` in `scripts/pilot_v2.py`.
Same pilot v2 recipe otherwise.

| | Current network | Wide network |
|---|---|---|
| CT view per descriptor | 85 mm | 215 mm (measured from gradients) |
| US view per descriptor | 85 mm | whole frame |
| Parameters (US + CT) | 132k | 573k |
| Training crop | 224^3 | 288^3 |
| Band dropped at inner crop faces | 4 cells | 11 cells (crop origins on multiples of 16) |

Crop vs whole-CT parity test: max difference 1.2e-7; negative controls fail as expected
(old band 1.1e-3, misaligned origin 3.1e-4). From the paper: U-Net shape without the last
upsampling, residual blocks, leaky ReLU, instance norm, 32-d descriptors at 1/8. Our choices:
levels, widths, upsampling, one extra CT level only.

Distractor fix (wide network only): a distractor crop counts only if it really contains
"no match" rows; without it the 288^3 crops gave about 2.4 sink rows per example instead of about 20.

Run: 20k updates (deadline; the cosine schedule ends at 20k, evaluations at 5k, 10k, 20k), launched
30 Nov 14:55 after pilot v2 had finished. Checked before launch: whole-CT evaluation of patient 398
with the wide network peaks at 8.62 GB (cap 9.18 GB = 80% of the card); a 300-update sanity run
trained without error (loss 12.3 -> 11.0, training peak 2.7 GB, 1.0 update per second). Expected
finish about 20:30 on 30 Nov. Run name `pilot_fold1_v2_wide`, log `outputs/pilot_fold1_v2_wide.log`.
Distractor rule as run: no matched row and at least 16 sink rows; this gives 8.3 sink rows per
example (3.6 without the rule in a 100-draw sample, 19.7 for the 224^3 recipe); patients with a CT
too short for such a crop (about 30% of distractor requests) get a positive instead.

| Wide, side prior | 5k | 10k | 20k |
|---|---|---|---|
| Training ref, single frame 25/25 | 84% | 100% | 100% |
| Held out, single frame 25/25 | 0% | 0% | 0% |
| Held out, median rotation | 54 deg | 70 deg | 55 deg |
| Held out, multi frame 25/25 | 0/5 | 0/5 | 0/5 |
| Best cell within 10 mm, training / held out | 14% / 2% | 14% / 1% | 25% / 2% |
| Whole CT held-out mean translation (other-kidney check) | 85 mm | 96 mm | 99 mm |

## Fold 1 test (outer test fold, evaluated once)

`scripts/evaluate_fold1.py`, run once on 30 Nov 20:33 after both runs had finished; output
`outputs/runs/fold1_test/` (the script refuses to run again). 12 kidneys of 7 patients, never used
for training, for choosing a recipe or for looking at results. Same frozen match rule, RANSAC and
metrics as `pilot_v2.py`. Checkpoints: pilot v2 `model_30k.pt`, wide `model_20k.pt`. A rehearsal on
the 5 pilot held-out kidneys first reproduced the pilot numbers exactly.

Constant-orientation baseline on these 12 kidneys (`scripts/constant_baseline.py`, rotation only):
median 45 deg, 2/12 within 25 deg.

| Fold 1 (12 kidneys, 128 frames with kidney) | Pilot v2 30k, whole CT | Pilot v2 30k, side prior | Wide 20k, whole CT | Wide 20k, side prior |
|---|---|---|---|---|
| Single frame < 25 deg & < 25 mm | 6% | 6% | 1% | 2% |
| Single frame rotation, median (modulo flip) | 85 deg (76) | 64 deg (57) | 126 deg (66) | 78 deg (44) |
| Single frame translation, median | 38 mm | 24 mm | 47 mm | 30 mm |
| Single frame poses found | 113/128 | 109/128 | 128/128 | 128/128 |
| Multi frame < 25 deg & < 25 mm | 2/12 | 2/12 | 0/12 | 1/12 |
| Multi frame rotation, median | 49 deg | 38 deg | 59 deg | 39 deg |
| Multi frame translation, mean | 61 mm | 28 mm | 77 mm | 32 mm |
| Multi frame rotation within 25 deg | 3/12 | 2/12 | 1/12 | 3/12 |
| Multi frame rotation below the kidney's constant baseline | 7/12 | 6/12 | 7/12 | 6/12 |
| Best cell within 10 mm | 2% | 2% | 1% | 1% |

Reading: on the test fold neither model registers (at most 2 of 12 kidneys within 25 deg / 25 mm
with all 11 frames; the paper reports 80.6% for liver MR-US). In rotation both models are level
with the constant baseline: median 38-39 deg against 45 deg, better on only 6 of 12 kidneys. (On the
5 pilot held-out kidneys the models looked better than the baseline only because those kidneys have
unusual orientations: baseline 121 deg there.) The side prior again halves the translation error
(61 -> 28 mm, 77 -> 32 mm), so the other-kidney confusion is also present on the test fold. The wide
network is not better than the local one. For the wide network several kidneys are close to a
180 degree turn about the beam (single-frame median 78 deg raw, 44 deg modulo flip).

## 8. Pilot v3: varied frames + a batch that fills the GPU (2-3 Dec)

Why: pilot v2 memorised (training 100%, held out 11%); its only views were 11 parallel planes per
kidney. The paper trained on thousands of freehand frames from many angles, so varied frames are
closer to the paper than the fixed sweep. Liam's Model B (random planes) also generalises better.

**Frames** (`scripts/build_frames_varied.py`, `Data/frames_varied`, summary `outputs/frames_varied/qc_summary.txt`):
- 200 random planes per kidney for the 42 training and 5 held-out kidneys = 9,400 frames
  (training: 8,400 instead of 462). Fold 1 is not built.
- Each plane = the central plane of the fixed sweep, tilted up to 35 deg (plane normal, random
  direction; measured 0.4-35.0 deg, median 24.6), rolled up to +-30 deg in its plane, shifted up to
  +-25 mm along elevation and +-10 mm in the plane. Placement uses the US image only (no masks, no
  landmarks), as for the fixed sweep. Same format: 128 x 128 pixels of 1.25 mm, same
  pixel_to_world, valid and kidney-mask conventions.
- Renderer check: with no tilt, roll or shift it reproduces the fixed sweep's central frame
  (mean difference 0.03 grey levels of 255, valid masks identical) for all 47 kidneys.
- Kidney visible (>= 100 mm^2) in 97% of the frames (per kidney: min 66%, median 100%).
- Ground-truth check on 10 kidneys: Dice between the GT US kidney in the frame and the GT CT kidney
  cut along `frame_to_ct`: varied frames median 0.88 (198 frames), fixed sweep 0.88 (107 frames).
  Pictures: `outputs/frames_varied/qc_frames.png`, `qc_ground_truth.png`.
- Deviation from the paper, labelled: still planes cut from one 3D US volume per kidney (TRUSTED
  has no freehand sweeps); tilt, roll and shift ranges are our choices.

**Sampler**: new option `frames_dir` (`src/ctus/markova/sampler.py`); the default is the fixed sweep
and gives exactly the same examples as before (checked on 25 draws against the old file;
`tests/test_sampler.py` has a new check, 7/7 pass).

**Training** (`scripts/pilot_v3_varied.py`, run `pilot_fold1_v3_varied`, log
`outputs/pilot_fold1_v3_varied.log`): pilot v2 recipe (paper loss + sharp target, PolyCrop + noise,
flip, AdamW 3e-4 warm-up + cosine, same split, seed, match rule, RANSAC), with two changes:
1. frames from `Data/frames_varied`;
2. a real batch: the frames of an update go through the networks together with one backward pass
   (pilot v2 ran 4 frames one after the other, about 1 GB). Batch size is not in the paper.

Run as launched: 7 frames per update, 20,000 updates (140,000 frames; pilot v2: 120,000), evaluation
at 3333 / 6667 / 13333 / 20000. The run was **interrupted at about update 18,000** (3 Dec, 15:44, the
process died silently, probably when the desktop session ended) and **resumed from the update-18,000 checkpoint**
(15:52 to 16:41, in a detached `screen` session). The resume restores the model, optimiser, scaler
and update number, so the cosine and the training examples continue exactly where they stopped.
0 updates skipped.

Results with the side prior:

| | 3333 | 6667 | 13333 | 20000 |
|---|---|---|---|---|
| Training ref, single frame 25/25 | 0% | 26% | 63% | 63% |
| Training ref, multi frame | 38 deg / 12 mm | 19 deg / 9 mm | 5 deg / 4 mm | 8 deg / 5 mm |
| Training ref, varied frames 25/25 (40 frames) | 5% | 38% | 57% | 52% |
| Held out, single frame 25/25 | 4% | 7% | 5% | 5% |
| Held out, median rotation | 52 deg | 60 deg | 77 deg | 68 deg |
| Held out, multi frame 25/25 | 1/5 | 1/5 | 1/5 | 1/5 |
| Held out, varied frames 25/25 (109 frames) | 8% | 8% | 6% | 6% |
| Best cell within 10 mm, training | 3% | 4% | 8% | 8% |
| Best cell within 10 mm, held out | 2% | 2% | 3% | 4% |

Whole CT at 20000: held out single frame 5% within 25/25, median rotation 138 deg, mean translation
88 mm (28 mm with the side prior); multi frame 1/5; varied frames 6%. Training reference: single
frame 32%, multi frame 1/2, varied frames 30%.

Reading the numbers:
- Varied frames **did not help the held-out kidneys**: 5% of single frames within 25/25 and 1/5 multi
  frame, against 11% and 1/5 for pilot v2; median rotation 68 deg, worse than pilot v2's 46 deg.
  With 55 correlated frames from 5 kidneys, 5% against 11% is within the noise; the rotation is not better.
- The model still **fits the training kidneys and not the new ones**: training reference 63% single
  frame and 2/2 multi frame, held out 5% and 1/5. More views of the same 42 kidneys did not close the gap.
- Training fits less tightly than pilot v2 (63% against 100% single frame), as expected with 8,400
  frames instead of 462; matches are no sharper (best cell within 10 mm: 8% training, 4% held out).
- Without the L/R label the model still confuses the two kidneys (whole CT: held-out mean translation
  88 mm, and only 1 of the 2 training reference kidneys is found).

## Open points for the report
- Paper comparison: Markova's 25/25 figure (80.6%) is multi frame on liver MR-US; ours is kidney CT-US
  with frames cut from 3D US, rigid kidney-based ground truth, and 5 held-out kidneys in one fold.
- Only 5 held-out kidneys: one kidney changes a multi-frame percentage by 20 points.
- Not done: local refinement (cannot rescue 45-60 deg starts), full 5-fold evaluation.
