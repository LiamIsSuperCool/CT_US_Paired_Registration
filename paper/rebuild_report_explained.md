# Learning to register kidney ultrasound to CT: the complete explained report

**Project:** rebuild of Markova et al. 2022 (learned local descriptors + dual softmax with a sink + RANSAC)
on the TRUSTED kidney CT–US dataset.
**Branch:** `mina/markova-trusted`. **Period:** 25 Nov – 1 Dec 2026.
**Figures:** `paper/figures/` (10 figures, made from the saved results by `report_figures.py`).
**Companion files:** `paper/rebuild_experiment_log.md` (short log with every number),
`notebooks/rebuild_00 … 05_*.ipynb` (one notebook per step, with plots).

This document assumes **no background**. It explains the problem, the method, every file and function
we wrote, every parameter and *why* it has its value, every experiment in the order we ran it, and
what the results mean. Words in **bold** the first time they appear are defined in the glossary at
the end (section 12).

---

## Contents

1. [The problem in plain words](#1-the-problem-in-plain-words)
2. [The method we copy: Markova et al. 2022](#2-the-method-we-copy-markova-et-al-2022)
3. [The data: TRUSTED](#3-the-data-trusted)
4. [The whole pipeline on one page](#4-the-whole-pipeline-on-one-page)
5. [The code, file by file: every function and parameter](#5-the-code-file-by-file)
6. [How we evaluate (metrics)](#6-how-we-evaluate-metrics)
7. [The experiments, in order, and why each one was done](#7-the-experiments-in-order)
8. [The final test on fold 1](#8-the-final-test-on-fold-1)
9. [Conclusions](#9-conclusions)
10. [Where we differ from the paper, and why](#10-where-we-differ-from-the-paper)
11. [Limitations and what we would do next](#11-limitations-and-next-steps)
12. [Glossary](#12-glossary)
13. [File map and how to re-run everything](#13-file-map-and-how-to-re-run)
14. [Presenting Model A (slides, script, questions)](#14-presenting-model-a-slides-script-questions)

---

## 1. The problem in plain words

### 1.1 Two pictures of the same kidney
- A **CT** scan is a 3D X-ray picture of the whole belly. It is sharp, shows both kidneys, the spine,
  liver, spleen, and every voxel has a known position in millimetres. It is taken before the procedure.
- An **ultrasound (US)** image is a live 2D slice taken with a hand-held probe. It is noisy, shows only
  a fan-shaped window of about 16 cm, and you do not know *where in the body* that slice is.

**Registration** means: find the position and orientation of the US slice inside the CT. Once you
know it, a doctor can see the live US overlaid on the sharp CT (for example to guide a needle).

### 1.2 What "position and orientation" means
A slice can be moved in 3 directions (left–right, front–back, head–foot) and turned around 3 axes.
That is 6 numbers, called a **rigid pose** (rotation + translation). Our job: given one US frame (or a
short sweep of frames) and the CT, output these 6 numbers.

### 1.3 Why it is hard
- US and CT look completely different (different physics). You cannot just compare pixel brightness.
- The US frame shows a small area; many places in the CT look a bit like a kidney.
- Every CT shows **two** kidneys; the US shows one. The model can pick the wrong one.
- The US image's left–right direction depends on how the probe was held.

### 1.4 The goal in this project
Not to invent a new method, but to **rebuild one published method faithfully** (Markova et al. 2022,
which worked on liver MR–US) and find out whether it works on kidney CT–US with the public TRUSTED
dataset. Where TRUSTED forces a change, we make the change and label it.

---

## 2. The method we copy: Markova et al. 2022

### 2.1 The idea in one sentence
Teach two neural networks to give every 1 cm patch of the US and every 1 cm cube of the CT a short
"fingerprint" (32 numbers), so that the **same piece of anatomy gets the same fingerprint in both
images**; then match fingerprints and fit a pose to the matches.

### 2.2 The four parts
1. **Descriptor networks.** A 2D network reads the US frame and outputs one 32-number vector
   (a **descriptor**) per 10 mm × 10 mm cell. A 3D network reads the CT and outputs one descriptor
   per 10 mm cube. (In the code, "cell" means one of these patches/cubes.)
2. **Scores.** The similarity of US cell *i* and CT cell *j* is the dot product of their descriptors:
   `S[i, j] = <US_i, CT_j>`. Big = similar.
3. **Dual softmax with a sink** (paper Eq. 1–2). For each US cell, turn its scores over all CT cells
   into probabilities (a **softmax** over the row). Do the same for each CT cell over all US cells
   (softmax over the column). Multiply the two: a match is likely only if both sides "agree".
   An extra option called the **sink** (score `alpha`, learned) means "this cell has no partner"
   (for example, the US shows something outside the CT, or noise).
4. **Pose by RANSAC.** Each accepted match says "this US point is at that CT point". Some matches
   are wrong. **RANSAC** repeatedly picks 3 matches, computes the pose they imply, and counts how many
   other matches agree; the pose with the most agreeing matches wins.

### 2.3 How the networks learn (paper Eq. 3–4)
During training we *know* the true pose, so for each US cell we know which CT cell is the true
partner, called `m(i)`. The loss rewards high probability on `m(i)`, and some (smaller) probability
on its neighbours, because the "truth" is never perfectly exact:

```
L = − Σ_ij w(i,j) · log A(i,j)  /  Σ_ij w(i,j)
w(i,j) = exp(−beta · distance between cell j and m(i), in cells)   for real CT cells
w(i,sink) = 1                                                      if cell i has no partner
```

- `A(i, j)` is the dual-softmax probability from step 3.
- `beta` controls how fast the reward falls off with distance. The paper does not give the value.
- In words: "put as much probability as possible on the right cell and its close neighbours; if
  there is no right cell, put it on the sink."

### 2.4 What the paper reports
On liver MR–US, after the initial pose (before any refinement), **80.6% of cases within 25° and 25 mm**
using multiple frames. That is the number we compare with.

---

## 3. The data: TRUSTED

| Thing | Count / value |
|---|---|
| Kidneys with US | 59 (left "L" or right "R", e.g. `517R`) |
| Patients with paired CT and US | 39 |
| CT scans in the dataset | 48 (all with the same axis orientation) |
| US data | one **3D** US volume per kidney (not a video of 2D frames) |
| Annotations | 7 landmarks per kidney in both US and CT (landmark #1 = renal pelvis centre, #2–#7 on the surface), kidney masks, meshes |
| Official split | 5 **folds** (listed in `Data/TRUSTED/README.txt`) |

**Important differences from the paper's data:**
- The paper had thousands of freehand tracked 2D frames. TRUSTED has one 3D volume per kidney. We cut
  2D frames out of it (section 5.3): 11 parallel slices, 5 mm apart.
- The paper had a deformable ground-truth registration. TRUSTED gives landmarks; we fit a **rigid**
  transform to them (section 5.1). It is accurate near the kidney (pelvis error median 2.4 mm), less
  certain far from it.

### 3.1 How we split the data (fixed before any training)
- **Fold 1** (12 kidneys of 7 patients) = the **outer test fold**. Never used for training, for picking
  a recipe or for looking at results. Evaluated exactly **once** at the very end (section 8).
- Folds 2–5 (32 patients, 47 kidneys): 4 patients drawn at random with seed 0 are **held out**
  (5 kidneys: `610L 517R 517L 398R 711L`). The other **28 patients (42 kidneys) are for training**.
- 2 training kidneys (`510L 755L`, drawn with seed 1) are also evaluated as a **training reference**:
  they tell us whether the model fits what it has seen.
- Code: `split()` in `scripts/pilot.py`.

Why this split? Held-out kidneys tell us whether the model works on **new patients** (the real use).
The training reference tells us whether it at least learned the training data. If training is good
and held-out is bad, the model **memorises** instead of learning something general (**overfitting**).

---

## 4. The whole pipeline on one page

```
 PREPARATION (once)                                                  
 ───────────────────                                                 
 TRUSTED 3D US volume ──► frames.py: cut 11 parallel 2D frames (128×128 px, 1.25 mm) ──► Data/frames_v1/
 TRUSTED CT           ──► ct_cache.py: resample to 1.25 mm voxels, int16             ──► Data/ct_1.25mm/
 Landmarks            ──► geometry.py: rigid US→CT "reference transform" (the ground truth)
 US kidney mask       ──► build_training_targets.py: which frame pixels are kidney (evaluation only)

 TRAINING (each update)                                              
 ──────────────────────                                              
 sampler.py: pick a training kidney + frame; pick a CT crop (224³ voxels) around the kidney (75%)
             or somewhere without the kidney (25% "distractor"); augment (PolyCrop, noise, flip)
             compute targets: for each US cell, its true CT cell m(i) or "sink"
 networks.py: US encoder → 16×16 = 256 descriptors; CT encoder → one descriptor per 10 mm cube
 matching.py + loss.py: dual softmax with sink, weighted log loss (Eq. 3–4) → backpropagation

 EVALUATION                                                          
 ──────────                                                          
 CT encoder on the WHOLE CT (~170,000 cells) ; US encoder on each of the 11 frames
 matching.match: for each US cell, best CT cell; keep it only if it beats the sink
 [optional side prior: only CT cells on the scanned kidney's side of the body]
 pose.ransac_pose: pose from the accepted matches (single frame, or all 11 frames = multi frame)
 compare with the reference transform → rotation error (°), translation error (mm)
```

Units used everywhere:
- **Voxel** = 1.25 mm cube (CT); **pixel** = 1.25 mm square (US).
- **Cell** = 8 × 8 (× 8) voxels/pixels = **10 mm**. Every descriptor belongs to one cell.

---

## 5. The code, file by file

All library code is in `src/ctus/markova/`; runnable programs are in `scripts/`; checks are in
`tests/` (57 automatic tests). For each file: what it is for, then each function, then its constants.

### 5.1 `geometry.py`: where files are, coordinates, the ground truth

**Why it exists:** everything else needs to know where points are in millimetres and what the true
US→CT pose is.

**Coordinates.** Every image has an **affine** matrix (4×4) that converts voxel indices (i, j, k) into
**world** millimetres. All points (landmarks, cell centres) are kept in world mm.

| Function | What it does | Why |
|---|---|---|
| `read_folds()` | Reads the 5 official folds from `Data/TRUSTED/README.txt` | So the split follows the dataset, not our choice |
| `all_kidneys()` | Sorted list of all 59 kidney ids | Loops over the dataset |
| `us_image_path`, `ct_image_path`, `us_mask_path`, `ct_mask_path` | File paths for a kidney (CT is per patient: first 3 characters of the id) | One place for all paths |
| `us_landmarks(kidney, annotation="GT")`, `ct_landmarks(...)` | The 7 landmarks (7×3 mm). `annotation` = `"GT"` (consensus), `"Annotator1"` or `"Annotator2"` | Ground truth comes from these |
| `us_mesh`, `ct_mesh`, `read_obj_vertices` | Kidney surface meshes; flips x and y back (`LPS_TO_WORLD`) because the files store them negated | Used only in the geometry audit |
| `trusted_initial_transform(kidney)` | The dataset's own initial transform, corrected by the CT origin shift | Check that our coordinates agree with the dataset's (they do, to 0.04 mm median) |
| `apply(transform, points)` | Applies a 4×4 transform to N×3 points | Used everywhere |
| `world_to_voxel`, `voxel_to_world` | Convert between mm and voxel indices | |
| `rotation_angle_degrees(R)` | Angle of a rotation matrix: `arccos((trace(R) − 1)/2)` | Rotation error in degrees |
| `scale_of(T)` | Singular values of the linear part (1, 1, 1 for a rigid transform) | Sanity check |
| `fit_rigid(us, ct, indices=SURFACE)` | Best rotation + translation mapping US landmarks to CT landmarks (least squares) | **This is the ground truth** |
| `fit_similarity(...)` | Same, but also allows a uniform scale | Audit: how different are US and CT kidney sizes |
| `reference_transform(kidney)` | `fit_rigid` on the 6 GT **surface** landmarks | The pelvis (landmark #1) is left out so its error is an honest check |
| `ct_grid(kidney)` | Affine and shape of the CT resampled to 1.25 mm | The grid the CT network works on |
| `snap_to_ct_cells(points, affine, shape, phase)` | Nearest 10 mm cell centre for each point | Used by the pose oracle |
| `surface_distance(a, b)` | Mean nearest-point distance between two point sets | Audit of the reference |
| `rigid_icp(moving, fixed, start, iterations=50, tolerance=1e-4)` | Iterative closest point refinement | Diagnostic only, never used as truth |

| Constant | Value | Meaning |
|---|---|---|
| `PELVIS` | 0 | Row of landmark #1 (renal pelvis) |
| `SURFACE` | (1–6) | Rows of the 6 surface landmarks used for the fit |
| `TRUSTED_INIT` | (2, 3, 4) | Landmarks the dataset itself uses for its initial transforms |
| `CT_SPACING_MM` | 1.25 | Our CT voxel size. Matches the US pixel size, so a cell is 10 mm in both |
| `CELL_VOXELS` | 8 | Voxels per cell (8 × 1.25 = 10 mm) |

**How good is the ground truth?** (`scripts/geometry_audit.py`, all 59 kidneys)
- Fit error on the 6 surface landmarks: median 5.2 mm.
- Error at the pelvis (not used in the fit): **median 2.4 mm**, max 9.6 mm.
- Two human annotators disagree by median 3.6 mm and 8° with each other.
So our truth is good to about 5 mm. That is why a 10 mm cell is a sensible size, and why the training
target gives some weight to neighbouring cells.

### 5.2 `ct_cache.py`: CT on a common grid

**Why:** CTs come with different voxel sizes (0.8–2.0 mm between slices). The network needs one
size (1.25 mm). Resampling 39 CTs every time would be slow, so we do it once and save the result.

| Function | What it does |
|---|---|
| `resample_to_grid(volume, spacing, output_shape, sigma_mm=0.87)` | (1) clamp values below −1024 HU (air); (2) blur with a Gaussian of 0.87 mm along axes finer than 1.25 mm (**anti-aliasing**: removes detail too fine for the new grid, which would otherwise create false patterns); (3) linear interpolation onto the 1.25 mm grid |
| `build_patient(patient)` | Resamples one patient's CT, rounds to int16 |
| `load(patient, mmap=True)` | Loads the cached CT. **Memory-mapped**: read from disk only when needed, so a 92 M-voxel CT does not fill RAM |

| Constant | Value | Why |
|---|---|---|
| `SIGMA_MM` | 0.87 | Standard anti-aliasing width for going to 1.25 mm; same value as the US frames so both images are treated alike |
| `AIR_HU` | −1024 | Air in **Hounsfield units (HU)**; anything lower is scanner padding |
| `TRUNCATE` | 4.0 | Gaussian is cut at 4 sigma (standard) |

Result (`scripts/build_ct_cache.py`): 39 CTs, 4.2 GB, largest = patient 398 (399 × 399 × 581 = 92.5 M voxels).

### 5.3 `frames.py`: cutting 2D frames from the 3D US

**Why:** the method registers a 2D US frame. TRUSTED gives 3D US volumes. We cut a fixed **sweep** of
11 parallel frames from each volume, once, and freeze them (a SHA-256 checksum proves they never
changed). Only the US *image* is used to place the frames; never the masks or landmarks (otherwise we
would leak the answer).

| Function | What it does | Why |
|---|---|---|
| `UltrasoundVolume` (class) | Holds the volume, its affine and its **support** (the region with real image) | |
| `find_support(data)` | Largest connected non-zero region (at 1/4 resolution), holes filled | Removes the scanner's burned-in text and icons |
| `UltrasoundVolume.support_slice(k)` | Full-resolution support of one slice | |
| `support_bounding_box(volume)` | Box around the support | The sweep is centred in it |
| `beam_axis_check(volume)` | Finds which axis is depth: the fan gets wider along the beam | Checked: axis 1 for all 59 volumes |
| `file_digest(path)` | SHA-256 of a file | Proves the source data did not change |
| `pixel_to_world_matrix(centre, column_dir, row_dir, size=128, pixel_mm=1.25)` | 4×4 matrix from frame pixel (column, row) to world mm | Defines a frame's position |
| `sweep_geometry(volume, offsets_mm, size, pixel_mm)` | The 11 frame planes: centred on the support, at −25, −20, …, +25 mm along the sweep direction | |
| `pixel_world_coordinates(matrix, size)` | World mm of every pixel | |
| `render_frame(volume, matrix, size, sigma_mm)` | Samples one frame: Gaussian anti-aliasing (0.87 mm) **normalised by the support** (so the black outside the fan does not darken the edge), then linear interpolation. Returns the image and a `valid` mask (inside the fan) | |

| Constant | Value | Why |
|---|---|---|
| `FRAME_SIZE` | 128 | 128 × 1.25 mm = 160 mm: covers the fan |
| `PIXEL_MM` | 1.25 | Same as CT voxels, so 8 pixels = one 10 mm cell = 8 CT voxels |
| `OFFSETS_MM` | −25 … +25 step 5 (11 planes) | Covers the kidney (about 50 mm thick) |
| `ANTI_ALIAS_SIGMA_MM` | 0.87 | As for CT |
| `SUPPORT_STRIDE` | 4 | Support found at 1/4 resolution (fast) |

Result (`scripts/build_frames.py`, `scripts/frames_qc.py`): 59 × 11 = 649 frames, all kept. Median 73%
of a frame is inside the fan. 58 of 59 kidneys show the kidney on at least 7 of 11 frames.
`scripts/build_training_targets.py` adds, per frame, which pixels are kidney (from the GT mask). This is
**not** a network input; it only decides which US cells count as "kidney rows" in the evaluation.

![Figure 1](figures/fig1_us_frames.png)

*Figure 1. Three of the 11 frames of kidney 510L (first, central, last) and the 16 × 16 grid of 10 mm cells. Each cell gets one descriptor; only cells inside the fan are used.*

### 5.4 `networks.py`: the two descriptor networks

**Why:** this is the part that "learns to see" the same anatomy in both images.

**Input normalisation** (so the network gets numbers in a sensible range):

| Function | What it does | Why |
|---|---|---|
| `normalise_us(image, valid)` | Clip to the 1st–99th percentile of in-fan pixels, then subtract mean and divide by standard deviation (in-fan only); outside the fan = 0 | US brightness varies by machine and gain; standardising removes that |
| `normalise_ct(hu)` | Clip HU to [−200, 300], scale to [0, 1] | Soft tissue and kidney lie in this window; bone and air are clipped |

**Building blocks:**

| Class / function | What it is |
|---|---|
| `ResidualBlock(dims, in, out, normalise)` | Two 3×3 convolutions with **instance norm** and **leaky ReLU** (slope 0.01), plus a shortcut that adds the input back (a **residual** connection: makes deep networks easier to train). Paper: residual blocks, leaky ReLU, instance norm |
| `Downsample(dims, channels)` | Convolution with kernel 2, stride 2, no padding: halves the size. Unpadded so that cell *n* covers exactly pixels 8n … 8n+7 |
| `Encoder(dims, widths, descriptor_size, normalise)` | Stem block (stride 1) → 3 × (downsample + block) → 1×1 convolution to 32 numbers. Output: one descriptor per 8 pixels/voxels |
| `DescriptorModel(widths, alpha=1.0, ct_instance_norm=False)` | The full model: `.us` (2D encoder), `.ct` (3D encoder), `.alpha` (the learned sink score, starts at 1.0) |
| `deterministic()` | Exact float32 maths and deterministic GPU kernels, so runs can be repeated exactly |

| Constant | Value | Why |
|---|---|---|
| `WIDTHS` | (8, 16, 24, 32) | Channels per level. The paper uses "small" widths; small keeps the whole-CT pass within GPU memory |
| `DESCRIPTOR_SIZE` | 32 | From the paper |
| `CELL` | 8 | Descriptors at 1/8 resolution (paper) |
| `CT_WINDOW_HU` | (−200, 300) | Soft-tissue window |

**A deliberate change: no normalisation in the CT network.** Instance norm computes statistics over
the whole input. A training **crop** (a 280 mm cube) and the whole CT at test time have different
statistics (different amounts of air and table), so the same CT cell got a different descriptor in
training and in testing. Without normalisation, each CT descriptor depends only on the 68 × 68 × 68
voxels around it (its **receptive field**, 85 mm), so crop and whole CT give exactly the same
descriptor. `scripts/parity_check.py` verifies this (difference < 1e-4), and verifies that the check
*fails* if you break it on purpose. The US network keeps instance norm (frames always have the same size).

Size: **132,000 parameters** (US + CT together).

**The wide network** (added 30 Nov, section 7.6):

| Class / function | What it is |
|---|---|
| `ContextEncoder(dims, widths, deep_widths, ...)` | The same 4 levels, then extra deeper levels (stride 16, 32), then a decoder that brings the deep, wide-view features back to the 10 mm grid and joins them with the original features (a **U-Net** without the last upsampling, as in the paper) |
| `upsample_to(coarse, shape)` | Copies each coarse cell to its 2 fine cells per axis |
| `WideDescriptorModel(widths, alpha=1.0)` | `.us` = ContextEncoder with 2 extra levels (48, 64 channels); `.ct` = 1 extra level (48), no normalisation |

| Constant | Value | Why |
|---|---|---|
| `WIDE_US_DEEP_WIDTHS` | (48, 64) | US view grows from 85 mm to more than the whole frame |
| `WIDE_CT_DEEP_WIDTHS` | (48,) | CT view grows from 85 mm to **215 mm** (reaches spine, liver, spleen). Only one level: a second would need a 24-cell band and huge crops |
| `WIDE_CROP` | 288 | Training crops must grow (see band below) |
| `WIDE_BAND_CELLS` | 11 | Cells dropped at inner crop faces: worst case 7 cells + 30 voxels = 86 voxels ≈ 10.75 cells, rounded up |
| `WIDE_ORIGIN_STEP` | 16 | Crop corners on multiples of 16 voxels so the stride-16 cells line up between crop and whole CT |
| `WIDE_DISTRACTOR_MIN_SINK_ROWS` | 16 | A distractor crop must leave at least 16 US cells (one row of the 16×16 grid) outside the crop (section 5.7) |

Size: **573,000 parameters**.

### 5.5 `matching.py`: turning descriptors into matches

| Function | What it does |
|---|---|
| `log_probabilities(us, ct, alpha)` | Scores `S = us @ ct.T` (all pairs). Adds the sink `alpha` as an extra column and an extra row. Returns: `row_log` (log-softmax of each US row over CT cells + sink), `sink_row_log` (log-probability of the sink for each row), `column_log` (log-softmax of each CT column over US cells + sink). `log A = row_log + column_log` (paper Eq. 2) |
| `match(us, ct, alpha)` | The **frozen match rule** (fixed before training): for each US cell take the CT cell with the highest `log A`; **accept** it only if its row probability is at least the sink's. One match per US cell |

Everything here runs in float32 (numerically safe). **Logsumexp** is used for the softmax sums so
large numbers do not overflow.

### 5.6 `loss.py`: what the network is rewarded for

| Function | What it does | Why |
|---|---|---|
| `kidney_distance(kidney_pixels, pixel_mm)` | Distance of each US cell centre to the kidney in the frame | Defines "kidney rows" |
| `us_cell_rows(valid, kidney_pixels)` | For the 256 US cells: `in_fan` (its 4 central pixels hold image) and `eligible` (in fan and within 10 mm of the kidney) | Cells outside the fan hold no image and are left out. `eligible` is for evaluation only |
| `soft_targets(mapped_voxels, kept_low, kept_cells, crop_voxels, beta=1.0, cutoff_cells=None)` | For each US cell: find its true CT cell `m(i)` in the crop. If inside the usable part of the crop → **matched**, weights `exp(−beta·distance)` over all usable crop cells (optionally 0 beyond `cutoff_cells`). If outside the crop → **sink** target. If in the dropped band → **ignored** | Paper Eq. 4 |
| `row_status(...)` | Same matched / sink decision, without computing weights | Fast; used to test many candidate crops |
| `matching_loss(us, ct, alpha, in_fan, weights, matched, sink)` | Paper Eq. 3: `−(Σ w · (row_log + column_log) over matched rows + Σ sink_row_log over sink rows) / (Σ w + number of sink rows)` | The number that training makes smaller |

| Constant | Value | Why |
|---|---|---|
| `BETA_PER_CELL` | 1.0 (v1) → **2.0** (v2) | Not in the paper. With 1.0 and no cut-off, the true cell gets only **2.4%** of the weight; about half of it sits more than 27 mm away (measured in `outputs/training_targets/summary.txt`). The target was too blurry (section 7.5) |
| cut-off | none (v1) → **2 cells** (v2) | With beta 2 and a 20 mm cut-off the true cell gets ~35%, cells within 10 mm ~63%. Nothing beyond 20 mm is rewarded, because RANSAC counts a match as right only within 10 mm |
| `KIDNEY_MARGIN_MM` | 10 | "Kidney row" = within 10 mm of the kidney (one cell) |

![Figure 4](figures/fig4_target_weights.png)

*Figure 4. Left: how the training reward falls with distance from the true cell. Right: v1 spreads the reward so widely that the true cell gets only a few percent and about half goes to cells more than 27 mm away; v2 concentrates it near the true cell.*

**A worked example of the loss.** Suppose a US cell's true CT cell is `m`. Its neighbour 1 cell
away gets weight `exp(−2·1) = 0.135`, 2 cells away `exp(−4) = 0.018`, beyond that 0 (v2). If the
network gives probability 0.5 to `m`, then `−log 0.5 = 0.69` is added with weight 1; if it gives 0.01,
`−log 0.01 = 4.6`. So the loss pushes the probability of the right cell (and its neighbours) up. The
loss values printed in the logs (for example "4.06" at the end of the wide run) are averages of these.

### 5.7 `sampler.py`: making one training example

**Why:** each update needs a US frame, a piece of CT and the targets. We cannot feed the whole CT in
training (too big for the GPU with gradients), so we use a **crop** (224³ voxels = 280 mm cube).

`TrainingSampler(kidneys, seed, flip_share=0, beta=1, cutoff_cells=None, crop=224, band_cells=4,
origin_step=8, distractor_min_sink_rows=0)`. Calling `sampler(step)` returns one example. The random
generator is seeded with `(seed, step)`, so **any run can be replayed exactly**.

What one example is made of (`TrainingSampler.example`):
1. Pick a training kidney and one of its 11 frames, uniformly.
2. Kind: **positive** with probability 75%, **distractor** 25% (`POSITIVE_SHARE`).
   - Positive: crop centred on the renal pelvis, moved randomly by up to ±20 mm per axis
     (`JITTER_MM`, so the kidney is not always in the exact middle), corner snapped to a multiple of
     8 voxels. Must contain at least one matched US cell (up to 20 tries).
   - Distractor: a random crop of the same CT that does **not** contain the frame's anatomy. Every US
     cell should then choose the sink. This teaches "no match". Up to 50 tries, otherwise a positive
     is used (counted as a **fallback**).
3. Optional **flip** (v2): mirror the US frame left–right with probability `flip_share`. Mirroring a
   flat frame is the same as looking at it from the other side, i.e. a 180° turn about the beam axis
   (`FLIP_ABOUT_BEAM = diag(−1, 1, −1, 1)`). The ground-truth transform is multiplied by this matrix,
   so the targets stay on the same anatomy. Why: in TRUSTED the probe's left–right direction points
   head-ward in 36 kidneys and foot-ward in 23; the model must handle both.
4. **PolyCrop** augmentation (paper): cut the fan with a random convex polygon (5–8 corners at 50–100%
   of the fan radius; about 65% of the fan kept on average). Teaches the model to work with partial views.
5. Compute targets (`loss.soft_targets`) for the in-fan US cells.
6. Normalise the images and add **Gaussian noise** (paper): US noise sigma random in [0, 0.2],
   CT noise sigma in [0, 0.02] (≈ up to 10 HU).

![Figure 2](figures/fig2_augmentation.png)

*Figure 2. Augmentation of one training frame: PolyCrop keeps a random polygon of the fan; the flip mirrors the frame (used in v2 and the wide run).*

| Helper | What it does | Why |
|---|---|---|
| `polycrop(valid, rng)` | The PolyCrop above | Paper augmentation |
| `frame_to_us(pixel_to_world)` | 4×4 from frame mm (origin at frame centre) to US world | |
| `us_cell_frame_coordinates()` | Positions of the 256 US cell centres in the frame | |
| `highest_origin(shape, crop, step)` | Largest allowed crop corner, **rounded up** so crops can reach the far faces of the CT | Rounding down (the first version) meant the last 4 cells at every far CT face were never trained, and those untrained cells then won wrong matches |
| `kept_cells(origin, shape, crop, band_cells)` | Which cells of a crop are usable | See "the band" below |
| `crop_descriptors(descriptors, example)` | Takes the usable cells' descriptors from the crop output | |

**The band.** A CT descriptor sees 30 voxels beyond its own cell on each side. Near a crop face that
lies *inside* the CT, it sees "nothing" in the crop but real tissue in the whole CT, so it would
differ between training and test. We therefore drop the 4 cells (32 voxels) next to such faces
(`BAND_CELLS = 4`). A full 224³ crop keeps the central 20³ = 8,000 cells. (Faces at the real CT
boundary keep their cells, because there the whole CT also ends.)

| Constant | Value | Why |
|---|---|---|
| `CROP` | 224 | 280 mm: kidney plus surroundings; fits in GPU memory with gradients |
| `BAND_CELLS` | 4 | From the 68-voxel receptive field (30 voxels beyond the cell → 4 cells) |
| `POSITIVE_SHARE` | 0.75 | Our choice: mostly positives, enough distractors to train the sink |
| `JITTER_MM` | 20 | Our choice: kidney position varies inside the crop |
| `POLYCROP_VERTICES` | (5, 8) | Our choice (paper gives no value) |
| `POLYCROP_RADIUS` | (0.5, 1.0) | Our choice |
| `US_NOISE_MAX` | 0.2 | Our choice (in standard deviations of the US image) |
| `CT_NOISE_MAX` | 0.02 | Our choice (on the [0, 1] scale ≈ 10 HU) |

### 5.8 `pose.py`: from matches to a pose (RANSAC)

| Function | What it does |
|---|---|
| `kabsch(source, target)` | The best rotation + translation between two point sets (least squares via SVD; no mirror images allowed) |
| `smallest_altitude(points)` | Smallest height of a triangle: a very thin triangle cannot fix a rotation |
| `spread_2d(points)` | How "2D" a point set is (≈ 0 if the points lie on a line) |
| `ransac_pose(source, target, rng, target_ids)` | RANSAC: draw triples of matches → Kabsch → count matches within 10 mm (**inliers**). Best = most inliers (each CT cell counted once), then smallest error. Refit on the inliers twice. Fail explicitly if fewer than 6 inliers or they lie on a line |
| `to_central_frame(points, frame_to_us, central_to_us)` | **Multi-frame**: moves points of any of the 11 frames into the central frame's coordinates using the US positions only (the "tracking"), never the CT truth. Then all matches go into one RANSAC |
| `as_matrix(R, t)` | 4×4 matrix |
| `pose_error(estimated, truth, point)` | Rotation error (°) and displacement (mm) at a point (the frame centre in our evaluations) |
| `success(rot, dist, 10, 10)` | Within 10° and 10 mm |
| `paper_metrics(...)`, `paper_metrics_line(...)` | The paper's numbers: mean ± std (median) of rotation and translation, % within 25°/25 mm, % beyond 50°/50 mm. A failed RANSAC counts as "beyond 50" |

| Constant | Value | Why |
|---|---|---|
| `INLIER_RADIUS_MM` | 10 | One cell: a match within one cell of where the pose puts it is "right" |
| `MIN_ALTITUDE_MM` | 5 | Skip too-thin triangles |
| `MAX_HYPOTHESES` | 20,000 | Enough tries even with many wrong matches |
| `MAX_DRAWS` | 200,000 | Upper limit on drawing |
| `MIN_INLIERS` | 6 | Fewer is not trustworthy |
| `MIN_SPREAD_MM` | 5 | Inliers must not lie on a line |

All values were fixed before any training, and checked with the **pose oracle** (section 7.1).

### 5.9 Training scripts

**`scripts/train.py`**: `training_step(model, optimiser, example)` = forward pass of both encoders on
one example → loss → backward (gradients). Fixed settings: float32, **AdamW** with learning rate
3e-4 and weight decay 0.01, one frame per step. `--smoke` runs 50 steps twice to check the run repeats exactly.

**`scripts/pilot.py`** (pilot v1): trains on the 28 patients for 30,000 steps with seed 0; evaluates at
5k, 10k, 20k, 30k. `split()` makes the split (section 3.1). `summarise()` and `sweep_line()` print one
line of metrics per group. `--resume` continues from a checkpoint (used for 60k).

**`scripts/pilot_v2.py`** (pilot v2 and the wide run). Changes from v1, with reasons:

| Parameter | Value | Why |
|---|---|---|
| `BETA_PER_CELL`, `CUTOFF_CELLS` | 2.0, 2 | Sharper target (section 5.6) |
| `FLIP_SHARE` | 0.5 | Half the frames mirrored (section 5.7) |
| `FRAMES_PER_UPDATE` | 4 | Average the gradient of 4 examples: less noisy learning. Run one after the other and summed; the networks have no batch statistics, so this equals a batch of 4 and needs no extra memory |
| `LEARNING_RATE` → `FINAL_LEARNING_RATE` | 3e-4 → 1.5e-5 | `learning_rate(step, steps)`: **warm-up** for 500 updates (rising from 0 to 3e-4, avoids big early jumps), then a **cosine** decrease to 1.5e-5 (big steps early, fine steps at the end). v1 used a constant 3e-4 and got worse from 30k to 60k |
| `WEIGHT_DECAY` | 0.01 | As v1 |
| `STEPS` | 30,000 (v2), 20,000 (wide, because of the deadline; the cosine ends at 20k, not cut off) | |
| `EVALUATE_AT` | 5k, 10k, 20k, 30k | |
| `SEED` | 0 | Repeatability |
| `DATA_WORKERS` | 8 | Make examples on 8 CPU cores in parallel so the GPU never waits |
| `GPU_MEMORY_SHARE` | 0.8 | This process may use at most 80% of the 12 GB card |
| mixed precision | on | Encoders run in float16 during training (3× faster); matching and loss stay float32; evaluation is all float32 |

Other functions: `Updates` (gives the 4 examples of one update to the data workers), `update()` (one
optimiser step with mixed precision), `pose_check_with_flip()` (also records the rotation error
"modulo flip"), `evaluate_kidney()` (evaluates one kidney with or without the side prior),
`extra_line()` (prints rotation modulo flip and best-cell sharpness). Options: `--network local|wide`,
`--steps`, `--resume`, `--no-evaluation`, `--full-precision`.

### 5.10 Evaluation code: `scripts/overfit_one_kidney.py`

Used by every later script for evaluation:
- `Kidney(name)`: loads a kidney's whole CT, all 11 frames (no augmentation), the true position of
  every US cell, the true CT cell (**oracle** cell).
- `evaluate(model, kidney, step, matches)`: runs the CT network on the **whole CT**, the US network on
  each frame, the frozen match rule, RANSAC per frame, and records ~30 numbers per frame (accepted
  matches, their errors, rank of the true cell, best-cell sharpness, rotation, displacement, …).
- `sweep_pose(kidney, matches)`: the multi-frame pose (all 11 frames, one RANSAC).
- `oracle(kidney)`, `oracle_sweep(kidney)`: the same with perfect matches (upper limit).
- `ransac`, `pose_check`, `write_csv`, `gradient_norm`, `log_row`: small helpers.

### 5.11 Other scripts

| Script | Purpose |
|---|---|
| `geometry_audit.py` | Checks coordinate conventions and the quality of the ground truth (section 5.1) |
| `build_frames.py`, `frames_qc.py` | Cut and check the 649 frames |
| `build_ct_cache.py` | Resample and cache the CTs |
| `build_training_targets.py` | Kidney pixels per frame; measured the target blur (2.4% on the true cell) |
| `pose_oracle.py` | Can RANSAC on 10 mm cells reach the goal if all matches are right? (yes, section 7.1) |
| `memory_check.py` | Does a whole-CT pass fit in GPU memory? |
| `parity_check.py` | Crop and whole CT give the same descriptors (section 5.4) |
| `replay_row_groups.py` | Which US rows caused wrong poses in the overfit test |
| `evaluate_sweep.py` | Multi-frame evaluation of a saved checkpoint |
| `side_check.py` | Do wrong poses land on the **other** kidney? (section 7.3) |
| `side_prior_eval.py` | The side prior (section 7.4). `body_midline_x(kidney)`: mean x of CT voxels above −500 HU (`BODY_HU`). `own_side_cells(kidney)`: CT cells on the scanned side. `restricted_log_probabilities()`: gives excluded cells a score of −∞, so they can never win and add nothing to the softmax |
| `constant_baseline.py` | The "no images" guess (section 6.3). `frame_rotation()`, `angle_between()`, `baseline_errors()` |
| `evaluate_fold1.py` | The final test on fold 1, run once (section 8). Refuses to run again if its output exists. `--rehearsal` runs it on the 5 known held-out kidneys instead |

---

## 6. How we evaluate (metrics)

### 6.1 Errors
- **Rotation error**: the angle (°) of the rotation between the estimated and the true pose. 0° = perfect,
  180° = upside down.
- **Translation error**: distance (mm) between where the estimated and the true pose put the frame centre.
- **Rotation modulo flip**: the smaller of the error against the true pose and against the true pose
  turned 180° about the beam. If raw is bad but modulo flip is good, the model found the plane but
  confused the probe's left and right.

### 6.2 Headline numbers
| Name | Meaning |
|---|---|
| **25/25** | rotation < 25° **and** translation < 25 mm (the paper's metric for the initial pose). Higher is better |
| **>50/>50** | rotation > 50° **or** translation > 50 mm (or no pose). Lower is better |
| **Single frame** | one pose per US frame, from that frame's matches only |
| **Multi frame** | one pose per kidney, from all 11 frames together (the paper's "multiple frames") |
| **Best cell within 10 mm** | share of kidney rows whose single highest-scoring CT cell is within 10 mm of the truth: how sharp the matching is, before the sink and RANSAC |
| **Accepted-match error** | distance between accepted matches and the truth |
| 10/10, 15/20 | stricter secondary thresholds (the paper reports them only after a refinement step we do not have) |

### 6.3 The constant-orientation baseline (a "dumb" guess)
A method should beat a guess that does not look at the images. For each kidney, the guess is the
**average orientation of all other patients' kidneys on the same side** (left or right), computed
with `scipy.spatial.transform.Rotation.mean` (leave one patient out). Its error:
- over all 59 kidneys: median **51°** (43° right, 69° left);
- on the 5 pilot held-out kidneys: median **121°** (these kidneys happen to have unusual orientations);
- on the 12 fold-1 kidneys: median **45°**.
For scale, a completely random rotation is off by 132° in the median.

### 6.4 Search region
- **Whole CT**: every CT cell is a candidate. Shows what the model itself can do.
- **Side prior**: only CT cells on the scanned kidney's side of the body. Uses the L/R label, which a
  sonographer knows. The paper does not use this, so we report both.

### 6.5 What "25° and 25 mm" looks like
The model's answer (the pose) has two parts, so it has two errors:
- **Translation error (mm):** how far the centre of the frame, where the model put it, is from the
  centre where it really is. 25 mm = 2.5 cm, about the width of a thumb.
- **Rotation error (°):** how far you must turn the model's frame to line it up with the true one.
  0° = perfect, 90° = at a right angle, 180° = upside down.

A frame is a **success** only if **both** are small: rotation error < 25° **and** translation error
< 25 mm. If either one is bigger, it is a failure. The paper uses 25/25 to judge the **first, rough
guess**: a later fine-tuning step (refinement) can usually fix a start inside 25/25, but not one that
is 45° or 60° off. So 25/25 means "close enough to finish the job". An everyday picture: putting a
photo back in an album. 25 mm = the right page, slightly off-centre; 25° = a bit crooked, but not
sideways or upside down.

How to read the results with this in mind:
- "**11% within 25/25**" = 11 of every 100 frames were a success.
- "**2/12 kidneys (multi frame)**" = for 2 of 12 kidneys, the pose from all 11 frames together was a success.
- "**Median rotation 38°**" = half of the answers were turned less than 38°, half more.
- "**Constant guess 45°**" = the "dumb" answer that never looks at the images (section 6.3) is off by
  45° in the median. A useful model must be clearly better than that.

![Figure 9](figures/fig9_pose_error.png)

*Figure 9. Five example answers. Dashed green = where the frame really is; solid = the model's answer; the square marks the probe side. A and B are inside 25/25 (success). C fails because the angle is too big, D because it is too far away, E because it is upside down, even though its centre is perfect.*

---

## 7. The experiments, in order

Each step below answers one question. The answer decided the next step.

### 7.1 Can the pipeline work at all? Checks without learning (25 Nov)
- **Pose oracle** (`pose_oracle.py`): give RANSAC perfect matches snapped to 10 mm cells. Result:
  **100% of 3,894 single-frame cases within 10°/10 mm** (median 0.4°, 0.3 mm). So 10 mm cells and our
  RANSAC are good enough; any failure later is the network's fault.
- **Memory check**: a whole-CT pass of the largest CT fits on the GPU.
- **Parity check**: crop and whole CT give the same CT descriptors (after removing instance norm).

### 7.2 Can the network memorise one kidney? (25–26 Nov, notebook 01)
**Why:** if it cannot even learn one kidney, there is a bug. Kidney `701R`, 4 attempts:

| Run | Change | Why | Result (11 frames) |
|---|---|---|---|
| `overfit_701R` | loss on kidney rows only | start where the truth is best | 8/11; non-kidney rows got matched and misled RANSAC |
| `overfit_701R_farsink` | non-kidney rows → sink target | teach those rows "no match" | 7/11; far CT faces had untrained cells |
| `overfit_701R_faces` | crops can reach the far CT faces (`highest_origin` rounds up) | train every cell | **11/11** |
| `overfit_701R_paper` | the paper's exact loss (Eq. 3–4 on every in-fan cell) + PolyCrop + noise | follow the paper before changing it | **11/11, matches 5.2 mm from the truth** (floor: 4.9 mm) |

**Conclusion:** geometry, network, loss, sampler and matching are correct. Every later model starts
from the `overfit_701R_paper` recipe.

### 7.3 Pilot v1: the paper's recipe on 28 patients (26 Nov, notebook 02)
(A first attempt, `pilot_fold1`, used the early loss of the overfit test. At 10k steps it had 0% of
frames within 10°/10 mm even on the training kidneys (accepted matches 30 mm off), so it was stopped
and we switched to the paper's loss.)

Recipe: paper loss (beta 1, no cut-off), PolyCrop + noise, 1 frame per step, AdamW 3e-4 constant,
30k steps.

| Whole CT, at 30k | Training reference | Held out |
|---|---|---|
| Single frame 25/25 | 79% | **4%** |
| Single frame median error | 15° / 14 mm | 74° / 28 mm |
| Multi frame 25/25 | 2/2 | **0/5** |

Training to 60k (`pilot_fold1_paper_60k`) made everything worse (training 47%, held-out 0%, 126°).
**Conclusion:** the model learns the training patients but not new ones. More training does not help.

### 7.4 Diagnosis: the other kidney (26 Nov, notebook 03)
`side_check.py` showed that many wrong poses sit on the patient's **other** kidney: 28–41% of held-out
matches landed there; for `517R` the pose was 14 mm from the other kidney's pelvis and 150 mm from its own.

**Why it happens:** training crops (280 mm) are centred on the scanned kidney, so the other kidney is
almost never inside a crop. The model is never taught "kidney-like, but the wrong one". At test time
the whole CT has both. Locally (85 mm view), left and right kidneys look alike.

**Fix at match time, the side prior** (`side_prior_eval.py`): body midline from the CT alone (mean x of
voxels above −500 HU); keep only CT cells on the scanned side. Checked on all 39 patients: the own
kidney is always on the correct side with at least 46 mm margin.

| Held out, v1 30k | Whole CT | Side prior |
|---|---|---|
| Mean translation | 61 mm | **30 mm** |
| Median rotation | 74° | 60° |
| 25/25 | 4% | 0% |

**Conclusion:** the other-kidney jumps are gone, but the **rotation stays wrong**. The other kidney
was one problem, not the main one.

![Figure 3](figures/fig3_ct_side_prior.png)

*Figure 3. One CT slice at kidney level (patient 510). Both kidneys are visible. For the left kidney (510L), the side prior removes every CT cell on the other side of the body midline (grey), so the right kidney can no longer be matched. Image orientation: patient left on the image right, as usual in radiology.*

### 7.5 Independent review (30 Nov)
A second reviewer (Claude Fable) went through code and results and found:
1. **The training target was too blurry:** with beta 1 and no cut-off the true cell had 2.4% of the
   weight; matches stayed vague even on training kidneys (best cell within 10 mm ≈ 5%).
2. **The US left–right direction is arbitrary** across kidneys (36 head-ward, 23 foot-ward).
3. **Noisy optimisation:** one frame per update, constant learning rate.
4. **Few views:** 11 parallel slices per kidney versus thousands of freehand frames in the paper.
5. **Narrow view:** each descriptor sees only 85 mm.
6. The **constant baseline** (section 6.3) was introduced.

### 7.6 Pilot v2: fix 1–3 (30 Nov, notebook 04)
Changes: beta 2 with a 2-cell cut-off; 50% flip; 4 frames per update; warm-up + cosine learning rate;
plus speed-ups (mixed precision, 8 workers: 3× faster). Every evaluation is done twice (whole CT and
side prior).

Success criteria fixed **before** the run: training best cell within 10 mm > 40%; held-out rotation
clearly below the constant baseline.

| With the side prior | 5k | 10k | 20k | 30k |
|---|---|---|---|---|
| Training ref, single frame 25/25 | 42% | 74% | 89% | **100%** |
| Training ref, multi frame | 30° / 10 mm | 11° / 6 mm | 7° / 3 mm | **7° / 2 mm** |
| Held out, single frame 25/25 | 13% | 4% | 7% | **11%** |
| Held out, median rotation | 48° | 45° | 47° | **46°** |
| Held out, multi frame 25/25 | 1/5 | 0/5 | 1/5 | 1/5 |
| Best cell within 10 mm, training | 7% | 8% | 14% | 15% |
| Best cell within 10 mm, held out | 3% | 3% | 3% | 3% |

Reading:
- The sharper target helped **a little** (training sharpness 5% → 15%, far from the 40% goal).
- Held-out 46° is better than the 121° constant guess **for these 5 kidneys** (it beats it on 4 of 5).
  But only 11% of held-out frames are within 25/25; differences between checkpoints are noise
  (55 correlated frames from 5 kidneys).
- Whole CT at 30k: held-out 7% within 25/25, 87°, mean translation 77 mm. The model itself still
  confuses the two kidneys.
- The flip rarely matters (rotation modulo flip ≈ raw for 4 of 5 held-out kidneys).

**This was the best model.**

![Figure 7](figures/fig7_v2_progress.png)

*Figure 7. Pilot v2 during training (side prior). Training kidneys keep improving; held-out kidneys do not, and their match sharpness stays at 3%.*

### 7.7 Wide-context network (30 Nov, notebook 05)
**Question:** is the 85 mm view the limit? A wider view would show the spine, liver and spleen, which
tell *where* you are and *which* kidney it is in any patient.

Design: `WideDescriptorModel` (section 5.4): CT view 215 mm, US view the whole frame, 573k parameters,
288³ crops, 11-cell band, crop corners on multiples of 16. Parity test: difference 1.2e-7 (passes),
and fails as it should when broken (1.1e-3 with the old band, 3.1e-4 with a misaligned corner).

**The distractor fix:** a 288³ crop covers most of a CT, so a random "distractor" crop usually just
had the US frame in its dropped band (ignored), not outside it: only ~3.6 sink rows per example instead
of ~20. New rule: a distractor needs no matched row **and** at least 16 sink rows → 8.3 sink rows per example.

Run: 20,000 updates, 5.56 hours (30 Nov 14:55–20:31).

| Wide, side prior | 5k | 10k | 20k |
|---|---|---|---|
| Training ref, single frame 25/25 | 84% | 100% | **100%** |
| Training ref, multi frame | 6° / 3 mm | 2° / 2 mm | **0.3° / 1.2 mm** |
| Held out, single frame 25/25 | 0% | 0% | **0%** |
| Held out, median rotation | 54° | 70° | **55°** |
| Held out, multi frame 25/25 | 0/5 | 0/5 | 0/5 |
| Best cell within 10 mm, training / held out | 14% / 2% | 14% / 1% | 25% / 2% |
| Whole CT, held-out mean translation | 85 mm | 96 mm | 99 mm |

On the whole CT, one of the two **training** kidneys still lands on the wrong kidney at 20k.

**Conclusion:** more context and 4× the parameters bought **faster memorisation, not transfer** to new
patients. The narrow view is ruled out as the main cause.

![Figure 5](figures/fig5_loss_curves.png)

*Figure 5. Training loss of the three multi-patient runs. The wide network fits the training patients fastest, but the loss is measured on training patients only, so it says nothing about new patients (the held-out tables above do).*

### 7.8 How many models did we train?
| # | Model | Updates | Purpose |
|---|---|---|---|
| 1–4 | Overfit 701R (4 versions) | 10k each | Is the pipeline correct? |
| 5 | Pilot `pilot_fold1` (first loss) | stopped early | Underfitted → switch to paper loss |
| 6 | Pilot v1 (`pilot_fold1_paper`) | 30k | Paper recipe on 28 patients |
| 7 | Pilot v1 continued (`pilot_fold1_paper_60k`) | 60k | Does longer training help? (no) |
| 8 | Pilot v2 (`pilot_fold1_v2`) | 30k | Sharp target, flip, batch 4, cosine |
| 9 | Wide (`pilot_fold1_v2_wide`) | 20k | Wider view |

The side prior and the constant baseline are not trained models; they are evaluation tools. A few
short "sanity" runs (200–300 updates) only checked that the code runs.

![Figure 6](figures/fig6_models_summary.png)

*Figure 6. All multi-patient models on one chart: training kidneys (blue) against held-out kidneys from new patients (orange).*

---

## 8. The final test on fold 1

**Why a separate test?** We looked at the 5 held-out kidneys many times while choosing recipes, so they
are no longer completely "unseen" by our decisions. Fold 1 was never looked at. It is evaluated
**once**, with the two finished models, exactly the same evaluation, nothing tuned
(`scripts/evaluate_fold1.py`, 30 Nov 20:33). A rehearsal on the 5 known kidneys first reproduced the
earlier numbers exactly, which shows the script is right.

12 kidneys of 7 patients, 128 frames that show the kidney. Constant baseline on these kidneys:
median 45°, 2/12 within 25°.

| Fold 1 | v2 30k, whole CT | v2 30k, side prior | Wide 20k, whole CT | Wide 20k, side prior |
|---|---|---|---|---|
| Single frame 25/25 | 6% | 6% | 1% | 2% |
| Single frame rotation median (modulo flip) | 85° (76°) | 64° (57°) | 126° (66°) | 78° (44°) |
| Single frame translation median | 38 mm | 24 mm | 47 mm | 30 mm |
| Multi frame 25/25 | 2/12 | 2/12 | 0/12 | 1/12 |
| Multi frame rotation median | 49° | 38° | 59° | 39° |
| Multi frame translation mean | 61 mm | 28 mm | 77 mm | 32 mm |
| Multi frame rotation better than the kidney's constant guess | 7/12 | 6/12 | 7/12 | 6/12 |
| Best cell within 10 mm | 2% | 2% | 1% | 1% |

**What it means:**
- **No reliable registration on unseen patients:** at best 2 of 12 kidneys within 25°/25 mm with all
  11 frames, against the paper's 80.6% on liver MR–US.
- **Rotation is level with the dumb guess:** 38–39° against 45°, better on only 6 of 12 kidneys (a coin
  flip). The earlier "clearly better than the guess" held only for the 5 unusual pilot kidneys.
- **The other-kidney confusion is present here too:** the side prior halves the translation error.
- **The wide network is not better** than the local one.
- **The flip matters for some kidneys:** for the wide network, `794L` and `250L` are almost exactly
  180° turned (167° → 36° and 169° → 11° modulo flip).

Output: `outputs/runs/fold1_test/summary.txt`, `eval.csv`, `sweep.csv` (per kidney, with its baseline).

![Figure 8](figures/fig8_fold1_per_kidney.png)

*Figure 8. Fold-1 test, multi-frame rotation error per kidney (side prior). Grey = the constant guess that never looks at the images. The models beat it on about half the kidneys and lose on the other half; only a few bars are below 25°. Bars near 170° (e.g. 794L, 250L for the wide model) are the 180° flip confusion.*

---

## 9. Conclusions

1. **The rebuild is correct.** With perfect matches the pose is perfect (oracle 100%); the network can
   memorise one kidney to 5.2 mm; crop and whole-CT descriptors agree to 1e-7.
2. **The models learn the training patients very well** (v2: 100% within 25/25; wide: 0.3° / 1.2 mm).
3. **They do not transfer to new patients.** On the untouched test fold, at most 2 of 12 kidneys
   register, and rotation is no better than always guessing the average orientation for that side.
4. **Every fix we tried improved training fit, not new patients:** sharper target, flip, batch 4 +
   cosine, side prior, wider view.
5. **Most likely cause: too little training variety.** 28 patients, and only 11 parallel slices per
   kidney (5 mm apart, all at the same angle), versus thousands of freehand frames from many angles in
   the paper. The models memorise each training patient instead of learning anatomy that generalises.
6. **The other-kidney confusion** is real (training crops never show the other kidney). The side prior
   fixes the translation part at test time but does not teach the model.

One-sentence summary for the report:
> A faithful rebuild of Markova et al. on TRUSTED fits training patients almost perfectly but does not
> register unseen patients (≤ 2/12 kidneys within 25°/25 mm; rotation level with a constant guess);
> more capacity and context did not help, which points to the training data (28 patients, 11 parallel
> slices each) as the limit, not the network.

---

## 10. Where we differ from the paper

| Topic | Paper | Us | Why |
|---|---|---|---|
| Anatomy, modalities | Liver, MR–US | Kidney, CT–US | Dataset |
| US frames | Thousands of tracked freehand 2D frames | 11 parallel slices cut from one 3D US volume | TRUSTED has 3D volumes |
| Ground truth | Deformable registration | Rigid fit to 6 landmarks (pelvis error 2.4 mm) | TRUSTED gives landmarks |
| CT network normalisation | Instance norm | None | Crop and whole CT must give the same descriptors |
| beta in Eq. 4 | Not given | 1 (v1), 2 with 2-cell cut-off (v2) | Measured target blur |
| Augmentation parameters | Not given | Section 5.7 | Our choices |
| Optimiser, steps, batch | Not given | AdamW 3e-4, 30k, 1 → 4 frames | Our choices |
| Left–right flip | No | Yes (v2) | Probe direction varies in TRUSTED |
| Side prior | No | Reported separately | Uses the known L/R side |
| Refinement after the initial pose | Yes | No | Out of scope; cannot rescue 45–60° starts anyway |
| Test | Their splits | 5 held-out kidneys + one untouched test fold (12 kidneys) | TRUSTED folds |

---

## 11. Limitations and next steps

**Limitations:**
- Small evaluation sets: 5 held-out kidneys (one kidney = 20 percentage points in multi-frame results)
  and 12 test kidneys. Only one of the five folds was tested.
- Frames are synthetic slices of a 3D volume, not real freehand frames.
- Ground truth is rigid and landmark-based, less certain far from the kidney.
- No local refinement step.

**What would most likely help (not done):**
1. **More varied training views:** cut frames at many angles and positions from each 3D volume (not
   only 11 parallel ones). This attacks the most likely cause.
2. **Teach the other kidney as a negative:** training crops that contain both kidneys.
3. **Pre-training or more patients**, if more data is available.
4. **Full 5-fold evaluation** for reliable numbers.
5. A **local refinement** step after the initial pose (as in the paper), once the initial pose is close enough.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| Affine | 4×4 matrix converting voxel indices to millimetres |
| AdamW | A standard optimiser (the rule that changes network weights) with weight decay (pulls weights slightly toward 0 to reduce overfitting) |
| Anti-aliasing | Blurring before shrinking an image so fine detail does not turn into false patterns |
| Augmentation | Random changes to training examples (crop, noise, flip) so the model does not memorise exact images |
| Backpropagation / gradient | How the network learns: compute how each weight should change to lower the loss |
| Cell | A 10 mm square (US) or cube (CT); one descriptor each |
| Checkpoint | Saved network weights at some update (e.g. `model_30k.pt`) |
| Cosine schedule | Learning rate that decreases smoothly like half a cosine wave |
| Crop | A cube cut out of the CT for training |
| CT, HU | Computed tomography; Hounsfield units (air −1000, water 0, bone > 300) |
| Descriptor | 32-number fingerprint of a cell |
| Distractor | Training example whose CT crop does not contain the frame's anatomy; teaches "no match" |
| Dot product | Sum of element-wise products; large when two vectors point the same way |
| Dual softmax | Softmax over rows times softmax over columns; a match must win in both directions |
| Fold | One of 5 fixed parts of the dataset |
| Held out | Not used for training; used to test on new patients |
| Inlier | A match that agrees with the pose (within 10 mm) |
| Instance norm | Standardising each feature over the whole image |
| Kabsch | Formula for the best rotation between two point sets |
| Landmark | A hand-placed point on a recognisable spot (e.g. renal pelvis) |
| Learning rate | How big each weight change is |
| Leaky ReLU | Activation: keeps positive values, multiplies negatives by 0.01 |
| Loss | The number training tries to make small |
| Memory-mapped | File read from disk on demand instead of loaded into RAM |
| Mixed precision | Using 16-bit numbers where safe to go faster |
| Multi frame | One pose from all 11 frames of a kidney together |
| Oracle | A test with perfect matches: the best possible result |
| Overfitting | Learning the training data by heart instead of the general rule |
| Parameter | One learnable number in the network |
| Parity | Crop and whole CT giving identical descriptors |
| PolyCrop | Augmentation that cuts the US fan with a random polygon |
| Pose (rigid) | Rotation + translation (6 numbers) |
| RANSAC | Repeatedly fit to random small subsets, keep the fit most matches agree with |
| Receptive field | The region of the input one output can "see" |
| Reference transform | Our ground-truth US→CT pose (rigid fit to landmarks) |
| Registration | Finding the pose that aligns two images |
| Residual block | Layers whose output is added to their input |
| Seed | Number that fixes the random choices, so runs repeat exactly |
| Side prior | Searching only the scanned kidney's half of the body |
| Sink | The "no match" option, with learned score alpha |
| Softmax | Turns scores into probabilities that sum to 1 |
| Training reference | 2 training kidneys evaluated to check the fit to seen data |
| U-Net | Network that goes down to coarse scales and back up, joining both |
| Voxel / pixel | 3D / 2D image element; here 1.25 mm |
| Warm-up | Starting with a small learning rate and increasing it |

---

## 13. File map and how to re-run

**Data products**
- `Data/frames_v1/<kidney>.npz`: the 11 frozen frames per kidney; `<kidney>_kidney.npz`: kidney pixels.
- `Data/ct_1.25mm/<patient>.npy`, `<patient>_affine.npy`: resampled CTs.

**Runs** (`outputs/runs/<run>/`: `summary.txt`, `log.csv`, `eval.csv`, `sweep.csv`, `model_*.pt`)
- `overfit_701R*`, `pilot_fold1_paper`, `pilot_fold1_paper_60k`, `pilot_fold1_v2`, `pilot_fold1_v2_wide`,
  `fold1_test`. Text logs in `outputs/*.log`.
- `outputs/constant_baseline.csv`: baseline per kidney.

**Notebooks** (`notebooks/`, read saved results only, safe to re-run)
- `rebuild_00_overview`, `01_overfit_one_kidney`, `02_pilot_v1_paper_recipe`,
  `03_two_kidneys_side_prior`, `04_pilot_v2_sharp_target_flip`, `05_wide_context_network`.

**Commands** (from the project root)
```bash
# data (once)
.venv/bin/python scripts/build_frames.py
.venv/bin/python scripts/build_ct_cache.py
.venv/bin/python scripts/build_training_targets.py
# checks
.venv/bin/python scripts/pose_oracle.py
.venv/bin/python scripts/parity_check.py
.venv/bin/python -m pytest tests
# experiments
.venv/bin/python -W ignore scripts/overfit_one_kidney.py --run-name overfit_701R_paper
.venv/bin/python -W ignore scripts/pilot.py --run-name pilot_fold1_paper
.venv/bin/python -W ignore scripts/side_prior_eval.py --checkpoint outputs/runs/pilot_fold1_paper/model_30k.pt
.venv/bin/python -W ignore scripts/pilot_v2.py --run-name pilot_fold1_v2
.venv/bin/python -W ignore scripts/pilot_v2.py --network wide --steps 20000 --run-name pilot_fold1_v2_wide
.venv/bin/python -W ignore scripts/constant_baseline.py
.venv/bin/python -W ignore scripts/evaluate_fold1.py          # refuses to run twice
```
Approximate times on the 12 GB GPU: overfit 1.5 h; pilot v1 4 h; pilot v2 4.5 h; wide 5.6 h; fold-1 test a few minutes.

---

## 14. Presenting Model A (slides, script, questions)

In the team presentation, **Model A** is this work: a faithful rebuild of Markova et al. on a **fixed
sweep of 11 parallel frames** per kidney, followed by one-at-a-time fixes and a single final test.
(Model B is a teammate's model and is not described in this report.)

### 14.1 What to say about Model A in one sentence
"Model A rebuilds the paper exactly, proves the pipeline is correct on one kidney, then tests one fix
at a time; it learns the training patients perfectly but, on 12 untouched kidneys, it is no better
than a fixed guess."

### 14.2 Slide "Markova Derived Models": the Model A box (about 15 seconds)
Suggested text for the box:
- **Model A: Faithful Markova rebuild (fixed 11-frame sweep)**
- **Objectives:** reproduce the paper exactly (32-number descriptors, dual softmax with a "no match"
  sink, RANSAC); check the pipeline on one kidney; then test one fix at a time (sharper target,
  left–right flip, side search, wider view); evaluate once on 12 untouched kidneys.

What to say: "Model A is the faithful rebuild. I first copied the paper exactly, then changed one
thing at a time, so every change can be measured."

### 14.3 Slide "Model A: Results" (1 minute)
Use Figure 10 as the chart: it has plain labels instead of run names.

![Figure 10](figures/fig10_model_a_slide.png)

*Figure 10. Slide version of the results. Left: every Model A version learns the training kidneys (blue) but not new patients (orange). Right: on the final test, the best version's median rotation error (38°) is close to a fixed guess that never looks at the images (45°), and far from the 25° goal.*

Script (about 140 words, one minute at a calm pace):
> "First I checked the pipeline: trained on one kidney, all 11 frames are placed within 10 degrees and
> 10 millimetres, so the code is correct. Then I trained on 28 patients. Blue is the kidneys the model
> trained on, orange is new patients. The paper's recipe learns the training kidneys but places only 4%
> of new frames correctly, and training longer made it worse. My improved recipe, with a sharper
> target, left–right flips, and searching only the scanned side of the body, reaches 100% on training
> kidneys but only 11% on new ones. A wider view did not help. On the final test, 12 kidneys nobody had
> looked at, only 2 kidneys are registered, and the rotation error, 38 degrees, is about the same as a
> fixed guess. So the limit is the training data: 28 patients with 11 parallel slices each."

### 14.4 Questions you may be asked, with short answers

| Question | Short answer |
|---|---|
| What does 25°/25 mm mean? | The answer counts as right only if it is turned less than 25° **and** moved less than 25 mm from the truth (section 6.5). It is the paper's test for a first guess that a fine-tuning step could finish. |
| Why is it so much worse than the paper (80.6%)? | Different data: the paper had thousands of freehand frames from many angles; we have 11 parallel slices per kidney from 28 patients. Also liver MR vs kidney CT. |
| Is it a bug? | No. With perfect matches the pose is perfect (oracle 100%), and the network memorises one kidney to 5 mm (sections 7.1–7.2). The failure is on new patients only. |
| What is the "side search" (side prior)? | We know if the left or right kidney was scanned, so we search only that half of the body. It stopped jumps to the other kidney but did not fix the rotation. The paper does not use it, so we report both. |
| Why not train longer? | We did: 60k steps made everything worse (training 47%, new 0%). |
| Why did the wide network not help? | It sees 215 mm (spine, liver, spleen) but only memorised the training patients faster: 0% on new patients. |
| How do you know the test is fair? | Fold 1 was fixed before training, never looked at, and evaluated once with a script that refuses to run twice. |
| What is the "fixed guess"? | The average orientation of the same-side kidney in all other patients, without looking at the images. A useful model must clearly beat it; Model A does on only 6 of 12 test kidneys. |
| What would you do next? | Train on many more varied frames (many angles and positions cut from each 3D volume), show the other kidney as a "wrong answer" in training, test all 5 folds, and add a fine-tuning step. |

### 14.5 Numbers to remember

| Number | Meaning |
|---|---|
| 39 patients, 59 kidneys | TRUSTED dataset |
| 28 / 5 / 12 | training patients / held-out kidneys / final-test kidneys |
| 11 frames, 5 mm apart | ultrasound frames per kidney |
| 10 mm | cell size; 32 numbers per descriptor |
| 11/11 | frames registered when overfitting one kidney (pipeline check) |
| 100% vs 11% | best recipe: training vs new kidneys (frames within 25/25) |
| 2 of 12 | final-test kidneys within 25/25 (all 11 frames together) |
| 38° vs 45° | final test median rotation: Model A vs fixed guess |
| 80.6% | the paper's result on liver (for comparison) |
