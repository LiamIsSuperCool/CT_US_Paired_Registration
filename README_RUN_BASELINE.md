# Run the first end-to-end Markova-style CT/US baseline

This package starts **actual descriptor-network training** and performs
**full-CT registration evaluation**. It adds files and does not change the
previously validated encoders, MONAI adapter, paired dataset, matcher, or loss.

The baseline is *Markova-style*, not an exact published model reproduction:
we use the previously selected compact residual U-Nets and an explicitly
patch-local adaptation of the paper's spatial loss. The approximate six-surface-
landmark rigid reference is used only for training targets and post-prediction
metrics, never for blind pose inference.

## Setup

Extract the ZIP into the **project root** so these files exist:

- `scripts/train_markova.py`
- `scripts/evaluate_markova.py`
- `src/ctus/native_registration/markova_run_utils.py`
- `notebooks/run_markova_baseline.ipynb` (optional)

Run from your repo root (`CT_US_Paired_Registration`). No extra installation is
required beyond the torch, nibabel, MONAI and other dependencies you've used
in the successful notebooks. The scripts use the project's `.venv` interpreter
in the commands below.

Required existing files:

- `outputs/native_registration/patient_splits_seed42.json`
- `Data/Generated_US_2D/manifest.csv` and the generated US `.npz` files
- `Data/TRUSTED/CT_DATA/CT_images/...` and TRUSTED landmarks
- `src/ctus/native_registration/{paired_dataset,markova_encoders,markova_matching,markova_spatial_loss,ct_sliding_window,pair}.py`

## Step 1. Train now

In the **VS Code terminal (PowerShell)**:

```powershell
.\.venv\Scripts\python.exe scripts\train_markova.py --epochs 8
```

This trains on all **820 train images** and monitors all **180 validation
images** in the fixed seed-42 patient split. The test patients are untouched.
Default batch size is 1, full float32 (conservative for numerical stability),
AdamW at learning rate 1e-4, loss spatial beta 0.25/mm. Logs print every 25
samples. Outputs are in:

`outputs/native_registration/markova_baseline_v1/`

- `best.pt`: best validation-loss checkpoint, ready for inference.
- `latest.pt`: latest completed epoch, including optimizer state.
- `recovery.pt`: periodic emergency recovery (restarts current epoch).
- `training_history.csv`: losses and positive-patch matching recall/error.
- `run_config.json`: parameters, counts and manifest checksum.

To **resume** after a completed epoch and reach, for example, 12 total epochs:

```powershell
.\.venv\Scripts\python.exe scripts\train_markova.py --epochs 12 --resume outputs\native_registration\markova_baseline_v1\latest.pt
```

To shorten training for an initial run on the real data, reduce `--epochs`.
For RAM or GPU constraints, keep `--num-workers 0` and batch size 1. If the
CUDA kernel reports out-of-memory on your card, close other GPU workloads.
The optional `--amp` flag enables mixed precision, but do not enable it unless
needed, since it changes numerical behavior.

## Step 2. Full-CT validation using the trained network

Once `best.pt` exists, run:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_markova.py --split val
```

This runs one held-out US frame per validation kidney, and evaluates against
its **entire paired native CT**. The CT descriptors are extracted using MONAI
sliding windows. Global matching is performed by the existing exact chunked
dual-softmax implementation, then a **single rigid RANSAC pose** is estimated
in millimetres. The entire CT is processed once per patient, not once per US
frame. Input to inference includes only US pixels, pixel spacing and CT voxels;
no masks, manual CT crops, landmark poses or initial pose.

For all 180 validation US frames:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_markova.py --split val --samples-per-kidney 0
```

**After choosing model/hyperparameters using validation only**, run the held-out
test patients:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_markova.py --split test --samples-per-kidney 0
```

Output folders, e.g. `outputs/native_registration/markova_baseline_v1/evaluation_val/`:

- `summary.json`: pose success rate, reference-pose rotation and centre errors,
  held-out renal-pelvis TRE, inlier counts.
- `per_sample.csv`: one row per registration attempt, including failures.
- `predictions.jsonl`: actual estimated 4x4 frame-to-CT-world poses.

**Important:** A successful forward pass and decreasing training loss are not
registration accuracy. RANSAC failures count as failures. The six-landmark
reference is approximate, and the pelvis landmark is held out from its fit.
Pose metrics use landmarks only *after* blind registration has completed.

## Interpretation / limitations

- Training is patch-local and uses the existing one-CT-patch dataset for speed.
  It is a deliberately simple **first baseline**; the full CT is searched at
  inference. It does not yet have multi-patch training or a negative sampler.
- Patch-local sinks are correct for the *given patch comparison*, but 60% of
  valid US cells are unmatched solely because they are outside the training
  patch. This may limit learning and whole-volume performance.
- No threshold tuning or architecture changes should be made using the **test**
  patients. Baseline report all failures, not just successful samples.
- Source poses are relative to the generated US image's metric frame, origin at
  image centre. All CT target coordinates are in the original CT NIfTI world
  coordinate system, in millimetres.
- This package does **not** run training on your PC automatically. Start the
  command above in VS Code. It was tested here using synthetic tensors and
  geometry only; the full 820-image training run requires your local TRUSTED
  files and CUDA environment.
