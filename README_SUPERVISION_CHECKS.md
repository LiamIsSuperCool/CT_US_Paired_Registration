# Markova-style training supervision verification

This package **only adds diagnostics and a reusable masking helper**. It does not overwrite any existing `paired_dataset.py`, `markova_matching.py`, `markova_spatial_loss.py`, `markova_encoders.py` or MONAI files. It does not modify the original TRUSTED data or saved patient splits.

## Install

Extract `markova_supervision_checks.zip` into the root of `CT_US_Paired_Registration`. It adds:

- `src/ctus/native_registration/markova_supervision_checks.py`
- `src/ctus/native_registration/audit_markova_supervision.py`
- `notebooks/test_markova_supervision_checks.ipynb`
- `tests/test_markova_supervision_checks.py`

No new package installations are needed beyond those used by the existing project.

## Run

Open `notebooks/test_markova_supervision_checks.ipynb` in VS Code using your working `.venv` kernel.

- **Cell 1:** quick controlled synthetic test of valid, unmatched and ignored US cells. Verifies matching-loss gradients.
- **Cell 2:** loads existing `418R` pair, *simulates* removing up to 8 matched and 8 patch-unmatched US cells, and checks forward/backward propagation. No saved data are edited.
- **Cell 3:** compares existing selected patch versus best single patch and greedy union of two or three patches using only existing geometric metadata. No alternate CT patch voxel data are loaded.
- **Cell 4 (optional):** change `RUN_FULL_DATASET_AUDIT = True` to run on all 1,180 samples, saving reports to `outputs/native_registration/markova_supervision_audit/`. The full run reads the usual selected CT patch for each dataset item, as your earlier loader audit did.

For automated tests, from project root, run:

```powershell
uv run python -m pytest tests/test_markova_supervision_checks.py -q
```

If `pytest` is not part of the current environment, the independent notebook cells can be run without it.

## Correct interpretation

We distinguish three geometric cases for a projected ultrasound descriptor:

1. **Matched:** inside acquired US and inside the selected training CT patch.
2. **Patch-local sink:** inside acquired US but outside that selected CT patch. Such locations may still project **inside the complete CT** and are not globally unmatched.
3. **Ignored:** outside the acquired US volume (not included in the dual-softmax at all).

The audit additionally separates patch-local sink cells into locations *inside* the full CT versus outside its boundaries, based on the approximate reference pose. It computes best-one and greedy-two/three **geometric** patch coverage; it does **not** test a learned descriptor matcher, anatomical kidney coverage, RANSAC or registration accuracy. A multiple-patch union is diagnostic only, not a finished training sampler. The greedy result is not guaranteed optimal.

The mask filtering is performed on descriptor vectors **after** the US encoder, so removed descriptor vectors have zero direct matching gradients. Convolutional receptive fields may still couple nearby features inside the US encoder. This check does not imply such features are entirely invisible to the network.

The existing loss `markova_spatial_loss.py` is **unchanged**. For later training we can call `prepare_patch_supervision()` before the matcher to avoid source-volume-invalid US cells. The choice of patch-local sink supervision is an explicit adaptation of the Markova paper and still needs experimental validation.

## Reporting

- `summary.txt`: totals and distribution of patch coverage.
- `per_sample.csv`: per-frame counts and one/two/three-patch coverage.
- `per_kidney.csv`: condensed grouping by kidney.
- `errors.csv`: generated only if any sample fails the audit.

None of these outputs should be treated as reference ground truth: the available six-point rigid registration is an approximate reference and the anatomical quality of projected descriptor matches has not been demonstrated.
