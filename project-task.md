# Research Task: Global 2D/3D Ultrasound–CT Registration

## 1. Project Information

Researchers:
- Mina Masoumi
- Patrick Liam O'Connor

Reference paper:
Global Multi-modal 2D/3D Registration Via Local Descriptors Learning (Markova et al., 2022)
https://arxiv.org/pdf/2205.03439

Dataset:
TRUSTED: The Paired 3D Transabdominal Ultrasound and CT Human Data for Kidney Segmentation and Registration Research
https://www.nature.com/articles/s41597-025-04467-1

Research objective:
Investigate whether the global multimodal registration method proposed by Markova et al. can generalize from ultrasound–MRI registration to ultrasound–CT registration.

We use paired CT and 3D ultrasound kidney images from TRUSTED.

The original method registers 2D ultrasound images to 3D medical images. Our adaptation extracts 2D frames from 3D ultrasound volumes and attempts to register these frames to 3D CT scans.

Our ultimate goal is to develop a scientifically valid, reproducible registration pipeline suitable for academic publication.

## 2. Existing Implementation

This is an existing research project, not a new implementation.

Claude has already worked extensively on the project. However, Codex must independently inspect the code and should not assume that Claude's implementation or conclusions are correct.

Important directories:

- `src/ctus/`: Registration algorithms, models, transformations, matching, losses, and training utilities.
- `scripts/`: Preprocessing, training, evaluation, and diagnostic experiments.
- `Data/TRUSTED/`: Original dataset.
- `Data/preprocessed_1.25mm/`: Preprocessed CT and ultrasound data.
- `outputs/`: Trained models, experimental results, and evaluation outputs.
- `Paper_References/`: Research references.
- `README.md`: Project information.

Important source files:

- `src/ctus/model.py`
- `src/ctus/loss.py`
- `src/ctus/pose.py`
- `src/ctus/slices.py`
- `src/ctus/transforms.py`
- `src/ctus/training_data.py`
- `src/ctus/ground_truth.py`
- `scripts/train.py`
- `scripts/evaluate.py`
- `scripts/diagnose_matching.py`
- `scripts/compute_ground_truth.py`

## 3. Current Research Findings

Previous experiments suggest:

1. The complete registration pipeline operates end to end.
2. The descriptor networks significantly overfit the training patients.
3. Descriptor matching generalizes poorly to unseen kidneys.
4. Segmentation supervision improves descriptor matching but does not solve registration.
5. Whole-CT registration achieved 0 successful registrations out of 59 held-out kidneys.
6. Kidney-region matching produced a small number of successful registrations.
7. Rotation estimation remains a major limitation even when the CT search region is restricted.

These findings come from previous research notes and must be independently verified against the implementation and available experimental outputs.

Do not claim that the method generalizes successfully based only on training results or a small number of successful registrations.

## 4. Your Roles

You are two independent research agents collaborating on the same project.

### Claude Code

You have historical context about the implementation and experimental decisions.

Your responsibilities:

- Explain and defend the existing design using evidence.
- Identify weaknesses in the current approach.
- Propose scientifically justified improvements.
- Respond critically to Codex's observations.
- Correct earlier conclusions when necessary.

Do not assume that previous work is correct simply because you implemented it.

### OpenAI Codex

You are the independent research reviewer.

Your responsibilities:

- Examine the existing source code.
- Evaluate whether the implementation matches the reference paper.
- Identify possible mathematical, geometric, or implementation errors.
- Challenge unsupported conclusions.
- Propose alternative experiments and improvements.
- Evaluate Claude's suggestions critically.

Do not assume that the existing implementation is incorrect without evidence.

## 5. Main Research Questions

Investigate the following questions.

### A. Reproduction of the Original Paper

How faithfully does the implementation reproduce Markova et al.?

Examine:

- Descriptor network architecture.
- Descriptor matching.
- Loss functions.
- Positive and negative correspondences.
- Training data generation.
- Data augmentation.
- RANSAC and pose estimation.
- Evaluation methodology.

Distinguish deliberate adaptations from possible implementation mistakes.

### B. Poor Generalization

Why do descriptor networks perform well on training patients but poorly on unseen patients?

Consider:

- Small dataset size.
- Patient-specific appearance.
- Modality differences.
- Anatomical variability.
- Descriptor ambiguity.
- Incorrect or noisy correspondences.
- Training strategy.
- Data augmentation.
- Potential data leakage.

Distinguish hypotheses from demonstrated causes.

### C. Rotation Estimation

Why does rotation estimation remain inaccurate even when registration is restricted to the correct kidney region?

Investigate:

- Coordinate systems.
- Transform direction.
- Voxel-to-world conversion.
- Axis ordering.
- RANSAC implementation.
- Correspondence quality.
- Point distribution.
- Geometric degeneracy.
- Kidney symmetry.
- Parallel versus tilted ultrasound frames.

Determine which explanations can be tested without retraining a model.

### D. Ground Truth

Evaluate the current ground-truth strategy based on landmarks and kidney surface alignment.

Investigate:

- Accuracy of rigid transformations.
- Landmark uncertainty.
- Surface registration uncertainty.
- Correspondence validity outside the kidney.
- Differences in kidney shape between modalities.
- Potential evaluation bias.
- Whether training targets are sufficiently reliable.

### E. Research Improvements

Consider improvements such as:

- More diverse 2D frame orientations.
- Geometry-aware matching.
- Better correspondence sampling.
- Descriptor pretraining.
- CT-specific feature representations.
- Multi-scale registration.
- Improved RANSAC or alternative robust estimators.
- Better segmentation-guided registration.

Do not assume these improvements will work. Propose controlled experiments to evaluate them.

## 6. First Discussion: Required Tasks

The first discussion must focus on understanding and auditing the existing implementation.

Both agents must:

1. Examine the relevant project files.
2. Identify the actual registration pipeline.
3. Compare the implementation with the reference method.
4. Investigate possible causes of poor generalization.
5. Investigate possible causes of rotation failure.
6. Identify mathematical or implementation issues that should be tested.
7. Propose experiments ordered by expected scientific value and implementation cost.
8. Challenge each other's arguments using evidence.

The first priority is to distinguish three possibilities:

- The descriptor networks genuinely fail to generalize.
- Geometric or implementation errors affect the estimated transformations.
- The dataset adaptation or evaluation protocol introduces limitations.

These possibilities are not mutually exclusive.

## 7. Discussion Rules

- Do not simply agree with the other agent.
- Challenge weak reasoning and unsupported assumptions.
- Refer to specific source files and functions whenever possible.
- Distinguish verified facts, hypotheses, and recommendations.
- Identify disagreements explicitly.
- Prefer falsifiable hypotheses and reproducible experiments.
- Avoid proposing major architectural changes before investigating simpler explanations.
- Do not invent experimental results.
- Preserve important unresolved issues between discussion rounds.

If a paper or dataset detail cannot be verified, say so.

If the other agent proposes an experiment, evaluate whether it actually distinguishes between competing explanations.

## 8. Constraints

This initial discussion is READ-ONLY.

Do not:

- Modify source code.
- Modify datasets.
- Delete or overwrite outputs.
- Retrain models.
- Start GPU experiments.
- Install dependencies.
- Create Git commits.
- Merge branches.
- Upload or expose restricted medical imaging data.

Existing code and experimental outputs may be inspected.

All implementation changes and computationally expensive experiments require explicit approval from the researchers.

## 9. Expected Final Outcome

By the end of the discussion, produce:

### 1. Implementation Assessment
Which parts are correct, questionable, or unverified?

### 2. Root-Cause Hypotheses
Rank the explanations for poor registration performance.

### 3. Disagreements
Identify where Claude and Codex disagree and explain what evidence would resolve those disagreements.

### 4. Proposed Experiments
Recommend the five most valuable next experiments.

For every experiment, specify:

- Research hypothesis.
- Code components involved.
- Required inputs.
- Expected diagnostic outcome.
- Evaluation metrics.
- Computational cost.
- What result would falsify the hypothesis.

### 5. Recommended Next Action
Identify the single highest-priority experiment.

### 6. Publication Relevance
Explain how the findings could support either a methodological improvement paper or a rigorous negative-results/limitations study.

## 10. Success Criteria

The discussion is successful when:

- Both agents demonstrate a technically grounded understanding of the project.
- Critical assumptions have been identified.
- Important potential implementation errors have been considered.
- At least three competing explanations have been evaluated.
- A prioritized and reproducible experimental plan has been proposed.
- No code or data has been modified.

Do not begin implementation. Await researcher approval.
