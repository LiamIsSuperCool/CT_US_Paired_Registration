__Github Link__: https://github.com/LiamIsSuperCool/CT_US_Paired_Registration

**Final report (PDF):** [CT_US_Registration_Final_Report.pdf](CT_US_Registration_Final_Report.pdf)

# Start-up instructions
The following instructions allow you to set up and run the project:
1. If you have not already done this for your computer, install the package manager. This only needs to be done once per computer
         Windows: "winget install --id astral-sh.uv --exact --source winget"
         Linux:   "curl -LsSf https://astral.sh/uv/install.sh | sh"
2. Clone and open the repository
3. Set up the environment by running the following code in your project root: uv sync --locked
4. Select a Python interpreter (easiest to do from VSCode. The Python version used is listed in the .python-version and pyproject.toml)


Work summary (method, results so far and the Nov 16 lab stand-up):
         https://claude.ai/artifact/N5gsx7eYwcsBshh4x7kEuR

# Models
There are 2 models, Model A and Model B. Each model is stored within its own branch.

Although each model is present in its own branch, they have both been merged into the main branch too. Each model has its own instructions on running it and ensuring that they work. Tests of the behaviours will require you to have the trusted dataset. Following the instructions from the section "Start-up instructions" should install all of the basic requirements to run the models. The following sections describe each model's core code and how to run it.

## Model A: 
This implementation reconstructs the registration method proposed by Markova et al. using the TRUSTED dataset. The model training and evaluation are performed through Python scripts in scripts/, while the notebooks in notebooks/ document the experiments and visualize their results.

### Branch
Model A is stored in the branch named ModelA located here: https://github.com/LiamIsSuperCool/CT_US_Paired_Registration/tree/ModelA.

### Instructions
You can run the six notebooks individually, or you can use rebuild_00_overview.ipynb. 

### Training
This implementation reconstructs the registration method proposed by Markova et al. using the TRUSTED dataset. The model training and evaluation are performed through Python scripts in `scripts/`, while the notebooks in `notebooks/` document the experiments and visualize their results.

#### Stage 1: Dataset Preparation
- `build_frames.py`: Generates 11 parallel 2D ultrasound frames per kidney from the original 3D US volumes.
- `build_ct_cache.py`: Resamples and caches CT volumes at a uniform resolution of 1.25 mm.
- `build_training_targets.py`: Generates the reference correspondence information required for descriptor training.

#### Stage 2: Pipeline Validation
- `geometry_audit.py`: Validates spatial coordinates, landmark transformations and reference registration accuracy.
- `frames_qc.py`: Checks the generated US frames for anatomical coverage and image clipping.
- `pose_oracle.py`: Uses known correspondences to determine whether RANSAC can recover the reference transformation independently of descriptor learning.
- `parity_check.py`: Verifies consistency between descriptors extracted from CT training crops and complete CT volumes.
- `memory_check.py`: Evaluates GPU memory requirements and computational feasibility.

#### Stage 3: Single-Kidney Training
The `overfit_one_kidney.py` script tests whether the descriptor networks can learn registration on a single kidney. Several training configurations are evaluated to identify problems with supervision, unmatched descriptors and CT crop coverage before training on multiple patients.

#### Stage 4: Pilot v1
The `pilot.py` script trains the descriptor networks on multiple patients using a training configuration closely following the Markova paper. It evaluates registration on training-reference kidneys and held-out patients to assess generalization.

#### Stage 5: Kidney-Side Analysis
The `side_check.py` script investigates whether incorrect correspondences originate from the patient's opposite kidney.

The `side_prior_eval.py` script restricts CT correspondence candidates to the known scanned side of the body. This reduces incorrect localization to the opposite kidney without retraining the networks.

#### Stage 6: Pilot v2
The `pilot_v2.py` script introduces three main training modifications:

- Sharper spatial correspondence targets using beta = 2 and a 20 mm cut-off.
- Left-right US flip augmentation with corresponding adjustments to the reference transformation.
- Four frames per optimizer update, learning-rate warm-up and cosine decay.

These modifications aim to improve correspondence accuracy, training stability and generalization.

#### Stage 7: Wide-Context Network
The wide-context configuration is trained using `pilot_v2.py --network wide`. It increases the CT descriptor receptive field from approximately 85 mm to 215 mm and increases the training crop size from 224³ to 288³ voxels.

The objective is to determine whether additional anatomical context improves registration on unseen patients.

#### Stage 8: Model Evaluation
- `evaluate_fold1.py`: Evaluates trained checkpoints on the untouched outer test fold.
- `evaluate_sweep.py`: Combines correspondences from multiple US frames to estimate a single registration.
- `constant_baseline.py`: Calculates a reference rotation error using a constant-orientation prediction without image information.

Registration accuracy is evaluated using rotation error, displacement error and the percentage of registrations within 25° and 25 mm.

### Source Files
`rebuild_00_overview.ipynb`: Summarizes the training runs, configurations and experimental outcomes.

`rebuild_01_overfit_one_kidney.ipynb`: Evaluates oracle registration and the four single-kidney training experiments.

`rebuild_02_pilot_v1_paper_recipe.ipynb`: Analyzes the original training configuration and extended training from 30,000 to 60,000 updates.

`rebuild_03_two_kidneys_side_prior.ipynb`: Investigates opposite-kidney matching and evaluates the side prior.

`rebuild_04_pilot_v2_sharp_target_flip.ipynb`: Explains the revised loss, augmentation and learning-rate schedule and analyzes their results.

`rebuild_05_wide_context_network.ipynb`: Compares the original and wider descriptor networks.

`debug_behaviours.ipynb`: Provides exploratory image, landmark, slice-generation and spatial transformation validation.

`markova/networks.py`: Defines the standard and wide-context US and CT descriptor networks.

`markova/matching.py`: Implements descriptor matching, dual-softmax and unmatched correspondence handling.

`markova/loss.py`: Implements Markova-inspired spatial correspondence supervision.

`markova/pose.py`: Implements rigid pose estimation, RANSAC and registration error calculations.

`markova/sampler.py`: Handles training crop selection, frame sampling and data augmentation.

`markova/geometry.py`: Handles reference transformations and physical coordinate conversions.

`markova/frames.py`: Implements US frame extraction and frame geometry.

`markova/ct_cache.py`: Handles cached CT volumes.

`dataset.py`: Discovers paired TRUSTED images.

`registration.py`: Implements landmark-based registration.

`validation.py`: Validates dataset geometry and landmark consistency.

## Model B: 
Running models is done through the Jupyter notebooks in the notebooks folder. The notebooks are relatively light as each model has its behaviours separated into Python scripts throughout the project. To determine which behaviours are most important to the individual model, you must go to that model`s section below.

### Branch
Model B is stored in the branch named ModelB located here: https://github.com/LiamIsSuperCool/CT_US_Paired_Registration/tree/ModelB.

### Instructions
In order to run Model B, you must first open the `main_notebook.ipynb`

### Experiments
__Dataset Creation (Step 1)__: This step creates the dataset of 2D ultrasound images from the TRUSTED 3D volume. This process takes a long time to generate depending on the number of slices per US volume you make.

__Baseline Model (Step 2)__: This creates the baseline model described in the report.

__Experiment 2 - Multi-Patch Supervision (Steps 3-6)__: This introduces two CT patches during training from the baseline to increase the anatomical coverage of the corresponding ultrasound frame.

__Experiment 3 - Global Negative Sampling (Steps 7-9)__: Introduces negative CT patches from the complete CT volume, outside a 25mm exclusion region.

__Experiment 4 - Hard-negative Mining (Steps 10-12)__: Extends global negative sampling by evaluating 3 candidate negative CT patches.

__Experiment 5 - Correspondence and Geometry Analysis (Step 13)__: Evaluates descriptor matching independently of model training.

__Experiment 6 - Top-K Geometric Matching (Step 14)__: Investigates whether considering multiple potential CT correspondences per US descriptor improves registration. The experiment compares top-1, top-5 and top-10 candidate matching using geometric constraints and RANSAC, without retraining the models.

__Experiment 7 - Multiscale Anatomical Context (Steps 15–16)__: Introduces dilated convolutions into both descriptor networks to increase their receptive fields without reducing the descriptor resolution.

__Experiment 8 - Pose-aware Ranking Loss (Steps 17–19)__: Introduces an additional training loss that compares the descriptor-matching scores of the reference transformation against randomly perturbed transformations.

### Source Files
All files are relative to the path __src/ctus__.
This list is a collection of the most important source files for Model B:

`preprocessing/slice_generator.py`: Generates randomized 2D US slices and their spatial metadata.

`preprocessing/ct_preprocessing.py`: Loads and preprocesses native-resolution CT volumes and extracts CT patches.

`data/pair.py`: Establishes paired image geometry and reference transformations.

`data/paired_dataset.py`: Constructs training samples and patient-level dataset splits.

`data/global_negative_dataset.py`: Samples spatially separated negative CT patches.

`data/hard_negative_dataset.py`: Generates candidate patches for hard-negative mining.

`models/markova/markova_encoders.py`: Defines the 2D US and 3D CT descriptor networks.

`models/markova/markova_matching.py`: Implements descriptor similarity and dual-softmax matching.

`models/markova/markova_spatial_loss.py`: Calculates the spatial correspondence loss.

`models/markova/markova_contrastive_loss.py`: Calculates the contrastive learning loss.

`models/markova/markova_hard_negative_mining.py`: Ranks and selects confusing negative candidates.

`models/markova/markova_pose_ranking.py`: Implements pose-aware ranking loss.

`models/markova/markova_run_utils.py`: Provides training utilities, RANSAC and geometric calculations.

`training/train_markova.py`: Controls model training and checkpoint generation.

`evaluation/evaluate_markova.py`: Performs global registration and evaluates predicted transformations.

`evaluation/ct_sliding_window.py`: Extracts descriptors across complete CT volumes.

`evaluation/geometry_topk.py`: Implements multi-candidate geometric pose estimation.
