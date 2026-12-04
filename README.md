# Start-up instructions
The following instructions allow you to setup and run the project:
1. If you have not already done this for your computer, install the package manager. This only needs to be done once per computer
         Windows: "winget install --id astral-sh.uv --exact --source winget"
         Linux:   "curl -LsSf https://astral.sh/uv/install.sh | sh"
2. Clone and open the repository
3. Set up the environment by running the following code in your project root: uv sync --locked
4. Select a python interpreter (easiest to do from VSCode. The python version used is listed in the .python-version and pyproject.toml)


Work summary (method, results so far and the Nov 16 lab stand-up):
         https://claude.ai/artifact/N5gsx7eYwcsBshh4x7kEuR

# Models
There are 2 models, Model A and Model B. Each model is stored within its own branches.

Although each model is present in its own branch, they have both been merged into the main branch too. Each model has its own instructions on running it and ensuring that they work. Tests of the behaviours will require you to have the trusted dataset. Following the instructions from the section "Start-up instructions" should install all of the basic requirements to run the models. The following sections describe each model's core code and how to run it.

Running models is done through the Jupyter notebooks in the notebooks folder. The notebooks are relatively light as each model has its behaviours separated into Python scripts throughout the project. To determine which behaviours are most important to the individual model, you must go to that model's section below. 

## Model A: 
## Model B: 
### Branch
Model B is stored in the branch named ModelB.

### Instructions
In order to run Model B you must first open the main_notebook.ipynb

#### Experiments
__Dataset Creation (Step 1)__: This step creates the dataset of 2D ultrasound images from the TRUSTED 3D volume. This process takes a long time to generate depending on the number of slices per US volume you make.
__Baseline Model (Step 2)__: This creates the baseline model described in the report.
__Experiment 2 - Multi-Patch Supervision (Steps 3-6)__: This introduces two CT patches during training from the baseline to increase the anatomical coverage of the corresponding ultrasound frame.
__Experiment 3 - Global Negative Sampling (Steps 7-9)__: Introduces negative CT patches from the complete CT volume, outside a 25mm exclusion region.
__Experiment 4 - Hard-negative Mining (Steps 10-12)__: Extends global negative sampling by evaluating 3 candidate negative CT patches.
__Experiment 5 - Correspondence and Geometry Analysis (Step 13)__: Evaluates descriptor matching independently of model training. Known
__Experiment 6 - Top-K Geometric Matching (Step 14)__: Investigates whether considering multiple potential CT correspondences per US descriptor improves registration. The experiment compares top-1, top-5 and top-10 candidate matching using geometric constraints and RANSAC, without retraining the models.
__Experiment 7 - Multiscale Anatomical Context (Steps 15–16)__: Introduces dilated convolutions into both descriptor networks to increase their receptive fields without reducing the descriptor resolution.
__Experiment 8 - Pose-aware Ranking Loss (Steps 17–19)__: Introduces an additional training loss that compares the descriptor-matching scores of the reference transformation against randomly perturbed transformations.
