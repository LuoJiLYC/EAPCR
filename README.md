# EAPCR

Official experiment code and data archive for **"Exposure and Efficient Sampling for Predictive Modeling without a Reliable Feature Relational Prior."**

Embedding--Attention--Permuted-CNN--Residual (EAPCR) is a neural architecture for prediction tasks in which a reliable feature relational prior (FRP) is unavailable. The model aligns heterogeneous feature states in a shared embedding space, exposes pairwise relations as an interaction surface, samples complementary neighborhoods from the original and deterministically permuted surfaces with convolutional operators, and retains direct feature information through a residual pathway.

This repository contains the experiments reported in the paper, including controlled image reindexing, heterogeneous scientific and tabular benchmarks, synthetic interaction recovery, architecture comparisons, module-reuse studies, and scientific or engineering applications.

## Repository structure

```text
.
|-- 01_iamge_tasks/           # Controlled invertible image-reindexing task
|-- 02_science_tasks/         # Heterogeneous scientific and tabular prediction benchmarks
|-- 03_interaction_recovery/  # Controlled recovery of known positive-gain feature pairs
|-- 04_cg-mlp/                # Feature-organization and sample-efficiency comparison
|-- 05_eapcr-ae/              # EAPCR module reuse in reconstruction-based anomaly detection
|-- 06_lstm-eapcr/            # EAPCR module reuse in multi-sensor sequence fusion
|-- 07_microfluidic/          # Microfluidic prediction application
|-- 08_protein/               # Davis protein--ligand binding-affinity application
`-- 09_electricity/           # Electricity-load and electricity-price forecasting applications
```

## Environment

The archive is organized as independent experiment folders rather than as an installable Python package. The scripts were developed with Python and PyTorch; CUDA is recommended for the neural experiments. Python 3.10 is a practical starting point.

Create an isolated environment and install the common dependencies:

```bash
conda create -n eapcr python=3.10 -y
conda activate eapcr

# Install the PyTorch build appropriate for your CUDA version first.
pip install torch torchvision
pip install numpy pandas scipy scikit-learn matplotlib seaborn pillow \
  opencv-python tqdm imbalanced-learn xgboost lightgbm catboost \
  dcor pyod torchmetrics openpyxl datasets evaluate pytz

# Install a TabPFN release and checkpoint compatible with TabPFN v2.
pip install tabpfn
```

Different experiments use different subsets of these packages. The repository currently preserves the original experiment environments and does not provide a single pinned dependency lock file. The TabPFN results reported in the paper use **TabPFN v2**, not the newer default TabPFN v2.5/v2.6 models. When using a current TabPFN package, select the v2 model checkpoint explicitly or install a release whose default model is TabPFN v2. CUDA-enabled PyTorch should be installed according to the local hardware.

## Running experiments

Run a script from its own directory because several modules use paths relative to the current working directory. Configuration-only experiments expose dataset paths and hyperparameters in `config.py`.

### Synthetic interaction recovery

The quick mode is the smallest self-contained smoke test:

```bash
cd 03_interaction_recovery/code/EAPCR
python run.py --quick --out quick_results
```

For the released-scale defaults:

```bash
python run.py --seeds 5 --epochs 10 --out results
```

Detailed data and output definitions are provided in [`03_interaction_recovery/README.md`](03_interaction_recovery/README.md).

### Controlled relational-prior mismatch task

The image experiments are not conventional image-classification benchmarks. A fixed invertible reindexing preserves the represented pixel values and class labels while transforming native spatial adjacency. Comparing the original and shuffled layouts provides a controlled test of relational-prior mismatch: a predefined spatial relation that is appropriate for the original layout need not remain valid after an information-preserving relation transformation.

The configurations currently retain the absolute data paths used on the original training server (for example, `/data/luyuchao/...`). Before running a task, change `train_path`, `val_path`, and `test_path` in its `config.py` to the corresponding files under `01_iamge_tasks/data/`. Some baseline scripts also define their dataset path near the bottom of the file.

### Heterogeneous scientific and tabular benchmarks

Select a task and method, verify its `config.py`, and run the local entry point. For example:

```bash
cd 02_science_tasks/01_HeartD/06_eapcr
python main.py
```

### Davis protein--ligand affinity

Run one model/seed pair on a selected GPU:

```bash
cd 08_protein
python train_seed.py --model eapcr --seed 47 --gpu 0
python train_seed.py --model eacr  --seed 47 --gpu 0
python summarize.py
```

The released protocol uses seeds 47--51 and reports the fixed final epoch 2000. The shell launchers in this directory provide examples for distributing paired runs across GPUs.

### Electricity forecasting

Run only the final configurations for five seeds:

```bash
cd 09_electricity/load_prediction
python code/load_experiments.py --only L12_final_no336 --seeds 0,1,2,3,4

cd ../price_prediction
python code/price_experiments.py --only P10_dual_anchor_final --seeds 0,1,2,3,4
```

Omit `--only` to execute the full modeling ladder. Existing successful rows are skipped unless `--force` is supplied. Per-run records are written to `results/raw/experiment_runs.csv`, and aggregated results are written to `results.csv`.

## Large data files

`06_lstm-eapcr/swat/data/SWaT_train.csv` is 184,872,960 bytes (176.31 MiB) and is tracked with Git LFS because it exceeds GitHub's regular 100 MiB per-file limit.

Install Git LFS before cloning the repository:

```bash
git lfs install
git clone <repository-url>
```

For an existing clone that contains only the LFS pointer, run `git lfs pull` to download the data file.
