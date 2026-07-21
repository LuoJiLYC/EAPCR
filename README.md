# EAPCR

Official experiment archive for **“Exposure and Efficient Sampling for Predictive Modeling without a Reliable Feature Relational Prior.”**

This release is synchronized with the organized experiment snapshot dated 2026-07-20. It contains the data, executable code, and saved results needed to inspect or reproduce each experiment. Internal technical reports are maintained separately and are not part of this GitHub repository.

## Repository structure

| Directory | Experiment |
|---|---|
| `01_iamge_tasks/` | Controlled invertible image reindexing |
| `02_science_tasks/` | Scientific and tabular benchmarks |
| `03_interaction_recovery/` | Synthetic interaction recovery |
| `04_cg-mlp/` | CG-MLP feature organization and capacity controls |
| `05_eapcr-ae/` | EAPCR module reuse for anomaly detection |
| `06_lstm-eapcr/` | EAPCR module reuse for multivariate sequence classification |
| `07_microfluidic/` | Microfluidic regression |
| `08_protein/` | Davis protein–ligand affinity prediction |
| `09_electricity/` | Electricity load and price forecasting |
| `10_parity/` | Eight synthetic parity experiment families |

Each directory has its own `README.md` with the environment, working directory, commands, outputs, and protocol-specific notes. Run scripts from the directory stated in that README because several archived implementations use paths relative to the current working directory.

## Environment

The repository is an experiment archive, not a single installable Python package. Use a separate environment for each experiment when an `environment.yml` or `requirements.txt` is provided. Python 3.10 and a CUDA-enabled PyTorch build are the common baseline.

The scientific-task and microfluidic TabPFN results used **TabPFN v2**. A current TabPFN installation may select a newer checkpoint by default, so select a v2-compatible package and checkpoint when reproducing those results.

## Running experiments

Start with the README in the target directory. Useful verification entry points include:

```bash
python 02_science_tasks/code/validate_package.py
python 03_interaction_recovery/code/reproduce.py verify
python 08_protein/code/verify_artifacts.py
python 09_electricity/scripts/verify_reproduction.py
python 10_parity/verify_package.py
```

These commands validate packaged artifacts; full training commands and expected output locations are documented per experiment.

## Large data files

`06_lstm-eapcr/swat/data/SWaT_train.csv` is tracked with Git LFS because it exceeds GitHub’s regular 100 MiB file limit.

```bash
git lfs install
git clone https://github.com/LuoJiLYC/EAPCR.git
cd EAPCR
git lfs pull
```

## Citation

Please cite the associated EAPCR paper when using this archive. The final bibliographic record will be added after publication.

## License

Third-party code and datasets retain their original licenses and terms. Check the source-specific files and dataset providers before redistribution or commercial use.
