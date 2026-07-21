# Controlled image-reindexing experiments

This experiment compares original and deterministically reindexed image representations. Reindexing is invertible: pixel values and labels are preserved while native spatial adjacency is changed, creating a controlled relational-prior mismatch rather than a conventional image benchmark.

## Contents

- `data/`: tabularized train/validation/test files for CIFAR-10, STL-10, ImageNet10, and TF Flowers at four- and eight-level quantization.
- `<dataset>_<level>/`: original-layout code.
- `<dataset>_<level>_shuffled/`: fixed reindexed-layout code.
- Each task contains `dl/` for MLP/EAPCR, `ml/` for tree ensembles, `image_models/` for VGG16/ResNet50, and `tabpfn/` for TabPFN.
- `output/` and the root CSV files contain the archived run-level and aggregate results.

## Environment

Use Python 3.10 and install a CUDA-compatible PyTorch build first. The complete method set additionally requires torchvision, NumPy, pandas, scikit-learn, matplotlib, seaborn, Pillow, XGBoost, LightGBM, CatBoost, and a TabPFN v2-compatible installation.

## Configure data paths

The archived `config.py` files preserve absolute paths from the original server. Before running, replace `train_path`, `val_path`, and `test_path` with matching files under this directory's `data/` folder. Check the TabPFN and image-model scripts in the same way.

## Run one task

For the original four-level CIFAR-10 representation:

```bash
cd 01_iamge_tasks/cifar10_4level/dl
python main.py

cd ../ml
python main.py

cd ../tabpfn
python tabpfn_clf.py

cd ../image_models
python vgg16.py
python resnet50.py
```

Use the corresponding `_shuffled` directory for the paired reindexed representation. Keep the dataset split and method settings identical when comparing the two layouts. The consolidated archive is `results.csv`.
