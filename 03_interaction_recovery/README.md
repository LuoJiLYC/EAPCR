# Synthetic interaction-recovery experiment

This self-contained experiment tests whether EAPCR recovers eight known positive-gain interaction pairs in a 60-feature binary classification problem, under the generation order and a fixed alternative feature order.

## Contents

- `data/`: deterministic source data and the fixed reordered-layout manifest.
- `code/`: generation, training, attribution, analysis, audit, and unified reproduction scripts.
- `results/manuscript_reference/`: archived manuscript-reference results.
- `results/reproduction_20260720/`: independent ten-seed reproduction.
- `results/analysis/`: artifact audit, interaction metrics, and verification summaries.

## Environment

```bash
conda env create -f code/environment.yml
conda activate eapcr310-repro
```

## Verify or analyze archived results

Run from `03_interaction_recovery/`:

```bash
python code/reproduce.py verify
python code/reproduce.py analyze
```

Both commands audit the packaged data and recompute aggregate interaction metrics. `verify` checks the default `results/reproduction_20260720` run against the saved reference tolerances.

## Rerun training

Two GPUs in parallel:

```bash
python code/reproduce.py train --device-original cuda:0 --device-reordered cuda:1 --output results/reproduction_new --analysis-output results/analysis_new
```

Add `--serial` to run the two layouts sequentially. The command refuses to overwrite a non-empty output directory. The final protocol uses 10 seeds, 20 epochs, 20,000 training samples, and 5,000 test samples per seed.
