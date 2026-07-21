# Updated figure generation

Run from the experiment root:

```powershell
python code\visualization\plot_updated_results.py
```

Inputs:

- `results/tables/original_results.csv`
- `results/tables/capacity_matched_random_runs.csv`

Outputs:

- `results/tables/updated_accuracy_summary.csv`
- `results/figures/figure_a_learning_curves.*`
- `results/figures/figure_b_method_heatmap.*`
- `results/figures/figure_caption.txt`

The historical low-capacity Random CG-MLP rows are deliberately excluded and replaced with the completed updated Random CG-MLP results. The parameter-matching protocol is documented separately in the experiment report.
