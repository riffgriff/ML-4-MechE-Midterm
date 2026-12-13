# ME 8813 Final Project — Wind-tunnel acoustics (Group 2)

**Research question:** Does increasing model flexibility reduce noise-prediction errors in particular frequency bands on unseen wind-tunnel configurations?

- **Data:** NASA Airfoil Self-Noise (UCI 291, DOI 10.24432/C5VW2C), wind-tunnel measurements.
- **Development set:** 1195 observations from 84 configurations.
- **Test set:** 308 observations from 22 configurations.
- **Validation:** 5 grouped cross-validation folds within the development set.

A configuration is defined by angle of attack, chord length, free-stream velocity and displacement thickness. Measurements at different frequencies from the same configuration always remain together.

## Files

| File | Purpose |
|---|---|
| `data_and_split.py` | Data loading, grouped splitting and standardization |
| `models.py` | Regression, polynomial models, interactions, PCA, MLP, Bayesian regression and SVD |
| `select_regression.py` | Regression model selection using development data |
| `select_mlp.py` | MLP hyperparameter selection using development data |
| `evaluate_test.py` | Final evaluation of the selected models on the test set |
| `plots.py` | Figure generation |
| `study_one_fold.py` | Example of one grouped cross-validation fold |

## Results

| Folder | Content |
|---|---|
| `results/validation/` | Cross-validation results and selected settings |
| `results/test/` | Final test results |
| `results/figures/` | Generated figures |

## How to run

From the repository root:

```bash
python -m final.data_and_split
python -m final.study_one_fold
python -m final.select_regression
python -m final.select_mlp
python -m final.evaluate_test
```
