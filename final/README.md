# ME 8813 Final Project — Wind-tunnel acoustics (Group 2)

**Question.** Does increasing model flexibility reduce noise-prediction errors in particular
frequency bands on unseen wind-tunnel configurations?

Data: NASA Airfoil Self-Noise (UCI 291, DOI 10.24432/C5VW2C), wind-tunnel measurements.
Split: the Midterm grouped split from `student_support/shared/project_2_metadata.json`.
- 1195 development observations (84 configurations), with 5 grouped CV folds.
- 308 test observations (22 configurations).

A configuration is defined by angle, chord, velocity and displacement thickness. All of its
frequencies always stay together.

## Files

| File | Role |
|---|---|
| `main.py` | Shared functions: data and split, metrics, Ridge, the polynomial helpers (Carina), interaction terms, MLP and training loop (Griffin, modified), Bayesian regression, PCA |
| `select_regression.py` | Stage 1, development only: Ridge, additive polynomials, interactions, SVD conditioning, PCA + Ridge, Bayesian validation coverage |
| `select_mlp.py` | Stage 2, development only: staged MLP study (optimizer, architecture, activation, weight decay, batch size, PCA inputs) |
| `evaluate_test.py` | Stage 3: frozen models are refitted on development and evaluated **once** on the test set |
| `plots.py` | Matplotlib helpers used by the three stages |
| `results/validation/` | Development-only results (CSV/JSON) |
| `results/test/` | Test results, written only by `evaluate_test.py` |
| `results/figures/` | All figures (PNG + PDF) |

## How to run (macOS, Python 3.12)

From the repository root (the folder that contains `final/`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r final/requirements.txt
.venv/bin/python -m final.main                 # data and split checks only
.venv/bin/python -m final.select_regression    # ~5 s
.venv/bin/python -m final.select_mlp           # ~30-40 min on CPU (cached afterwards)
.venv/bin/python -m final.evaluate_test        # ~2 min
```

Use `python -m final.<script>` from the repository root. Running `python final/main.py`
fails because of the package import.

Seeds 8813, 42 and 2026 are fixed in `main.py`. Finished MLP cross-validation runs are
cached in `results/validation/mlp_cv_runs_cache.json`. Delete that file to recompute
everything from scratch.
