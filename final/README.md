# ME 8813 Final Project — Wind-tunnel acoustics (Group 2)

**Question.** Does increasing model flexibility reduce noise-prediction errors in particular
frequency bands on unseen wind-tunnel configurations?

- **Data:** NASA Airfoil Self-Noise (UCI 291, DOI 10.24432/C5VW2C), wind-tunnel measurements.
- **Split:** the Midterm grouped split from `student_support/shared/project_2_metadata.json`.
  - 1195 development observations (84 configurations), with 5 grouped CV folds.
  - 308 test observations (22 configurations).
  - A configuration is defined by angle, chord, velocity and displacement thickness; its 8–19
    frequencies always stay together.

## Files: what to study and what is only used to run the experiments

**Study these files (the machine-learning part):**

| File | Content |
|---|---|
| `data_and_split.py` | Data loading, wind-tunnel configurations, grouped split with safety checks, standardization with training statistics |
| `models.py` | All models: OLS/Ridge, Carina's additive polynomial, interaction terms, PCA scores, grouped cross-validation, the MLP and its training loop, Bayesian regression, SVD diagnostics |
| `study_one_fold.py` | Learning example: one fold done slowly (Ridge, interactions, MLP). No study results |

**Experiment scripts (only need to know what they do):**

| File | Content |
|---|---|
| `select_regression.py` | Stage 1, development only: Ridge, 243 additive polynomials, interactions, SVD conditioning, PCA, Bayesian validation coverage |
| `select_mlp.py` | Stage 2, development only: staged MLP study (architecture × activation, optimizers, weight decay, batch size, PCA inputs) with a cache of finished runs |
| `evaluate_test.py` | Stage 3: the frozen models are refitted on the development data and evaluated **once** on the test set |
| `plots.py` | Matplotlib figures only |

**Results:**

| Folder | Content |
|---|---|
| `results/validation/` | Development-only results (CSV and JSON). `selection_*.json` contain the selected settings |
| `results/test/` | Test results, written only by `evaluate_test.py` |
| `results/figures/` | All figures (PNG + PDF) |

## How to run (macOS, Python 3.12)

From the repository root (the folder that contains `final/`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r final/requirements.txt
.venv/bin/python -m final.data_and_split       # data and split checks only
.venv/bin/python -m final.study_one_fold       # learning example, ~10 s
.venv/bin/python -m final.select_regression    # ~5 s
.venv/bin/python -m final.select_mlp           # ~1 h on CPU without the cache, seconds with it
.venv/bin/python -m final.evaluate_test        # ~1 min
```

Use `python -m final.<script>` from the repository root. `python final/<script>.py` fails
because of the package imports.

Seeds 8813, 42 and 2026 are fixed in `data_and_split.py`. All finished MLP cross-validation runs
(155 configuration x seed runs, 5 folds each) are included in
`results/validation/mlp_cv_runs_cache.json`, so `select_mlp` rebuilds every table and figure in seconds
without training. Delete that file to recompute everything from scratch (about one hour on a laptop CPU).

## Original code of the teammates

`original/main_original.py` is an unmodified copy of `final/main.py` from `main` (commit `0b7a984`):
Griffin's MLP prototype and Carina's additive-polynomial search. It is kept for reference only and is
not imported by the study. Their functions are reused verbatim in `data_and_split.py` and `models.py`;
the only logic change is in `train_MLP`, which now monitors a validation set (never the test set),
lets the optimizer be chosen and returns the loss curves. Two unused helpers (`train_test_split`,
`make_group_folds`) are not used by the study and remain in the archived copy.
