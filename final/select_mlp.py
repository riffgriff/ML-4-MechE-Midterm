"""Stage 2 - MLP study with grouped cross-validation (DEVELOPMENT DATA ONLY).

Run from the repository root:   python -m final.select_mlp
(about one hour on a laptop CPU; every finished training run is cached in
results/validation/mlp_cv_runs_cache.json, so an interrupted run can simply be restarted)

How one MLP configuration is scored (Ch. 5 notes p. 9, Ch. 5 guided exercise Step 4):
  - for each of the 5 official grouped folds, train on the fold's training
    configurations for max_epochs epochs and record the validation error after every epoch;
  - pool the validation squared errors of the 5 folds -> one validation curve (dB);
  - repeat with 3 seeds fixed in advance and average the 3 curves;
  - the selected number of epochs E* is the minimum of the averaged curve, and the
    CV RMSE of the configuration is the averaged curve at E*.
  The final model (evaluate_test.py) is retrained on ALL development data for E* epochs,
  so neither early stopping nor any other choice ever looks at the test set.

Stages (decided before running; no architecture gets special treatment):
  A  architecture x activation: single hidden layers of 8, 16, 32, 64 neurons (the width
     sweep of the Ch. 5 guided exercise, Task 1) and two hidden layers 8-8, 16-16, 32-32,
     each with ReLU (course exercises) and tanh (Griffin's prototype). Optimizer Adam (HW3),
     weight decay 1e-4, batch 128. Each combination gets its own learning rate from
     {1e-3, 3e-3, 1e-2} (1 seed), then 3 seeds at that learning rate.
     -> "A-best" (lowest CV) and "A-parsimonious" (parsimony rule below).
  B  optimizer: SGD, Adam and AdamW for A-best and A-parsimonious, each optimizer with its
     own learning-rate grid (1 seed), then 3 seeds at its best rate.
  C  weight decay {0, 1e-4, 1e-3, 1e-2} and D batch size {32, 64, 128} for both candidates.
  Final rule over every configuration run with 3 seeds:
    "best"          = lowest mean CV RMSE
    "parsimonious"  = fewest parameters with CV MSE <= 1.10 x best CV MSE
                      (course parsimony rule, Ch. 3 guided exercise Step 9, p. 11)
  E  the best configuration with PCA inputs (5, 4, 3 components).
Griffin's prototype (5-32-32-1, tanh, AdamW, lr 1e-3) is also scored as a reference only.
A staged search is NOT a guarantee of the global optimum: hyperparameters interact.
"""
import csv
import json
import os

import numpy as np
import torch

from final import main as fm
from final import plots

CACHE_FILE = os.path.join(fm.VALIDATION_DIR, "mlp_cv_runs_cache.json")

# Griffin's prototype, scored only as a reference (not used as a starting point)
GRIFFIN_PROTOTYPE = {"hidden": [32, 32], "activation": "tanh", "optimizer": "AdamW",
                     "learn_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 2000}
# common settings of stage A (Adam with weight decay 1e-4 as in HW3)
STAGE_A = {"optimizer": "Adam", "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 2000}
ARCHITECTURES = [[8], [16], [32], [64], [8, 8], [16, 16], [32, 32]]
ACTIVATIONS = ["relu", "tanh"]
LEARNING_RATES = {"SGD": [0.03, 0.1, 0.3], "Adam": [1e-3, 3e-3, 1e-2], "AdamW": [1e-3, 3e-3, 1e-2]}
WEIGHT_DECAYS = [0.0, 1e-4, 1e-3, 1e-2]
BATCH_SIZES = [32, 64, 128]


def config_key(config, seed, pca_k=None):
    return json.dumps({"config": config, "seed": seed, "pca_k": pca_k}, sort_keys=True)


def describe(config):
    hidden = "-".join(str(h) for h in config["hidden"])
    return (f"5-{hidden}-1 {config['activation']} {config['optimizer']} lr={config['learn_rate']:g} "
            f"wd={config['weight_decay']:g} bs={config['batch_size']}")


class MLPStudy:
    # Keeps the data, the folds and the cache of finished cross-validation runs.

    def __init__(self):
        X_full, b_full, encoded, metadata = fm.pull_dataset()
        self.X = X_full                      # (5 x 1503), course orientation
        self.b = b_full.ravel()
        dev_idx, test_idx, folds, groups = fm.official_grouped_split(metadata)
        fm.check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
        self.folds = folds                   # only development indices are inside the folds
        self.cache = {}
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE) as fh:
                self.cache = json.load(fh)
        self.summary = []                    # one row per evaluated configuration

    def run_one(self, config, seed, pca_k=None):
        key = config_key(config, seed, pca_k)
        if key not in self.cache:
            transform = fm.pca_transform(pca_k) if pca_k is not None else None
            result = fm.cv_curve_mlp(config, self.X, self.b, self.folds, seed, input_transform=transform)
            self.cache[key] = {"val": np.round(result["val_rmse_curve"], 5).tolist(),
                               "train": np.round(result["train_rmse_curve"], 5).tolist(),
                               "n_parameters": result["n_parameters"], "seconds": result["seconds"]}
            os.makedirs(fm.VALIDATION_DIR, exist_ok=True)
            with open(CACHE_FILE, "w") as fh:
                json.dump(self.cache, fh)
        return self.cache[key]

    def evaluate(self, config, seeds, stage, pca_k=None):
        runs = [self.run_one(config, s, pca_k) for s in seeds]
        val = np.array([r["val"] for r in runs], dtype=float)       # (n_seeds x epochs)
        train = np.array([r["train"] for r in runs], dtype=float)
        val[~np.isfinite(val)] = np.inf                              # a diverged run never wins
        mean_val = val.mean(axis=0)
        e_star = int(np.argmin(mean_val))                            # index; epochs counted from 1
        per_seed_at_e = val[:, e_star]
        row = {"stage": stage, "description": describe(config) + (f" | PCA k={pca_k}" if pca_k else ""),
               "config": config, "pca_k": pca_k, "n_seeds": len(seeds),
               "n_parameters": runs[0]["n_parameters"],
               "cv_rmse": float(mean_val[e_star]), "selected_epochs": e_star + 1,
               "cv_rmse_per_seed": per_seed_at_e.tolist(),
               "seed_std": float(np.std(per_seed_at_e, ddof=1)) if len(seeds) > 1 else None,
               "best_epoch_per_seed": (np.argmin(val, axis=1) + 1).tolist(),
               "train_rmse_at_selected": float(train.mean(axis=0)[e_star]),
               "cv_rmse_last_epoch": float(mean_val[-1]),
               "seconds_per_seed": float(np.mean([r["seconds"] for r in runs])),
               "mean_val_curve": mean_val, "min_val_curve": val.min(axis=0), "max_val_curve": val.max(axis=0),
               "mean_train_curve": train.mean(axis=0)}
        self.summary.append(row)
        print(f"[{stage}] {row['description']:<62} params {row['n_parameters']:>5} | CV {row['cv_rmse']:.4f} dB "
              f"at {row['selected_epochs']:>4} ep | seeds {np.round(per_seed_at_e, 3)} | "
              f"train {row['train_rmse_at_selected']:.3f} | {row['seconds_per_seed']:.0f}s/seed", flush=True)
        return row


def tune_learning_rate(study, config, rates, seeds, stage):
    # learning-rate grid with the first seed, then all seeds at the best rate
    grid = [study.evaluate(dict(config, learn_rate=lr), seeds[:1], stage + " lr grid (1 seed)") for lr in rates]
    best_lr = min(grid, key=lambda r: r["cv_rmse"])["config"]["learn_rate"]
    return study.evaluate(dict(config, learn_rate=best_lr), seeds, stage + " (3 seeds)")


def parsimonious_row(rows):
    best = min(rows, key=lambda r: r["cv_rmse"])
    return min([r for r in rows if r["cv_rmse"] ** 2 <= 1.10 * best["cv_rmse"] ** 2],
               key=lambda r: (r["n_parameters"], r["cv_rmse"]))


def main():
    torch.set_num_threads(4)
    study = MLPStudy()
    seeds = fm.SEEDS

    ### reference: Griffin's prototype, retrained with the corrected protocol ###
    reference = study.evaluate(dict(GRIFFIN_PROTOTYPE), seeds, "Ref Griffin prototype")

    ### A - architecture x activation (each with its own Adam learning rate) ###
    a_rows = []
    for hidden in ARCHITECTURES:
        for act in ACTIVATIONS:
            a_rows.append(tune_learning_rate(study, dict(STAGE_A, hidden=hidden, activation=act),
                                             LEARNING_RATES["Adam"], seeds, "A arch x activation"))
    a_best = min(a_rows, key=lambda r: r["cv_rmse"])
    a_pars = parsimonious_row(a_rows)
    print("A-best:", a_best["description"], "| A-parsimonious:", a_pars["description"], flush=True)
    plots.plot_architecture_activation(a_rows, "fig08_mlp_architectures_activations")

    ### B - optimizers for both candidates ###
    candidates = [("best", a_best), ("parsimonious", a_pars)] if a_pars is not a_best else [("best", a_best)]
    b_rows_by_candidate = {}
    for tag, row in candidates:
        b_rows = []
        for opt in ["SGD", "Adam", "AdamW"]:
            b_rows.append(tune_learning_rate(study, dict(row["config"], optimizer=opt),
                                             LEARNING_RATES[opt], seeds, f"B optimizer ({tag})"))
        b_rows_by_candidate[tag] = b_rows
        net = "5-" + "-".join(map(str, row["config"]["hidden"])) + "-1 " + row["config"]["activation"]
        plots.plot_curves([(r["mean_val_curve"], r["min_val_curve"], r["max_val_curve"]) for r in b_rows],
                          [f"{r['config']['optimizer']} (lr = {r['config']['learn_rate']:g})" for r in b_rows],
                          f"Optimizers on the {net} network: validation curves\n(line: mean of 3 seeds, band: min-max)",
                          f"fig09_optimizer_validation_curves_{tag}", ylim=(2.0, 6.0))
        plots.plot_curves([(r["mean_train_curve"], r["mean_train_curve"], r["mean_train_curve"]) for r in b_rows],
                          [f"{r['config']['optimizer']} (lr = {r['config']['learn_rate']:g})" for r in b_rows],
                          f"Optimizers on the {net} network: training RMSE (mean of 3 seeds)",
                          f"fig09b_optimizer_training_curves_{tag}", ylim=(0.0, 6.0))

    ### C - weight decay and D - batch size for both candidates ###
    for tag, row in candidates:
        current = min(b_rows_by_candidate[tag], key=lambda r: r["cv_rmse"])["config"]
        c_rows = [study.evaluate(dict(current, weight_decay=wd), seeds, f"C weight decay ({tag})")
                  for wd in WEIGHT_DECAYS]
        current = min(c_rows, key=lambda r: r["cv_rmse"])["config"]
        for bs in BATCH_SIZES:
            study.evaluate(dict(current, batch_size=bs), seeds, f"D batch size ({tag})")

    ### final rule over every configuration evaluated with 3 seeds (the reference included) ###
    three_seed = {}
    for r in study.summary:
        if r["n_seeds"] == 3 and r["pca_k"] is None:
            three_seed[r["description"]] = r                      # duplicates collapse
    candidates_3 = list(three_seed.values())
    final_best = min(candidates_3, key=lambda r: r["cv_rmse"])
    final_pars = parsimonious_row(candidates_3)
    print("\nSelected (best):        ", final_best["description"], f"{final_best['cv_rmse']:.4f} dB", flush=True)
    print("Selected (parsimonious):", final_pars["description"], f"{final_pars['cv_rmse']:.4f} dB", flush=True)

    ordered = sorted(candidates_3, key=lambda r: r["cv_rmse"])
    plots.plot_seed_points([str(i + 1) for i in range(len(ordered))], [r["cv_rmse_per_seed"] for r in ordered],
                           list(range(1, len(ordered) + 1)), "Configuration rank (see mlp_stage_summary.csv)",
                           "Seed stability of every 3-seed MLP configuration", "fig11_mlp_seed_stability")
    plots.plot_curves([(r["mean_val_curve"], r["min_val_curve"], r["max_val_curve"]) for r in [final_best, final_pars]]
                      + [(reference["mean_val_curve"], reference["min_val_curve"], reference["max_val_curve"])],
                      ["Selected best: " + final_best["description"], "Selected parsimonious: " + final_pars["description"],
                       "Griffin prototype: " + reference["description"]],
                      "Validation curves of the selected MLPs (mean of 3 seeds, band: min-max)",
                      "fig11b_selected_mlp_validation_curves", ylim=(2.0, 6.0))

    ### E - PCA inputs with the best configuration ###
    pca_rows = [study.evaluate(final_best["config"], seeds, "E PCA inputs", pca_k=k) for k in [5, 4, 3]]
    with open(os.path.join(fm.VALIDATION_DIR, "pca_ridge_validation.csv")) as fh:
        ridge_rows = list(csv.reader(fh))[1:]
    plots.plot_pca_study(["5 inputs"] + [f"{k} PCs" for k in [5, 4, 3]], [float(r[3]) for r in ridge_rows],
                         [final_best["cv_rmse"]] + [r["cv_rmse"] for r in pca_rows],
                         [min(final_best["cv_rmse_per_seed"])] + [min(r["cv_rmse_per_seed"]) for r in pca_rows],
                         [max(final_best["cv_rmse_per_seed"])] + [max(r["cv_rmse_per_seed"]) for r in pca_rows],
                         [f"{float(r[1]):.1f}% var." for r in ridge_rows], "fig12_pca_inputs")

    ### save ###
    with open(os.path.join(fm.VALIDATION_DIR, "mlp_stage_summary.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rank_3seed", "stage", "description", "n_parameters", "n_seeds", "cv_rmse_dB",
                         "seed_std_dB", "cv_rmse_per_seed", "selected_epochs", "best_epoch_per_seed",
                         "train_rmse_at_selected_dB", "cv_rmse_last_epoch_dB", "seconds_per_seed"])
        rank = {r["description"]: i + 1 for i, r in enumerate(ordered)}
        for r in study.summary:
            writer.writerow([rank.get(r["description"], "") if r["n_seeds"] == 3 and not r["pca_k"] else "",
                             r["stage"], r["description"], r["n_parameters"], r["n_seeds"],
                             round(r["cv_rmse"], 4), None if r["seed_std"] is None else round(r["seed_std"], 4),
                             " ".join(f"{v:.3f}" for v in r["cv_rmse_per_seed"]), r["selected_epochs"],
                             " ".join(map(str, r["best_epoch_per_seed"])), round(r["train_rmse_at_selected"], 4),
                             round(r["cv_rmse_last_epoch"], 4), round(r["seconds_per_seed"], 1)])
    curve_rows = []
    curve_sets = [r for rows in b_rows_by_candidate.values() for r in rows] + [final_best, final_pars, reference]
    for r in curve_sets:
        for e, v in enumerate(r["mean_val_curve"]):
            curve_rows.append([r["description"], e + 1, round(float(v), 5), round(float(r["mean_train_curve"][e]), 5)])
    with open(os.path.join(fm.VALIDATION_DIR, "mlp_validation_curves.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["configuration", "epoch", "mean_cv_rmse_dB", "mean_train_rmse_dB"])
        writer.writerows(curve_rows)

    def strip(r):
        return {k: v for k, v in r.items() if not k.startswith("mean_") and not k.startswith("min_")
                and not k.startswith("max_")}
    selection = {"best": strip(final_best), "parsimonious": strip(final_pars),
                 "reference_griffin_prototype": strip(reference),
                 "stage_A_best": strip(a_best), "stage_A_parsimonious": strip(a_pars),
                 "pca": [strip(r) for r in pca_rows], "seeds": seeds,
                 "epoch_rule": "E* = argmin of the 3-seed mean pooled grouped-CV curve; final refit on all "
                               "development data for E* epochs (no validation or test monitoring)",
                 "parsimony_rule": "fewest parameters with CV MSE <= 1.10 x lowest CV MSE (3-seed configurations)"}
    with open(os.path.join(fm.VALIDATION_DIR, "selection_mlp.json"), "w") as fh:
        json.dump(selection, fh, indent=2)
    print("Saved results/validation/selection_mlp.json", flush=True)


if __name__ == "__main__":
    main()
