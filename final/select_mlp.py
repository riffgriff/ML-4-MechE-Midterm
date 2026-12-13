"""MLP hyperparameter selection using development data only.

Runs the staged search, grouped cross-validation and saves the selected settings.
"""

import csv
import json
import os

import numpy as np
import torch

from final import data_and_split
from final import models
from final import plots

CACHE_FILE = os.path.join(data_and_split.VALIDATION_DIR, "mlp_cv_runs_cache.json")

# Reference configuration
GRIFFIN_PROTOTYPE = {"hidden": [32, 32], "activation": "tanh", "optimizer": "AdamW",
                     "learn_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 2000}

# Stage A settings
STAGE_A = {"optimizer": "Adam", "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 2000}
ARCHITECTURES = [[8], [16], [32], [64], [8, 8], [16, 16], [32, 32]]
ACTIVATIONS = ["relu", "tanh"]
LEARNING_RATES = {"SGD": [0.03, 0.1, 0.3], "Adam": [1e-3, 3e-3, 1e-2], "AdamW": [1e-3, 3e-3, 1e-2]}
WEIGHT_DECAYS = [0.0, 1e-4, 1e-3, 1e-2]
BATCH_SIZES = [32, 64, 128]


# Helpers

def with_setting(config, key, value):
    # Return a copy with one setting changed
    new_config = dict(config)
    new_config[key] = value
    return new_config


def describe(config):
    # Short readable configuration name
    hidden = "-".join(str(h) for h in config["hidden"])
    return (f"5-{hidden}-1 {config['activation']} {config['optimizer']} lr={config['learn_rate']:g} "
            f"wd={config['weight_decay']:g} bs={config['batch_size']}")


def lowest_cv_row(rows):
    # Configuration with the lowest CV RMSE
    best = rows[0]
    for row in rows[1:]:
        if row["cv_rmse"] < best["cv_rmse"]:
            best = row
    return best


def parsimonious_row(rows):
    # Choose the simplest model within the 10% MSE rule
    best = lowest_cv_row(rows)
    eligible = []
    for row in rows:
        if row["cv_rmse"] ** 2 <= 1.10 * best["cv_rmse"] ** 2:
            eligible.append(row)
    chosen = eligible[0]
    for row in eligible[1:]:
        if (row["n_parameters"], row["cv_rmse"]) < (chosen["n_parameters"], chosen["cv_rmse"]):
            chosen = row
    return chosen


# Training cache

def cache_key(config, seed, pca_k=None):
    return json.dumps({"config": config, "seed": seed, "pca_k": pca_k}, sort_keys=True)


def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as fh:
            return json.load(fh)
    return {}


def save_cache(cache):
    os.makedirs(data_and_split.VALIDATION_DIR, exist_ok=True)
    with open(CACHE_FILE, "w") as fh:
        json.dump(cache, fh)


# Configuration scoring

def cv_curves_one_seed(study, config, seed, pca_k):
    # Load cached curves or run grouped cross-validation
    key = cache_key(config, seed, pca_k)
    if key not in study["cache"]:
        result = models.cv_curve_mlp(config, study["X"], study["b"], study["folds"], seed, pca_k=pca_k)
        study["cache"][key] = {"val": np.round(result["val_rmse_curve"], 5).tolist(),
                               "train": np.round(result["train_rmse_curve"], 5).tolist(),
                               "n_parameters": result["n_parameters"], "seconds": result["seconds"]}
        save_cache(study["cache"])
    return study["cache"][key]


def score_configuration(study, config, seeds, stage, pca_k=None):
    # Score one configuration across one or more seeds
    runs = []
    for seed in seeds:
        runs.append(cv_curves_one_seed(study, config, seed, pca_k))

    val = np.array([r["val"] for r in runs], dtype=float)
    train = np.array([r["train"] for r in runs], dtype=float)
    val[~np.isfinite(val)] = np.inf
    mean_val = val.mean(axis=0)
    e_star = int(np.argmin(mean_val))
    per_seed_at_e = val[:, e_star]

    description = describe(config)
    if pca_k:
        description = description + f" | PCA k={pca_k}"
    seed_std = None
    if len(seeds) > 1:
        seed_std = float(np.std(per_seed_at_e, ddof=1))
    row = {"stage": stage, "description": description,
           "config": config, "pca_k": pca_k, "n_seeds": len(seeds),
           "n_parameters": runs[0]["n_parameters"],
           "cv_rmse": float(mean_val[e_star]),
           "selected_epochs": e_star + 1,
           "cv_rmse_per_seed": per_seed_at_e.tolist(),
           "seed_std": seed_std,
           "best_epoch_per_seed": (np.argmin(val, axis=1) + 1).tolist(),
           "train_rmse_at_selected": float(train.mean(axis=0)[e_star]),
           "cv_rmse_last_epoch": float(mean_val[-1]),
           "seconds_per_seed": float(np.mean([r["seconds"] for r in runs])),
           # Curves used only for figures
           "mean_val_curve": mean_val, "min_val_curve": val.min(axis=0), "max_val_curve": val.max(axis=0),
           "mean_train_curve": train.mean(axis=0)}
    study["rows"].append(row)
    print(f"[{stage}] {row['description']:<62} params {row['n_parameters']:>5} | CV {row['cv_rmse']:.4f} dB "
          f"at {row['selected_epochs']:>4} ep | seeds {np.round(per_seed_at_e, 3)} | "
          f"train {row['train_rmse_at_selected']:.3f} | {row['seconds_per_seed']:.0f}s/seed", flush=True)
    return row


def tune_learning_rate(study, config, rates, stage):
    # Tune learning rate with one seed, then evaluate the best with three
    grid_rows = []
    for lr in rates:
        grid_rows.append(score_configuration(study, with_setting(config, "learn_rate", lr),
                                             data_and_split.SEEDS[:1], stage + " lr grid (1 seed)"))
    best_lr = lowest_cv_row(grid_rows)["config"]["learn_rate"]
    return score_configuration(study, with_setting(config, "learn_rate", best_lr),
                               data_and_split.SEEDS, stage + " (3 seeds)")


# Search stages

def stage_a_architecture_activation(study):
    rows = []
    for hidden in ARCHITECTURES:
        for activation in ACTIVATIONS:
            config = with_setting(STAGE_A, "hidden", hidden)
            config = with_setting(config, "activation", activation)
            rows.append(tune_learning_rate(study, config, LEARNING_RATES["Adam"], "A arch x activation"))
    a_best = lowest_cv_row(rows)
    a_pars = parsimonious_row(rows)
    print("A-best:", a_best["description"], "| A-parsimonious:", a_pars["description"], flush=True)
    plots.plot_architecture_activation(rows, "fig08_mlp_architectures_activations")
    return a_best, a_pars


def stage_b_optimizers(study, tag, candidate):
    # Compare optimizers with their own learning-rate grids
    rows = []
    for optimizer in ["SGD", "Adam", "AdamW"]:
        config = with_setting(candidate["config"], "optimizer", optimizer)
        rows.append(tune_learning_rate(study, config, LEARNING_RATES[optimizer], f"B optimizer ({tag})"))
    net = "5-" + "-".join(str(h) for h in candidate["config"]["hidden"]) + "-1 " + candidate["config"]["activation"]
    labels = []
    for r in rows:
        labels.append(f"{r['config']['optimizer']} (lr = {r['config']['learn_rate']:g})")
    plots.plot_curves([(r["mean_val_curve"], r["min_val_curve"], r["max_val_curve"]) for r in rows], labels,
                      f"Optimizers on the {net} network: validation curves\n(line: mean of 3 seeds, band: min-max)",
                      f"fig09_optimizer_validation_curves_{tag}", ylim=(2.0, 6.0))
    plots.plot_curves([(r["mean_train_curve"], r["mean_train_curve"], r["mean_train_curve"]) for r in rows], labels,
                      f"Optimizers on the {net} network: training RMSE (mean of 3 seeds)",
                      f"fig09b_optimizer_training_curves_{tag}", ylim=(0.0, 6.0))
    return rows


def stages_c_d_regularization_batch(study, tag, b_rows):
    # Tune weight decay and batch size
    current = lowest_cv_row(b_rows)["config"]
    c_rows = []
    for wd in WEIGHT_DECAYS:
        c_rows.append(score_configuration(study, with_setting(current, "weight_decay", wd),
                                          data_and_split.SEEDS, f"C weight decay ({tag})"))
    current = lowest_cv_row(c_rows)["config"]
    for bs in BATCH_SIZES:
        score_configuration(study, with_setting(current, "batch_size", bs),
                            data_and_split.SEEDS, f"D batch size ({tag})")


def three_seed_candidates(study):
    # Keep each non-PCA configuration scored with three seeds
    by_description = {}
    for row in study["rows"]:
        if row["n_seeds"] == 3 and row["pca_k"] is None:
            by_description[row["description"]] = row
    return list(by_description.values())


def cv_of(row):
    return row["cv_rmse"]


# Save results

def without_curves(row):
    # Remove long curves from the JSON summary
    short = {}
    for key, value in row.items():
        if not (key.startswith("mean_") or key.startswith("min_") or key.startswith("max_")):
            short[key] = value
    return short


def save_outputs(study, ordered, b_rows_by_candidate, final_best, final_pars, reference, a_best, a_pars, pca_rows):
    # Save summary of all scored configurations
    rank = {}
    for i, r in enumerate(ordered):
        rank[r["description"]] = i + 1
    with open(os.path.join(data_and_split.VALIDATION_DIR, "mlp_stage_summary.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rank_3seed", "stage", "description", "n_parameters", "n_seeds", "cv_rmse_dB",
                         "seed_std_dB", "cv_rmse_per_seed", "selected_epochs", "best_epoch_per_seed",
                         "train_rmse_at_selected_dB", "cv_rmse_last_epoch_dB", "seconds_per_seed"])
        for r in study["rows"]:
            rank_text = ""
            if r["n_seeds"] == 3 and not r["pca_k"]:
                rank_text = rank.get(r["description"], "")
            seed_std = None
            if r["seed_std"] is not None:
                seed_std = round(r["seed_std"], 4)
            writer.writerow([rank_text, r["stage"], r["description"], r["n_parameters"], r["n_seeds"],
                             round(r["cv_rmse"], 4), seed_std,
                             " ".join(f"{v:.3f}" for v in r["cv_rmse_per_seed"]), r["selected_epochs"],
                             " ".join(str(e) for e in r["best_epoch_per_seed"]), round(r["train_rmse_at_selected"], 4),
                             round(r["cv_rmse_last_epoch"], 4), round(r["seconds_per_seed"], 1)])

    # Save validation and training curves
    curve_sets = []
    for rows in b_rows_by_candidate.values():
        curve_sets.extend(rows)
    curve_sets.extend([final_best, final_pars, reference])
    curve_rows = []
    for r in curve_sets:
        for e, v in enumerate(r["mean_val_curve"]):
            curve_rows.append([r["description"], e + 1, round(float(v), 5), round(float(r["mean_train_curve"][e]), 5)])
    with open(os.path.join(data_and_split.VALIDATION_DIR, "mlp_validation_curves.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["configuration", "epoch", "mean_cv_rmse_dB", "mean_train_rmse_dB"])
        writer.writerows(curve_rows)

    # Save selected configurations for final evaluation
    pca_short = []
    for r in pca_rows:
        pca_short.append(without_curves(r))
    selection = {"best": without_curves(final_best), "parsimonious": without_curves(final_pars),
                 "reference_griffin_prototype": without_curves(reference),
                 "stage_A_best": without_curves(a_best), "stage_A_parsimonious": without_curves(a_pars),
                 "pca": pca_short, "seeds": data_and_split.SEEDS,
                 "epoch_rule": "E* = argmin of the 3-seed mean pooled grouped-CV curve; final refit on all "
                               "development data for E* epochs (no validation or test monitoring)",
                 "parsimony_rule": "fewest parameters with CV MSE <= 1.10 x lowest CV MSE (3-seed configurations)"}
    with open(os.path.join(data_and_split.VALIDATION_DIR, "selection_mlp.json"), "w") as fh:
        json.dump(selection, fh, indent=2)
    print("Saved results/validation/selection_mlp.json", flush=True)


# Main

def main():
    torch.set_num_threads(4)

    # Load data, grouped folds and saved runs
    X_full, b_full, encoded, metadata = data_and_split.pull_dataset()
    dev_idx, test_idx, folds, groups = data_and_split.official_grouped_split(metadata)
    data_and_split.check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
    study = {"X": X_full,
             "b": b_full.ravel(),
             "folds": folds,
             "cache": load_cache(),
             "rows": []}

    # Reference configuration
    reference = score_configuration(study, dict(GRIFFIN_PROTOTYPE), data_and_split.SEEDS, "Ref Griffin prototype")

    # Stage A: architecture and activation
    a_best, a_pars = stage_a_architecture_activation(study)

    # Stages B, C and D
    candidates = [("best", a_best)]
    if a_pars["description"] != a_best["description"]:
        candidates.append(("parsimonious", a_pars))
    b_rows_by_candidate = {}
    for tag, candidate in candidates:
        b_rows_by_candidate[tag] = stage_b_optimizers(study, tag, candidate)
    for tag, candidate in candidates:
        stages_c_d_regularization_batch(study, tag, b_rows_by_candidate[tag])

    # Final selection across all three-seed configurations
    candidates_3 = three_seed_candidates(study)
    final_best = lowest_cv_row(candidates_3)
    final_pars = parsimonious_row(candidates_3)
    print("\nSelected (best):        ", final_best["description"], f"{final_best['cv_rmse']:.4f} dB", flush=True)
    print("Selected (parsimonious):", final_pars["description"], f"{final_pars['cv_rmse']:.4f} dB", flush=True)

    ordered = sorted(candidates_3, key=cv_of)
    plots.plot_seed_points([str(i + 1) for i in range(len(ordered))], [r["cv_rmse_per_seed"] for r in ordered],
                           list(range(1, len(ordered) + 1)), "Configuration rank (see mlp_stage_summary.csv)",
                           "Seed stability of every 3-seed MLP configuration", "fig11_mlp_seed_stability")
    plots.plot_curves([(r["mean_val_curve"], r["min_val_curve"], r["max_val_curve"])
                       for r in [final_best, final_pars, reference]],
                      ["Selected best: " + final_best["description"], "Selected parsimonious: " + final_pars["description"],
                       "Griffin prototype: " + reference["description"]],
                      "Validation curves of the selected MLPs (mean of 3 seeds, band: min-max)",
                      "fig11b_selected_mlp_validation_curves", ylim=(2.0, 6.0))

    # Stage E: PCA inputs
    pca_rows = []
    for k in [5, 4, 3]:
        pca_rows.append(score_configuration(study, final_best["config"], data_and_split.SEEDS, "E PCA inputs", pca_k=k))
    with open(os.path.join(data_and_split.VALIDATION_DIR, "pca_ridge_validation.csv")) as fh:
        ridge_rows = list(csv.reader(fh))[1:]
    plots.plot_pca_study(["5 inputs"] + [f"{k} PCs" for k in [5, 4, 3]], [float(r[3]) for r in ridge_rows],
                         [final_best["cv_rmse"]] + [r["cv_rmse"] for r in pca_rows],
                         [min(final_best["cv_rmse_per_seed"])] + [min(r["cv_rmse_per_seed"]) for r in pca_rows],
                         [max(final_best["cv_rmse_per_seed"])] + [max(r["cv_rmse_per_seed"]) for r in pca_rows],
                         [f"{float(r[1]):.1f}% var." for r in ridge_rows], "fig12_pca_inputs")

    save_outputs(study, ordered, b_rows_by_candidate, final_best, final_pars, reference, a_best, a_pars, pca_rows)


if __name__ == "__main__":
    main()
