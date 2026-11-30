"""Stage 2 - MLP study with grouped cross-validation (DEVELOPMENT DATA ONLY).

Run from the repository root:   python -m final.select_mlp
(about 30 minutes on a laptop CPU; finished runs are cached, so a re-run is fast)

How one MLP configuration is scored (Ch. 5 notes p. 9, Ch. 5 guided exercise Step 4):
  - for each of the 5 official grouped folds, train on the fold's training
    configurations for max_epochs epochs and record the validation error after every epoch;
  - pool the validation squared errors of the 5 folds -> one validation curve (dB);
  - repeat with 3 seeds fixed in advance and average the 3 curves;
  - the selected number of epochs E* is the minimum of the averaged curve, and the
    CV RMSE of the configuration is the averaged curve at E*.
  The final model (evaluate_test.py) is retrained on ALL development data for E* epochs,
  so neither early stopping nor any other choice ever looks at the test set.

Stages (each one changes ONE kind of decision, the others stay fixed):
  S1 Griffin's reference configuration
  S2 optimizer (SGD / Adam / AdamW) with a small learning-rate grid for each
  S3 architecture (number of layers and neurons)
  S4 activation (tanh / ReLU)
  S5 weight decay
  S6 batch size
  Final rule, defined before looking at the results:
    "best"          = lowest mean CV RMSE among all configurations run with 3 seeds
    "parsimonious"  = fewest parameters with CV MSE <= 1.10 x best CV MSE (Ch. 3 GE Step 9)
  S7 the best configuration with PCA inputs (5, 4, 3 components)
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

REFERENCE = {"hidden": [32, 32], "activation": "tanh", "optimizer": "AdamW",
             "learn_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 2000}
LEARNING_RATES = {"SGD": [0.01, 0.03, 0.1], "Adam": [3e-4, 1e-3, 3e-3], "AdamW": [3e-4, 1e-3, 3e-3]}
ARCHITECTURES = [[8], [16], [32], [16, 16], [32, 32]]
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


def main():
    torch.set_num_threads(4)
    study = MLPStudy()
    seeds = fm.SEEDS

    ### S1 - Griffin's reference configuration ###
    reference = study.evaluate(dict(REFERENCE), seeds, "S1 reference")

    ### S2 - optimizers: learning-rate grid with the first seed, then 3 seeds for the best rate ###
    best_rate_rows = []
    for opt, rates in LEARNING_RATES.items():
        grid_rows = []
        for lr in rates:
            cfg = dict(REFERENCE, optimizer=opt, learn_rate=lr)
            grid_rows.append(study.evaluate(cfg, seeds[:1], "S2 lr grid (1 seed)"))
        best_lr = min(grid_rows, key=lambda r: r["cv_rmse"])["config"]["learn_rate"]
        best_rate_rows.append(study.evaluate(dict(REFERENCE, optimizer=opt, learn_rate=best_lr), seeds,
                                             "S2 optimizer (3 seeds)"))
    chosen_opt = min(best_rate_rows, key=lambda r: r["cv_rmse"])["config"]
    plots.plot_curves([(r["mean_val_curve"], r["min_val_curve"], r["max_val_curve"]) for r in best_rate_rows],
                      [f"{r['config']['optimizer']} (lr = {r['config']['learn_rate']:g})" for r in best_rate_rows],
                      "Optimizers on the 5-32-32-1 tanh network: validation curves\n"
                      "(line: mean of 3 seeds, band: min-max)", "fig09_optimizer_validation_curves", ylim=(2.0, 6.0))
    plots.plot_curves([(r["mean_train_curve"], r["mean_train_curve"], r["mean_train_curve"]) for r in best_rate_rows],
                      [f"{r['config']['optimizer']} (lr = {r['config']['learn_rate']:g})" for r in best_rate_rows],
                      "Optimizers: training RMSE on the fold training data (mean of 3 seeds)",
                      "fig09b_optimizer_training_curves", ylim=(0.0, 6.0))

    ### S3 - architectures with the chosen optimizer ###
    arch_rows = [study.evaluate(dict(chosen_opt, hidden=h), seeds, "S3 architecture") for h in ARCHITECTURES]
    arch_best = min(arch_rows, key=lambda r: r["cv_rmse"])
    arch_pars = min([r for r in arch_rows if r["cv_rmse"] ** 2 <= 1.10 * arch_best["cv_rmse"] ** 2],
                    key=lambda r: (r["n_parameters"], r["cv_rmse"]))
    plots.plot_seed_points(["-".join(map(str, r["config"]["hidden"])) for r in arch_rows],
                           [r["cv_rmse_per_seed"] for r in arch_rows], [r["n_parameters"] for r in arch_rows],
                           "Trainable parameters (log scale)", f"Hidden-layer architectures ({chosen_opt['optimizer']}, tanh)",
                           "fig08_mlp_architectures", xlog=True)

    ### S4 - activation function (tanh vs ReLU) for the best and the parsimonious architecture ###
    act_rows = []
    for row in {id(arch_best): arch_best, id(arch_pars): arch_pars}.values():
        for act in ["tanh", "relu"]:
            act_rows.append(study.evaluate(dict(row["config"], activation=act), seeds, "S4 activation"))
    current = min(act_rows, key=lambda r: r["cv_rmse"])["config"]
    plots.plot_seed_points([f"{'-'.join(map(str, r['config']['hidden']))}\n{r['config']['activation']}" for r in act_rows],
                           [r["cv_rmse_per_seed"] for r in act_rows], list(range(len(act_rows))),
                           "Configuration", "Activation functions", "fig10_mlp_activation")

    ### S5 - weight decay and S6 - batch size, around the current best ###
    wd_rows = [study.evaluate(dict(current, weight_decay=wd), seeds, "S5 weight decay") for wd in WEIGHT_DECAYS]
    current = min(wd_rows, key=lambda r: r["cv_rmse"])["config"]
    bs_rows = [study.evaluate(dict(current, batch_size=bs), seeds, "S6 batch size") for bs in BATCH_SIZES]

    ### final rule over every configuration evaluated with 3 seeds ###
    three_seed = {}
    for r in study.summary:
        if r["n_seeds"] == 3 and r["pca_k"] is None:
            three_seed[r["description"]] = r                      # duplicates collapse
    candidates = list(three_seed.values())
    final_best = min(candidates, key=lambda r: r["cv_rmse"])
    final_pars = min([r for r in candidates if r["cv_rmse"] ** 2 <= 1.10 * final_best["cv_rmse"] ** 2],
                     key=lambda r: (r["n_parameters"], r["cv_rmse"]))
    print("\nSelected (best):        ", final_best["description"], f"{final_best['cv_rmse']:.4f} dB")
    print("Selected (parsimonious):", final_pars["description"], f"{final_pars['cv_rmse']:.4f} dB")

    ordered = sorted(candidates, key=lambda r: r["cv_rmse"])
    plots.plot_seed_points([str(i + 1) for i in range(len(ordered))], [r["cv_rmse_per_seed"] for r in ordered],
                           list(range(1, len(ordered) + 1)), "Configuration rank (see mlp_stage_summary.csv)",
                           "Seed stability of every 3-seed MLP configuration", "fig11_mlp_seed_stability")

    ### S7 - PCA inputs with the best configuration ###
    pca_rows = [study.evaluate(final_best["config"], seeds, "S7 PCA inputs", pca_k=k) for k in [5, 4, 3]]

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
    # validation curves of the optimizer comparison and of the selected models (for re-plotting)
    curve_rows = []
    for r in best_rate_rows + [final_best, final_pars]:
        for e, v in enumerate(r["mean_val_curve"]):
            curve_rows.append([r["description"], e + 1, round(float(v), 5), round(float(r["mean_train_curve"][e]), 5)])
    with open(os.path.join(fm.VALIDATION_DIR, "mlp_validation_curves.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["configuration", "epoch", "mean_cv_rmse_dB", "mean_train_rmse_dB"])
        writer.writerows(curve_rows)

    def strip(r):
        return {k: v for k, v in r.items() if not k.startswith("mean_") and not k.startswith("min_")
                and not k.startswith("max_")}
    selection = {"best": strip(final_best), "parsimonious": strip(final_pars), "reference_griffin": strip(reference),
                 "chosen_optimizer_stage": strip(min(best_rate_rows, key=lambda r: r["cv_rmse"])),
                 "pca": [strip(r) for r in pca_rows], "seeds": seeds,
                 "epoch_rule": "E* = argmin of the 3-seed mean pooled grouped-CV curve; final refit on all "
                               "development data for E* epochs (no validation or test monitoring)"}
    with open(os.path.join(fm.VALIDATION_DIR, "selection_mlp.json"), "w") as fh:
        json.dump(selection, fh, indent=2)
    print("Saved results/validation/selection_mlp.json")


if __name__ == "__main__":
    main()
