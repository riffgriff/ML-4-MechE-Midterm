"""Stage 3 - ONE final evaluation of the frozen models on the 22 test configurations.

Run from the repository root, ONLY after both selection stages have finished:
    python -m final.evaluate_test

Rules (Ch. 3 notes p. 40; Ch. 5 slide 21 "select using validation; assess once on test"):
  - every setting comes from results/validation/selection_*.json (development data only);
  - the settings are copied to results/test/FROZEN_PROTOCOL.json before any test prediction;
  - each model is refitted on ALL 1195 development observations and predicts the 308 test
    observations once; nothing below feeds back into a model choice.

Steps (one function each, called in this order by main()):
  1. write the frozen protocol
  2. development-only complement: out-of-fold errors by frequency band (84 configurations)
  3. refit every frozen model on the development data and predict the test data
  4. global metrics (train / CV / test RMSE, MAE)
  5. per-observation predictions and residuals (residual = predicted - measured)
  6. error by frequency band
  7. configuration-level analysis and cluster bootstrap against Ridge
  8. Bayesian prediction intervals: coverage and width by band
  9. figures, and the reproduction check against the Midterm
Outputs: results/test/*.csv and the test figures in results/figures/.

How the three MLP seeds are reported (decided before the test, see FROZEN_PROTOCOL.json):
  global and band metrics use every seed and their mean; the per-observation CSV, the
  configuration analysis, the bootstrap and the figures use the first seed (8813).
"""
import csv
import datetime
import json
import os
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import torch

from final import data_and_split
from final import models
from final import plots

FIGURE_MODELS = ["Ridge (linear)", "Additive polynomial", "Polynomial + interactions", "MLP", "MLP (parsimonious)"]


def rmse(r):
    # root mean square of an array of residuals (dB)
    return float(np.sqrt(np.mean(r ** 2)))


def save_test_csv(filename, header, rows):
    data_and_split.write_csv(os.path.join(data_and_split.TEST_DIR, filename), header, rows)


###   step 1 - frozen protocol   ###

def write_frozen_protocol(split_summary, sel_reg, sel_mlp):
    # Records exactly what was decided on the development data before predicting the test set.
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=data_and_split.FINAL_DIR).stdout.strip()
    except OSError:
        commit = "unknown"
    regression_selection = {}
    for key, value in sel_reg.items():
        if key != "svd_pca_midterm_check":
            regression_selection[key] = value
    frozen = {"frozen_at": datetime.datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
              "split": split_summary, "regression_selection": regression_selection,
              "mlp_selection": {"best": sel_mlp["best"], "parsimonious": sel_mlp["parsimonious"],
                                "seeds": sel_mlp["seeds"], "epoch_rule": sel_mlp["epoch_rule"]},
              "mlp_test_reporting": "global and band metrics: every seed and their mean; per-observation "
                                    "CSV, configuration analysis, bootstrap and figures: the first "
                                    "predetermined seed (8813)",
              "bands_Hz": data_and_split.FREQUENCY_BANDS}
    with open(os.path.join(data_and_split.TEST_DIR, "FROZEN_PROTOCOL.json"), "w") as fh:
        json.dump(frozen, fh, indent=2)
    print("Frozen protocol written.")


###   step 2 - development-only band analysis (no test data)   ###

def development_oof_analysis(X_full, b_flat, folds, groups, sel_mlp):
    # Complement to the test analysis on the 84 development configurations: out-of-fold
    # predictions of every frozen model. The regression predictions come from
    # select_regression.py; the frozen MLPs are retrained in every fold for their selected
    # number of epochs (seed 8813). E* was chosen on these same folds, so these MLP numbers
    # are slightly optimistic. These results are VALIDATION results, not test results.
    with open(os.path.join(data_and_split.VALIDATION_DIR, "oof_predictions_regression.csv")) as fh:
        rows = list(csv.reader(fh))
    header, table = rows[0], rows[1:]
    row_idx = np.array([int(r[0]) for r in table])      # development row numbers (sorted)
    freq = np.array([float(r[2]) for r in table])
    measured = np.array([float(r[3]) for r in table])
    predictions = {}
    for k in range(4, len(header)):
        predictions[header[k].replace(" (dB)", "")] = np.array([float(r[k]) for r in table])
    position = {}                                        # row number -> line of the table
    for j, i in enumerate(row_idx):
        position[i] = j
    # the regression CSV and the folds must describe the same development observations
    all_val = np.concatenate([val_idx for train_idx, val_idx in folds])
    assert set(row_idx) == set(all_val), "OOF rows and folds differ"

    for name, key in [("MLP", "best"), ("MLP (parsimonious)", "parsimonious")]:
        sel = sel_mlp[key]
        if key == "parsimonious" and sel["description"] == sel_mlp["best"]["description"]:
            continue
        pred = np.zeros(len(row_idx))
        for train_idx, val_idx in folds:
            _, _, p_val = models.train_final_mlp(sel["config"], X_full[:, train_idx], b_flat[train_idx],
                                                 X_full[:, val_idx], sel["selected_epochs"], sel_mlp["seeds"][0])
            pred[[position[i] for i in val_idx]] = p_val
        predictions[name] = pred

    band = data_and_split.band_of_frequency(freq)
    out = []
    for name, p in predictions.items():
        r = p - measured
        for k, label in enumerate(data_and_split.BAND_LABELS):
            sel = band == k
            out.append([name, label, int(sel.sum()), len(set(groups[row_idx[sel]])), round(rmse(r[sel]), 4),
                        round(float(np.mean(r[sel])), 4), round(float(np.std(r[sel], ddof=1)), 4)])
    data_and_split.write_csv(os.path.join(data_and_split.VALIDATION_DIR, "oof_band_errors_all_models.csv"),
                             ["model", "band", "n_obs", "n_configurations", "rmse_dB", "mean_residual_dB",
                              "residual_std_dB"], out)
    fig_models = [n for n in FIGURE_MODELS if n in predictions]
    plots.plot_residuals_vs_frequency(fig_models, freq, [predictions[n] - measured for n in fig_models],
                                      "fig04a_residuals_vs_frequency_development_oof",
                                      [plots.MODEL_COLORS[n] for n in fig_models],
                                      title="Out-of-fold residuals against frequency, 84 development configurations")
    print("Development out-of-fold band analysis saved (no test data used).")


###   step 3 - refit the frozen models on the development data   ###

def refit_frozen_models(X_full, X_rows, bd, bt, dev_idx, test_idx, sel_reg, sel_mlp):
    # Returns:
    #   fitted:        name -> {"pred_dev", "pred_test", "n_params", "cv_rmse", "settings"}
    #   mlp_seed_test: name -> list of 3 test-prediction arrays (one per seed), MLPs only
    Xd_rows, Xt_rows = X_rows[dev_idx], X_rows[test_idx]   # (1195 x 5), (308 x 5)
    Xd, Xt = X_full[:, dev_idx], X_full[:, test_idx]       # (5 x 1195), (5 x 308)
    fitted = {}

    # training-mean baseline
    fitted["Training mean"] = {"pred_dev": np.full(len(bd), bd.mean()), "pred_test": np.full(len(bt), bd.mean()),
                               "n_params": 1, "cv_rmse": sel_reg["baseline_cv_rmse"], "settings": "mean of b_dev"}

    # Model 1: OLS and Ridge on the 5 standardized inputs
    A_dev, A_test, _, _ = models.build_design_matrix(Xd_rows, Xt_rows)
    m1 = sel_reg["model1_linear"]
    for name, lam, cv in [("OLS (linear)", 0.0, m1["ols_cv_rmse"]),
                          ("Ridge (linear)", m1["ridge_lambda"], m1["ridge_cv_rmse"])]:
        beta = models.fit_ridge(A_dev, bd, lam)
        fitted[name] = {"pred_dev": A_dev @ beta, "pred_test": A_test @ beta, "n_params": A_dev.shape[1],
                        "cv_rmse": cv, "settings": f"lambda = {lam:g}"}

    # Model 2: Carina's additive polynomial (minimum CV and parsimonious degrees)
    m2 = sel_reg["model2_additive"]
    for name, degrees, cv in [("Additive polynomial", tuple(m2["best_degrees"]), m2["best_cv_rmse"]),
                              ("Additive polynomial (parsimonious)", tuple(m2["parsimonious_degrees"]),
                               m2["parsimonious_cv_rmse"])]:
        beta, p_dev, p_test = models.fit_poly(degrees, Xd_rows, bd, Xt_rows)
        fitted[name] = {"pred_dev": p_dev, "pred_test": p_test, "n_params": len(beta), "cv_rmse": cv,
                        "settings": f"degrees (f, alpha, c, U, delta) = {degrees}, OLS"}

    # Model 3: polynomial with interactions (the parsimonious one only if it is different)
    m3 = sel_reg["model3_interactions"]
    for name, set_name in [("Polynomial + interactions", m3["best"]),
                           ("Polynomial + interactions (parsimonious)", m3["parsimonious"])]:
        if name.endswith("(parsimonious)") and set_name == m3["best"]:
            continue                                 # same model as the best one
        info = m3["feature_sets"][set_name]
        pairs = [tuple(p) for p in info["pairs"]]
        A_d, A_t, names = models.build_interaction_design_matrix(Xd_rows, Xt_rows, info["squares"], pairs)
        beta = models.fit_ridge(A_d, bd, info["lambda"])
        fitted[name] = {"pred_dev": A_d @ beta, "pred_test": A_t @ beta, "n_params": A_d.shape[1],
                        "cv_rmse": info["cv_ridge"], "settings": f"{set_name}, lambda = {info['lambda']:g}"}

    # Model 4: the two selected MLPs, retrained for E* epochs with each of the 3 seeds
    mlp_seed_test = {}
    for name, key in [("MLP", "best"), ("MLP (parsimonious)", "parsimonious")]:
        sel = sel_mlp[key]
        if key == "parsimonious" and sel["description"] == sel_mlp["best"]["description"]:
            continue
        preds_dev, preds_test = [], []
        for seed in sel_mlp["seeds"]:
            _, p_dev, p_test = models.train_final_mlp(sel["config"], Xd, bd, Xt, sel["selected_epochs"], seed)
            preds_dev.append(p_dev)
            preds_test.append(p_test)
        mlp_seed_test[name] = preds_test
        fitted[name] = {"pred_dev": preds_dev[0], "pred_test": preds_test[0], "n_params": sel["n_parameters"],
                        "cv_rmse": sel["cv_rmse"], "settings": sel["description"] + f", {sel['selected_epochs']} epochs",
                        "seed_train": [models.calc_rmse(bd, p) for p in preds_dev],
                        "seed_test": [models.calc_rmse(bt, p) for p in preds_test]}
    return fitted, mlp_seed_test


###   step 4 - global metrics   ###

def global_metrics(fitted, mlp_seed_test, bd, bt):
    # RMSE on the development refit ("train"), the CV RMSE from the selection stage and the
    # test RMSE. For the MLPs: the mean over the three seeds.
    table = []
    for name, mod in fitted.items():
        train_rmse = models.calc_rmse(bd, mod["pred_dev"])
        test_rmse = models.calc_rmse(bt, mod["pred_test"])
        test_mae = models.calc_mae(bt, mod["pred_test"])
        seed_info = ""
        if "seed_test" in mod:
            train_rmse = float(np.mean(mod["seed_train"]))
            test_rmse = float(np.mean(mod["seed_test"]))
            test_mae = float(np.mean([models.calc_mae(bt, p) for p in mlp_seed_test[name]]))
            seed_info = " ".join(f"{v:.3f}" for v in mod["seed_test"])
        mod["train_rmse"] = train_rmse
        mod["test_rmse"] = test_rmse
        mod["test_mae"] = test_mae
        table.append([name, mod["n_params"], round(train_rmse, 4), round(mod["cv_rmse"], 4), round(test_rmse, 4),
                      round(test_mae, 4), seed_info, mod["settings"]])
        print(f"{name:<42} p = {mod['n_params']:>5} | train {train_rmse:.4f} | CV {mod['cv_rmse']:.4f} | "
              f"test {test_rmse:.4f} | MAE {test_mae:.4f} {seed_info}")
    save_test_csv("global_metrics.csv", ["model", "n_parameters", "train_rmse_dB", "cv_rmse_dB", "test_rmse_dB",
                                         "test_mae_dB", "test_rmse_per_seed_dB", "settings"], table)


###   step 5 - per-observation predictions   ###

def write_test_predictions(fitted, test_idx, groups_t, freq_t, band_t, bt):
    names = list(fitted.keys())
    table = []
    for j, i in enumerate(test_idx):
        row = [int(i), int(groups_t[j]), freq_t[j], data_and_split.BAND_LABELS[band_t[j]], bt[j]]
        for n in names:
            row.append(round(float(fitted[n]["pred_test"][j]), 4))
            row.append(round(float(fitted[n]["pred_test"][j] - bt[j]), 4))     # residual
        table.append(row)
    header = ["row_index", "configuration", "frequency_Hz", "band", "measured_dB"]
    for n in names:
        header.append(f"{n} predicted_dB")
        header.append(f"{n} residual_dB")
    save_test_csv("test_predictions.csv", header, table)


###   step 6 - error by frequency band   ###

def band_metrics(fitted, mlp_seed_test, bt, band_t, groups_t):
    # For every model and band: number of observations and configurations, RMSE, MAE,
    # mean residual (systematic bias) and residual spread. MLPs: mean over the seeds.
    table = []
    band_rmse_for_plot = {}
    for name in fitted:
        if name in mlp_seed_test:
            residual_list = [p - bt for p in mlp_seed_test[name]]      # one array per seed
        else:
            residual_list = [fitted[name]["pred_test"] - bt]
        band_rmse_for_plot[name] = []
        for k, label in enumerate(data_and_split.BAND_LABELS):
            sel = band_t == k
            rmse_per_seed = [rmse(r[sel]) for r in residual_list]
            band_rmse_for_plot[name].append(float(np.mean(rmse_per_seed)))
            per_seed_text = ""
            if len(residual_list) > 1:
                per_seed_text = " ".join(f"{v:.3f}" for v in rmse_per_seed)
            table.append([name, label, int(sel.sum()), len(set(groups_t[sel])),
                          round(float(np.mean(rmse_per_seed)), 4),
                          round(float(np.mean([np.mean(np.abs(r[sel])) for r in residual_list])), 4),
                          round(float(np.mean([np.mean(r[sel]) for r in residual_list])), 4),
                          round(float(np.mean([np.std(r[sel], ddof=1) for r in residual_list])), 4),
                          per_seed_text])
    save_test_csv("band_metrics.csv", ["model", "band", "n_obs", "n_configurations", "rmse_dB", "mae_dB",
                                       "mean_residual_dB", "residual_std_dB", "rmse_per_seed_dB"], table)
    return band_rmse_for_plot


###   step 7 - configurations and cluster bootstrap   ###

def configuration_analysis(fitted, Xt, bt, groups_t, band_t):
    # Are the improvements driven by a few configurations?
    # (a) RMSE of every model on each of the 22 test configurations;
    # (b) cluster bootstrap: resample the 22 TEST CONFIGURATIONS with replacement (never
    #     single measurements, which are correlated within a configuration) and recompute
    #     RMSE(model) - RMSE(Ridge), 2000 times -> 95% interval from the 2.5 / 97.5 percentiles.
    #     One random generator (seed 8813) is used for all models and bands, in this order.
    names = list(fitted.keys())
    configs_t = np.unique(groups_t)
    ref = "Ridge (linear)"
    cfg_rmse = {}
    for n in names:
        values = []
        for c in configs_t:
            sel = groups_t == c
            values.append(rmse(fitted[n]["pred_test"][sel] - bt[sel]))
        cfg_rmse[n] = np.array(values)

    table = []
    for ci, c in enumerate(configs_t):
        sel = groups_t == c
        x0 = Xt[:, sel][:, 0]                    # the configuration's angle, chord, velocity, thickness
        row = [int(c), int(sel.sum()), x0[1], x0[2], x0[3], x0[4]]
        for n in names:
            row.append(round(float(cfg_rmse[n][ci]), 4))
        table.append(row)
    save_test_csv("configuration_metrics.csv",
                  ["configuration", "n_obs", "angle_deg", "chord_m", "velocity_m_s", "displacement_thickness_m"] +
                  [f"{n} rmse_dB" for n in names], table)

    rng = np.random.default_rng(8813)
    n_boot = 2000
    cfg_index = []                               # observation indices of each configuration
    for c in configs_t:
        cfg_index.append(np.where(groups_t == c)[0])
    band_choices = [(None, "all")]
    for k, label in enumerate(data_and_split.BAND_LABELS):
        band_choices.append((k, label))
    boot_table = []
    for n in names:
        if n == ref:
            continue
        for k, label in band_choices:
            diffs = []
            for _ in range(n_boot):
                pick = rng.integers(0, len(configs_t), len(configs_t))     # 22 configurations
                idx = np.concatenate([cfg_index[c] for c in pick])
                if k is not None:
                    idx = idx[band_t[idx] == k]
                if len(idx) == 0:
                    # few configurations reach the highest band; a resample may contain none
                    continue
                diffs.append(rmse(fitted[n]["pred_test"][idx] - bt[idx]) - rmse(fitted[ref]["pred_test"][idx] - bt[idx]))
            if k is None:
                sel = np.ones(len(bt), bool)
                better = int(np.sum(cfg_rmse[n] < cfg_rmse[ref]))
            else:
                sel = band_t == k
                better = ""
            observed = rmse(fitted[n]["pred_test"][sel] - bt[sel]) - rmse(fitted[ref]["pred_test"][sel] - bt[sel])
            boot_table.append([n, label, round(observed, 4), round(float(np.percentile(diffs, 2.5)), 4),
                               round(float(np.percentile(diffs, 97.5)), 4), better])
    save_test_csv("difference_to_ridge_bootstrap.csv",
                  ["model", "band", "rmse_minus_ridge_dB", "ci95_low_dB", "ci95_high_dB",
                   "configs_better_than_ridge_of_22"], boot_table)
    return configs_t, cfg_rmse


###   step 8 - Bayesian prediction intervals   ###

def bayesian_test_coverage(X_rows, bd, bt, band_t, dev_idx, test_idx, sel_reg):
    # Posterior from the 1195 development observations, 95% intervals for the 308 test
    # observations (Ch. 4 notes, pp. 24 and 29). Two intervals per observation:
    #   prediction interval (new measurement): mean +/- 1.96 sqrt(sigma^2 + a^T S_N a)
    #   interval for the mean only:            mean +/- 1.96 sqrt(a^T S_N a)
    Xd_rows, Xt_rows = X_rows[dev_idx], X_rows[test_idx]
    m1 = sel_reg["model1_linear"]
    m3 = sel_reg["model3_interactions"]
    m3_info = m3["feature_sets"][m3["best"]]
    A_dev, A_test, _, _ = models.build_design_matrix(Xd_rows, Xt_rows)
    A_d3, A_t3, _ = models.build_interaction_design_matrix(Xd_rows, Xt_rows, m3_info["squares"],
                                                           [tuple(p) for p in m3_info["pairs"]])
    bayes_models = [("Bayesian linear", A_dev, A_test, m1["ridge_lambda"], m1["ridge_cv_rmse"]),
                    ("Bayesian polynomial + interactions", A_d3, A_t3, m3_info["lambda"], m3_info["cv_ridge"])]
    table, cov_plot, width_plot, labels, intervals = [], [], [], [], {}
    for name, A_d, A_t, lam, cv in bayes_models:
        m_d, p = A_d.shape
        lam_rss = m_d * lam                                  # residual-sum convention
        mu_N, _ = models.bayesian_posterior(A_d, bd, lam_rss, 1.0)
        rss = np.sum((A_d @ mu_N - bd) ** 2)
        for variant, sigma2 in [("A: sigma2 = RSS/(m-p)", rss / (m_d - p)), ("B: sigma2 = CV MSE", cv ** 2)]:
            mu_N, S_N = models.bayesian_posterior(A_d, bd, lam_rss, sigma2)
            mean, var_mean, var_pred = models.bayesian_predict(A_t, mu_N, S_N, sigma2)
            half_pred = 1.96 * np.sqrt(var_pred)
            half_mean = 1.96 * np.sqrt(var_mean)
            inside = np.abs(bt - mean) <= half_pred          # True if the measurement is covered
            inside_mean = np.abs(bt - mean) <= half_mean
            cov_k, wid_k = [], []
            for k in range(4):
                cov_k.append(float(inside[band_t == k].mean()))
                wid_k.append(float(2 * half_pred[band_t == k].mean()))
            row = [name, variant, round(float(sigma2), 3), round(100 * inside.mean(), 2),
                   round(100 * inside_mean.mean(), 2), round(float(2 * half_pred.mean()), 3),
                   round(float(2 * half_mean.mean()), 3)]
            for c in cov_k:
                row.append(round(100 * c, 2))
            for w in wid_k:
                row.append(round(w, 3))
            table.append(row)
            cov_plot.append(cov_k)
            width_plot.append(wid_k)
            labels.append(f"{name}, {variant}")
            intervals[(name, variant)] = (mean - half_pred, mean + half_pred)
            print(f"{name}, {variant}: sigma = {np.sqrt(sigma2):.3f} dB | prediction-interval coverage "
                  f"{100 * inside.mean():.1f}% (by band {np.round(100 * np.array(cov_k), 1)}) | "
                  f"mean-interval coverage {100 * inside_mean.mean():.1f}%")
    header = ["model", "sigma2_variant", "sigma2_dB2", "prediction_interval_coverage_percent",
              "mean_interval_coverage_percent", "prediction_interval_width_dB", "mean_interval_width_dB"]
    for b in data_and_split.BAND_LABELS:
        header.append(f"coverage_{b}")
    for b in data_and_split.BAND_LABELS:
        header.append(f"width_{b}_dB")
    save_test_csv("bayesian_coverage.csv", header, table)
    plots.plot_coverage_by_band(labels, cov_plot, width_plot,
                                "Test coverage of 95% Bayesian prediction intervals (22 unseen configurations)",
                                "fig14_bayesian_coverage_test")
    return intervals


###   step 9 - figures   ###

def make_test_figures(fitted, band_rmse_for_plot, configs_t, cfg_rmse, intervals, Xt, bt, freq_t, groups_t):
    fig_models = [n for n in FIGURE_MODELS if n in fitted]
    colors = [plots.MODEL_COLORS[n] for n in fig_models]
    table_models = list(fitted.keys())
    plots.plot_global_rmse(table_models, [fitted[n]["train_rmse"] for n in table_models],
                           [fitted[n]["cv_rmse"] for n in table_models],
                           [fitted[n]["test_rmse"] for n in table_models], "fig02_global_rmse")
    plots.plot_band_rmse(fig_models, [band_rmse_for_plot[n] for n in fig_models], "fig03_band_rmse", colors)
    plots.plot_residuals_vs_frequency(fig_models, freq_t, [fitted[n]["pred_test"] - bt for n in fig_models],
                                      "fig04_residuals_vs_frequency", colors)
    plots.plot_parity(fig_models, bt, [fitted[n]["pred_test"] for n in fig_models], "fig05_parity", colors)

    # three configurations chosen by a documented rule: lowest, median and highest Ridge test RMSE
    ref = "Ridge (linear)"
    order = np.argsort(cfg_rmse[ref])
    chosen = [order[0], order[len(order) // 2], order[-1]]
    titles, f_list, meas_list, interval_list = [], [], [], []
    pred_lists = [[] for _ in fig_models]
    lo_all, hi_all = intervals[("Bayesian linear", "A: sigma2 = RSS/(m-p)")]
    for tag, ci in zip(["lowest", "median", "highest"], chosen):
        sel = groups_t == configs_t[ci]
        x0 = Xt[:, sel][:, 0]
        titles.append(f"{tag} Ridge RMSE ({cfg_rmse[ref][ci]:.1f} dB): alpha = {x0[1]:g} deg, c = {x0[2]:g} m,\n"
                      f"U = {x0[3]:g} m/s, delta* = {x0[4]:.2e} m")
        f_list.append(freq_t[sel])
        meas_list.append(bt[sel])
        interval_list.append((lo_all[sel], hi_all[sel]))
        for m_i, n in enumerate(fig_models):
            pred_lists[m_i].append(fitted[n]["pred_test"][sel])
    plots.plot_config_spectra(titles, f_list, meas_list, fig_models, pred_lists, colors,
                              "fig15_configuration_spectra", interval_list=interval_list)
    plots.plot_config_differences([str(c) for c in configs_t[order]],
                                  [cfg_rmse[n][order] - cfg_rmse[ref][order] for n in fig_models[1:]],
                                  fig_models[1:], colors[1:], "fig16_configuration_differences")

    # Bayesian intervals of every test point against frequency (variant A)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, key in zip(axes, [("Bayesian linear", "A: sigma2 = RSS/(m-p)"),
                              ("Bayesian polynomial + interactions", "A: sigma2 = RSS/(m-p)")]):
        lo, hi = intervals[key]
        mid = (lo + hi) / 2
        inside = (bt >= lo) & (bt <= hi)
        ax.errorbar(freq_t, mid - bt, yerr=(hi - lo) / 2, fmt="none", ecolor="#9ecae1", alpha=0.5)
        ax.scatter(freq_t[inside], (mid - bt)[inside], s=8, color="#1f77b4", label="measurement inside 95% PI")
        ax.scatter(freq_t[~inside], (mid - bt)[~inside], s=14, color="#d62728", label="measurement outside")
        ax.axhline(0, color="k", linewidth=0.8)
        plots.format_frequency_axis(ax)
        ax.set_xlabel("Frequency (Hz, log scale)")
        ax.set_title(key[0] + f" ({100 * inside.mean():.1f}% inside)")
        plots.add_band_edges(ax)
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].set_ylabel("Predicted mean - measured (dB), bar = 95% PI half-width")
    axes[0].legend(fontsize=8)
    plots.save_figure(fig, "fig13_bayesian_prediction_intervals")


###   main: run the steps in order   ###

def main():
    torch.set_num_threads(4)
    os.makedirs(data_and_split.TEST_DIR, exist_ok=True)

    # data, split and the frozen selections (both must exist)
    X_full, b_full, encoded, metadata = data_and_split.pull_dataset()
    X_rows, b_flat = encoded, b_full.ravel()
    dev_idx, test_idx, folds, groups = data_and_split.official_grouped_split(metadata)
    split_summary = data_and_split.check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
    with open(os.path.join(data_and_split.VALIDATION_DIR, "selection_regression.json")) as fh:
        sel_reg = json.load(fh)
    with open(os.path.join(data_and_split.VALIDATION_DIR, "selection_mlp.json")) as fh:
        sel_mlp = json.load(fh)

    write_frozen_protocol(split_summary, sel_reg, sel_mlp)
    development_oof_analysis(X_full, b_flat, folds, groups, sel_mlp)
    print("Now refitting on development data and predicting the test set once.")

    bd, bt = b_flat[dev_idx], b_flat[test_idx]          # measured dB, development and test
    Xt = X_full[:, test_idx]                            # (5 x 308) test inputs
    freq_t = X_full[0, test_idx]
    groups_t = groups[test_idx]
    band_t = data_and_split.band_of_frequency(freq_t)

    fitted, mlp_seed_test = refit_frozen_models(X_full, X_rows, bd, bt, dev_idx, test_idx, sel_reg, sel_mlp)
    global_metrics(fitted, mlp_seed_test, bd, bt)
    write_test_predictions(fitted, test_idx, groups_t, freq_t, band_t, bt)
    band_rmse_for_plot = band_metrics(fitted, mlp_seed_test, bt, band_t, groups_t)
    configs_t, cfg_rmse = configuration_analysis(fitted, Xt, bt, groups_t, band_t)
    intervals = bayesian_test_coverage(X_rows, bd, bt, band_t, dev_idx, test_idx, sel_reg)
    make_test_figures(fitted, band_rmse_for_plot, configs_t, cfg_rmse, intervals, Xt, bt, freq_t, groups_t)

    # reproduction check against the Midterm (same split, same OLS/Ridge code)
    midterm = {"Training mean": 7.0588, "OLS (linear)": 4.6078, "Ridge (linear)": 4.6030}
    for n, v in midterm.items():
        print(f"Midterm check {n}: test RMSE {fitted[n]['test_rmse']:.4f} (Midterm {v:.4f})")
    print("Saved results/test/ and the test figures.")


if __name__ == "__main__":
    main()
