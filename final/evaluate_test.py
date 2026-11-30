"""Stage 3 - ONE final evaluation of the frozen models on the 22 test configurations.

Run from the repository root, ONLY after both selection stages have finished:
    python -m final.evaluate_test

Rules (Ch. 3 notes p. 40; Ch. 5 slide 21 "select using validation; assess once on test"):
  - every setting comes from results/validation/selection_*.json (development data only);
  - the settings are copied to results/test/FROZEN_PROTOCOL.json before any test prediction;
  - each model is refitted on ALL 1195 development observations and predicts the 308 test
    observations once; nothing below feeds back into a model choice.
Outputs: results/test/*.csv and the test figures in results/figures/.
"""
import csv
import datetime
import json
import os
import subprocess

import numpy as np
import torch

from final import main as fm
from final import plots


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def rmse(r):
    return float(np.sqrt(np.mean(r ** 2)))


def development_oof_analysis(X_full, b_flat, folds, groups, sel_mlp):
    # Development-only complement to the test analysis (uses the 84 development
    # configurations, NOT the test set): out-of-fold predictions of every frozen model.
    # Regression models come from select_regression.py; the frozen MLPs are retrained
    # in every fold for their selected number of epochs (seed 8813). E* was chosen on
    # these same folds, so these MLP numbers are slightly optimistic.
    with open(os.path.join(fm.VALIDATION_DIR, "oof_predictions_regression.csv")) as fh:
        rows = list(csv.reader(fh))
    header, data = rows[0], rows[1:]
    row_idx = np.array([int(r[0]) for r in data])
    freq = np.array([float(r[2]) for r in data])
    measured = np.array([float(r[3]) for r in data])
    preds = {header[k].replace(" (dB)", ""): np.array([float(r[k]) for r in data]) for k in range(4, len(header))}
    position = {i: j for j, i in enumerate(row_idx)}
    # the regression CSV and the folds must describe the same development observations
    assert set(row_idx) == set(np.concatenate([v for _, v in folds])), "OOF rows and folds differ"
    for name, key in [("MLP", "best"), ("MLP (parsimonious)", "parsimonious")]:
        sel = sel_mlp[key]
        if key == "parsimonious" and sel["description"] == sel_mlp["best"]["description"]:
            continue
        pred = np.zeros(len(row_idx))
        for train_idx, val_idx in folds:
            _, _, p_val = fm.train_final_mlp(sel["config"], X_full[:, train_idx], b_flat[train_idx],
                                             X_full[:, val_idx], sel["selected_epochs"], sel_mlp["seeds"][0])
            pred[[position[i] for i in val_idx]] = p_val
        preds[name] = pred
    band = fm.band_of_frequency(freq)
    out = []
    for name, p in preds.items():
        r = p - measured
        for k, label in enumerate(fm.BAND_LABELS):
            sel = band == k
            out.append([name, label, int(sel.sum()), len(set(groups[row_idx[sel]])), round(rmse(r[sel]), 4),
                        round(float(np.mean(r[sel])), 4), round(float(np.std(r[sel], ddof=1)), 4)])
    write_csv(os.path.join(fm.VALIDATION_DIR, "oof_band_errors_all_models.csv"),
              ["model", "band", "n_obs", "n_configurations", "rmse_dB", "mean_residual_dB", "residual_std_dB"], out)
    fig_models = [n for n in ["Ridge (linear)", "Additive polynomial", "Polynomial + interactions", "MLP",
                              "MLP (parsimonious)"] if n in preds]
    plots.plot_residuals_vs_frequency(fig_models, freq, [preds[n] - measured for n in fig_models],
                                      "fig04a_residuals_vs_frequency_development_oof",
                                      [plots.MODEL_COLORS[n] for n in fig_models],
                                      title="Out-of-fold residuals against frequency, 84 development configurations")
    print("Development out-of-fold band analysis saved (no test data used).")


def main():
    torch.set_num_threads(4)
    os.makedirs(fm.TEST_DIR, exist_ok=True)

    ### 1. data, split and frozen selections ###
    X_full, b_full, encoded, metadata = fm.pull_dataset()
    X_rows, b_flat = encoded, b_full.ravel()
    dev_idx, test_idx, folds, groups = fm.official_grouped_split(metadata)
    split_summary = fm.check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
    with open(os.path.join(fm.VALIDATION_DIR, "selection_regression.json")) as fh:
        sel_reg = json.load(fh)
    with open(os.path.join(fm.VALIDATION_DIR, "selection_mlp.json")) as fh:
        sel_mlp = json.load(fh)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=fm.FINAL_DIR).stdout.strip()
    except OSError:
        commit = "unknown"
    frozen = {"frozen_at": datetime.datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
              "split": split_summary, "regression_selection": {k: v for k, v in sel_reg.items()
                                                               if k != "svd_pca_midterm_check"},
              "mlp_selection": {"best": sel_mlp["best"], "parsimonious": sel_mlp["parsimonious"],
                                "seeds": sel_mlp["seeds"], "epoch_rule": sel_mlp["epoch_rule"]},
              "mlp_test_reporting": "global and band metrics: every seed and their mean; per-observation "
                                    "CSV, configuration analysis, bootstrap and figures: the first "
                                    "predetermined seed (8813)",
              "bands_Hz": fm.FREQUENCY_BANDS}
    with open(os.path.join(fm.TEST_DIR, "FROZEN_PROTOCOL.json"), "w") as fh:
        json.dump(frozen, fh, indent=2)
    print("Frozen protocol written.")
    development_oof_analysis(X_full, b_flat, folds, groups, sel_mlp)
    print("Now refitting on development data and predicting the test set once.")

    Xd_rows, Xt_rows = X_rows[dev_idx], X_rows[test_idx]
    Xd, Xt = X_full[:, dev_idx], X_full[:, test_idx]
    bd, bt = b_flat[dev_idx], b_flat[test_idx]
    freq_t = X_full[0, test_idx]
    groups_t = groups[test_idx]
    band_t = fm.band_of_frequency(freq_t)

    ### 2. refit every frozen model on the development set ###
    models = {}   # name -> dict(pred_dev, pred_test, n_params, cv_rmse, settings)

    models["Training mean"] = {"pred_dev": np.full(len(bd), bd.mean()), "pred_test": np.full(len(bt), bd.mean()),
                               "n_params": 1, "cv_rmse": sel_reg["baseline_cv_rmse"], "settings": "mean of b_dev"}

    A_dev, A_test, _, _ = fm.build_design_matrix(Xd_rows, Xt_rows)
    for name, lam, cv in [("OLS (linear)", 0.0, sel_reg["model1_linear"]["ols_cv_rmse"]),
                          ("Ridge (linear)", sel_reg["model1_linear"]["ridge_lambda"],
                           sel_reg["model1_linear"]["ridge_cv_rmse"])]:
        beta = fm.fit_ridge(A_dev, bd, lam)
        models[name] = {"pred_dev": A_dev @ beta, "pred_test": A_test @ beta, "n_params": A_dev.shape[1],
                        "cv_rmse": cv, "settings": f"lambda = {lam:g}", "beta": beta}

    m2 = sel_reg["model2_additive"]
    for name, degrees, cv in [("Additive polynomial", tuple(m2["best_degrees"]), m2["best_cv_rmse"]),
                              ("Additive polynomial (parsimonious)", tuple(m2["parsimonious_degrees"]),
                               m2["parsimonious_cv_rmse"])]:
        beta, p_dev, p_test = fm.fit_poly(degrees, Xd_rows, bd, Xt_rows)
        models[name] = {"pred_dev": p_dev, "pred_test": p_test, "n_params": len(beta), "cv_rmse": cv,
                        "settings": f"degrees (f, alpha, c, U, delta) = {degrees}, OLS"}

    m3 = sel_reg["model3_interactions"]
    for name, set_name in [("Polynomial + interactions", m3["best"]),
                           ("Polynomial + interactions (parsimonious)", m3["parsimonious"])]:
        if name.endswith("(parsimonious)") and set_name == m3["best"]:
            continue                                 # same model as the best one
        info = m3["feature_sets"][set_name]
        A_d, A_t, names = fm.build_interaction_design_matrix(Xd_rows, Xt_rows, info["squares"],
                                                             [tuple(p) for p in info["pairs"]])
        beta = fm.fit_ridge(A_d, bd, info["lambda"])
        models[name] = {"pred_dev": A_d @ beta, "pred_test": A_t @ beta, "n_params": A_d.shape[1],
                        "cv_rmse": info["cv_ridge"], "settings": f"{set_name}, lambda = {info['lambda']:g}",
                        "beta": beta, "term_names": names}

    mlp_seed_test = {}
    for name, key in [("MLP", "best"), ("MLP (parsimonious)", "parsimonious")]:
        sel = sel_mlp[key]
        if key == "parsimonious" and sel["description"] == sel_mlp["best"]["description"]:
            continue
        preds_dev, preds_test = [], []
        for seed in sel_mlp["seeds"]:
            _, p_dev, p_test = fm.train_final_mlp(sel["config"], Xd, bd, Xt, sel["selected_epochs"], seed)
            preds_dev.append(p_dev)
            preds_test.append(p_test)
        mlp_seed_test[name] = preds_test
        models[name] = {"pred_dev": preds_dev[0], "pred_test": preds_test[0], "n_params": sel["n_parameters"],
                        "cv_rmse": sel["cv_rmse"], "settings": sel["description"] + f", {sel['selected_epochs']} epochs",
                        "seed_train": [fm.calc_rmse(bd, p) for p in preds_dev],
                        "seed_test": [fm.calc_rmse(bt, p) for p in preds_test]}

    ### 3. global metrics ###
    global_rows = []
    for name, mod in models.items():
        tr = fm.calc_rmse(bd, mod["pred_dev"])
        te = fm.calc_rmse(bt, mod["pred_test"])
        mae = fm.calc_mae(bt, mod["pred_test"])
        seed_info = ""
        if "seed_test" in mod:
            tr, te = float(np.mean(mod["seed_train"])), float(np.mean(mod["seed_test"]))
            mae = float(np.mean([fm.calc_mae(bt, p) for p in mlp_seed_test[name]]))
            seed_info = " ".join(f"{v:.3f}" for v in mod["seed_test"])
        mod.update(train_rmse=tr, test_rmse=te, test_mae=mae)
        global_rows.append([name, mod["n_params"], round(tr, 4), round(mod["cv_rmse"], 4), round(te, 4),
                            round(mae, 4), seed_info, mod["settings"]])
        print(f"{name:<42} p = {mod['n_params']:>5} | train {tr:.4f} | CV {mod['cv_rmse']:.4f} | "
              f"test {te:.4f} | MAE {mae:.4f} {seed_info}")
    write_csv(os.path.join(fm.TEST_DIR, "global_metrics.csv"),
              ["model", "n_parameters", "train_rmse_dB", "cv_rmse_dB", "test_rmse_dB", "test_mae_dB",
               "test_rmse_per_seed_dB", "settings"], global_rows)

    ### 4. per-observation predictions and residuals (residual = predicted - measured) ###
    names = list(models.keys())
    obs_rows = []
    for j, i in enumerate(test_idx):
        row = [int(i), int(groups_t[j]), freq_t[j], fm.BAND_LABELS[band_t[j]], bt[j]]
        for n in names:
            row += [round(float(models[n]["pred_test"][j]), 4),
                    round(float(models[n]["pred_test"][j] - bt[j]), 4)]
        obs_rows.append(row)
    header = ["row_index", "configuration", "frequency_Hz", "band", "measured_dB"]
    for n in names:
        header += [f"{n} predicted_dB", f"{n} residual_dB"]
    write_csv(os.path.join(fm.TEST_DIR, "test_predictions.csv"), header, obs_rows)

    ### 5. error by frequency band ###
    band_rows = []
    band_rmse_plot = {}
    for n in names:
        r_all = [p - bt for p in mlp_seed_test[n]] if n in mlp_seed_test else [models[n]["pred_test"] - bt]
        band_rmse_plot[n] = []
        for k, label in enumerate(fm.BAND_LABELS):
            sel = band_t == k
            band_rmse_seed = [rmse(r[sel]) for r in r_all]
            r0 = r_all[0][sel]
            band_rmse_plot[n].append(float(np.mean(band_rmse_seed)))
            band_rows.append([n, label, int(sel.sum()), len(set(groups_t[sel])),
                              round(float(np.mean(band_rmse_seed)), 4),
                              round(float(np.mean([np.mean(np.abs(r[sel])) for r in r_all])), 4),
                              round(float(np.mean([np.mean(r[sel]) for r in r_all])), 4),
                              round(float(np.mean([np.std(r[sel], ddof=1) for r in r_all])), 4),
                              " ".join(f"{v:.3f}" for v in band_rmse_seed) if len(r_all) > 1 else ""])
    write_csv(os.path.join(fm.TEST_DIR, "band_metrics.csv"),
              ["model", "band", "n_obs", "n_configurations", "rmse_dB", "mae_dB", "mean_residual_dB",
               "residual_std_dB", "rmse_per_seed_dB"], band_rows)

    ### 6. configuration-level analysis: are improvements driven by a few configurations? ###
    configs_t = np.unique(groups_t)
    ref = "Ridge (linear)"
    cfg_rmse = {n: np.array([rmse(models[n]["pred_test"][groups_t == c] - bt[groups_t == c]) for c in configs_t])
                for n in names}
    cfg_rows = []
    for ci, c in enumerate(configs_t):
        sel = groups_t == c
        x0 = Xt[:, sel][:, 0]
        cfg_rows.append([int(c), int(sel.sum()), x0[1], x0[2], x0[3], x0[4]] +
                        [round(float(cfg_rmse[n][ci]), 4) for n in names])
    write_csv(os.path.join(fm.TEST_DIR, "configuration_metrics.csv"),
              ["configuration", "n_obs", "angle_deg", "chord_m", "velocity_m_s", "displacement_thickness_m"] +
              [f"{n} rmse_dB" for n in names], cfg_rows)

    # Cluster bootstrap: resample the 22 TEST CONFIGURATIONS (not single measurements, which are
    # not independent within a configuration) and recompute the RMSE difference to Ridge.
    rng = np.random.default_rng(8813)
    n_boot = 2000
    boot_rows = []
    cfg_index = [np.where(groups_t == c)[0] for c in configs_t]
    for n in names:
        if n == ref:
            continue
        for k, label in [(None, "all")] + list(enumerate(fm.BAND_LABELS)):
            diffs = []
            for _ in range(n_boot):
                pick = rng.integers(0, len(configs_t), len(configs_t))
                idx = np.concatenate([cfg_index[c] for c in pick])
                if k is not None:
                    idx = idx[band_t[idx] == k]
                if len(idx) == 0:
                    # few configurations reach the highest band; a resample may contain none
                    continue
                diffs.append(rmse(models[n]["pred_test"][idx] - bt[idx]) - rmse(models[ref]["pred_test"][idx] - bt[idx]))
            sel = np.ones(len(bt), bool) if k is None else band_t == k
            observed = rmse(models[n]["pred_test"][sel] - bt[sel]) - rmse(models[ref]["pred_test"][sel] - bt[sel])
            better = int(np.sum(cfg_rmse[n] < cfg_rmse[ref])) if k is None else ""
            boot_rows.append([n, label, round(observed, 4), round(float(np.percentile(diffs, 2.5)), 4),
                              round(float(np.percentile(diffs, 97.5)), 4), better])
    write_csv(os.path.join(fm.TEST_DIR, "difference_to_ridge_bootstrap.csv"),
              ["model", "band", "rmse_minus_ridge_dB", "ci95_low_dB", "ci95_high_dB",
               "configs_better_than_ridge_of_22"], boot_rows)

    ### 7. Bayesian prediction intervals on the test configurations ###
    bayes = sel_reg["bayesian"]
    m3_info = m3["feature_sets"][m3["best"]]
    bayes_models = [("Bayesian linear", A_dev, A_test, sel_reg["model1_linear"]["ridge_lambda"],
                     sel_reg["model1_linear"]["ridge_cv_rmse"])]
    A_d3, A_t3, _ = fm.build_interaction_design_matrix(Xd_rows, Xt_rows, m3_info["squares"],
                                                       [tuple(p) for p in m3_info["pairs"]])
    bayes_models.append(("Bayesian polynomial + interactions", A_d3, A_t3, m3_info["lambda"], m3_info["cv_ridge"]))
    cov_rows, cov_plot, width_plot, labels_plot, interval_store = [], [], [], [], {}
    for name, A_d, A_t, lam, cv in bayes_models:
        m_d, p = A_d.shape
        lam_rss = m_d * lam
        mu_N, _ = fm.bayesian_posterior(A_d, bd, lam_rss, 1.0)
        rss = np.sum((A_d @ mu_N - bd) ** 2)
        for variant, sigma2 in [("A: sigma2 = RSS/(m-p)", rss / (m_d - p)), ("B: sigma2 = CV MSE", cv ** 2)]:
            mu_N, S_N = fm.bayesian_posterior(A_d, bd, lam_rss, sigma2)
            mean, var_mean, var_pred = fm.bayesian_predict(A_t, mu_N, S_N, sigma2)
            half_pred = 1.96 * np.sqrt(var_pred)
            half_mean = 1.96 * np.sqrt(var_mean)
            inside = np.abs(bt - mean) <= half_pred
            inside_mean = np.abs(bt - mean) <= half_mean
            cov_k = [float(inside[band_t == k].mean()) for k in range(4)]
            wid_k = [float(2 * half_pred[band_t == k].mean()) for k in range(4)]
            cov_rows.append([name, variant, round(float(sigma2), 3), round(100 * inside.mean(), 2),
                             round(100 * inside_mean.mean(), 2), round(float(2 * half_pred.mean()), 3),
                             round(float(2 * half_mean.mean()), 3)] + [round(100 * c, 2) for c in cov_k] +
                            [round(w, 3) for w in wid_k])
            cov_plot.append(cov_k)
            width_plot.append(wid_k)
            labels_plot.append(f"{name}, {variant}")
            interval_store[(name, variant)] = (mean - half_pred, mean + half_pred)
            print(f"{name}, {variant}: sigma = {np.sqrt(sigma2):.3f} dB | prediction-interval coverage "
                  f"{100 * inside.mean():.1f}% (by band {np.round(100 * np.array(cov_k), 1)}) | "
                  f"mean-interval coverage {100 * inside_mean.mean():.1f}%")
    write_csv(os.path.join(fm.TEST_DIR, "bayesian_coverage.csv"),
              ["model", "sigma2_variant", "sigma2_dB2", "prediction_interval_coverage_percent",
               "mean_interval_coverage_percent", "prediction_interval_width_dB", "mean_interval_width_dB"] +
              [f"coverage_{b}" for b in fm.BAND_LABELS] + [f"width_{b}_dB" for b in fm.BAND_LABELS], cov_rows)
    plots.plot_coverage_by_band(labels_plot, cov_plot, width_plot,
                                "Test coverage of 95% Bayesian prediction intervals (22 unseen configurations)",
                                "fig14_bayesian_coverage_test")

    ### 8. figures ###
    fig_models = [n for n in ["Ridge (linear)", "Additive polynomial", "Polynomial + interactions", "MLP",
                              "MLP (parsimonious)"] if n in models]
    colors = [plots.MODEL_COLORS[n] for n in fig_models]
    table_models = list(models.keys())
    plots.plot_global_rmse(table_models, [models[n]["train_rmse"] for n in table_models],
                           [models[n]["cv_rmse"] for n in table_models],
                           [models[n]["test_rmse"] for n in table_models], "fig02_global_rmse")
    plots.plot_band_rmse(fig_models, [band_rmse_plot[n] for n in fig_models], "fig03_band_rmse", colors)
    plots.plot_residuals_vs_frequency(fig_models, freq_t, [models[n]["pred_test"] - bt for n in fig_models],
                                      "fig04_residuals_vs_frequency", colors)
    plots.plot_parity(fig_models, bt, [models[n]["pred_test"] for n in fig_models], "fig05_parity", colors)

    # configurations chosen by a documented rule: lowest, median and highest Ridge test RMSE
    order = np.argsort(cfg_rmse[ref])
    chosen = [order[0], order[len(order) // 2], order[-1]]
    titles, f_list, meas_list, intervals = [], [], [], []
    pred_lists = [[] for _ in fig_models]
    lo_all, hi_all = interval_store[("Bayesian linear", "A: sigma2 = RSS/(m-p)")]
    for tag, ci in zip(["lowest", "median", "highest"], chosen):
        sel = groups_t == configs_t[ci]
        x0 = Xt[:, sel][:, 0]
        titles.append(f"{tag} Ridge RMSE ({cfg_rmse[ref][ci]:.1f} dB): alpha = {x0[1]:g} deg, c = {x0[2]:g} m,\n"
                      f"U = {x0[3]:g} m/s, delta* = {x0[4]:.2e} m")
        f_list.append(freq_t[sel])
        meas_list.append(bt[sel])
        intervals.append((lo_all[sel], hi_all[sel]))
        for m_i, n in enumerate(fig_models):
            pred_lists[m_i].append(models[n]["pred_test"][sel])
    plots.plot_config_spectra(titles, f_list, meas_list, fig_models, pred_lists, colors,
                              "fig15_configuration_spectra", interval_list=intervals)
    plots.plot_config_differences([str(c) for c in configs_t[order]],
                                  [cfg_rmse[n][order] - cfg_rmse[ref][order] for n in fig_models[1:]],
                                  fig_models[1:], colors[1:], "fig16_configuration_differences")

    # Bayesian intervals on all test points against frequency (linear model, variant A)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, key in zip(axes, [("Bayesian linear", "A: sigma2 = RSS/(m-p)"),
                              ("Bayesian polynomial + interactions", "A: sigma2 = RSS/(m-p)")]):
        lo, hi = interval_store[key]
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

    ### 9. reproduction check against the Midterm (same split, same OLS/Ridge code) ###
    midterm = {"Training mean": 7.0588, "OLS (linear)": 4.6078, "Ridge (linear)": 4.6030}
    for n, v in midterm.items():
        print(f"Midterm check {n}: test RMSE {models[n]['test_rmse']:.4f} (Midterm {v:.4f})")
    print("Saved results/test/ and the test figures.")


if __name__ == "__main__":
    main()
