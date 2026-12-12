"""Stage 1 - selection of the REGRESSION models (DEVELOPMENT DATA ONLY).

Run from the repository root:   python -m final.select_regression      (about 5 seconds)

No test observation is used anywhere in this file. Every number comes from grouped
5-fold cross-validation inside the 1195 development observations (84 configurations).

Steps (one function each, called in this order by main()):
  1. check the grouped split and reproduce the Midterm SVD/PCA numbers
  2. Model 1: training-mean baseline, OLS and Ridge on the 5 standardized inputs
  3. Model 2: Carina's additive polynomial search (243 degree combinations)
  4. Model 3: squares, interactions and regularization (controlled comparison)
  5. SVD conditioning of the design matrices
  6. PCA scores as Ridge inputs
  7. out-of-fold predictions of every regression model, by frequency band
  8. Bayesian linear regression: out-of-fold coverage of 95% prediction intervals
  9. save the selected settings in results/validation/selection_regression.json
"""
import json
import os

import numpy as np

from final import data_and_split
from final import models
from final import plots

ALL_FIVE = [0, 1, 2, 3, 4]          # indices of the five inputs (f, alpha, c, U, delta)


def save_csv(filename, header, rows):
    # every table of this stage goes to results/validation/
    data_and_split.write_csv(os.path.join(data_and_split.VALIDATION_DIR, filename), header, rows)


def parsimonious_choice(candidates):
    # Course parsimony rule (Ch. 3 guided exercise, Step 9 p. 11 and Task 4 p. 18):
    # E_threshold = 1.10 * E_min, where E is the cross-validation MSE (= RMSE squared).
    # Among the candidates under the threshold, keep the one with the fewest terms
    # (ties broken by the lower CV error).
    # candidates: list of dictionaries with keys "name", "cv_rmse" and "size".
    best_rmse = min(c["cv_rmse"] for c in candidates)
    eligible = []
    for c in candidates:
        if c["cv_rmse"] ** 2 <= 1.10 * best_rmse ** 2:
            eligible.append(c)
    chosen = eligible[0]
    for c in eligible[1:]:
        if (c["size"], c["cv_rmse"]) < (chosen["size"], chosen["cv_rmse"]):
            chosen = c
    return chosen


###   step 1 - split check and Midterm SVD / PCA numbers   ###

def check_midterm_svd_pca(X_dev):
    # Reproduces Problems 1-2 of the Midterm on the development inputs X_dev (5 x 1195).
    rank_X, cond_X, s_X = models.numerical_rank_and_condition(X_dev)
    Z_dev, _, _ = data_and_split.standardize_training(X_dev)
    rank_Z, cond_Z, s_Z = models.numerical_rank_and_condition(Z_dev)
    m_dev = X_dev.shape[1]
    eigenvalues = s_Z ** 2 / (m_dev - 1)              # lambda_j = sigma_j^2 / (m - 1)
    cumulative = 100 * np.cumsum(eigenvalues) / eigenvalues.sum()
    U, S, Vt = np.linalg.svd(Z_dev, full_matrices=False)
    Z_4 = U[:, :4] @ (U[:, :4].T @ Z_dev)             # reconstruction with 4 components
    recon_error_4 = np.linalg.norm(Z_dev - Z_4) ** 2 / np.linalg.norm(Z_dev) ** 2
    print(f"SVD/PCA check: cond(X) = {cond_X:.1f}, cond(Z) = {cond_Z:.4f}, "
          f"cumulative variance = {np.round(cumulative, 2)}, recon. error k=4 = {recon_error_4:.6f}")
    return {"singular_values_X": s_X.tolist(), "singular_values_Z": s_Z.tolist(),
            "rank_X": rank_X, "rank_Z": rank_Z, "cond_X": cond_X, "cond_Z": cond_Z,
            "eigenvalues_R": eigenvalues.tolist(), "cumulative_variance_percent": cumulative.tolist(),
            "relative_reconstruction_error_k4": recon_error_4,
            "midterm_reference": {"cond_X": 530064.2426157604, "cond_Z": 3.6827238073935042,
                                  "cumulative_variance_percent": [43.02, 65.95, 83.79, 96.83, 100.0],
                                  "relative_reconstruction_error_k4": 0.031723}}


###   step 2 - Model 1: baseline, OLS and Ridge   ###

def run_model1(X_rows, b_flat, folds, n_dev):
    # Baseline: predict the mean of the fold's training responses for every validation
    # observation (Ch. 5 notes, p. 10). Then OLS and Ridge on the 5 standardized inputs.
    base_sse = 0.0
    for train_idx, val_idx in folds:
        base_sse += np.sum((np.mean(b_flat[train_idx]) - b_flat[val_idx]) ** 2)
    baseline_cv = np.sqrt(base_sse / n_dev)

    ols_cv = models.cv_rmse("linear", {}, X_rows, b_flat, folds, 0.0)
    ridge_lambda, ridge_cv, ridge_curve = models.select_lambda("linear", {}, X_rows, b_flat, folds)
    print(f"Model 1: baseline CV {baseline_cv:.4f} | OLS CV {ols_cv:.4f} | "
          f"Ridge CV {ridge_cv:.4f} at lambda = {ridge_lambda:g}  (Midterm: 6.8847 / 4.9271 / 4.9256 at 0.01)")
    curve_rows = []
    for lam, value in zip(models.RIDGE_LAMBDAS, ridge_curve):
        curve_rows.append([lam, value])
    save_csv("ridge_linear_validation_curve.csv", ["lambda", "pooled_cv_rmse_dB"], curve_rows)
    return baseline_cv, ols_cv, ridge_lambda, ridge_cv


###   step 3 - Model 2: Carina's additive polynomial search   ###

def run_model2_additive_search(X_rows, b_flat, folds, ols_cv):
    # Carina's search (unchanged logic, now on the official folds): every input gets
    # degree 0, 1 or 2 -> 3^5 = 243 candidate models, all fitted with OLS.
    results = [] # for each polynomial: (cv_rmse, degrees, number_of_terms)
    for d0 in [0, 1, 2]:                  # frequency
        for d1 in [0, 1, 2]:              # angle
            for d2 in [0, 1, 2]:          # chord length
                for d3 in [0, 1, 2]:      # velocity
                    for d4 in [0, 1, 2]:  # displacement thickness
                        degrees = (d0, d1, d2, d3, d4)
                        cv_rmse = models.cv_rmse_poly(X_rows, b_flat, degrees, folds)
                        results.append((cv_rmse, degrees, sum(degrees)))

    # (key=lambda r: r[0] means "compare the rows by their first element", the CV RMSE;
    #  key=lambda r: (r[2], r[0]) below compares by number of terms first, then CV RMSE)
    results.sort(key=lambda r: r[0]) # sort by CV RMSE (lowest on top)

    # best by CV error
    best_cv_rmse, best_degrees, best_terms = results[0]

    # parsimonious: fewest terms within 10% of the best CV MSE (based on ch3 guided exercise)
    eligible = [r for r in results if r[0]**2 <= 1.10 * best_cv_rmse**2]
    pars_cv_rmse, pars_degrees, pars_terms = min(eligible, key=lambda r: (r[2], r[0]))

    print(f"Model 2: min-CV degrees {best_degrees} ({best_cv_rmse:.4f} dB, {best_terms} terms) | "
          f"parsimonious {pars_degrees} ({pars_cv_rmse:.4f} dB, {pars_terms} terms)")
    table = []
    for c, d, t in results:
        table.append([str(d), t, round(float(c), 5)])
    save_csv("additive_polynomial_search.csv",
             ["degrees_f_alpha_c_U_delta", "n_terms_without_intercept", "pooled_cv_rmse_dB"], table)
    plots.plot_poly_complexity([r[2] for r in results], [r[0] for r in results],
                               (best_terms, best_cv_rmse, str(best_degrees)),
                               (pars_terms, pars_cv_rmse, str(pars_degrees)), ols_cv,
                               "fig06_additive_polynomial_complexity")
    return {"best_degrees": list(best_degrees), "best_cv_rmse": best_cv_rmse,
            "parsimonious_degrees": list(pars_degrees), "parsimonious_cv_rmse": pars_cv_rmse,
            "rule": "parsimony: fewest terms with CV MSE <= 1.10 x minimum CV MSE (Ch.3 GE Step 9)"}


###   step 4 - Model 3: squares, interactions and regularization   ###

def run_model3_feature_sets(X_rows, b_flat, folds, ols_cv):
    # Controlled comparison: the SAME folds, each set of terms fitted with OLS (lambda = 0)
    # and with Ridge (lambda chosen by grouped CV). This separates the effect of squares,
    # of interactions and of regularization.
    pairs = models.all_interaction_pairs()                 # the 10 products z_i * z_k
    f_pairs = [p for p in pairs if p[0] == 0]              # f*alpha, f*c, f*U, f*delta
    feature_sets = [("Linear", [], []),
                    ("Linear + squares", ALL_FIVE, []),
                    ("Linear + interactions", [], pairs),
                    ("Linear + squares + f-interactions", ALL_FIVE, f_pairs),
                    ("Full quadratic", ALL_FIVE, pairs)]
    table, set_info = [], {}
    for label, squares, set_pairs in feature_sets:
        settings = {"squares": squares, "pairs": set_pairs}
        cv_ols = models.cv_rmse("interactions", settings, X_rows, b_flat, folds, 0.0)
        lam, cv_ridge, curve = models.select_lambda("interactions", settings, X_rows, b_flat, folds)
        p = 6 + len(squares) + len(set_pairs)             # 5 linear terms + intercept + extras
        table.append([label, p, round(cv_ols, 4), lam, round(cv_ridge, 4)])
        pair_lists = []
        for pair in set_pairs:
            pair_lists.append(list(pair))
        set_info[label] = {"squares": squares, "pairs": pair_lists, "p": p,
                           "cv_ols": cv_ols, "lambda": float(lam), "cv_ridge": float(cv_ridge)}
        print(f"  {label:<36} p = {p:>2} | OLS CV {cv_ols:.4f} | Ridge CV {cv_ridge:.4f} (lambda {lam:g})")
    save_csv("feature_set_comparison.csv",
             ["feature_set", "n_coefficients", "cv_rmse_ols_dB", "selected_lambda", "cv_rmse_ridge_dB"], table)
    plots.plot_feature_set_comparison([r[0] for r in table], [r[1] for r in table],
                                      [r[2] for r in table], [r[4] for r in table],
                                      "fig07_squares_interactions_regularization")

    # Consistency checks between implementations (must agree to round-off):
    #  - "Linear" built here = Model 1 OLS;
    #  - "Linear + squares" built here = Carina's (2,2,2,2,2) model.
    carina_full = models.cv_rmse_poly(X_rows, b_flat, (2, 2, 2, 2, 2), folds)
    assert abs(set_info["Linear"]["cv_ols"] - ols_cv) < 1e-9, "linear builders disagree"
    assert abs(set_info["Linear + squares"]["cv_ols"] - carina_full) < 1e-9, "Carina builder disagrees"
    return set_info


def scan_single_interactions(X_rows, b_flat, folds, set_info):
    # Which single interaction helps most when added to the linear + squares model (OLS)?
    base_cv = set_info["Linear + squares"]["cv_ols"]
    names = data_and_split.SHORT_NAMES
    table, gains, labels = [], [], []
    for pair in models.all_interaction_pairs():
        settings = {"squares": ALL_FIVE, "pairs": [pair]}
        cv_pair = models.cv_rmse("interactions", settings, X_rows, b_flat, folds, 0.0)
        label = names[pair[0]] + "*" + names[pair[1]]
        table.append([label, round(cv_pair, 4), round(base_cv - cv_pair, 4)])
        gains.append(base_cv - cv_pair)
        labels.append(label)
    save_csv("single_interaction_scan.csv", ["added_interaction", "cv_rmse_ols_dB", "cv_rmse_reduction_dB"], table)
    plots.plot_single_interactions(labels, gains, "fig07b_single_interaction_scan")


def choose_model3(set_info):
    # Model 3 candidates: the feature sets that contain interactions, each with its
    # CV-selected lambda. "best" = lowest CV RMSE; "parsimonious" = course rule.
    candidates = []
    for name in ["Linear + interactions", "Linear + squares + f-interactions", "Full quadratic"]:
        candidates.append({"name": name, "cv_rmse": set_info[name]["cv_ridge"], "size": set_info[name]["p"]})
    best = candidates[0]
    for c in candidates[1:]:
        if c["cv_rmse"] < best["cv_rmse"]:
            best = c
    pars = parsimonious_choice(candidates)
    print(f"Model 3: min-CV '{best['name']}' ({best['cv_rmse']:.4f} dB) | "
          f"parsimonious '{pars['name']}' ({pars['cv_rmse']:.4f} dB)")
    return best["name"], pars["name"]


def settings_of(set_info, name):
    # squares and interaction pairs of one feature set, ready for models.make_design_matrices
    pairs = []
    for pair in set_info[name]["pairs"]:
        pairs.append(tuple(pair))
    return {"squares": set_info[name]["squares"], "pairs": pairs}


###   step 5 - SVD conditioning of the design matrices   ###

def design_conditioning(X_rows, dev_idx, ridge_lambda, set_info):
    # Condition numbers (sigma_1 / sigma_r) of the development design matrices, with and
    # without standardization, and of the Ridge matrix M = A^T A + m lambda Gamma^T Gamma.
    # This is a diagnostic, not a predictive model (Ch. 1 and Ch. 3 notes, p. 18).
    Xd_rows = X_rows[dev_idx]                       # (1195 x 5) raw inputs
    m_dev = len(dev_idx)
    ones = np.ones((m_dev, 1))
    Zd = (Xd_rows - Xd_rows.mean(axis=0)) / Xd_rows.std(axis=0, ddof=1)
    pairs = models.all_interaction_pairs()

    # full quadratic (1195 x 21) built from raw inputs and from z, column by column
    raw_columns = [Xd_rows]
    z_columns = [Zd]
    for j in ALL_FIVE:
        raw_columns.append(Xd_rows[:, [j]] ** 2)
        z_columns.append(Zd[:, [j]] ** 2)
    for i, k in pairs:
        raw_columns.append(Xd_rows[:, [i]] * Xd_rows[:, [k]])
        z_columns.append(Zd[:, [i]] * Zd[:, [k]])
    raw_columns.append(ones)
    z_columns.append(ones)
    raw_quadratic = np.column_stack(raw_columns)
    z_quadratic = np.column_stack(z_columns)

    A_lin, _, _, _ = models.build_design_matrix(Xd_rows, Xd_rows)
    A_sq, _ = models.build_poly_design_matrix(Xd_rows, Xd_rows, (2, 2, 2, 2, 2))
    A_full, _, _ = models.build_interaction_design_matrix(Xd_rows, Xd_rows, ALL_FIVE, pairs)
    cases = [("Linear, physical units", np.column_stack((Xd_rows, ones)), None),
             ("Linear, standardized", A_lin, ridge_lambda),
             ("Linear + squares (Carina, z^k)", A_sq, set_info["Linear + squares"]["lambda"]),
             ("Full quadratic, physical units", raw_quadratic, None),
             ("Full quadratic, z products", z_quadratic, None),
             ("Full quadratic, columns standardized", A_full, set_info["Full quadratic"]["lambda"])]
    table = []
    for label, A, lam in cases:
        rank, cond_A, s = models.numerical_rank_and_condition(A)
        cond_M = np.nan
        if lam is not None:
            p = A.shape[1]
            gamma = np.eye(p)
            gamma[-1, -1] = 0
            M = A.T @ A + m_dev * lam * gamma
            cond_M = np.linalg.cond(M)
        table.append([label, A.shape[1], rank, float(cond_A), float(cond_A ** 2), lam, float(cond_M)])
        print(f"  cond: {label:<38} p = {A.shape[1]:>2} rank = {rank:>2} cond(A) = {cond_A:.3e}  "
              f"cond(M) = {cond_M:.3e}")
    save_csv("design_matrix_conditioning.csv",
             ["design_matrix", "p", "numerical_rank", "cond_A", "cond_AtA", "lambda", "cond_M_ridge"], table)
    cond_M_for_plot = []
    for row in table:
        if np.isnan(row[6]):
            cond_M_for_plot.append(0)
        else:
            cond_M_for_plot.append(row[6])
    plots.plot_conditioning([r[0] for r in table], [r[3] for r in table], cond_M_for_plot,
                            "fig_svd_design_conditioning")


###   step 6 - PCA scores as Ridge inputs   ###

def pca_ridge_study(X_full, X_rows, b_flat, folds, ridge_lambda, ridge_cv):
    # Question: does retaining most of the input variance also keep the information
    # needed to predict the noise? PCA is fitted inside every training fold.
    table = []
    pca_ridge = {}
    for k in [5, 4, 3]:
        lam_k, cv_k, _ = models.select_lambda("pca", {"k": k}, X_rows, b_flat, folds)
        # retained variance inside each training fold (mean over folds)
        retained = []
        for train_idx, _ in folds:
            Zf, _, _ = data_and_split.standardize_training(X_full[:, train_idx])
            sf = np.linalg.svd(Zf, compute_uv=False)
            retained.append(100 * np.sum(sf[:k] ** 2) / np.sum(sf ** 2))
        pca_ridge[k] = {"lambda": float(lam_k), "cv": float(cv_k), "retained_percent": float(np.mean(retained))}
        table.append([f"{k} PCs", round(np.mean(retained), 2), lam_k, round(cv_k, 4)])
        if k == 5:
            # invariance check: with 5 components PCA is a rotation, so Ridge with the same
            # lambda must give the same predictions as with the standardized inputs
            _, p_pca = models.cv_predictions("pca", {"k": 5}, X_rows, b_flat, folds, ridge_lambda)
            _, p_std = models.cv_predictions("linear", {}, X_rows, b_flat, folds, ridge_lambda)
            pca_ridge["max_abs_difference_k5_vs_inputs_dB"] = float(np.max(np.abs(p_pca - p_std)))
    table.insert(0, ["5 standardized inputs", 100.0, ridge_lambda, round(ridge_cv, 4)])
    save_csv("pca_ridge_validation.csv",
             ["inputs", "retained_variance_percent", "selected_lambda", "pooled_cv_rmse_dB"], table)
    print("PCA + Ridge:", table, "| k=5 vs inputs max diff:", pca_ridge["max_abs_difference_k5_vs_inputs_dB"])
    return pca_ridge


###   step 7 - out-of-fold predictions and errors by frequency band   ###

def out_of_fold_band_analysis(X_full, X_rows, b_flat, folds, groups, dev_idx, regression_models):
    # regression_models: list of (name, model_type, settings, lambda).
    # Every development observation is predicted by a model that never saw its
    # configuration; the residuals are then summarized by frequency band.
    freq_all = X_full[0]
    sorted_dev = np.sort(dev_idx)
    predictions = {}
    band_table = []
    for name, model_type, settings, lam in regression_models:
        val_idx, pred = models.cv_predictions(model_type, settings, X_rows, b_flat, folds, lam)
        order = np.argsort(val_idx)
        predictions[name] = pred[order]                    # sorted by row number
        band = data_and_split.band_of_frequency(freq_all[val_idx])
        r = models.residuals(b_flat[val_idx], pred)        # predicted - measured
        for k, label in enumerate(data_and_split.BAND_LABELS):
            sel = band == k
            band_table.append([name, label, int(sel.sum()), round(float(np.sqrt(np.mean(r[sel] ** 2))), 4),
                               round(float(np.mean(r[sel])), 4)])
    names = []
    for m in regression_models:
        names.append(m[0])
    rows = []
    for j, i in enumerate(sorted_dev):
        row = [int(i), int(groups[i]), freq_all[i], b_flat[i]]
        for n in names:
            row.append(round(float(predictions[n][j]), 4))
        rows.append(row)
    header = ["row_index", "configuration", "frequency_Hz", "measured_dB"]
    for n in names:
        header.append(n + " (dB)")
    save_csv("oof_predictions_regression.csv", header, rows)
    save_csv("oof_band_errors_regression.csv", ["model", "band", "n_obs", "rmse_dB", "mean_residual_dB"], band_table)


###   step 8 - Bayesian linear regression: out-of-fold interval coverage   ###

def bayesian_out_of_fold_coverage(X_full, X_rows, b_flat, folds, bayes_models):
    # bayes_models: list of (name, model_type, settings, lambda, CV RMSE of that model).
    # For every fold: posterior from the training configurations (Ch. 4 notes, p. 24),
    # 95% prediction interval mean +/- 1.96 sqrt(sigma^2 + a^T S_N a) for the validation
    # configurations, and a check whether each measurement falls inside.
    # Variant A (course formulation): sigma^2 = RSS/(m - p) of the training fit (Ch. 4 notes, p. 20).
    # Variant B: sigma^2 = pooled grouped-CV MSE of the same model, i.e. the scatter observed
    #            on UNSEEN configurations (Ch. 4 notes p. 25: sigma^2 may represent the total
    #            unexplained scatter, not only sensor noise). Uses development data only.
    freq_all = X_full[0]
    table, coverage_plot, width_plot, labels = [], [], [], []
    for name, model_type, settings, lam, cv_model in bayes_models:
        for variant in ["A: sigma2 = RSS/(m-p)", "B: sigma2 = CV MSE"]:
            covered, width, freq_v = [], [], []
            for train_idx, val_idx in folds:
                A_tr, A_va = models.make_design_matrices(model_type, X_rows[train_idx], X_rows[val_idx], settings)
                m_tr, p = A_tr.shape
                lam_rss = m_tr * lam                          # residual-sum convention
                mu_N, _ = models.bayesian_posterior(A_tr, b_flat[train_idx], lam_rss, 1.0)
                rss = np.sum((A_tr @ mu_N - b_flat[train_idx]) ** 2)
                if variant.startswith("A"):
                    sigma2 = rss / (m_tr - p)
                else:
                    sigma2 = cv_model ** 2
                mu_N, S_N = models.bayesian_posterior(A_tr, b_flat[train_idx], lam_rss, sigma2)
                mean, var_mean, var_pred = models.bayesian_predict(A_va, mu_N, S_N, sigma2)
                half = 1.96 * np.sqrt(var_pred)               # half-width of the interval
                covered.append(np.abs(b_flat[val_idx] - mean) <= half)
                width.append(2 * half)
                freq_v.append(freq_all[val_idx])
            covered = np.concatenate(covered)
            width = np.concatenate(width)
            band = data_and_split.band_of_frequency(np.concatenate(freq_v))
            cov_k, wid_k = [], []
            for k in range(4):
                cov_k.append(float(covered[band == k].mean()))
                wid_k.append(float(width[band == k].mean()))
            row = [name, variant, round(100 * covered.mean(), 2), round(width.mean(), 3)]
            for c in cov_k:
                row.append(round(100 * c, 2))
            table.append(row)
            coverage_plot.append(cov_k)
            width_plot.append(wid_k)
            labels.append(f"{name}, {variant}")
            print(f"  OOF coverage {name}, {variant}: {100 * covered.mean():.1f}% | by band "
                  f"{np.round(100 * np.array(cov_k), 1)}")
    header = ["model", "sigma2_variant", "coverage_percent", "mean_width_dB"]
    for b in data_and_split.BAND_LABELS:
        header.append(f"coverage_{b}")
    save_csv("bayesian_oof_coverage.csv", header, table)
    plots.plot_coverage_by_band(labels, coverage_plot, width_plot,
                                "Out-of-fold (validation) coverage of 95% Bayesian prediction intervals",
                                "fig14a_bayesian_coverage_validation")


###   main: run the steps in order   ###

def main():
    os.makedirs(data_and_split.VALIDATION_DIR, exist_ok=True)

    # step 1 - data and grouped split
    X_full, b_full, encoded, metadata = data_and_split.pull_dataset()
    X_rows = encoded            # (1503 x 5): observations in rows, as in the Midterm design matrices
    b_flat = b_full.ravel()     # (1503,)
    dev_idx, test_idx, folds, groups = data_and_split.official_grouped_split(metadata)
    split_summary = data_and_split.check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
    print("Grouped split:", split_summary)
    # From here on only dev_idx (and the folds, which are inside dev_idx) are used.
    X_dev = X_full[:, dev_idx]                 # (5 x 1195)
    plots.plot_development_spectra(X_dev[0], b_flat[dev_idx], groups[dev_idx], X_dev[3], X_dev[2],
                                   "fig01_development_spectra")
    svd_pca = check_midterm_svd_pca(X_dev)

    # steps 2 to 4 - the three regression models
    baseline_cv, ols_cv, ridge_lambda, ridge_cv = run_model1(X_rows, b_flat, folds, len(dev_idx))
    model2 = run_model2_additive_search(X_rows, b_flat, folds, ols_cv)
    set_info = run_model3_feature_sets(X_rows, b_flat, folds, ols_cv)
    scan_single_interactions(X_rows, b_flat, folds, set_info)
    m3_best, m3_pars = choose_model3(set_info)

    # steps 5 and 6 - SVD and PCA studies
    design_conditioning(X_rows, dev_idx, ridge_lambda, set_info)
    pca_ridge = pca_ridge_study(X_full, X_rows, b_flat, folds, ridge_lambda, ridge_cv)

    # step 7 - out-of-fold band analysis of every regression model
    regression_models = [
        ("Ridge (linear)", "linear", {}, ridge_lambda),
        ("OLS (linear)", "linear", {}, 0.0),
        ("Additive polynomial", "additive", {"degrees": tuple(model2["best_degrees"])}, 0.0),
        ("Additive polynomial (parsimonious)", "additive", {"degrees": tuple(model2["parsimonious_degrees"])}, 0.0),
        ("Polynomial + interactions", "interactions", settings_of(set_info, m3_best), set_info[m3_best]["lambda"]),
        ("Polynomial + interactions (parsimonious)", "interactions", settings_of(set_info, m3_pars),
         set_info[m3_pars]["lambda"])]
    out_of_fold_band_analysis(X_full, X_rows, b_flat, folds, groups, dev_idx, regression_models)

    # step 8 - Bayesian intervals (linear model and the selected Model 3 terms)
    bayes_models = [("Bayesian linear", "linear", {}, ridge_lambda, ridge_cv),
                    ("Bayesian polynomial + interactions", "interactions", settings_of(set_info, m3_best),
                     set_info[m3_best]["lambda"], set_info[m3_best]["cv_ridge"])]
    bayesian_out_of_fold_coverage(X_full, X_rows, b_flat, folds, bayes_models)

    # step 9 - selected settings, frozen before any test evaluation
    selection = {
        "split": split_summary,
        "svd_pca_midterm_check": svd_pca,
        "baseline_cv_rmse": baseline_cv,
        "model1_linear": {"ols_cv_rmse": ols_cv, "ridge_lambda": float(ridge_lambda), "ridge_cv_rmse": float(ridge_cv)},
        "model2_additive": model2,
        "model3_interactions": {"feature_sets": set_info, "best": m3_best, "parsimonious": m3_pars,
                                "rule": "lambda by grouped CV (lambda = 0 allowed); same parsimony rule"},
        "pca_ridge": pca_ridge,
        "bayesian": {"models": ["Bayesian linear (Ridge lambda)",
                                f"Bayesian {m3_best} (its lambda)"],
                     "variants": ["A: sigma2 = RSS/(m-p) of the development fit",
                                  "B: sigma2 = pooled grouped-CV MSE of the model"],
                     "lambda_conversion": "lambda_RSS = m_train * lambda_Midterm",
                     "interval": "mean +/- 1.96 sqrt(sigma2 + a^T S_N a)"},
    }
    with open(os.path.join(data_and_split.VALIDATION_DIR, "selection_regression.json"), "w") as fh:
        json.dump(selection, fh, indent=2, default=float)
    print("Saved results/validation/selection_regression.json")


if __name__ == "__main__":
    main()
