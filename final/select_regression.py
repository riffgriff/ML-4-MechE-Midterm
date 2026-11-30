"""Stage 1 - regression models, SVD/PCA and Bayesian set-up (DEVELOPMENT DATA ONLY).

Run from the repository root:   python -m final.select_regression

What this script does (no test observation is used anywhere):
  1. checks the official grouped split and reproduces the Midterm SVD/PCA numbers
  2. Model 1: OLS and Ridge on the 5 standardized inputs (lambda by grouped CV)
  3. Model 2: Carina's additive polynomial search (243 degree combinations)
  4. Model 3: polynomial terms with interactions, compared with and without Ridge
  5. SVD conditioning of the design matrices
  6. PCA inputs for Ridge (the MLP part of the PCA study is in select_mlp.py)
  7. Bayesian linear regression: out-of-fold prediction-interval coverage
  8. writes the selected settings to results/validation/selection_regression.json
"""
import csv
import json
import os

import numpy as np

from final import main as fm
from final import plots


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def parsimonious_choice(candidates, error_index, size_index):
    # Course parsimony rule (Ch. 3 guided exercise, Step 9 p. 11 and Task 4 p. 18):
    # E_threshold = 1.10 * E_min, where E is the cross-validation MSE (not the RMSE).
    # Among the candidates under the threshold, keep the one with the fewest terms
    # (ties broken by the lower CV error).
    best_rmse = min(c[error_index] for c in candidates)
    eligible = [c for c in candidates if c[error_index] ** 2 <= 1.10 * best_rmse ** 2]
    return min(eligible, key=lambda c: (c[size_index], c[error_index]))


def interaction_builder(squares, pairs):
    # returns a function builder(X_train_rows, X_eval_rows) -> (A_train, A_eval)
    # for one choice of squared terms and interaction pairs
    def builder(X_tr_rows, X_ev_rows):
        A_tr, A_ev, _ = fm.build_interaction_design_matrix(X_tr_rows, X_ev_rows, squares, pairs)
        return A_tr, A_ev
    return builder


def additive_builder(degrees):
    # Carina's design matrix as a builder function
    def builder(X_tr_rows, X_ev_rows):
        return fm.build_poly_design_matrix(X_tr_rows, X_ev_rows, degrees)
    return builder


def oof_band_table(model_name, b_true, pred, freq):
    rows = []
    band = fm.band_of_frequency(freq)
    r = fm.residuals(b_true, pred)
    for k, label in enumerate(fm.BAND_LABELS):
        sel = band == k
        rows.append([model_name, label, int(sel.sum()), round(float(np.sqrt(np.mean(r[sel] ** 2))), 4),
                     round(float(np.mean(r[sel])), 4)])
    return rows


def main():
    os.makedirs(fm.VALIDATION_DIR, exist_ok=True)

    ### 1. data and grouped split ###
    X_full, b_full, encoded, metadata = fm.pull_dataset()
    X_rows = encoded            # (1503 x 5): observations in rows, as in the Midterm design matrices
    b_flat = b_full.ravel()     # (1503,)
    dev_idx, test_idx, folds, groups = fm.official_grouped_split(metadata)
    split_summary = fm.check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
    print("Grouped split:", split_summary)

    # From here on only dev_idx (and the folds, which are inside dev_idx) are used.
    X_dev = X_full[:, dev_idx]                 # (5 x 1195)
    b_dev = b_flat[dev_idx]
    freq_all = X_full[0]

    plots.plot_development_spectra(X_dev[0], b_dev, groups[dev_idx], X_dev[3], X_dev[2],
                                   "fig01_development_spectra")

    ### 1b. Midterm SVD / PCA numbers (development data, Problems 1-2) ###
    rank_X, cond_X, s_X = fm.numerical_rank_and_condition(X_dev)
    Z_dev, _, _ = fm.standardize_training(X_dev)
    rank_Z, cond_Z, s_Z = fm.numerical_rank_and_condition(Z_dev)
    m_dev = X_dev.shape[1]
    eigenvalues = s_Z ** 2 / (m_dev - 1)              # lambda_j = sigma_j^2 / (m - 1)
    cumulative = 100 * np.cumsum(eigenvalues) / eigenvalues.sum()
    U, S, Vt = np.linalg.svd(Z_dev, full_matrices=False)
    Z_4 = U[:, :4] @ (U[:, :4].T @ Z_dev)             # reconstruction with 4 components
    recon_error_4 = np.linalg.norm(Z_dev - Z_4) ** 2 / np.linalg.norm(Z_dev) ** 2
    svd_pca = {"singular_values_X": s_X.tolist(), "singular_values_Z": s_Z.tolist(),
               "rank_X": rank_X, "rank_Z": rank_Z, "cond_X": cond_X, "cond_Z": cond_Z,
               "eigenvalues_R": eigenvalues.tolist(), "cumulative_variance_percent": cumulative.tolist(),
               "relative_reconstruction_error_k4": recon_error_4,
               "midterm_reference": {"cond_X": 530064.2426157604, "cond_Z": 3.6827238073935042,
                                     "cumulative_variance_percent": [43.02, 65.95, 83.79, 96.83, 100.0],
                                     "relative_reconstruction_error_k4": 0.031723}}
    print(f"SVD/PCA check: cond(X) = {cond_X:.1f}, cond(Z) = {cond_Z:.4f}, "
          f"cumulative variance = {np.round(cumulative, 2)}, recon. error k=4 = {recon_error_4:.6f}")

    ### 2. Model 1: baseline, OLS and Ridge on the 5 standardized inputs ###
    base_sse = 0.0
    for train_idx, val_idx in folds:
        base_sse += np.sum((np.mean(b_flat[train_idx]) - b_flat[val_idx]) ** 2)
    baseline_cv = np.sqrt(base_sse / len(dev_idx))

    def linear_builder(X_tr_rows, X_ev_rows):
        A_tr, A_ev, _, _ = fm.build_design_matrix(X_tr_rows, X_ev_rows)
        return A_tr, A_ev

    ols_cv = fm.cv_rmse_for_builder(linear_builder, X_rows, b_flat, folds, 0.0)
    ridge_lambda, ridge_cv, ridge_curve = fm.select_lambda(linear_builder, X_rows, b_flat, folds)
    print(f"Model 1: baseline CV {baseline_cv:.4f} | OLS CV {ols_cv:.4f} | "
          f"Ridge CV {ridge_cv:.4f} at lambda = {ridge_lambda:g}  (Midterm: 6.8847 / 4.9271 / 4.9256 at 0.01)")
    write_csv(os.path.join(fm.VALIDATION_DIR, "ridge_linear_validation_curve.csv"),
              ["lambda", "pooled_cv_rmse_dB"], [[l, v] for l, v in zip(fm.RIDGE_LAMBDAS, ridge_curve)])

    ### 3. Model 2: Carina's additive polynomial search (unchanged logic, official folds) ###
    results = [] # for each polynomial: (cv_rmse, degrees, number_of_terms)
    for d0 in [0, 1, 2]:                  # frequency
        for d1 in [0, 1, 2]:              # angle
            for d2 in [0, 1, 2]:          # chord length
                for d3 in [0, 1, 2]:      # velocity
                    for d4 in [0, 1, 2]:  # displacement thickness
                        degrees = (d0, d1, d2, d3, d4)
                        cv_rmse = fm.cv_rmse_poly(X_rows, b_flat, degrees, folds)
                        results.append((cv_rmse, degrees, sum(degrees)))
    results.sort(key=lambda r: r[0]) # sort by CV RMSE (lowest on top)
    best_cv_rmse, best_degrees, best_terms = results[0]
    pars_cv_rmse, pars_degrees, pars_terms = parsimonious_choice(results, 0, 2)
    print(f"Model 2: min-CV degrees {best_degrees} ({best_cv_rmse:.4f} dB, {best_terms} terms) | "
          f"parsimonious {pars_degrees} ({pars_cv_rmse:.4f} dB, {pars_terms} terms)")
    write_csv(os.path.join(fm.VALIDATION_DIR, "additive_polynomial_search.csv"),
              ["degrees_f_alpha_c_U_delta", "n_terms_without_intercept", "pooled_cv_rmse_dB"],
              [[str(d), t, round(float(c), 5)] for c, d, t in results])
    plots.plot_poly_complexity([r[2] for r in results], [r[0] for r in results],
                               (best_terms, best_cv_rmse, str(best_degrees)),
                               (pars_terms, pars_cv_rmse, str(pars_degrees)), ols_cv,
                               "fig06_additive_polynomial_complexity")
    # consistency check: the full additive model (2,2,2,2,2) by Carina's builder should give the
    # same OLS predictions as the new interaction builder with all squares and no products
    carina_full = fm.cv_rmse_poly(X_rows, b_flat, (2, 2, 2, 2, 2), folds)

    ### 4. Model 3: squares, interactions and regularization (controlled comparison) ###
    all5 = [0, 1, 2, 3, 4]
    pairs = fm.all_interaction_pairs()
    f_pairs = [p for p in pairs if p[0] == 0]          # f*alpha, f*c, f*U, f*delta
    feature_sets = [("Linear", [], []),
                    ("Linear + squares", all5, []),
                    ("Linear + interactions", [], pairs),
                    ("Linear + squares + f-interactions", all5, f_pairs),
                    ("Full quadratic", all5, pairs)]
    set_rows, set_info = [], {}
    for label, sq, pr in feature_sets:
        builder = interaction_builder(sq, pr)
        cv_ols_set = fm.cv_rmse_for_builder(builder, X_rows, b_flat, folds, 0.0)
        lam_set, cv_ridge_set, curve_set = fm.select_lambda(builder, X_rows, b_flat, folds)
        p = 6 + len(sq) + len(pr)
        set_rows.append([label, p, round(cv_ols_set, 4), lam_set, round(cv_ridge_set, 4)])
        set_info[label] = {"squares": sq, "pairs": [list(x) for x in pr], "p": p,
                           "cv_ols": cv_ols_set, "lambda": float(lam_set), "cv_ridge": float(cv_ridge_set)}
        print(f"  {label:<36} p = {p:>2} | OLS CV {cv_ols_set:.4f} | Ridge CV {cv_ridge_set:.4f} (lambda {lam_set:g})")
    write_csv(os.path.join(fm.VALIDATION_DIR, "feature_set_comparison.csv"),
              ["feature_set", "n_coefficients", "cv_rmse_ols_dB", "selected_lambda", "cv_rmse_ridge_dB"], set_rows)
    plots.plot_feature_set_comparison([r[0] for r in set_rows], [r[1] for r in set_rows],
                                      [r[2] for r in set_rows], [r[4] for r in set_rows],
                                      "fig07_squares_interactions_regularization")
    assert abs(set_info["Linear"]["cv_ols"] - ols_cv) < 1e-9, "linear builders disagree"
    assert abs(set_info["Linear + squares"]["cv_ols"] - carina_full) < 1e-9, "Carina builder disagrees"

    # which single interaction helps most when added to linear + squares (OLS)?
    base_cv = set_info["Linear + squares"]["cv_ols"]
    single_rows, gains, pair_labels = [], [], []
    for pr in pairs:
        builder = interaction_builder(all5, [pr])
        cv_pair = fm.cv_rmse_for_builder(builder, X_rows, b_flat, folds, 0.0)
        label = fm.SHORT_NAMES[pr[0]] + "*" + fm.SHORT_NAMES[pr[1]]
        single_rows.append([label, round(cv_pair, 4), round(base_cv - cv_pair, 4)])
        gains.append(base_cv - cv_pair)
        pair_labels.append(label)
    write_csv(os.path.join(fm.VALIDATION_DIR, "single_interaction_scan.csv"),
              ["added_interaction", "cv_rmse_ols_dB", "cv_rmse_reduction_dB"], single_rows)
    plots.plot_single_interactions(pair_labels, gains, "fig07b_single_interaction_scan")

    # Model 3 candidates: the feature sets that contain interactions, each with its CV-selected lambda
    m3_candidates = [(set_info[k]["cv_ridge"], k, set_info[k]["p"]) for k in
                     ["Linear + interactions", "Linear + squares + f-interactions", "Full quadratic"]]
    m3_best = min(m3_candidates)
    m3_pars = parsimonious_choice(m3_candidates, 0, 2)
    print(f"Model 3: min-CV '{m3_best[1]}' ({m3_best[0]:.4f} dB) | parsimonious '{m3_pars[1]}' ({m3_pars[0]:.4f} dB)")

    ### 5. SVD conditioning of the development design matrices ###
    Xd_rows = X_rows[dev_idx]
    md = len(dev_idx)
    ones = np.ones((md, 1))
    Zd = (Xd_rows - Xd_rows.mean(axis=0)) / Xd_rows.std(axis=0, ddof=1)
    raw_quadratic = np.column_stack([Xd_rows] + [Xd_rows[:, [j]] ** 2 for j in all5] +
                                    [Xd_rows[:, [i]] * Xd_rows[:, [k]] for i, k in pairs] + [ones])
    z_quadratic = np.column_stack([Zd] + [Zd[:, [j]] ** 2 for j in all5] +
                                  [Zd[:, [i]] * Zd[:, [k]] for i, k in pairs] + [ones])
    A_lin, _, _, _ = fm.build_design_matrix(Xd_rows, Xd_rows)
    A_sq, _ = fm.build_poly_design_matrix(Xd_rows, Xd_rows, (2, 2, 2, 2, 2))
    A_full, _, _ = fm.build_interaction_design_matrix(Xd_rows, Xd_rows, all5, pairs)
    cond_cases = [("Linear, physical units", np.column_stack((Xd_rows, ones)), None),
                  ("Linear, standardized", A_lin, ridge_lambda),
                  ("Linear + squares (Carina, z^k)", A_sq, set_info["Linear + squares"]["lambda"]),
                  ("Full quadratic, physical units", raw_quadratic, None),
                  ("Full quadratic, z products", z_quadratic, None),
                  ("Full quadratic, columns standardized", A_full, set_info["Full quadratic"]["lambda"])]
    cond_rows = []
    for label, A, lam in cond_cases:
        rank, cond_A, s = fm.numerical_rank_and_condition(A)
        cond_M = np.nan
        if lam is not None:
            p = A.shape[1]
            gamma = np.eye(p)
            gamma[-1, -1] = 0
            M = A.T @ A + md * lam * gamma
            cond_M = np.linalg.cond(M)
        cond_rows.append([label, A.shape[1], rank, float(cond_A), float(cond_A ** 2), lam, float(cond_M)])
        print(f"  cond: {label:<38} p = {A.shape[1]:>2} rank = {rank:>2} cond(A) = {cond_A:.3e}  "
              f"cond(M) = {cond_M:.3e}")
    write_csv(os.path.join(fm.VALIDATION_DIR, "design_matrix_conditioning.csv"),
              ["design_matrix", "p", "numerical_rank", "cond_A", "cond_AtA", "lambda", "cond_M_ridge"], cond_rows)
    plots.plot_conditioning([r[0] for r in cond_rows], [r[3] for r in cond_rows],
                            [r[6] if not np.isnan(r[6]) else 0 for r in cond_rows],
                            "fig_svd_design_conditioning")

    ### 6. PCA inputs for Ridge (PCA fitted inside every training fold) ###
    pca_rows = []
    pca_ridge = {}
    for k in [5, 4, 3]:
        transform = fm.pca_transform(k)

        def pca_builder(X_tr_rows, X_ev_rows, transform=transform):
            Y_tr, Y_ev = transform(X_tr_rows.T, X_ev_rows.T)        # (k x m) scores
            return (np.column_stack((Y_tr.T, np.ones(Y_tr.shape[1]))),
                    np.column_stack((Y_ev.T, np.ones(Y_ev.shape[1]))))
        lam_k, cv_k, _ = fm.select_lambda(pca_builder, X_rows, b_flat, folds)
        # retained variance inside each training fold (mean over folds)
        retained = []
        for train_idx, _ in folds:
            Zf, _, _ = fm.standardize_training(X_full[:, train_idx])
            sf = np.linalg.svd(Zf, compute_uv=False)
            retained.append(100 * np.sum(sf[:k] ** 2) / np.sum(sf ** 2))
        pca_ridge[k] = {"lambda": float(lam_k), "cv": float(cv_k), "retained_percent": float(np.mean(retained))}
        pca_rows.append([f"{k} PCs", round(np.mean(retained), 2), lam_k, round(cv_k, 4)])
        if k == 5:
            # invariance check: same lambda on 5 PC scores vs standardized inputs
            _, p_pca = fm.cv_predictions_for_builder(pca_builder, X_rows, b_flat, folds, ridge_lambda)
            _, p_std = fm.cv_predictions_for_builder(linear_builder, X_rows, b_flat, folds, ridge_lambda)
            pca_ridge["max_abs_difference_k5_vs_inputs_dB"] = float(np.max(np.abs(p_pca - p_std)))
    pca_rows.insert(0, ["5 standardized inputs", 100.0, ridge_lambda, round(ridge_cv, 4)])
    write_csv(os.path.join(fm.VALIDATION_DIR, "pca_ridge_validation.csv"),
              ["inputs", "retained_variance_percent", "selected_lambda", "pooled_cv_rmse_dB"], pca_rows)
    print("PCA + Ridge:", pca_rows, "| k=5 vs inputs max diff:", pca_ridge["max_abs_difference_k5_vs_inputs_dB"])

    ### 7. out-of-fold predictions of the regression models and Bayesian intervals ###
    def m3_builder_for(name):
        info = set_info[name]
        return interaction_builder(info["squares"], [tuple(x) for x in info["pairs"]])

    oof_models = [("Ridge (linear)", linear_builder, ridge_lambda),
                  ("OLS (linear)", linear_builder, 0.0),
                  ("Additive polynomial", additive_builder(best_degrees), 0.0),
                  ("Additive polynomial (parsimonious)", additive_builder(pars_degrees), 0.0),
                  ("Polynomial + interactions", m3_builder_for(m3_best[1]), set_info[m3_best[1]]["lambda"]),
                  ("Polynomial + interactions (parsimonious)", m3_builder_for(m3_pars[1]),
                   set_info[m3_pars[1]]["lambda"])]
    band_rows, oof_table = [], {}
    for name, builder, lam in oof_models:
        val_idx, pred = fm.cv_predictions_for_builder(builder, X_rows, b_flat, folds, lam)
        order = np.argsort(val_idx)
        oof_table[name] = pred[order]
        band_rows += oof_band_table(name, b_flat[val_idx], pred, freq_all[val_idx])
    names = [m[0] for m in oof_models]
    write_csv(os.path.join(fm.VALIDATION_DIR, "oof_predictions_regression.csv"),
              ["row_index", "configuration", "frequency_Hz", "measured_dB"] + [n + " (dB)" for n in names],
              [[int(i), int(groups[i]), freq_all[i], b_flat[i]] + [round(float(oof_table[n][j]), 4) for n in names]
               for j, i in enumerate(np.sort(dev_idx))])
    write_csv(os.path.join(fm.VALIDATION_DIR, "oof_band_errors_regression.csv"),
              ["model", "band", "n_obs", "rmse_dB", "mean_residual_dB"], band_rows)

    # Bayesian linear regression (Ch. 4): out-of-fold 95% prediction intervals.
    # Variant A (course formulation): sigma^2 = RSS/(m - p) of the training fit (Ch. 4 notes, p. 20).
    # Variant B: sigma^2 = pooled grouped-CV MSE of the same model, i.e. the scatter observed
    #            on UNSEEN configurations (Ch. 4 notes p. 25: sigma^2 may represent the total
    #            unexplained scatter, not only sensor noise). Uses development data only.
    bayes_models = [("Bayesian linear", linear_builder, ridge_lambda, ridge_cv),
                    ("Bayesian polynomial + interactions", m3_builder_for(m3_best[1]),
                     set_info[m3_best[1]]["lambda"], set_info[m3_best[1]]["cv_ridge"])]
    z95 = 1.96
    cov_rows, coverage_plot, width_plot, variant_labels = [], [], [], []
    for name, builder, lam, cv_model in bayes_models:
        for variant in ["A: sigma2 = RSS/(m-p)", "B: sigma2 = CV MSE"]:
            covered, width, freq_v = [], [], []
            for train_idx, val_idx in folds:
                A_tr, A_va = builder(X_rows[train_idx], X_rows[val_idx])
                m_tr, p = A_tr.shape
                lam_rss = m_tr * lam
                mu_N, _ = fm.bayesian_posterior(A_tr, b_flat[train_idx], lam_rss, 1.0)
                rss = np.sum((A_tr @ mu_N - b_flat[train_idx]) ** 2)
                sigma2 = rss / (m_tr - p) if variant.startswith("A") else cv_model ** 2
                mu_N, S_N = fm.bayesian_posterior(A_tr, b_flat[train_idx], lam_rss, sigma2)
                mean, var_mean, var_pred = fm.bayesian_predict(A_va, mu_N, S_N, sigma2)
                half = z95 * np.sqrt(var_pred)
                covered.append(np.abs(b_flat[val_idx] - mean) <= half)
                width.append(2 * half)
                freq_v.append(freq_all[val_idx])
            covered, width, freq_v = np.concatenate(covered), np.concatenate(width), np.concatenate(freq_v)
            band = fm.band_of_frequency(freq_v)
            cov_k = [float(covered[band == k].mean()) for k in range(4)]
            wid_k = [float(width[band == k].mean()) for k in range(4)]
            cov_rows.append([name, variant, round(100 * covered.mean(), 2), round(width.mean(), 3)] +
                            [round(100 * c, 2) for c in cov_k])
            coverage_plot.append(cov_k)
            width_plot.append(wid_k)
            variant_labels.append(f"{name}, {variant}")
            print(f"  OOF coverage {name}, {variant}: {100 * covered.mean():.1f}% | by band "
                  f"{np.round(100 * np.array(cov_k), 1)}")
    write_csv(os.path.join(fm.VALIDATION_DIR, "bayesian_oof_coverage.csv"),
              ["model", "sigma2_variant", "coverage_percent", "mean_width_dB"] +
              [f"coverage_{b}" for b in fm.BAND_LABELS], cov_rows)
    plots.plot_coverage_by_band(variant_labels, coverage_plot, width_plot,
                                "Out-of-fold (validation) coverage of 95% Bayesian prediction intervals",
                                "fig14a_bayesian_coverage_validation")

    ### 8. selected settings (frozen before any test evaluation) ###
    selection = {
        "split": split_summary,
        "svd_pca_midterm_check": svd_pca,
        "baseline_cv_rmse": baseline_cv,
        "model1_linear": {"ols_cv_rmse": ols_cv, "ridge_lambda": float(ridge_lambda), "ridge_cv_rmse": float(ridge_cv)},
        "model2_additive": {"best_degrees": list(best_degrees), "best_cv_rmse": best_cv_rmse,
                            "parsimonious_degrees": list(pars_degrees), "parsimonious_cv_rmse": pars_cv_rmse,
                            "rule": "parsimony: fewest terms with CV MSE <= 1.10 x minimum CV MSE (Ch.3 GE Step 9)"},
        "model3_interactions": {"feature_sets": set_info, "best": m3_best[1], "parsimonious": m3_pars[1],
                                "rule": "lambda by grouped CV (lambda = 0 allowed); same parsimony rule"},
        "pca_ridge": pca_ridge,
        "bayesian": {"models": ["Bayesian linear (Ridge lambda)",
                                f"Bayesian {m3_best[1]} (its lambda)"],
                     "variants": ["A: sigma2 = RSS/(m-p) of the development fit",
                                  "B: sigma2 = pooled grouped-CV MSE of the model"],
                     "lambda_conversion": "lambda_RSS = m_train * lambda_Midterm",
                     "interval": "mean +/- 1.96 sqrt(sigma2 + a^T S_N a)"},
    }
    with open(os.path.join(fm.VALIDATION_DIR, "selection_regression.json"), "w") as fh:
        json.dump(selection, fh, indent=2, default=float)
    print("Saved results/validation/selection_regression.json")


if __name__ == "__main__":
    main()
