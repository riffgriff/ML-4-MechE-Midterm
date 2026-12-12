"""FIGURES of the Final study (Matplotlib only). You do not need to study this file to
understand the models: every function only DRAWS numbers that were computed by
select_regression.py, select_mlp.py or evaluate_test.py, and each figure has a CSV file
with the same numbers in final/results/validation/ or final/results/test/.

Figures are saved as PNG and PDF in final/results/figures/.
Three small helpers are shared by all figures:
    save_figure          saves and closes a figure
    draw_grouped_bars    side-by-side bars (one colour per series) for every group
    format_frequency_axis / add_band_edges   log frequency axis and band edges
"""
import os

import matplotlib
matplotlib.use("Agg")            # draw to files, no window needed
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from final.data_and_split import FIGURE_DIR, FREQUENCY_BANDS, BAND_LABELS

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                     "legend.fontsize": 9, "figure.dpi": 100})

# One fixed colour per model family, used in every figure.
MODEL_COLORS = {
    "Training mean": "#888888",
    "OLS (linear)": "#9ecae1",
    "Ridge (linear)": "#1f77b4",
    "Additive polynomial": "#2ca02c",
    "Additive polynomial (parsimonious)": "#98df8a",
    "Polynomial + interactions": "#ff7f0e",
    "Polynomial + interactions (parsimonious)": "#ffbb78",
    "MLP": "#d62728",
    "MLP (parsimonious)": "#ff9896",
}


###   shared helpers   ###

def save_figure(fig, name, bottom_space=0.0):
    # bottom_space > 0 leaves room for a legend placed under the panels
    os.makedirs(FIGURE_DIR, exist_ok=True)
    fig.tight_layout(rect=(0, bottom_space, 1, 1))
    fig.savefig(os.path.join(FIGURE_DIR, name + ".png"), dpi=200)
    fig.savefig(os.path.join(FIGURE_DIR, name + ".pdf"))
    plt.close(fig)


def draw_grouped_bars(ax, group_labels, series_values, series_names, colors=None, rotation=0):
    # series_values[s][g] = height of series s in group g. The series of one group are
    # drawn side by side, centred on the group's tick.
    x = np.arange(len(group_labels))
    n_series = len(series_values)
    width = 0.8 / n_series
    for s in range(n_series):
        offset = (s - (n_series - 1) / 2) * width
        color = None
        if colors is not None:
            color = colors[s]
        ax.bar(x + offset, series_values[s], width, label=series_names[s], color=color)
    ax.set_xticks(x)
    if rotation == 0:
        ax.set_xticklabels(group_labels)
    else:
        ax.set_xticklabels(group_labels, rotation=rotation, ha="right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    return x


def format_frequency_axis(ax):
    # log-scale frequency axis with readable ticks (no overlapping minor labels)
    ax.set_xscale("log")
    ticks = [200, 500, 1000, 2000, 5000, 10000, 20000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def add_band_edges(ax):
    # vertical dotted lines at the frequency-band edges (1, 3 and 8 kHz)
    for lo, hi in FREQUENCY_BANDS[1:]:
        ax.axvline(lo, color="k", linestyle=":", linewidth=0.8, alpha=0.6)


###   data exploration   ###

def plot_development_spectra(freq, spl, groups, velocity, chord, name):
    # left: every development measurement, coloured by flow speed;
    # right: the spectra (SPL vs frequency) of four development configurations
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sc = axes[0].scatter(freq, spl, c=velocity, s=8, cmap="viridis", alpha=0.7)
    fig.colorbar(sc, ax=axes[0], label="Free-stream velocity (m/s)")
    axes[0].set_title("Development data (84 configurations)")

    for g in np.unique(groups)[[0, 20, 45, 70]]:
        sel = groups == g
        order = np.argsort(freq[sel])
        axes[1].plot(freq[sel][order], spl[sel][order], "o-", markersize=3,
                     label=f"config {g}: U = {velocity[sel][0]:.1f} m/s, c = {chord[sel][0]:.3f} m")
    axes[1].set_title("Spectra of four development configurations")
    axes[1].legend()
    for ax in axes:
        format_frequency_axis(ax)
        ax.set_xlabel("Frequency (Hz, log scale)")
        ax.set_ylabel("Scaled sound pressure level (dB)")
        add_band_edges(ax)
        ax.grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


###   regression selection (select_regression.py)   ###

def plot_poly_complexity(n_terms, cv_rmse, best, pars, linear_cv, name):
    # every one of Carina's 243 additive models: number of terms vs CV RMSE
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    jitter = (np.random.default_rng(0).random(len(n_terms)) - 0.5) * 0.25   # spread points sideways
    ax.scatter(np.array(n_terms) + jitter, cv_rmse, s=14, color="#2ca02c", alpha=0.5,
               label="243 additive degree combinations (OLS)")
    # Pareto front: for each number of terms, the lowest CV error, kept only if it improves
    # on every simpler model (Ch. 3 notes, p. 35)
    front_x, front_y, best_so_far = [], [], np.inf
    for k in sorted(set(n_terms)):
        errors_with_k_terms = []
        for t, c in zip(n_terms, cv_rmse):
            if t == k:
                errors_with_k_terms.append(c)
        e = min(errors_with_k_terms)
        if e < best_so_far:
            best_so_far = e
            front_x.append(k)
            front_y.append(e)
    ax.plot(front_x, front_y, "k-", linewidth=1, label="Pareto front")
    ax.plot(best[0], best[1], "r*", markersize=14, label=f"Min CV: {best[2]}")
    ax.plot(pars[0], pars[1], "bs", markersize=9, label=f"Parsimonious (10% MSE rule): {pars[2]}")
    ax.axhline(linear_cv, color="#1f77b4", linestyle="--", linewidth=1, label="Linear OLS")
    ax.set_xlabel("Number of non-intercept terms")
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_title("Additive polynomial: complexity vs validation error")
    ax.set_ylim(top=min(max(cv_rmse) + 0.2, 7.2))
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_feature_set_comparison(labels, p_counts, cv_ols, cv_ridge, name):
    # OLS and Ridge CV RMSE of each set of polynomial terms (number of coefficients p on top)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = draw_grouped_bars(ax, labels, [cv_ols, cv_ridge], ["OLS (lambda = 0)", "Ridge (lambda by grouped CV)"],
                          ["#9ecae1", "#1f77b4"], rotation=15)
    for i in range(len(labels)):
        ax.text(x[i], max(cv_ols[i], cv_ridge[i]) + 0.05, f"p = {p_counts[i]}", ha="center", fontsize=9)
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_ylim(min(min(cv_ols), min(cv_ridge)) - 0.6, max(max(cv_ols), max(cv_ridge)) + 0.4)
    ax.set_title("Squares, interactions and regularization (development data)")
    ax.legend()
    save_figure(fig, name)


def plot_single_interactions(pair_labels, gains, name):
    # CV improvement from adding one interaction, sorted from largest to smallest
    order = np.argsort(gains)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    draw_grouped_bars(ax, list(np.array(pair_labels)[order]), [np.array(gains)[order]],
                      ["CV RMSE reduction"], ["#ff7f0e"], rotation=30)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel("CV RMSE reduction (dB)")
    ax.set_title("Adding ONE interaction to the linear + squares model (OLS)")
    save_figure(fig, name)


def plot_conditioning(labels, cond_A, cond_M, name):
    # condition numbers on a log scale (0 = no Ridge matrix computed for that case)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_grouped_bars(ax, labels, [cond_A, cond_M],
                      ["cond(A)", "cond(A^T A + m lambda Gamma^T Gamma), selected lambda"],
                      ["#7f7f7f", "#1f77b4"], rotation=15)
    ax.set_yscale("log")
    ax.set_ylabel("Condition number (log scale)")
    ax.set_title("Conditioning of the development design matrices (SVD)")
    ax.legend()
    save_figure(fig, name)


def plot_coverage_by_band(labels_variants, coverage, width, title, name):
    # left: share of measurements inside the 95% prediction interval, by band;
    # right: mean interval width. coverage[v][k], width[v][k] for variant v and band k.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    coverage_percent = []
    for v in range(len(labels_variants)):
        coverage_percent.append(100 * np.array(coverage[v]))
    draw_grouped_bars(axes[0], BAND_LABELS, coverage_percent, labels_variants)
    draw_grouped_bars(axes[1], BAND_LABELS, width, labels_variants)
    axes[0].axhline(95, color="k", linestyle="--", linewidth=1, label="Nominal 95%")
    axes[0].set_ylabel("Empirical coverage (%)")
    axes[0].set_ylim(0, 105)
    axes[1].set_ylabel("Mean 95% interval width (dB)")
    for ax in axes:
        ax.set_xlabel("Frequency band")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(title)
    save_figure(fig, name, bottom_space=0.12)


def plot_pca_study(k_labels, ridge_cv, mlp_cv_mean, mlp_cv_min, mlp_cv_max, retained, name):
    # CV RMSE with the 5 inputs and with 5, 4, 3 PCA scores; text = retained input variance
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(k_labels))
    ax.plot(x, ridge_cv, "o-", color="#1f77b4", label="Ridge (linear)")
    lower_error = np.array(mlp_cv_mean) - np.array(mlp_cv_min)
    upper_error = np.array(mlp_cv_max) - np.array(mlp_cv_mean)
    ax.errorbar(x, mlp_cv_mean, yerr=[lower_error, upper_error], fmt="s-", color="#d62728", capsize=4,
                label="Selected MLP (mean, min-max of 3 seeds)")
    for i, text in enumerate(retained):
        ax.text(x[i], ridge_cv[i] + 0.12, text, ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(k_labels)
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_title("Inputs: standardized variables vs PCA scores (fitted per fold)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


###   MLP selection (select_mlp.py)   ###

def plot_curves(curves, labels, title, name, ylim=None):
    # curves: list of (mean_curve, min_curve, max_curve); line = mean over seeds,
    # shaded band = range between the best and the worst seed
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (mean_c, min_c, max_c), label in zip(curves, labels):
        epochs = np.arange(1, len(mean_c) + 1)
        line, = ax.plot(epochs, mean_c, label=label)
        ax.fill_between(epochs, min_c, max_c, color=line.get_color(), alpha=0.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_architecture_activation(rows, name):
    # left: CV RMSE vs number of parameters, one colour per activation (error bar = seed min-max)
    # right: ReLU minus tanh for every architecture (negative = ReLU better)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"relu": "#9467bd", "tanh": "#8c564b"}
    for activation in ["relu", "tanh"]:
        rows_act = []
        for r in rows:
            if r["config"]["activation"] == activation:
                rows_act.append(r)
        x = [r["n_parameters"] for r in rows_act]
        y = [r["cv_rmse"] for r in rows_act]
        lower = [r["cv_rmse"] - min(r["cv_rmse_per_seed"]) for r in rows_act]
        upper = [max(r["cv_rmse_per_seed"]) - r["cv_rmse"] for r in rows_act]
        axes[0].errorbar(x, y, yerr=[lower, upper], fmt="o", capsize=3, color=colors[activation], label=activation)
        for r in rows_act:
            axes[0].annotate("-".join(str(h) for h in r["config"]["hidden"]), (r["n_parameters"], r["cv_rmse"]),
                             textcoords="offset points", xytext=(4, 4), fontsize=7, color=colors[activation])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Trainable parameters (log scale)")
    axes[0].set_ylabel("Pooled grouped-CV RMSE (dB)")
    axes[0].set_title("Architectures (Adam, own learning rate, 3 seeds)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    tanh_cv = {}
    for r in rows:
        if r["config"]["activation"] == "tanh":
            tanh_cv[tuple(r["config"]["hidden"])] = r["cv_rmse"]
    arch_labels, diffs, bar_colors = [], [], []
    for r in rows:
        if r["config"]["activation"] == "relu":
            hidden = tuple(r["config"]["hidden"])
            arch_labels.append("5-" + "-".join(str(h) for h in hidden) + "-1")
            diffs.append(r["cv_rmse"] - tanh_cv[hidden])
            bar_colors.append(colors["relu"] if diffs[-1] < 0 else colors["tanh"])
    axes[1].bar(np.arange(len(diffs)), diffs, color=bar_colors)
    axes[1].set_xticks(np.arange(len(diffs)))
    axes[1].set_xticklabels(arch_labels, rotation=20)
    axes[1].axhline(0, color="k", linewidth=0.8)
    axes[1].set_ylabel("CV RMSE(ReLU) - CV RMSE(tanh) (dB)")
    axes[1].set_title("Activation comparison (negative = ReLU better)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_seed_points(labels, per_seed, x_values, xlabel, title, name, xlog=False):
    # per_seed: one list of seed results per configuration (dots), with the mean (bar)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for x, values, label in zip(x_values, per_seed, labels):
        ax.plot([x] * len(values), values, "o", color="#d62728", alpha=0.6)
        ax.plot(x, np.mean(values), "k_", markersize=18, mew=2)
        ax.annotate(label, (x, max(values)), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    if xlog:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_title(title + "\n(dots: individual seeds, bar: mean)")
    ax.grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


###   final test evaluation (evaluate_test.py)   ###

def plot_global_rmse(model_names, train, cv, test, name):
    # training, validation (CV) and test RMSE of every model; the test value is written on top
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = draw_grouped_bars(ax, model_names, [train, cv, test],
                          ["Training (development refit)", "Validation (pooled grouped CV)",
                           "Test (22 unseen configurations)"], ["#c7c7c7", "#6baed6", "#08519c"], rotation=20)
    for i in range(len(x)):
        ax.text(x[i] + 0.27, test[i] + 0.08, f"{test[i]:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("RMSE (dB)")
    ax.set_title("Global error of every model")
    ax.legend()
    save_figure(fig, name)


def plot_band_rmse(model_names, band_rmse, name, colors):
    # band_rmse[m][k] = test RMSE of model m in band k
    fig, ax = plt.subplots(figsize=(10, 4.8))
    draw_grouped_bars(ax, BAND_LABELS, band_rmse, model_names, colors)
    ax.set_xlabel("Frequency band")
    ax.set_ylabel("Test RMSE (dB)")
    ax.set_title("Test error by frequency band (22 unseen configurations)")
    ax.legend(fontsize=8)
    save_figure(fig, name)


def plot_config_differences(config_labels, delta_list, model_names, colors, name):
    # delta_list[m][c] = RMSE(model m, config c) - RMSE(Ridge, config c); negative = better
    fig, ax = plt.subplots(figsize=(11, 4.5))
    draw_grouped_bars(ax, config_labels, delta_list, model_names, colors)
    ax.set_xticklabels(config_labels, rotation=90, fontsize=8)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xlabel("Test configuration (sorted by Ridge RMSE)")
    ax.set_ylabel("RMSE(model) - RMSE(Ridge) (dB)")
    ax.set_title("Per-configuration change of the test RMSE relative to Ridge (negative = better)")
    ax.legend(fontsize=8)
    save_figure(fig, name)


def plot_residuals_vs_frequency(model_names, freq, residual_list, name, colors,
                                title="Test residuals against frequency, 22 test configurations"):
    # one panel per model: residual of every observation (dots) and the mean residual at
    # each measured frequency (black line). A line away from zero = systematic bias.
    n = len(model_names)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.3 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    unique_f = np.unique(freq)
    for ax, model, r, color in zip(axes, model_names, residual_list, colors):
        ax.scatter(freq, r, s=8, alpha=0.45, color=color)
        means = []
        for f in unique_f:
            means.append(r[freq == f].mean())
        ax.plot(unique_f, means, "k-", linewidth=1.5, label="mean residual per frequency")
        ax.axhline(0, color="r", linestyle="--", linewidth=1)
        format_frequency_axis(ax)
        ax.set_title(model)
        add_band_edges(ax)
        ax.grid(True, linestyle="--", alpha=0.5)
    for ax in axes[n:]:
        ax.axis("off")                                   # hide unused panels
    for ax in axes[-ncols:]:
        ax.set_xlabel("Frequency (Hz, log scale)")
    for ax in axes[::ncols]:
        ax.set_ylabel("Residual (dB)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(title + "\nresidual = predicted - measured; positive = over-prediction")
    save_figure(fig, name)


def plot_parity(model_names, measured, predictions, name, colors):
    # predicted vs measured SPL; points on the dashed diagonal are perfect predictions
    n = len(model_names)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    all_values = [measured] + list(predictions)
    lo = min(v.min() for v in all_values) - 1
    hi = max(v.max() for v in all_values) + 1
    for ax, model, p, color in zip(axes, model_names, predictions, colors):
        ax.scatter(measured, p, s=8, alpha=0.5, color=color)
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(model)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.grid(True, linestyle="--", alpha=0.5)
    for ax in axes[n:]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel("Measured SPL (dB)")
    for ax in axes[::ncols]:
        ax.set_ylabel("Predicted SPL (dB)")
    fig.suptitle("Predicted vs measured sound pressure level on the test configurations")
    save_figure(fig, name)


def plot_config_spectra(config_titles, freq_list, measured_list, model_names, pred_lists, colors, name,
                        interval_list=None):
    # one panel per chosen configuration: measured spectrum, every model's prediction and
    # (optionally) the 95% Bayesian prediction interval of the linear model
    n = len(config_titles)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=False)
    axes = np.atleast_1d(axes)
    for c, ax in enumerate(axes):
        order = np.argsort(freq_list[c])
        f = freq_list[c][order]
        if interval_list is not None:
            lo, hi = interval_list[c]
            ax.fill_between(f, lo[order], hi[order], color="#1f77b4", alpha=0.15,
                            label="95% Bayesian prediction interval (linear)")
        ax.plot(f, measured_list[c][order], "ko-", markersize=4, linewidth=1.5, label="Measured")
        for m, model in enumerate(model_names):
            ax.plot(f, pred_lists[m][c][order], "-", color=colors[m], linewidth=1.3, label=model)
        format_frequency_axis(ax)
        ax.set_xlabel("Frequency (Hz, log scale)")
        ax.set_ylabel("SPL (dB)")
        ax.set_title(config_titles[c], fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=7)
    save_figure(fig, name)
