"""Plot helpers for the Final study (Matplotlib only).

Every function receives numbers that were computed by the stage scripts and saves
the figure as PNG (and PDF) in final/results/figures/. Nothing is computed here
except simple plotting quantities, so every figure can be traced back to a CSV file.
"""
import os

import matplotlib
matplotlib.use("Agg")            # draw to files, no window needed
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from final.main import FIGURE_DIR, FREQUENCY_BANDS, BAND_LABELS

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


def save_figure(fig, name):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, name + ".png"), dpi=200)
    fig.savefig(os.path.join(FIGURE_DIR, name + ".pdf"))
    plt.close(fig)


def format_frequency_axis(ax):
    # log-scale frequency axis with readable ticks (no overlapping minor labels)
    ax.set_xscale("log")
    ticks = [200, 500, 1000, 2000, 5000, 10000, 20000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def add_band_edges(ax):
    # vertical dashed lines at the frequency-band edges
    for lo, hi in FREQUENCY_BANDS[1:]:
        ax.axvline(lo, color="k", linestyle=":", linewidth=0.8, alpha=0.6)


# ---------------------------------------------------------------- exploration

def plot_development_spectra(freq, spl, groups, velocity, chord, name):
    # left: every development measurement; right: four example configurations
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sc = axes[0].scatter(freq, spl, c=velocity, s=8, cmap="viridis", alpha=0.7)
    format_frequency_axis(axes[0])
    axes[0].set_xlabel("Frequency (Hz, log scale)")
    axes[0].set_ylabel("Scaled sound pressure level (dB)")
    axes[0].set_title("Development data (84 configurations)")
    fig.colorbar(sc, ax=axes[0], label="Free-stream velocity (m/s)")
    add_band_edges(axes[0])
    axes[0].grid(True, linestyle="--", alpha=0.6)

    for g in np.unique(groups)[[0, 20, 45, 70]]:
        sel = groups == g
        order = np.argsort(freq[sel])
        axes[1].plot(freq[sel][order], spl[sel][order], "o-", markersize=3,
                     label=f"config {g}: U = {velocity[sel][0]:.1f} m/s, c = {chord[sel][0]:.3f} m")
    format_frequency_axis(axes[1])
    axes[1].set_xlabel("Frequency (Hz, log scale)")
    axes[1].set_ylabel("Scaled sound pressure level (dB)")
    axes[1].set_title("Spectra of four development configurations")
    axes[1].legend()
    add_band_edges(axes[1])
    axes[1].grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


# ---------------------------------------------------------------- regression selection

def plot_poly_complexity(n_terms, cv_rmse, best, pars, linear_cv, name):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    jitter = (np.random.default_rng(0).random(len(n_terms)) - 0.5) * 0.25
    ax.scatter(np.array(n_terms) + jitter, cv_rmse, s=14, color="#2ca02c", alpha=0.5,
               label="243 additive degree combinations (OLS)")
    # Pareto front: lowest CV error for each number of terms that improves on all simpler models
    front_x, front_y, best_so_far = [], [], np.inf
    for k in sorted(set(n_terms)):
        e = min(c for t, c in zip(n_terms, cv_rmse) if t == k)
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
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, cv_ols, 0.4, label="OLS (lambda = 0)", color="#9ecae1")
    ax.bar(x + 0.2, cv_ridge, 0.4, label="Ridge (lambda by grouped CV)", color="#1f77b4")
    for i in range(len(labels)):
        ax.text(x[i], max(cv_ols[i], cv_ridge[i]) + 0.05, f"p = {p_counts[i]}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_ylim(min(min(cv_ols), min(cv_ridge)) - 0.6, max(max(cv_ols), max(cv_ridge)) + 0.4)
    ax.set_title("Squares, interactions and regularization (development data)")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_single_interactions(pair_labels, gains, name):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    order = np.argsort(gains)[::-1]
    ax.bar(np.arange(len(order)), np.array(gains)[order], color="#ff7f0e")
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(np.array(pair_labels)[order], rotation=30, ha="right")
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel("CV RMSE reduction (dB)")
    ax.set_title("Adding ONE interaction to the linear + squares model (OLS)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_conditioning(labels, cond_A, cond_M, name):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, cond_A, 0.4, label="cond(A)", color="#7f7f7f")
    ax.bar(x + 0.2, cond_M, 0.4, label="cond(A^T A + m lambda Gamma^T Gamma), selected lambda", color="#1f77b4")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Condition number (log scale)")
    ax.set_title("Conditioning of the development design matrices (SVD)")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_pca_study(k_labels, ridge_cv, mlp_cv_mean, mlp_cv_min, mlp_cv_max, retained, name):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(k_labels))
    ax.plot(x, ridge_cv, "o-", color="#1f77b4", label="Ridge (linear)")
    if mlp_cv_mean is not None:
        ax.errorbar(x, mlp_cv_mean, yerr=[np.array(mlp_cv_mean) - np.array(mlp_cv_min),
                                         np.array(mlp_cv_max) - np.array(mlp_cv_mean)],
                    fmt="s-", color="#d62728", capsize=4, label="Selected MLP (mean, min-max of 3 seeds)")
    for i, r in enumerate(retained):
        ax.text(x[i], ax.get_ylim()[1] if False else ridge_cv[i] + 0.12, r, ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(k_labels)
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_title("Inputs: standardized variables vs PCA scores (fitted per fold)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_coverage_by_band(labels_variants, coverage, width, title, name):
    # coverage[v][k], width[v][k] for variant v and band k
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(BAND_LABELS))
    w = 0.8 / len(labels_variants)
    for v, label in enumerate(labels_variants):
        axes[0].bar(x + (v - (len(labels_variants) - 1) / 2) * w, 100 * np.array(coverage[v]), w, label=label)
        axes[1].bar(x + (v - (len(labels_variants) - 1) / 2) * w, width[v], w, label=label)
    axes[0].axhline(95, color="k", linestyle="--", linewidth=1, label="Nominal 95%")
    axes[0].set_ylabel("Empirical coverage (%)")
    axes[0].set_ylim(0, 105)
    axes[1].set_ylabel("Mean width of 95% prediction interval (dB)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_LABELS)
        ax.set_xlabel("Frequency band")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    os.makedirs(FIGURE_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURE_DIR, name + ".png"), dpi=200)
    fig.savefig(os.path.join(FIGURE_DIR, name + ".pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- MLP selection

def plot_curves(curves, labels, title, name, ylim=None):
    # curves: list of (epochs, mean_curve, min_curve, max_curve)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (mean_c, min_c, max_c), label in zip(curves, labels):
        epochs = np.arange(1, len(mean_c) + 1)
        line, = ax.plot(epochs, mean_c, label=label)
        ax.fill_between(epochs, min_c, max_c, color=line.get_color(), alpha=0.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_architecture_activation(rows, name):
    # left: CV RMSE vs number of parameters, one line per activation (error bar = seed min-max)
    # right: ReLU minus tanh for every architecture (negative = ReLU better)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"relu": "#9467bd", "tanh": "#8c564b"}
    by_act = {}
    for r in rows:
        by_act.setdefault(r["config"]["activation"], []).append(r)
    for act, rs in by_act.items():
        rs = sorted(rs, key=lambda r: r["n_parameters"])
        x = [r["n_parameters"] for r in rs]
        y = [r["cv_rmse"] for r in rs]
        lo = [r["cv_rmse"] - min(r["cv_rmse_per_seed"]) for r in rs]
        hi = [max(r["cv_rmse_per_seed"]) - r["cv_rmse"] for r in rs]
        axes[0].errorbar(x, y, yerr=[lo, hi], fmt="o", capsize=3, color=colors[act], label=act)
        for r in rs:
            axes[0].annotate("-".join(map(str, r["config"]["hidden"])), (r["n_parameters"], r["cv_rmse"]),
                             textcoords="offset points", xytext=(4, 4), fontsize=7, color=colors[act])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Trainable parameters (log scale)")
    axes[0].set_ylabel("Pooled grouped-CV RMSE (dB)")
    axes[0].set_title("Architectures (Adam, own learning rate, 3 seeds)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)
    archs = [tuple(r["config"]["hidden"]) for r in by_act.get("relu", [])]
    tanh_cv = {tuple(r["config"]["hidden"]): r["cv_rmse"] for r in by_act.get("tanh", [])}
    diffs = [r["cv_rmse"] - tanh_cv[tuple(r["config"]["hidden"])] for r in by_act.get("relu", [])]
    axes[1].bar(np.arange(len(archs)), diffs, color=["#9467bd" if d < 0 else "#8c564b" for d in diffs])
    axes[1].set_xticks(np.arange(len(archs)))
    axes[1].set_xticklabels(["5-" + "-".join(map(str, a)) + "-1" for a in archs], rotation=20)
    axes[1].axhline(0, color="k", linewidth=0.8)
    axes[1].set_ylabel("CV RMSE(ReLU) - CV RMSE(tanh) (dB)")
    axes[1].set_title("Activation comparison (negative = ReLU better)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_seed_points(labels, per_seed, x_values, xlabel, title, name, xlog=False):
    # per_seed: list of lists (one list of seed values per configuration)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for x, vals, label in zip(x_values, per_seed, labels):
        ax.plot([x] * len(vals), vals, "o", color="#d62728", alpha=0.6)
        ax.plot(x, np.mean(vals), "k_", markersize=18, mew=2)
        ax.annotate(label, (x, max(vals)), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    if xlog:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Pooled grouped-CV RMSE (dB)")
    ax.set_title(title + "\n(dots: individual seeds, bar: mean)")
    ax.grid(True, linestyle="--", alpha=0.6)
    save_figure(fig, name)


# ---------------------------------------------------------------- final test evaluation

def plot_global_rmse(model_names, train, cv, test, name):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(model_names))
    ax.bar(x - 0.27, train, 0.27, label="Training (development refit)", color="#c7c7c7")
    ax.bar(x, cv, 0.27, label="Validation (pooled grouped CV)", color="#6baed6")
    ax.bar(x + 0.27, test, 0.27, label="Test (22 unseen configurations)", color="#08519c")
    for i in range(len(x)):
        ax.text(x[i] + 0.27, test[i] + 0.08, f"{test[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=20, ha="right")
    ax.set_ylabel("RMSE (dB)")
    ax.set_title("Global error of every model")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_band_rmse(model_names, band_rmse, name, colors):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(BAND_LABELS))
    w = 0.8 / len(model_names)
    for i, model in enumerate(model_names):
        ax.bar(x + (i - (len(model_names) - 1) / 2) * w, band_rmse[i], w, label=model, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_LABELS)
    ax.set_xlabel("Frequency band")
    ax.set_ylabel("Test RMSE (dB)")
    ax.set_title("Test error by frequency band (22 unseen configurations)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, name)


def plot_residuals_vs_frequency(model_names, freq, residual_list, name, colors,
                                title="Test residuals against frequency (positive = over-prediction)"):
    n = len(model_names)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.3 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    unique_f = np.unique(freq)
    for ax, model, r, color in zip(axes, model_names, residual_list, colors):
        ax.scatter(freq, r, s=8, alpha=0.45, color=color)
        means = [r[freq == f].mean() for f in unique_f]
        ax.plot(unique_f, means, "k-", linewidth=1.5, label="mean residual per frequency")
        ax.axhline(0, color="r", linestyle="--", linewidth=1)
        format_frequency_axis(ax)
        ax.set_title(model)
        add_band_edges(ax)
        ax.grid(True, linestyle="--", alpha=0.5)
    for ax in axes[n:]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel("Frequency (Hz, log scale)")
    for ax in axes[::ncols]:
        ax.set_ylabel("Residual = predicted - measured (dB)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(title + "\nresidual = predicted - measured; positive = over-prediction")
    save_figure(fig, name)


def plot_parity(model_names, measured, predictions, name, colors):
    n = len(model_names)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    lo = min(measured.min(), min(p.min() for p in predictions)) - 1
    hi = max(measured.max(), max(p.max() for p in predictions)) + 1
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


def plot_config_differences(config_labels, delta_list, model_names, colors, name):
    # delta_list[m][c] = RMSE(model m, config c) - RMSE(Ridge, config c)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(config_labels))
    w = 0.8 / len(model_names)
    for m, model in enumerate(model_names):
        ax.bar(x + (m - (len(model_names) - 1) / 2) * w, delta_list[m], w, label=model, color=colors[m])
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(config_labels, rotation=90, fontsize=8)
    ax.set_xlabel("Test configuration (sorted by Ridge RMSE)")
    ax.set_ylabel("RMSE(model) - RMSE(Ridge) (dB)")
    ax.set_title("Per-configuration change of the test RMSE relative to Ridge (negative = better)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, name)
