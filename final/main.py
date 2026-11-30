"""ME 8813 Final Project - Wind-tunnel acoustics (NASA Airfoil Self-Noise, Group 2).

Research question:
    Does increasing model flexibility reduce noise-prediction errors in particular
    frequency bands on unseen wind-tunnel configurations?

This file holds the SHARED FUNCTIONS used by every stage of the study.
Running it directly only checks the data and the grouped split (no test results):

    python -m final.main                  # from the repository root

The study itself is run in three steps (see final/README.md):
    python -m final.select_regression     # development data only (Ridge, polynomials, PCA, Bayes)
    python -m final.select_mlp            # development data only (MLP optimizers, sizes, ...)
    python -m final.evaluate_test         # frozen models -> ONE evaluation on the test set

Authorship of the code below:
    - data loading, configurations, standardization, the MLP class and the training
      loop: Griffin (training loop modified, see train_MLP)
    - polynomial helpers (calc_rmse, build_poly_design_matrix, make_group_folds,
      cv_rmse_poly, fit_poly): Carina (unchanged)
    - build_design_matrix and fit_ridge: group Midterm code (branch final-review-fixes)
    - interaction terms, MLP validation helpers, Bayesian regression, PCA helpers,
      frequency bands: added for the Final study
The original versions are kept in git as tags `original-griffin-mlp` and
`original-carina-poly`.
"""

###   imports and configuration   ###

from dataclasses import dataclass
import random
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn

from final.student_support import load_project

# Folder where every stage writes its CSV files, JSON files and figures.
FINAL_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(FINAL_DIR, "results")
VALIDATION_DIR = os.path.join(RESULTS_DIR, "validation")   # development-only results
TEST_DIR = os.path.join(RESULTS_DIR, "test")               # written ONLY by evaluate_test.py
FIGURE_DIR = os.path.join(RESULTS_DIR, "figures")

# Names of the five inputs, in the column order of the data file.
INPUT_NAMES = ["frequency", "angle", "chord", "velocity", "displacement thickness"]
INPUT_UNITS = ["Hz", "deg", "m", "m/s", "m"]
SHORT_NAMES = ["f", "alpha", "c", "U", "delta"]   # used to label polynomial terms

# Frequency bands used in the Midterm residual analysis (lower edge included,
# upper edge excluded). The measured frequencies go from 200 Hz to 20 kHz, so the
# four bands cover every observation exactly once.
FREQUENCY_BANDS = [(0, 1000), (1000, 3000), (3000, 8000), (8000, 25000)]
BAND_LABELS = ["< 1 kHz", "1-3 kHz", "3-8 kHz", ">= 8 kHz"]

# Ridge penalty grid of the Midterm: lambda = 0 (OLS) plus 49 log-spaced values.
RIDGE_LAMBDAS = np.concatenate(([0.0], np.logspace(-6, 6, 49)))

# Seeds fixed in advance for every multi-seed comparison (never chosen afterwards).
SEEDS = [8813, 42, 2026]


def set_all_seeds(seed):
    # Python, NumPy and PyTorch each have their own random-number generator.
    # Fixing all three makes a run repeatable (same initial weights, same shuffles).
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


###   general helper functions (Griffin)   ###

def pull_dataset():
    # pull dataset from the student support file
    # returns X,b,encoded,metadata
    """
    X: n-by-m quantitative inputs; b: m-by-1 response; encoded: m-by-(p-1)
    unscaled quantitative inputs followed by the prescribed category indicators.
    All metadata indices are zero-based NumPy indices. See README.
    """
    return load_project.load_project(2) # same data as Group 2 from the midterm

def standardize_training(X):
    # X has the course orientation: rows = input variables, columns = observations.
    # Means and standard deviations are computed ONLY from the observations passed
    # in (the training subset). Using validation or test data here would leak
    # information about the data we later evaluate on (Ch. 3 notes, p. 38).

    # mean-center the data

    X_mean = np.mean(X, axis=1, keepdims=True)
    X_mean_centered = X - X_mean

    # divide by feature-wise standard deviation

    X_std = np.std(X_mean_centered, axis=1, keepdims=True, ddof=1)
    Z = X_mean_centered / X_std

    return Z, X_mean, X_std

def standardize_testing(X, mean_training, std_training):
    # standardize validation data by the mean/std from training

    X_mean_centered = X - mean_training
    Z = X_mean_centered / std_training

    return Z

@dataclass
class Configuration:
    angle: float # 2nd data point
    chord_l: float # 3rd data point
    velocity: float # 4th data point
    displacement_t: float # 5th data point
    data_indices: list[int] # list of the indices of data that are a part of this configuration

    def is_member(self, numpy_col):
        if (self.angle == numpy_col[1] and
            self.chord_l == numpy_col[2] and
            self.velocity == numpy_col[3] and
            self.displacement_t == numpy_col[4]):
            return True
        else:
            return False

    def __len__(self):
        return len(self.data_indices)

def pull_configurations(X):
    # find which data points all belong to a single configuration
    # returns a list of Configuration dataclasses

    configurations = []

    for i, column in enumerate(X.T):
        # check if the configuration already exists
        config_found = False
        for config in configurations:
            if config.is_member(column):
                config.data_indices.append(i)
                config_found = True
                break

        if not config_found:
            new_config = Configuration(column[1], column[2], column[3], column[4], [i])
            configurations.append(new_config)

    return configurations

def train_test_split(X, b, training_ratio, rand_seed=8813):
    # randomly split data into a training set and a validation set, keeping configurations together
    # X: (n_features, n_samples), b: (n_samples,)
    #
    # NOTE (Final study): this random split is NOT used any more. The professor asked
    # us to keep the Midterm grouped split, which is stored in the metadata (see
    # official_grouped_split below). It also kept 21 instead of 22 test configurations
    # because round() was used instead of the ceiling in the Midterm brief.

    rng = random.Random(rand_seed)

    configs = pull_configurations(X)
    n_train = round(training_ratio * len(configs))
    training_config_idx = set(rng.sample(range(len(configs)), k=n_train))

    train_idx, test_idx = [], []
    for i, config in enumerate(configs):
        if i in training_config_idx:
            train_idx.extend(config.data_indices)
        else:
            test_idx.extend(config.data_indices)

    X_train, X_test = X[:, train_idx], X[:, test_idx]
    b_train, b_test = b[train_idx], b[test_idx]

    return X_train, X_test, b_train, b_test


###   grouped data splitting (official Midterm partitions)   ###

def official_grouped_split(metadata):
    # The instructor's files already contain the grouped partitions of the Midterm:
    #   metadata["development"] : 1195 observations (84 configurations) for fitting and selection
    #   metadata["test"]        : 308 observations (22 configurations), kept for ONE final check
    #   metadata["folds"]       : 5 grouped cross-validation folds inside the development set
    #   metadata["groups"]      : configuration label of every observation
    # All indices are zero-based row numbers of the full data set (1503 rows).
    # A configuration = (angle, chord, velocity, displacement thickness); its 21-ish
    # frequency measurements always stay together, so a model is always evaluated on
    # wind-tunnel conditions it has never seen (Midterm brief, Group 2, p. 15).
    dev_idx = np.array(metadata["development"], dtype=int)
    test_idx = np.array(metadata["test"], dtype=int)
    groups = np.array(metadata["groups"], dtype=int)
    folds = []
    for fold in metadata["folds"]:
        train_idx = np.array(fold["train"], dtype=int)
        val_idx = np.array(fold["validation"], dtype=int)
        folds.append((train_idx, val_idx))
    return dev_idx, test_idx, folds, groups


def check_grouped_split(X, dev_idx, test_idx, folds, groups):
    # Safety checks that the split really keeps configurations together.
    # It raises an error (and stops the program) if anything is wrong.
    m = X.shape[1]
    assert len(set(dev_idx) & set(test_idx)) == 0, "development and test overlap"
    assert len(dev_idx) + len(test_idx) == m, "some observations are in no partition"

    # metadata groups must be exactly the physical configurations (Griffin's definition)
    configs = pull_configurations(X)
    for config in configs:
        labels = set(groups[config.data_indices])
        assert len(labels) == 1, "a configuration has more than one group label"

    # no configuration may appear on both sides of a split
    assert len(set(groups[dev_idx]) & set(groups[test_idx])) == 0
    all_val = []
    for train_idx, val_idx in folds:
        assert len(set(groups[train_idx]) & set(groups[val_idx])) == 0
        assert set(train_idx) | set(val_idx) == set(dev_idx)
        all_val.extend(val_idx)
    # every development observation is validated exactly once
    assert sorted(all_val) == sorted(dev_idx)

    return {"n_obs": m,
            "n_configurations": len(configs),
            "n_dev_obs": len(dev_idx), "n_dev_configs": len(set(groups[dev_idx])),
            "n_test_obs": len(test_idx), "n_test_configs": len(set(groups[test_idx])),
            "fold_sizes": [(len(t), len(v)) for t, v in folds]}


###   evaluation metrics   ###

eps_mach = np.finfo(float).eps # machine tolerance

def calc_rmse(b_true, b_pred):
    # compute root mean squared error
    return np.sqrt(np.mean((b_pred - b_true)**2))

def calc_mae(b_true, b_pred):
    # mean absolute error: average size of the error, less sensitive to a few large
    # misses than the RMSE (Ch. 3 guided exercise, Task 1). Same unit as b (dB).
    return np.mean(np.abs(b_pred - b_true))

def residuals(b_true, b_pred):
    # Course and Midterm convention: residual = predicted - measured (r = A beta - b).
    # Positive residual -> the model OVER-predicts the noise level.
    return b_pred - b_true

def band_of_frequency(freq):
    # returns the index (0..3) of the frequency band of every observation
    band = np.full(len(freq), -1)
    for k, (lo, hi) in enumerate(FREQUENCY_BANDS):
        band[(freq >= lo) & (freq < hi)] = k
    assert np.all(band >= 0), "a frequency falls outside every band"
    return band


###   linear and Ridge regression (group Midterm code)   ###

def build_design_matrix(X_train_raw, X_eval_raw):
    # X_*_raw: observations in ROWS (m x 5). Standardize with training statistics only,
    # then append the intercept column of ones LAST: A = [Z^T, 1_m]   (Ch. 3 notes, p. 10)
    mu = np.mean(X_train_raw, axis=0, keepdims=True)
    std = np.std(X_train_raw - mu, axis=0, keepdims=True, ddof=1)
    std[std == 0] = 1.0

    Z_train_T = (X_train_raw - mu) / std
    Z_eval_T = (X_eval_raw - mu) / std

    A_train = np.column_stack((Z_train_T, np.ones(X_train_raw.shape[0])))
    A_eval = np.column_stack((Z_eval_T, np.ones(X_eval_raw.shape[0])))

    return A_train, A_eval, mu.ravel(), std.ravel()


def fit_ridge(A, b, lam):
    # Minimizes (1/m)||b - A beta||^2 + lam ||Gamma beta||^2   (Midterm, Problem 4)
    # Gamma = diag(1,...,1,0) leaves the intercept (last coefficient) unpenalized.
    # Normal equation: (A^T A + m lam Gamma^T Gamma) beta = A^T b
    # Ridge shrinks the slopes towards zero: it trades a little bias for less
    # sensitivity to noise in poorly determined directions (Ch. 3 notes, p. 32;
    # Ch. 4 notes, p. 23: small singular values are damped by s/(s^2 + lambda)).
    m, p = A.shape
    if lam == 0:    # lambda = 0 is ordinary least squares, solved with the pseudoinverse
        rcond = np.finfo(float).eps * max(A.shape)
        return np.linalg.pinv(A, rcond=rcond) @ b
    gamma = np.eye(p)
    gamma[-1, -1] = 0
    M = A.T @ A + m * lam * (gamma.T @ gamma)
    return np.linalg.solve(M, A.T @ b)


###   polynomial exploration helpers (Carina)   ###

def build_poly_design_matrix(X_train_raw, X_eval_raw, degrees):
    # X_*_raw: 1503x5 matrix
    # degrees: max degree (0, 1, or 2) for each feature

    # standardize
    mu = np.mean(X_train_raw, axis=0, keepdims=True)
    std = np.std(X_train_raw - mu, axis=0, keepdims=True, ddof=1)
    std[std == 0] = 1.0 # handle constant columns (no printout: this runs hundreds of times)

    Z_train_T = (X_train_raw - mu) / std
    Z_eval_T = (X_eval_raw - mu) / std

    # construct non-constant columns of design matrix
    train_cols, eval_cols = [], []
    for j, d in enumerate(degrees):
        for power in range(1, d + 1):
            train_cols.append(Z_train_T[:, j] ** power)
            eval_cols.append(Z_eval_T[:, j] ** power)

    # add intercept column of ones to end of design matrix
    train_cols.append(np.ones(X_train_raw.shape[0]))
    eval_cols.append(np.ones(X_eval_raw.shape[0]))

    A_train = np.column_stack(train_cols)
    A_eval = np.column_stack(eval_cols)
    return A_train, A_eval

def make_group_folds(X, n_folds=5, seed=8813):
    # grouped cross-validation: whole configurations go into a fold together
    # X: m x 1503 matrix. returns a list of index (train_idx, val_idx) pairs
    # NOTE (Final study): kept for reference; the study uses the official Midterm
    # folds from the metadata so that every model sees exactly the same folds.
    configs = pull_configurations(X)
    rng = random.Random(seed)
    order = list(range(len(configs)))
    rng.shuffle(order)

    all_idx = np.arange(X.shape[1])
    folds = []
    for chunk in np.array_split(order, n_folds):
        val_idx = []
        for c in chunk:
            val_idx.extend(configs[c].data_indices)
        val_idx = np.array(val_idx, dtype=int)
        train_idx = np.setdiff1d(all_idx, val_idx) # everything not in validation
        folds.append((train_idx, val_idx))
    return folds

def cv_rmse_poly(X_rows, b_flat, degrees, folds):
    # pooled CV RMSE for one choice of degrees
    val_sse = 0.0
    val_obs_count = 0

    for train_idx, val_idx in folds:
        A_train, A_val = build_poly_design_matrix(X_rows[train_idx], X_rows[val_idx], degrees)

        rcond_fold = eps_mach * max(A_train.shape)
        beta = np.linalg.pinv(A_train, rcond=rcond_fold) @ b_flat[train_idx]

        val_sse += np.sum((A_val @ beta - b_flat[val_idx])**2)
        val_obs_count += len(val_idx)

    return np.sqrt(val_sse / val_obs_count)

def fit_poly(degrees, X_dev_rows, b_dev, X_eval_rows):
    # final fit on all development data
    # returns coefficients, dev predictions, and predictions on the eval data
    A_dev, A_eval = build_poly_design_matrix(X_dev_rows, X_eval_rows, degrees)
    rcond_dev = eps_mach * max(A_dev.shape)
    beta = np.linalg.pinv(A_dev, rcond=rcond_dev) @ b_dev
    return beta, A_dev @ beta, A_eval @ beta


###   polynomial terms with interactions   ###

def all_interaction_pairs():
    # the 10 products between two DIFFERENT inputs: (0,1), (0,2), ..., (3,4)
    return [(i, k) for i in range(5) for k in range(i + 1, 5)]


def build_interaction_design_matrix(X_train_raw, X_eval_raw, square_vars, interaction_pairs):
    # Builds a second-order polynomial library (Ch. 3 notes, pp. 10, 30, 34):
    #   linear terms      z_j            (always all 5: hierarchy - a product z_i z_k is
    #                                     only used together with its main effects z_i, z_k)
    #   squared terms     z_j^2          for j in square_vars
    #   interaction terms z_i * z_k      for (i, k) in interaction_pairs
    #   intercept         1              (last column, as in the course)
    # An interaction lets the effect of one input depend on the value of another one,
    # e.g. f * U: the slope of the noise level with frequency changes with flow speed.
    #
    # Two standardizations, both with TRAINING statistics only:
    #   1) the raw inputs -> z (so products are not dominated by frequency in Hz)
    #   2) every constructed column (z^2, z_i z_k, ...) -> mean 0, std 1, so that the
    #      Ridge penalty treats all terms on the same scale (Ch. 3 notes, p. 32:
    #      coefficient magnitudes depend on feature scaling). For OLS (lambda = 0) step 2
    #      does not change the predictions; it only rescales the coefficients.
    mu = np.mean(X_train_raw, axis=0, keepdims=True)
    std = np.std(X_train_raw - mu, axis=0, keepdims=True, ddof=1)
    std[std == 0] = 1.0
    Z_train = (X_train_raw - mu) / std
    Z_eval = (X_eval_raw - mu) / std

    train_cols, eval_cols, names = [], [], []
    for j in range(5):
        train_cols.append(Z_train[:, j])
        eval_cols.append(Z_eval[:, j])
        names.append(SHORT_NAMES[j])
    for j in square_vars:
        train_cols.append(Z_train[:, j] ** 2)
        eval_cols.append(Z_eval[:, j] ** 2)
        names.append(SHORT_NAMES[j] + "^2")
    for i, k in interaction_pairs:
        train_cols.append(Z_train[:, i] * Z_train[:, k])
        eval_cols.append(Z_eval[:, i] * Z_eval[:, k])
        names.append(SHORT_NAMES[i] + "*" + SHORT_NAMES[k])

    F_train = np.column_stack(train_cols)   # m_train x (number of terms), no intercept yet
    F_eval = np.column_stack(eval_cols)

    # step 2: column standardization with training statistics
    col_mean = F_train.mean(axis=0, keepdims=True)
    col_std = F_train.std(axis=0, keepdims=True, ddof=1)
    col_std[col_std == 0] = 1.0
    F_train = (F_train - col_mean) / col_std
    F_eval = (F_eval - col_mean) / col_std

    A_train = np.column_stack((F_train, np.ones(F_train.shape[0])))
    A_eval = np.column_stack((F_eval, np.ones(F_eval.shape[0])))
    names.append("intercept")
    return A_train, A_eval, names


def cv_predictions_for_builder(builder, X_rows, b_flat, folds, lam):
    # Out-of-fold predictions for one model: for every fold, build A with the fold's
    # training statistics, fit beta on the training part, predict the validation part.
    # builder(X_train_rows, X_eval_rows) must return (A_train, A_eval).
    # Returns the validation indices (concatenated) and their predictions.
    all_val, all_pred = [], []
    for train_idx, val_idx in folds:
        A_train, A_val = builder(X_rows[train_idx], X_rows[val_idx])
        beta = fit_ridge(A_train, b_flat[train_idx], lam)
        all_val.append(val_idx)
        all_pred.append(A_val @ beta)
    return np.concatenate(all_val), np.concatenate(all_pred)


def cv_rmse_for_builder(builder, X_rows, b_flat, folds, lam):
    # pooled CV RMSE (squared errors of all folds summed, then ONE square root;
    # Midterm brief p. 3 - fold RMSEs are not averaged)
    val_idx, pred = cv_predictions_for_builder(builder, X_rows, b_flat, folds, lam)
    return calc_rmse(b_flat[val_idx], pred)


def select_lambda(builder, X_rows, b_flat, folds, lambdas=RIDGE_LAMBDAS):
    # Grouped-CV selection of the Ridge penalty (Midterm protocol): every lambda is
    # scored on the same 5 folds; the smallest pooled CV RMSE wins. lambda = 0 (OLS)
    # is part of the grid, so CV may also decide that no penalty is needed.
    cv_values = np.array([cv_rmse_for_builder(builder, X_rows, b_flat, folds, lam)
                          for lam in lambdas])
    best = int(np.argmin(cv_values))
    return lambdas[best], cv_values[best], cv_values


###   neural network (Griffin)   ###

class MLP(nn.Module):
    # an instance of an MLP model
    # Each hidden neuron computes  h = activation(w^T x + c): a weighted sum of the
    # previous layer plus a bias, followed by a nonlinear function (Ch. 5 notes, p. 4).
    # Without the activation, stacked layers would collapse into one linear model.
    # Parameter count: sum over layers of d_out * (d_in + 1)  (Ch. 5 notes, p. 4).

    def __init__(self, n_inputs=5, n_outputs=1, hidden=(32, 32), activation=nn.Tanh):
        super().__init__()

        # build hidden layers
        layers = []
        prev = n_inputs # previous layer size
        for h in hidden:
            layers += [nn.Linear(prev, h), activation()]
            prev = h
        layers.append(nn.Linear(prev, n_outputs))

        # unpack layers into the net builder
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x) # see __init__


def count_parameters(model):
    # number of trainable weights and biases
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_optimizer(name, parameters, learn_rate, weight_decay):
    # The optimizer decides how the weights change after backpropagation has
    # computed the gradient of the loss (Ch. 5 notes, p. 9).
    #   SGD   : w <- w - lr * (grad + wd * w)   plain stochastic gradient descent, as in
    #           the Ch. 5 guided exercise (momentum 0). weight_decay = L2 penalty.
    #   Adam  : adaptive step size per weight (used in HW3). Its weight_decay ADDS
    #           wd * w to the gradient (classical L2 penalty), which then goes through
    #           Adam's adaptive scaling.
    #   AdamW : Adam with DECOUPLED weight decay: the weights are shrunk directly,
    #           w <- w - lr * wd * w, outside the adaptive scaling (Griffin's choice).
    # With adaptive optimizers the two forms of weight decay are NOT equivalent
    # (Ch. 5 notes, p. 9). Note: PyTorch applies weight decay to the biases too.
    if name == "SGD":
        return torch.optim.SGD(parameters, lr=learn_rate, weight_decay=weight_decay)
    if name == "Adam":
        return torch.optim.Adam(parameters, lr=learn_rate, weight_decay=weight_decay)
    if name == "AdamW":
        return torch.optim.AdamW(parameters, lr=learn_rate, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name}")


def train_MLP(model, Z_train, y_train, Z_val=None, y_val=None,
              learn_rate=1e-3, weight_decay=1e-4,
              max_epochs=2000, patience=None, batch_size=128, optimizer_name="AdamW"):
    # train a provided MLP model
    #
    # CHANGE for the Final study (Griffin's original is tag `original-griffin-mlp`):
    # the original version monitored the TEST set to decide when to stop, so the test
    # error was no longer an independent check. Now:
    #   - the monitored set is a VALIDATION set (Z_val, y_val) from the development
    #     data, or nothing at all (final refit with a fixed number of epochs);
    #   - patience=None runs all max_epochs and keeps the best validation checkpoint
    #     ("best-checkpoint selection", Ch. 5 notes, p. 9); a number keeps Griffin's
    #     early stopping;
    #   - the optimizer can be SGD, Adam or AdamW, and the loss curves are returned.
    # Inputs are tensors with observations in ROWS (PyTorch convention, Ch. 5 guided
    # exercise p. 14): Z_* is (m x n_inputs), y_* is (m x 1), both standardized.
    # Returns the model and a history dictionary with one loss value per epoch.

    opt = make_optimizer(optimizer_name, model.parameters(), learn_rate, weight_decay)
    loss_func = nn.MSELoss()   # mean squared error between prediction and target
    best_loss, best_state, wait = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": [], "best_epoch": None}

    # actually do the training loop
    for epoch in range(max_epochs):
        model.train()

        # scramble the rows so batches are also random
        perm = torch.randperm(Z_train.shape[0])

        # train/backpropagate doing batch_size chunks of the model at a time
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()                                   # forget the previous gradient
            loss = loss_func(model(Z_train[idx]), y_train[idx])   # forward pass + loss
            loss.backward()                                   # backpropagation (chain rule)
            opt.step()                                        # optimizer updates the weights

        # check how this epoch did (no gradient needed for monitoring)
        model.eval()
        with torch.no_grad():
            history["train_loss"].append(loss_func(model(Z_train), y_train).item())
            if Z_val is None:
                continue
            epoch_loss = loss_func(model(Z_val), y_val).item()
        history["val_loss"].append(epoch_loss)

        if epoch_loss < best_loss:
            best_loss, best_state, wait = epoch_loss, copy.deepcopy(model.state_dict()), 0
            history["best_epoch"] = epoch + 1      # epochs counted from 1
        else:
            # if performance against validation goes down, likely overfitting - avoid with patience
            wait += 1
            if patience is not None and wait >= patience:
                break

    # reset the model back to its best validation performance (if a validation set was given)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def prepare_mlp_data(X_train, b_train, X_eval):
    # X_*: inputs with the course orientation (5 x m); b_train: (m,) in dB.
    # Inputs and target are standardized with TRAINING statistics (Griffin's functions),
    # then transposed to PyTorch's rows-as-observations layout.
    Z_train, X_mean, X_std = standardize_training(X_train)
    Z_eval = standardize_testing(X_eval, X_mean, X_std)
    b_mean, b_std = b_train.mean(), b_train.std(ddof=1)
    y_train = (b_train - b_mean) / b_std
    Z_train_t = torch.tensor(Z_train.T, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    Z_eval_t = torch.tensor(Z_eval.T, dtype=torch.float32)
    return Z_train_t, y_train_t, Z_eval_t, b_mean, b_std


def mlp_predict_dB(model, Z_t, b_mean, b_std):
    # network output is a standardized noise level -> convert back to dB
    model.eval()
    with torch.no_grad():
        y_hat = model(Z_t).numpy().ravel()
    return y_hat * b_std + b_mean


def activation_from_name(name):
    return {"tanh": nn.Tanh, "relu": nn.ReLU}[name]


def cv_curve_mlp(config, X, b_flat, folds, seed, input_transform=None):
    # Grouped cross-validation of ONE MLP configuration with ONE seed.
    # For each fold the network is trained on the fold's training configurations for
    # config["max_epochs"] epochs, and after every epoch its validation error is stored.
    # The pooled validation MSE in dB^2 is accumulated epoch by epoch over the 5 folds,
    # so we obtain one validation curve for the whole development set.
    # input_transform(X_train, X_val) -> (X_train', X_val') is used by the PCA study.
    # Note: one fold trains on about 955 observations (8 mini-batches of 128 per epoch);
    # the final refit on 1195 observations has 10 mini-batches per epoch, so E* epochs
    # correspond to about 25% more weight updates in the final model.
    max_epochs = config["max_epochs"]
    sse_per_epoch = np.zeros(max_epochs)
    train_sse_per_epoch = np.zeros(max_epochs)
    n_val_total, n_train_total = 0, 0
    t0 = time.time()
    for fold_number, (train_idx, val_idx) in enumerate(folds):
        X_tr, X_va = X[:, train_idx], X[:, val_idx]
        if input_transform is not None:
            X_tr, X_va = input_transform(X_tr, X_va)
        Z_tr, y_tr, Z_va, b_mean, b_std = prepare_mlp_data(X_tr, b_flat[train_idx], X_va)
        y_va = torch.tensor(((b_flat[val_idx] - b_mean) / b_std).reshape(-1, 1), dtype=torch.float32)

        set_all_seeds(seed + fold_number)     # same seed -> same initial weights and shuffles
        model = MLP(n_inputs=Z_tr.shape[1], hidden=tuple(config["hidden"]),
                    activation=activation_from_name(config["activation"]))
        model, hist = train_MLP(model, Z_tr, y_tr, Z_va, y_va,
                                learn_rate=config["learn_rate"], weight_decay=config["weight_decay"],
                                max_epochs=max_epochs, patience=None,
                                batch_size=config["batch_size"], optimizer_name=config["optimizer"])
        # standardized MSE -> dB^2 (multiply by the training std squared), then sum
        sse_per_epoch += np.array(hist["val_loss"]) * b_std**2 * len(val_idx)
        train_sse_per_epoch += np.array(hist["train_loss"]) * b_std**2 * len(train_idx)
        n_val_total += len(val_idx)
        n_train_total += len(train_idx)
    return {"val_rmse_curve": np.sqrt(sse_per_epoch / n_val_total),
            "train_rmse_curve": np.sqrt(train_sse_per_epoch / n_train_total),
            "n_parameters": count_parameters(model),
            "seconds": time.time() - t0}


def train_final_mlp(config, X_dev, b_dev, X_eval, n_epochs, seed, input_transform=None):
    # Final refit on ALL development data for the number of epochs chosen by grouped
    # CV (no validation set, no test set is looked at during training).
    if input_transform is not None:
        X_dev, X_eval = input_transform(X_dev, X_eval)
    Z_dev, y_dev, Z_eval, b_mean, b_std = prepare_mlp_data(X_dev, b_dev, X_eval)
    set_all_seeds(seed)
    model = MLP(n_inputs=Z_dev.shape[1], hidden=tuple(config["hidden"]),
                activation=activation_from_name(config["activation"]))
    model, hist = train_MLP(model, Z_dev, y_dev, None, None,
                            learn_rate=config["learn_rate"], weight_decay=config["weight_decay"],
                            max_epochs=n_epochs, patience=None,
                            batch_size=config["batch_size"], optimizer_name=config["optimizer"])
    pred_dev = mlp_predict_dB(model, Z_dev, b_mean, b_std)
    pred_eval = mlp_predict_dB(model, Z_eval, b_mean, b_std)
    return model, pred_dev, pred_eval


###   Bayesian linear regression (Ch. 4)   ###

def bayesian_posterior(A, b, lam_rss, sigma2):
    # Gaussian likelihood b ~ N(A beta, sigma^2 I) and Gaussian prior on the slopes,
    # flat prior on the intercept (Gamma = diag(1,...,1,0)), lambda = sigma^2 / tau^2.
    # Posterior (Ch. 4 notes, p. 24, eq. 120-121; guided exercise eq. 8):
    #   M    = A^T A + lambda Gamma^T Gamma
    #   mu_N = M^-1 A^T b          (= MAP = Ridge coefficients)
    #   S_N  = sigma^2 M^-1        (posterior covariance of the coefficients)
    # lam_rss is lambda in the residual-SUM convention. The Ridge lambda of the Midterm
    # uses the residual MEAN, so lam_rss = m * lambda_Midterm (Ch. 3 notes, p. 32).
    m, p = A.shape
    gamma = np.eye(p)
    gamma[-1, -1] = 0
    M = A.T @ A + lam_rss * (gamma.T @ gamma)
    mu_N = np.linalg.solve(M, A.T @ b)
    S_N = sigma2 * np.linalg.solve(M, np.eye(p))
    return mu_N, S_N


def bayesian_predict(A_new, mu_N, S_N, sigma2):
    # Predictive distribution of a NEW measurement (Ch. 4 notes, p. 29, eq. 143):
    #   mean     = a^T mu_N
    #   var_mean = a^T S_N a          uncertainty of the fitted mean (coefficients only)
    #   var_pred = sigma^2 + a^T S_N a  adds the scatter of a new noisy reading
    # A 95% interval for the MEAN uses var_mean; a 95% PREDICTION interval for a new
    # measurement uses var_pred and is always wider.
    mean = A_new @ mu_N
    var_mean = np.einsum("ij,jk,ik->i", A_new, S_N, A_new)   # row-by-row a^T S a
    var_pred = sigma2 + var_mean
    return mean, var_mean, var_pred


###   SVD / PCA helpers (Ch. 1-2)   ###

def numerical_rank_and_condition(A):
    # numerical rank with the Midterm tolerance tau = eps * max(m, n) * sigma_1
    s = np.linalg.svd(A, compute_uv=False)
    tau = eps_mach * max(A.shape) * s[0]
    r = int((s > tau).sum())
    return r, s[0] / s[r - 1], s


def pca_transform(n_components):
    # Returns a function that maps (X_train, X_eval) -> (scores_train, scores_eval).
    # PCA is fitted on the TRAINING part only: standardize with training statistics,
    # take the SVD Z = U S V^T, keep the first k left singular vectors U_k and project:
    # Y_k = U_k^T Z   (Ch. 2 slides 15-21; Midterm Problem 2). X has the course
    # orientation (5 x m). The scores are not rescaled, so with k = 5 this is only an
    # orthogonal rotation of the standardized inputs.
    def transform(X_train, X_eval):
        Z_train, X_mean, X_std = standardize_training(X_train)
        Z_eval = standardize_testing(X_eval, X_mean, X_std)
        U, S, Vt = np.linalg.svd(Z_train, full_matrices=False)
        U_k = U[:, :n_components]
        return U_k.T @ Z_train, U_k.T @ Z_eval
    return transform


###   main execution: data and split check only   ###

if __name__ == "__main__":
    X_full, b_full, encoded, metadata = pull_dataset()
    dev_idx, test_idx, folds, groups = official_grouped_split(metadata)
    summary = check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
    print("Data:", X_full.shape, "(inputs x observations); response", b_full.shape, metadata["units"])
    print("Non-finite values:", int((~np.isfinite(encoded)).sum() + (~np.isfinite(b_full)).sum()))
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("Grouped split checks passed. No model is fitted and no test result is computed here.")
