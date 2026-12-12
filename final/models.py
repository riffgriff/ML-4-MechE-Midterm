"""ME 8813 Final Project - THE MACHINE-LEARNING MODELS (study this file first).

Every model of the study is implemented here, in the order of the research question
(linear -> individual curvature -> interactions -> flexible nonlinear):

    Section 1  error metrics
    Section 2  Model 1: OLS and Ridge on the 5 standardized inputs           (Ch. 3)
    Section 3  Model 2: additive polynomial, one curve per input (Carina)    (Ch. 3)
    Section 4  Model 3: polynomial with interaction terms                    (Ch. 3)
    Section 5  PCA scores as inputs                                          (Ch. 2)
    Section 6  grouped cross-validation for the regression models           (Ch. 3)
    Section 7  Model 4: multilayer perceptron (Griffin) and its training     (Ch. 5)
    Section 8  Bayesian linear regression and prediction intervals          (Ch. 4)
    Section 9  SVD diagnostics                                               (Ch. 1)

Conventions (same as the course):
  - X (5 x m): inputs with variables in ROWS and observations in COLUMNS.
  - "rows" arrays (m x 5): the same inputs with one observation per ROW, as in a
    design matrix.
  - A (m x p): design matrix, one row per observation, intercept column LAST.
  - b (m,): measured sound pressure level in dB.
  - residual = predicted - measured (positive = the model over-predicts the noise).
Page numbers refer to the course PDFs in Canvas_export (see COURSE_KNOWLEDGE.md).
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn

from final.data_and_split import (set_all_seeds, standardize_training,
                                  standardize_testing)

eps_mach = np.finfo(float).eps # machine tolerance

# Ridge penalty grid of the Midterm: lambda = 0 (= OLS) plus 49 log-spaced values
# from 1e-6 to 1e6 (Midterm brief, p. 9).
RIDGE_LAMBDAS = np.concatenate(([0.0], np.logspace(-6, 6, 49)))


###   Section 1 - error metrics   ###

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


###   Section 2 - Model 1: OLS and Ridge (group Midterm code)   ###

def build_design_matrix(X_train_raw, X_eval_raw):
    # X_*_raw: observations in ROWS (m x 5). Standardize with training statistics only,
    # then append the intercept column of ones LAST: A = [Z^T, 1_m]   (Ch. 3 notes, p. 10)
    # Output: A_train (m_train x 6), A_eval (m_eval x 6), the training means and stds.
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
    # Input: A (m x p), b (m,), lam >= 0.  Output: beta (p,).
    m, p = A.shape
    if lam == 0:    # lambda = 0 is ordinary least squares, solved with the pseudoinverse
        rcond = np.finfo(float).eps * max(A.shape)
        return np.linalg.pinv(A, rcond=rcond) @ b
    gamma = np.eye(p)
    gamma[-1, -1] = 0
    M = A.T @ A + m * lam * (gamma.T @ gamma)
    return np.linalg.solve(M, A.T @ b)


###   Section 3 - Model 2: additive polynomial (Carina)   ###
# Each input gets degree 0, 1 or 2: columns z_j and z_j^2, but no products between
# different inputs. The model is still LINEAR in beta, so least squares applies
# (Ch. 3 notes, p. 11; guided exercise Steps 2-3).

def build_poly_design_matrix(X_train_raw, X_eval_raw, degrees):
    # X_*_raw: 1503x5 matrix
    # degrees: max degree (0, 1, or 2) for each feature
    # (X_*_raw are the training / evaluation rows of that matrix, e.g. 954 x 5 and 241 x 5)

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


###   Section 4 - Model 3: polynomial with interaction terms   ###

def all_interaction_pairs():
    # the 10 products between two DIFFERENT inputs: (0,1), (0,2), ..., (3,4)
    pairs = []
    for i in range(5):
        for k in range(i + 1, 5):
            pairs.append((i, k))
    return pairs


def build_interaction_design_matrix(X_train_raw, X_eval_raw, square_vars, interaction_pairs):
    # Builds a second-order polynomial library (Ch. 3 notes, pp. 10, 30, 34):
    #   linear terms      z_j            (always all 5: hierarchy - a product z_i z_k is
    #                                     only used together with its main effects z_i, z_k)
    #   squared terms     z_j^2          for j in square_vars          (e.g. [0, 1, 2, 3, 4])
    #   interaction terms z_i * z_k      for (i, k) in interaction_pairs (e.g. [(0, 3)] = f*U)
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
    # Output: A_train (m_train x p), A_eval (m_eval x p) and the list of term names,
    # with p = 5 + len(square_vars) + len(interaction_pairs) + 1.
    names = ["f", "alpha", "c", "U", "delta"]
    mu = np.mean(X_train_raw, axis=0, keepdims=True)
    std = np.std(X_train_raw - mu, axis=0, keepdims=True, ddof=1)
    std[std == 0] = 1.0
    Z_train = (X_train_raw - mu) / std
    Z_eval = (X_eval_raw - mu) / std

    train_cols, eval_cols, term_names = [], [], []
    for j in range(5):
        train_cols.append(Z_train[:, j])
        eval_cols.append(Z_eval[:, j])
        term_names.append(names[j])
    for j in square_vars:
        train_cols.append(Z_train[:, j] ** 2)
        eval_cols.append(Z_eval[:, j] ** 2)
        term_names.append(names[j] + "^2")
    for i, k in interaction_pairs:
        train_cols.append(Z_train[:, i] * Z_train[:, k])
        eval_cols.append(Z_eval[:, i] * Z_eval[:, k])
        term_names.append(names[i] + "*" + names[k])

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
    term_names.append("intercept")
    return A_train, A_eval, term_names


###   Section 5 - PCA scores as inputs (Ch. 2)   ###

def pca_scores(X_train, X_eval, n_components):
    # PCA fitted on the TRAINING part only: standardize with training statistics,
    # take the SVD Z = U S V^T, keep the first k left singular vectors U_k and project:
    # Y_k = U_k^T Z   (Ch. 2 slides 15-21; Midterm Problem 2).
    # Input: X_train (5 x m_train), X_eval (5 x m_eval), course orientation.
    # Output: scores (k x m_train) and (k x m_eval). The scores are not rescaled, so
    # with k = 5 this is only an orthogonal rotation of the standardized inputs.
    Z_train, X_mean, X_std = standardize_training(X_train)
    Z_eval = standardize_testing(X_eval, X_mean, X_std)
    U, S, Vt = np.linalg.svd(Z_train, full_matrices=False)
    U_k = U[:, :n_components]
    return U_k.T @ Z_train, U_k.T @ Z_eval


###   Section 6 - grouped cross-validation for the regression models   ###

def make_design_matrices(model_type, X_train_rows, X_eval_rows, settings):
    # Builds (A_train, A_eval) for one regression model. Training statistics only.
    #   model_type "linear":       5 standardized inputs + intercept (Model 1)
    #   model_type "additive":     Carina's polynomial, settings["degrees"] (Model 2)
    #   model_type "interactions": settings["squares"] and settings["pairs"] (Model 3)
    #   model_type "pca":          the first settings["k"] PCA scores + intercept
    if model_type == "linear":
        A_train, A_eval, mu, std = build_design_matrix(X_train_rows, X_eval_rows)
    elif model_type == "additive":
        A_train, A_eval = build_poly_design_matrix(X_train_rows, X_eval_rows, settings["degrees"])
    elif model_type == "interactions":
        A_train, A_eval, term_names = build_interaction_design_matrix(
            X_train_rows, X_eval_rows, settings["squares"], settings["pairs"])
    elif model_type == "pca":
        # pca_scores uses the course orientation (5 x m), hence the transposes
        Y_train, Y_eval = pca_scores(X_train_rows.T, X_eval_rows.T, settings["k"])
        A_train = np.column_stack((Y_train.T, np.ones(Y_train.shape[1])))
        A_eval = np.column_stack((Y_eval.T, np.ones(Y_eval.shape[1])))
    else:
        raise ValueError(f"unknown model type {model_type}")
    return A_train, A_eval


def cv_predictions(model_type, settings, X_rows, b_flat, folds, lam):
    # Out-of-fold predictions (Ch. 3 notes, pp. 37-39). For each of the 5 grouped folds:
    #   1. build A with the statistics of the fold's TRAINING configurations,
    #   2. fit beta on the training part (Ridge; lam = 0 is OLS),
    #   3. predict the fold's VALIDATION configurations, which were not used in 1-2.
    # Every development observation is predicted exactly once.
    # Output: validation indices (1195,) and their predictions (1195,), fold by fold.
    all_val_idx, all_pred = [], []
    for train_idx, val_idx in folds:
        A_train, A_val = make_design_matrices(model_type, X_rows[train_idx], X_rows[val_idx], settings)
        beta = fit_ridge(A_train, b_flat[train_idx], lam)
        all_val_idx.append(val_idx)
        all_pred.append(A_val @ beta)
    return np.concatenate(all_val_idx), np.concatenate(all_pred)


def cv_rmse(model_type, settings, X_rows, b_flat, folds, lam):
    # Pooled CV RMSE: the squared errors of all 5 folds are summed and ONE square root
    # is taken (Midterm brief p. 3 - fold RMSEs are not averaged).
    val_idx, pred = cv_predictions(model_type, settings, X_rows, b_flat, folds, lam)
    return calc_rmse(b_flat[val_idx], pred)


def select_lambda(model_type, settings, X_rows, b_flat, folds):
    # Grouped-CV selection of the Ridge penalty (Midterm protocol): every lambda of
    # RIDGE_LAMBDAS is scored on the same 5 folds and the smallest pooled CV RMSE wins.
    # lambda = 0 (OLS) is part of the grid, so CV may also decide that no penalty is needed.
    # Output: chosen lambda, its CV RMSE, and the CV RMSE of every lambda (50,).
    cv_values = []
    for lam in RIDGE_LAMBDAS:
        cv_values.append(cv_rmse(model_type, settings, X_rows, b_flat, folds, lam))
    cv_values = np.array(cv_values)
    best = int(np.argmin(cv_values))
    return RIDGE_LAMBDAS[best], cv_values[best], cv_values


###   Section 7 - Model 4: multilayer perceptron (Griffin)   ###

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


def build_mlp(config, n_inputs):
    # Creates the network described by a configuration dictionary, for example
    # {"hidden": [8, 8], "activation": "tanh", ...} -> 5-8-8-1 network with tanh.
    if config["activation"] == "tanh":
        activation = nn.Tanh
    elif config["activation"] == "relu":
        activation = nn.ReLU
    else:
        raise ValueError(f"unknown activation {config['activation']}")
    return MLP(n_inputs=n_inputs, hidden=tuple(config["hidden"]), activation=activation)


def count_parameters(model):
    # number of trainable weights and biases
    n = 0
    for p in model.parameters():
        if p.requires_grad:
            n += p.numel()
    return n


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
    #
    # One epoch = one pass over the training data in mini-batches. For each mini-batch:
    #   forward pass (prediction) -> MSE loss -> backpropagation (gradients by the
    #   chain rule) -> optimizer step (weights move against the gradient).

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
    # then transposed (.T) to PyTorch's rows-as-observations layout (m x 5).
    # Output: Z_train (m_train x 5), y_train (m_train x 1), Z_eval (m_eval x 5) as
    # float32 tensors, plus the training mean and std of b to convert back to dB.
    Z_train, X_mean, X_std = standardize_training(X_train)
    Z_eval = standardize_testing(X_eval, X_mean, X_std)
    b_mean, b_std = b_train.mean(), b_train.std(ddof=1)
    y_train = (b_train - b_mean) / b_std
    Z_train_t = torch.tensor(Z_train.T, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    Z_eval_t = torch.tensor(Z_eval.T, dtype=torch.float32)
    return Z_train_t, y_train_t, Z_eval_t, b_mean, b_std


def mlp_predict_dB(model, Z_t, b_mean, b_std):
    # network output is a standardized noise level -> convert back to dB:
    # b_hat = y_hat * std(b_train) + mean(b_train)
    model.eval()
    with torch.no_grad():
        y_hat = model(Z_t).numpy().ravel()
    return y_hat * b_std + b_mean


def cv_curve_mlp(config, X, b_flat, folds, seed, pca_k=None):
    # Grouped cross-validation of ONE MLP configuration with ONE seed.
    # For each fold the network is trained on the fold's training configurations for
    # config["max_epochs"] epochs, and after every epoch its validation error is stored.
    # The pooled validation MSE in dB^2 is accumulated epoch by epoch over the 5 folds,
    # so we obtain one validation curve for the whole development set:
    #     curve[e] = sqrt( sum over folds of (sum of squared errors at epoch e) / 1195 )
    # pca_k = None uses the 5 standardized inputs; pca_k = k uses k PCA scores.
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
        if pca_k is not None:
            X_tr, X_va = pca_scores(X_tr, X_va, pca_k)
        Z_tr, y_tr, Z_va, b_mean, b_std = prepare_mlp_data(X_tr, b_flat[train_idx], X_va)
        y_va = torch.tensor(((b_flat[val_idx] - b_mean) / b_std).reshape(-1, 1), dtype=torch.float32)

        set_all_seeds(seed + fold_number)     # same seed -> same initial weights and shuffles
        model = build_mlp(config, n_inputs=Z_tr.shape[1])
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


def train_final_mlp(config, X_dev, b_dev, X_eval, n_epochs, seed, pca_k=None):
    # Final refit on ALL development data for the number of epochs chosen by grouped
    # CV (no validation set, no test set is looked at during training).
    # Output: the model, its predictions on the development data and on X_eval (dB).
    if pca_k is not None:
        X_dev, X_eval = pca_scores(X_dev, X_eval, pca_k)
    Z_dev, y_dev, Z_eval, b_mean, b_std = prepare_mlp_data(X_dev, b_dev, X_eval)
    set_all_seeds(seed)
    model = build_mlp(config, n_inputs=Z_dev.shape[1])
    model, hist = train_MLP(model, Z_dev, y_dev, None, None,
                            learn_rate=config["learn_rate"], weight_decay=config["weight_decay"],
                            max_epochs=n_epochs, patience=None,
                            batch_size=config["batch_size"], optimizer_name=config["optimizer"])
    pred_dev = mlp_predict_dB(model, Z_dev, b_mean, b_std)
    pred_eval = mlp_predict_dB(model, Z_eval, b_mean, b_std)
    return model, pred_dev, pred_eval


###   Section 8 - Bayesian linear regression (Ch. 4)   ###

def bayesian_posterior(A, b, lam_rss, sigma2):
    # Gaussian likelihood b ~ N(A beta, sigma^2 I) and Gaussian prior on the slopes,
    # flat prior on the intercept (Gamma = diag(1,...,1,0)), lambda = sigma^2 / tau^2.
    # Posterior (Ch. 4 notes, p. 24, eq. 120-121; guided exercise eq. 8):
    #   M    = A^T A + lambda Gamma^T Gamma
    #   mu_N = M^-1 A^T b          (= MAP = Ridge coefficients)
    #   S_N  = sigma^2 M^-1        (posterior covariance of the coefficients, p x p)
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
    # measurement uses var_pred and is always wider: mean +/- 1.96 sqrt(var_pred).
    # a is one row of A_new (m_new x p). The einsum line below is the one used in
    # hw3_starter.py; it computes a^T S_N a for every row and is equivalent to
    #     var_mean = np.array([a @ S_N @ a for a in A_new])
    mean = A_new @ mu_N
    var_mean = np.einsum("ij,jk,ik->i", A_new, S_N, A_new)
    var_pred = sigma2 + var_mean
    return mean, var_mean, var_pred


###   Section 9 - SVD diagnostics (Ch. 1)   ###

def numerical_rank_and_condition(A):
    # numerical rank with the Midterm tolerance tau = eps * max(m, n) * sigma_1, and the
    # condition number sigma_1 / sigma_r (large = nearly dependent columns)
    s = np.linalg.svd(A, compute_uv=False)
    tau = eps_mach * max(A.shape) * s[0]
    r = int((s > tau).sum())
    return r, s[0] / s[r - 1], s
