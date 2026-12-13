"""Machine-learning models used in the ME 8813 Final Project.

Includes regression, PCA, cross-validation, MLP, Bayesian and SVD methods.
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn

from final.data_and_split import (set_all_seeds, standardize_training,
                                  standardize_testing)

eps_mach = np.finfo(float).eps

# Ridge penalty grid used for model selection
RIDGE_LAMBDAS = np.concatenate(([0.0], np.logspace(-6, 6, 49)))

# Error metrics
def calc_rmse(b_true, b_pred):
    return np.sqrt(np.mean((b_pred - b_true)**2))

def calc_mae(b_true, b_pred):
    return np.mean(np.abs(b_pred - b_true))

def residuals(b_true, b_pred):
    # Positive residuals mean overprediction
    return b_pred - b_true

# Model 1: OLS and Ridge
def build_design_matrix(X_train_raw, X_eval_raw):
    # Standardize with training statistics and append the intercept
    mu = np.mean(X_train_raw, axis=0, keepdims=True)
    std = np.std(X_train_raw - mu, axis=0, keepdims=True, ddof=1)
    std[std == 0] = 1.0

    Z_train_T = (X_train_raw - mu) / std
    Z_eval_T = (X_eval_raw - mu) / std

    A_train = np.column_stack((Z_train_T, np.ones(X_train_raw.shape[0])))
    A_eval = np.column_stack((Z_eval_T, np.ones(X_eval_raw.shape[0])))

    return A_train, A_eval, mu.ravel(), std.ravel()

def fit_ridge(A, b, lam):
    # Ridge penalizes the slopes but not the intercept
    m, p = A.shape
    if lam == 0:    # OLS
        rcond = np.finfo(float).eps * max(A.shape)
        return np.linalg.pinv(A, rcond=rcond) @ b
    gamma = np.eye(p)
    gamma[-1, -1] = 0
    M = A.T @ A + m * lam * (gamma.T @ gamma)
    return np.linalg.solve(M, A.T @ b)

# Model 2: additive polynomial
def build_poly_design_matrix(X_train_raw, X_eval_raw, degrees):
    # Build polynomial terms after training-only standardization
    mu = np.mean(X_train_raw, axis=0, keepdims=True)
    std = np.std(X_train_raw - mu, axis=0, keepdims=True, ddof=1)
    std[std == 0] = 1.0

    Z_train_T = (X_train_raw - mu) / std
    Z_eval_T = (X_eval_raw - mu) / std

    train_cols, eval_cols = [], []
    for j, d in enumerate(degrees):
        for power in range(1, d + 1):
            train_cols.append(Z_train_T[:, j] ** power)
            eval_cols.append(Z_eval_T[:, j] ** power)

    train_cols.append(np.ones(X_train_raw.shape[0]))
    eval_cols.append(np.ones(X_eval_raw.shape[0]))

    A_train = np.column_stack(train_cols)
    A_eval = np.column_stack(eval_cols)
    return A_train, A_eval

def cv_rmse_poly(X_rows, b_flat, degrees, folds):
    # Pooled cross-validation RMSE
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
    # Refit on all development data
    A_dev, A_eval = build_poly_design_matrix(X_dev_rows, X_eval_rows, degrees)
    rcond_dev = eps_mach * max(A_dev.shape)
    beta = np.linalg.pinv(A_dev, rcond=rcond_dev) @ b_dev
    return beta, A_dev @ beta, A_eval @ beta

# Model 3: polynomial with interactions
def all_interaction_pairs():
    pairs = []
    for i in range(5):
        for k in range(i + 1, 5):
            pairs.append((i, k))
    return pairs

def build_interaction_design_matrix(X_train_raw, X_eval_raw, square_vars, interaction_pairs):
    # Add squared terms and selected pairwise interactions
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

    F_train = np.column_stack(train_cols)
    F_eval = np.column_stack(eval_cols)

    # Standardize the constructed terms using training statistics
    col_mean = F_train.mean(axis=0, keepdims=True)
    col_std = F_train.std(axis=0, keepdims=True, ddof=1)
    col_std[col_std == 0] = 1.0
    F_train = (F_train - col_mean) / col_std
    F_eval = (F_eval - col_mean) / col_std

    A_train = np.column_stack((F_train, np.ones(F_train.shape[0])))
    A_eval = np.column_stack((F_eval, np.ones(F_eval.shape[0])))
    term_names.append("intercept")
    return A_train, A_eval, term_names

# PCA
def pca_scores(X_train, X_eval, n_components):
    # Fit PCA on the training data only
    Z_train, X_mean, X_std = standardize_training(X_train)
    Z_eval = standardize_testing(X_eval, X_mean, X_std)
    U, S, Vt = np.linalg.svd(Z_train, full_matrices=False)
    U_k = U[:, :n_components]
    return U_k.T @ Z_train, U_k.T @ Z_eval

# Grouped cross-validation for regression models
def make_design_matrices(model_type, X_train_rows, X_eval_rows, settings):
    if model_type == "linear":
        A_train, A_eval, mu, std = build_design_matrix(X_train_rows, X_eval_rows)
    elif model_type == "additive":
        A_train, A_eval = build_poly_design_matrix(X_train_rows, X_eval_rows, settings["degrees"])
    elif model_type == "interactions":
        A_train, A_eval, term_names = build_interaction_design_matrix(
            X_train_rows, X_eval_rows, settings["squares"], settings["pairs"])
    elif model_type == "pca":
        # PCA uses variables in rows
        Y_train, Y_eval = pca_scores(X_train_rows.T, X_eval_rows.T, settings["k"])
        A_train = np.column_stack((Y_train.T, np.ones(Y_train.shape[1])))
        A_eval = np.column_stack((Y_eval.T, np.ones(Y_eval.shape[1])))
    else:
        raise ValueError(f"unknown model type {model_type}")
    return A_train, A_eval

def cv_predictions(model_type, settings, X_rows, b_flat, folds, lam):
    # Generate out-of-fold predictions
    all_val_idx, all_pred = [], []
    for train_idx, val_idx in folds:
        A_train, A_val = make_design_matrices(model_type, X_rows[train_idx], X_rows[val_idx], settings)
        beta = fit_ridge(A_train, b_flat[train_idx], lam)
        all_val_idx.append(val_idx)
        all_pred.append(A_val @ beta)
    return np.concatenate(all_val_idx), np.concatenate(all_pred)

def cv_rmse(model_type, settings, X_rows, b_flat, folds, lam):
    # Use one pooled RMSE across all folds
    val_idx, pred = cv_predictions(model_type, settings, X_rows, b_flat, folds, lam)
    return calc_rmse(b_flat[val_idx], pred)

def select_lambda(model_type, settings, X_rows, b_flat, folds):
    # Select the Ridge penalty by grouped cross-validation
    cv_values = []
    for lam in RIDGE_LAMBDAS:
        cv_values.append(cv_rmse(model_type, settings, X_rows, b_flat, folds, lam))
    cv_values = np.array(cv_values)
    best = int(np.argmin(cv_values))
    return RIDGE_LAMBDAS[best], cv_values[best], cv_values

# Model 4: multilayer perceptron
class MLP(nn.Module):
    def __init__(self, n_inputs=5, n_outputs=1, hidden=(32, 32), activation=nn.Tanh):
        super().__init__()

        # Build hidden layers
        layers = []
        prev = n_inputs
        for h in hidden:
            layers += [nn.Linear(prev, h), activation()]
            prev = h
        layers.append(nn.Linear(prev, n_outputs))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def build_mlp(config, n_inputs):
    if config["activation"] == "tanh":
        activation = nn.Tanh
    elif config["activation"] == "relu":
        activation = nn.ReLU
    else:
        raise ValueError(f"unknown activation {config['activation']}")
    return MLP(n_inputs=n_inputs, hidden=tuple(config["hidden"]), activation=activation)

def count_parameters(model):
    # Count trainable weights and biases
    n = 0
    for p in model.parameters():
        if p.requires_grad:
            n += p.numel()
    return n

def make_optimizer(name, parameters, learn_rate, weight_decay):
    # Select the optimizer used during training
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

    # Mini-batch training with optional validation monitoring
    opt = make_optimizer(optimizer_name, model.parameters(), learn_rate, weight_decay)
    loss_func = nn.MSELoss()
    best_loss, best_state, wait = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": [], "best_epoch": None}

    for epoch in range(max_epochs):
        model.train()

        # Shuffle the training rows before forming mini-batches
        perm = torch.randperm(Z_train.shape[0])

        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()                                   # Clear previous gradients
            loss = loss_func(model(Z_train[idx]), y_train[idx])   # Forward pass and loss
            loss.backward()                                   # Backpropagation
            opt.step()                                        # Update the weights

        # Monitor training and validation loss
        model.eval()
        with torch.no_grad():
            history["train_loss"].append(loss_func(model(Z_train), y_train).item())
            if Z_val is None:
                continue
            epoch_loss = loss_func(model(Z_val), y_val).item()
        history["val_loss"].append(epoch_loss)

        if epoch_loss < best_loss:
            best_loss, best_state, wait = epoch_loss, copy.deepcopy(model.state_dict()), 0
            history["best_epoch"] = epoch + 1
        else:
            wait += 1
            if patience is not None and wait >= patience:
                break

    # Restore the best validation checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history

def prepare_mlp_data(X_train, b_train, X_eval):
    # Standardize inputs and target using training statistics
    Z_train, X_mean, X_std = standardize_training(X_train)
    Z_eval = standardize_testing(X_eval, X_mean, X_std)
    b_mean, b_std = b_train.mean(), b_train.std(ddof=1)
    y_train = (b_train - b_mean) / b_std
    Z_train_t = torch.tensor(Z_train.T, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    Z_eval_t = torch.tensor(Z_eval.T, dtype=torch.float32)
    return Z_train_t, y_train_t, Z_eval_t, b_mean, b_std

def mlp_predict_dB(model, Z_t, b_mean, b_std):
    # Convert standardized predictions back to dB
    model.eval()
    with torch.no_grad():
        y_hat = model(Z_t).numpy().ravel()
    return y_hat * b_std + b_mean

def cv_curve_mlp(config, X, b_flat, folds, seed, pca_k=None):
    # Build a pooled grouped-CV error curve over the epochs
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

        set_all_seeds(seed + fold_number)     # Reproducible fold training
        model = build_mlp(config, n_inputs=Z_tr.shape[1])
        model, hist = train_MLP(model, Z_tr, y_tr, Z_va, y_va,
                                learn_rate=config["learn_rate"], weight_decay=config["weight_decay"],
                                max_epochs=max_epochs, patience=None,
                                batch_size=config["batch_size"], optimizer_name=config["optimizer"])

        # Convert standardized MSE back to dB²
        sse_per_epoch += np.array(hist["val_loss"]) * b_std**2 * len(val_idx)
        train_sse_per_epoch += np.array(hist["train_loss"]) * b_std**2 * len(train_idx)
        n_val_total += len(val_idx)
        n_train_total += len(train_idx)
    return {"val_rmse_curve": np.sqrt(sse_per_epoch / n_val_total),
            "train_rmse_curve": np.sqrt(train_sse_per_epoch / n_train_total),
            "n_parameters": count_parameters(model),
            "seconds": time.time() - t0}

def train_final_mlp(config, X_dev, b_dev, X_eval, n_epochs, seed, pca_k=None):
    # Refit on all development data for the selected number of epochs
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

# Bayesian linear regression
def bayesian_posterior(A, b, lam_rss, sigma2):
    # Gaussian posterior with an unpenalized intercept
    m, p = A.shape
    gamma = np.eye(p)
    gamma[-1, -1] = 0
    M = A.T @ A + lam_rss * (gamma.T @ gamma)
    mu_N = np.linalg.solve(M, A.T @ b)
    S_N = sigma2 * np.linalg.solve(M, np.eye(p))
    return mu_N, S_N

def bayesian_predict(A_new, mu_N, S_N, sigma2):
    # Predictive mean and variance for new observations
    mean = A_new @ mu_N
    var_mean = np.einsum("ij,jk,ik->i", A_new, S_N, A_new)
    var_pred = sigma2 + var_mean
    return mean, var_mean, var_pred

# SVD diagnostics
def numerical_rank_and_condition(A):
    # Numerical rank and condition number
    s = np.linalg.svd(A, compute_uv=False)
    tau = eps_mach * max(A.shape) * s[0]
    r = int((s > tau).sum())
    return r, s[0] / s[r - 1], s
