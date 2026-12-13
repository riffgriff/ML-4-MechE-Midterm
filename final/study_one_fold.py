"""Example of one grouped cross-validation fold.

Shows the main steps for Ridge, interactions and MLP models.
"""

import numpy as np
import torch

from final import data_and_split
from final import models


def rmse_dB(measured, predicted):
    return float(np.sqrt(np.mean((predicted - measured) ** 2)))


def main():
    torch.set_num_threads(4)

    # Data
    X_full, b_full, encoded, metadata = data_and_split.pull_dataset()
    b = b_full.ravel()
    print("X_full (inputs x observations):", X_full.shape, "| encoded (observations x inputs):", encoded.shape)

    # Grouped split
    dev_idx, test_idx, folds, groups = data_and_split.official_grouped_split(metadata)
    data_and_split.check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
    train_idx, val_idx = folds[0]
    print(f"Fold 1: {len(train_idx)} training observations ({len(set(groups[train_idx]))} configurations), "
          f"{len(val_idx)} validation observations ({len(set(groups[val_idx]))} configurations)")
    print("Configurations shared by training and validation:", len(set(groups[train_idx]) & set(groups[val_idx])))
    b_train, b_val = b[train_idx], b[val_idx]

    # Model 1: Ridge
    A_train, A_val, mu, std = models.build_design_matrix(encoded[train_idx], encoded[val_idx])
    print("\nModel 1  A_train:", A_train.shape, "A_val:", A_val.shape, "| training means:", np.round(mu, 4))
    for lam in [0.0, 0.01]:
        beta = models.fit_ridge(A_train, b_train, lam)
        print(f"  lambda = {lam:<5} beta = {np.round(beta, 3)}  validation RMSE = "
              f"{rmse_dB(b_val, A_val @ beta):.4f} dB")
    print("  (OLS on fold 1 = 4.3089 dB in the Midterm run_output.txt)")

    # Model 3: polynomial with interactions
    f_pairs = [(0, 1), (0, 2), (0, 3), (0, 4)]
    A_train3, A_val3, names = models.build_interaction_design_matrix(encoded[train_idx], encoded[val_idx],
                                                                      [0, 1, 2, 3, 4], f_pairs)
    beta3 = models.fit_ridge(A_train3, b_train, 0.0177828)
    print(f"\nModel 3  A_train: {A_train3.shape} columns = {names}")
    print(f"  validation RMSE = {rmse_dB(b_val, A_val3 @ beta3):.4f} dB")

    # Model 4: MLP
    config = {"hidden": [8, 8], "activation": "tanh", "optimizer": "Adam", "learn_rate": 0.01,
              "weight_decay": 0.001, "batch_size": 32, "max_epochs": 490}
    Z_tr, y_tr, Z_va, b_mean, b_std = models.prepare_mlp_data(X_full[:, train_idx], b_train, X_full[:, val_idx])
    print(f"\nModel 4  Z_train: {tuple(Z_tr.shape)}  y_train: {tuple(y_tr.shape)}  Z_val: {tuple(Z_va.shape)}")
    data_and_split.set_all_seeds(8813)
    net = models.build_mlp(config, n_inputs=5)
    print(f"  network: {net.net}  ->  {models.count_parameters(net)} trainable parameters")

    # Train for the selected number of epochs
    net, history = models.train_MLP(net, Z_tr, y_tr, None, None, learn_rate=config["learn_rate"],
                                    weight_decay=config["weight_decay"], max_epochs=config["max_epochs"],
                                    batch_size=config["batch_size"], optimizer_name=config["optimizer"])
    pred_val = models.mlp_predict_dB(net, Z_va, b_mean, b_std)
    print(f"  training loss (standardized MSE): epoch 1 = {history['train_loss'][0]:.3f}, "
          f"epoch {config['max_epochs']} = {history['train_loss'][-1]:.3f}")
    print(f"  validation RMSE = {rmse_dB(b_val, pred_val):.4f} dB")

    print("\nThe same steps run for all 5 folds give the pooled CV RMSE used for selection.")
    print("The test configurations are never used here.")


if __name__ == "__main__":
    main()
