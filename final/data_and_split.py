"""Data loading, grouped splitting and standardization.

Used to prepare the wind-tunnel data before model fitting.
"""

from dataclasses import dataclass
import csv
import os
import random

import numpy as np
import torch

from final.student_support import load_project


# Paths and fixed settings

FINAL_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(FINAL_DIR, "results")
VALIDATION_DIR = os.path.join(RESULTS_DIR, "validation")   # development results
TEST_DIR = os.path.join(RESULTS_DIR, "test")               # written by evaluate_test.py
FIGURE_DIR = os.path.join(RESULTS_DIR, "figures")

# Input names and units
INPUT_NAMES = ["frequency", "angle", "chord", "velocity", "displacement thickness"]
INPUT_UNITS = ["Hz", "deg", "m", "m/s", "m"]
SHORT_NAMES = ["f", "alpha", "c", "U", "delta"]   # polynomial term labels

# Frequency bands used for the residual analysis
FREQUENCY_BANDS = [(0, 1000), (1000, 3000), (3000, 8000), (8000, 25000)]
BAND_LABELS = ["< 1 kHz", "1-3 kHz", "3-8 kHz", ">= 8 kHz"]

# Fixed seeds for multi-seed comparisons
SEEDS = [8813, 42, 2026]


def set_all_seeds(seed):
    # Keep Python, NumPy and PyTorch runs reproducible
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Data loading

def pull_dataset():
    """
    X: n-by-m quantitative inputs; b: m-by-1 response; encoded: m-by-(p-1)
    unscaled quantitative inputs followed by the prescribed category indicators.
    All metadata indices are zero-based NumPy indices. See README.
    """
    return load_project.load_project(2) # same data  from the midterm


# Wind-tunnel configurations

@dataclass
class Configuration:
    angle: float
    chord_l: float
    velocity: float
    displacement_t: float
    data_indices: list[int]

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
    # Group observations that belong to the same configuration
    configurations = []

    for i, column in enumerate(X.T):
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


# Grouped Midterm partitions

def official_grouped_split(metadata):
    # Read the fixed development, test and cross-validation partitions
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
    # Check that configurations stay together across all splits
    m = X.shape[1]
    assert len(set(dev_idx) & set(test_idx)) == 0, "development and test overlap"
    assert len(dev_idx) + len(test_idx) == m, "some observations are in no partition"

    # Check that metadata groups match the physical configurations
    configs = pull_configurations(X)
    for config in configs:
        labels = set(groups[config.data_indices])
        assert len(labels) == 1, "a configuration has more than one group label"

    # No configuration can appear on both sides of a split
    assert len(set(groups[dev_idx]) & set(groups[test_idx])) == 0
    all_val = []
    for train_idx, val_idx in folds:
        assert len(set(groups[train_idx]) & set(groups[val_idx])) == 0
        assert set(train_idx) | set(val_idx) == set(dev_idx)
        all_val.extend(val_idx)

    # Every development observation is validated once
    assert sorted(all_val) == sorted(dev_idx)

    fold_sizes = []
    for train_idx, val_idx in folds:
        fold_sizes.append((len(train_idx), len(val_idx)))
    return {"n_obs": m,
            "n_configurations": len(configs),
            "n_dev_obs": len(dev_idx), "n_dev_configs": len(set(groups[dev_idx])),
            "n_test_obs": len(test_idx), "n_test_configs": len(set(groups[test_idx])),
            "fold_sizes": fold_sizes}


# Standardization

def standardize_training(X):
    # Fit the scaling using training observations only
    X_mean = np.mean(X, axis=1, keepdims=True)
    X_mean_centered = X - X_mean

    X_std = np.std(X_mean_centered, axis=1, keepdims=True, ddof=1)
    Z = X_mean_centered / X_std

    return Z, X_mean, X_std

def standardize_testing(X, mean_training, std_training):
    # Apply the training scaling to validation or test data
    X_mean_centered = X - mean_training
    Z = X_mean_centered / std_training

    return Z


# Helpers

def band_of_frequency(freq):
    # Assign each frequency to one of the four bands
    band = np.full(len(freq), -1)
    for k, (lo, hi) in enumerate(FREQUENCY_BANDS):
        band[(freq >= lo) & (freq < hi)] = k
    assert np.all(band >= 0), "a frequency falls outside every band"
    return band


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


# Data and split check

if __name__ == "__main__":
    X_full, b_full, encoded, metadata = pull_dataset()
    dev_idx, test_idx, folds, groups = official_grouped_split(metadata)
    summary = check_grouped_split(X_full, dev_idx, test_idx, folds, groups)
    print("Data:", X_full.shape, "(inputs x observations); response", b_full.shape, metadata["units"])
    n_bad = int((~np.isfinite(encoded)).sum() + (~np.isfinite(b_full)).sum())
    print("Non-finite values:", n_bad)
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("Grouped split checks passed. No model is fitted and no test result is computed here.")
