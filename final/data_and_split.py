"""ME 8813 Final Project - DATA, GROUPED SPLIT AND STANDARDIZATION.

Wind-tunnel acoustics (NASA Airfoil Self-Noise, Group 2).
Research question: does increasing model flexibility reduce noise-prediction errors
in particular frequency bands on unseen wind-tunnel configurations?

This file contains everything that happens BEFORE a model is fitted:
    1. load the data (instructor's loader)
    2. find the wind-tunnel configurations (Griffin)
    3. read the grouped development / test / fold partitions of the Midterm
    4. check that no configuration is split between training and evaluation
    5. standardize the inputs with TRAINING statistics only (Griffin)
plus a few small helpers (frequency bands, seeds, CSV writing).

Run it alone to check the data and the split (no model, no test result):
    python -m final.data_and_split        (from the repository root)
"""

from dataclasses import dataclass
import csv
import os
import random

import numpy as np
import torch

from final.student_support import load_project


###   folders, names and fixed settings   ###

FINAL_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(FINAL_DIR, "results")
VALIDATION_DIR = os.path.join(RESULTS_DIR, "validation")   # development-only results
TEST_DIR = os.path.join(RESULTS_DIR, "test")               # written ONLY by evaluate_test.py
FIGURE_DIR = os.path.join(RESULTS_DIR, "figures")

# The five inputs, in the column order of the data file, and their units.
INPUT_NAMES = ["frequency", "angle", "chord", "velocity", "displacement thickness"]
INPUT_UNITS = ["Hz", "deg", "m", "m/s", "m"]
SHORT_NAMES = ["f", "alpha", "c", "U", "delta"]   # used to label polynomial terms

# Frequency bands of the Midterm residual analysis: lower edge included, upper edge
# excluded. The measured frequencies go from 200 Hz to 20 kHz, so every observation
# falls in exactly one band.
FREQUENCY_BANDS = [(0, 1000), (1000, 3000), (3000, 8000), (8000, 25000)]
BAND_LABELS = ["< 1 kHz", "1-3 kHz", "3-8 kHz", ">= 8 kHz"]

# Seeds fixed in advance for every multi-seed comparison (never chosen afterwards).
SEEDS = [8813, 42, 2026]


def set_all_seeds(seed):
    # Python, NumPy and PyTorch each have their own random-number generator.
    # Fixing all three makes a run repeatable (same initial weights, same shuffles).
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


###   data loading (Griffin)   ###

def pull_dataset():
    # pull dataset from the student support file
    # returns X,b,encoded,metadata
    """
    X: n-by-m quantitative inputs; b: m-by-1 response; encoded: m-by-(p-1)
    unscaled quantitative inputs followed by the prescribed category indicators.
    All metadata indices are zero-based NumPy indices. See README.
    """
    # For our data set: X is (5 x 1503) with the course orientation (rows = inputs,
    # columns = observations), b is (1503 x 1) in dB, encoded is X transposed (1503 x 5).
    return load_project.load_project(2) # same data as Group 2 from the midterm


###   wind-tunnel configurations (Griffin)   ###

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


###   grouped partitions of the Midterm   ###

def official_grouped_split(metadata):
    # The instructor's files already contain the grouped partitions of the Midterm:
    #   metadata["development"] : 1195 observations (84 configurations) for fitting and selection
    #   metadata["test"]        : 308 observations (22 configurations), kept for ONE final check
    #   metadata["folds"]       : 5 grouped cross-validation folds inside the development set
    #   metadata["groups"]      : configuration label of every observation
    # All indices are zero-based row numbers of the full data set (1503 rows).
    # A configuration = (angle, chord, velocity, displacement thickness). Each one was
    # measured at 8 to 19 frequencies, and these measurements always stay together, so a
    # model is always evaluated on wind-tunnel conditions it has never seen
    # (Midterm brief, Group 2, p. 15).
    dev_idx = np.array(metadata["development"], dtype=int)
    test_idx = np.array(metadata["test"], dtype=int)
    groups = np.array(metadata["groups"], dtype=int)
    folds = []                        # list of 5 pairs (training indices, validation indices)
    for fold in metadata["folds"]:
        train_idx = np.array(fold["train"], dtype=int)
        val_idx = np.array(fold["validation"], dtype=int)
        folds.append((train_idx, val_idx))
    return dev_idx, test_idx, folds, groups


def check_grouped_split(X, dev_idx, test_idx, folds, groups):
    # Safety checks that the split really keeps configurations together.
    # Every `assert` stops the program with an error message if its condition is False.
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

    fold_sizes = []
    for train_idx, val_idx in folds:
        fold_sizes.append((len(train_idx), len(val_idx)))
    return {"n_obs": m,
            "n_configurations": len(configs),
            "n_dev_obs": len(dev_idx), "n_dev_configs": len(set(groups[dev_idx])),
            "n_test_obs": len(test_idx), "n_test_configs": len(set(groups[test_idx])),
            "fold_sizes": fold_sizes}


###   standardization (Griffin)   ###

def standardize_training(X):
    # X has the course orientation: rows = input variables, columns = observations.
    # Means and standard deviations are computed ONLY from the observations passed
    # in (the training subset). Using validation or test data here would leak
    # information about the data we later evaluate on (Ch. 3 notes, p. 38).
    # Output: Z (same shape as X), the means (n x 1) and the standard deviations (n x 1).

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


###   small helpers   ###

def band_of_frequency(freq):
    # Returns the band number (0, 1, 2 or 3) of every frequency in the array `freq`.
    band = np.full(len(freq), -1)
    for k, (lo, hi) in enumerate(FREQUENCY_BANDS):
        band[(freq >= lo) & (freq < hi)] = k
    assert np.all(band >= 0), "a frequency falls outside every band"
    return band


def write_csv(path, header, rows):
    # Writes a table: `header` is a list of column names, `rows` a list of lists.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


###   run alone: data and split check only   ###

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
