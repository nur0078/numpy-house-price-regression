"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    arr = np.array(X, dtype=float) 
    with np.errstate(all="ignore"):
        col_means = np.nanmean(arr, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)

    # Fill each NaN with its own column's mean
    arr = np.where(np.isnan(arr), col_means, arr) 

    return arr
    # pass

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    
    # Calculate Q1 (25th) and Q3 (75th) in a single pass
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    iqr = q3 - q1

    # Compute lower and upper fences
    lower = q1 - (k * iqr)
    upper = q3 + (k * iqr)


    return(lower, upper)

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    
    arr = X.copy()
    
    for i in range(len(arr)):
        for j in range(len(arr[i])):
            if ((arr[:, j][i]) < lower[j]):
                (arr[:, j][i]) = lower[j]
            elif ((arr[:, j][i]) > upper[j]):
                (arr[:, j][i]) = upper[j]
    
    return arr


    # or simply run below
    # return np.clip(X, lower, upper)

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    
    res = []
    for i in range(len(numerator)):
        ans = numerator[i] / (denominator[i] + eps)
        res.append(ans)

    
    return np.array(res)

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    pass

    arr = (X.copy()).tolist()
    # print(arr.shape) # (N, F)

    for i in range(len(arr)):
        arr[i].append(col[i])

    # need to return (N, F+1)
    return np.array(arr)


    # np solution below
    # new_col = np.append(X, col, axis=1)

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    
    vals, idx = np.unique(labels, return_inverse=True)

    res = np.eye(len(vals))[idx]

    return res

# Step 7 - fit_standardizer
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...

    mean = np.mean(X, axis=0)


    std = np.std(X, axis=0)

    std_dev = np.where(std == 0, 1.0, std)

    return([mean, std_dev])

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    pass

    arr = X.copy()

    return ((arr - mean) / std )

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    
    X_new = np.hstack((np.ones((X.shape[0], 1)), X))
    
    return X_new

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    # arr = np.arange(n_samples)

    np.random.seed(seed)
    b = np.random.permutation(n_samples)
    return b

# Step 11 - partition_indices (not yet solved)
# TODO: implement

# Step 12 - subset_xy (not yet solved)
# TODO: implement

# Step 13 - ols_fit (not yet solved)
# TODO: implement

# Step 14 - ols_predict (not yet solved)
# TODO: implement

# Step 15 - mean_absolute_error (not yet solved)
# TODO: implement

# Step 16 - root_mean_squared_error (not yet solved)
# TODO: implement

# Step 17 - r_squared (not yet solved)
# TODO: implement

# Step 18 - residual_summary (not yet solved)
# TODO: implement

# Step 19 - prepare_cleaned_features (not yet solved)
# TODO: implement

# Step 20 - assemble_feature_matrix (not yet solved)
# TODO: implement

# Step 21 - make_train_val_test (not yet solved)
# TODO: implement

# Step 22 - standardize_and_add_bias (not yet solved)
# TODO: implement

# Step 23 - evaluate_predictions (not yet solved)
# TODO: implement

# Step 24 - house_price_pipeline (not yet solved)
# TODO: implement

