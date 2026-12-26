# --- cell 1 ---
import numpy as np


def split_and_baseline(X, y, train_frac, val_frac, test_frac, seed):
    """Split rows into train/val/test folds, fit something on the training fold, predict the test fold.

    Returns
    -------
    test_predictions : np.ndarray, shape (len(test_idx),)
    train_idx, val_idx, test_idx : 1-D integer arrays forming a partition of range(len(y))
    """
    n = len(y)
    rng = np.random.default_rng(seed) 
    perm = rng.permutation(n)
    
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    
    train_idx = perm[:n_train]
    val_idx  = perm[n_train:n_train+n_val]
    test_idx = perm[n_train+n_val:]
    
    A_train = np.column_stack([X[train_idx], np.ones(len(train_idx))])
    theta, *_ = np.linalg.lstsq(A_train, y[train_idx], rcond=None)
    A_test = np.column_stack([X[test_idx], np.ones(len(test_idx))])
    test_predictions = A_test @ theta
    
    return test_predictions, train_idx, val_idx, test_idx