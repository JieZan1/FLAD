import numpy as np
from itertools import combinations
from scipy.spatial.distance import jensenshannon


def compute_distribution(X, bins=20):
    """
    Convert continuous feature data into a normalized histogram distribution.
    Each feature is binned independently and concatenated.
    """
    if len(X) == 0:
        return np.zeros(bins * X.shape[1])

    hist_list = []
    for dim in range(X.shape[1]):
        hist, _ = np.histogram(X[:, dim], bins=bins, density=True)
        hist_list.append(hist)

    dist = np.concatenate(hist_list)
    dist = dist / (dist.sum() + 1e-12)
    return dist


def hellinger_distance(p, q):
    """Hellinger distance between two probability distributions."""
    return np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))


def compute_mmd(p_samples, q_samples, sigma=1.0):
    """
    Maximum Mean Discrepancy (Gaussian kernel).
    Works directly on raw samples instead of histograms.
    """
    def rbf(x, y):
        diff = np.expand_dims(x, 1) - np.expand_dims(y, 0)
        return np.exp(-np.sum(diff**2, axis=2) / (2 * sigma**2))

    k_xx = rbf(p_samples, p_samples).mean()
    k_yy = rbf(q_samples, q_samples).mean()
    k_xy = rbf(p_samples, q_samples).mean()

    return k_xx + k_yy - 2 * k_xy


def compute_pairwise_distances(client_data, bins=20):
    """
    Compute pairwise:
    - Jensen–Shannon Divergence (JSD)
    - Hellinger Distance (HD)
    - MMD (Gaussian kernel)
    
    Args:
        client_data: dict = {id: (X_client, y_client)} or {id: X_client}
        X_full: Not used, kept for compatibility
        bins: Number of bins for histogram computation
    
    Returns:
        dict with keys "jsd", "hd", "mmd"
    """
    client_ids = list(client_data.keys())
    n_clients = len(client_ids)

    if n_clients < 2:
        return {"jsd": 0.0, "hd": 0.0, "mmd": 0.0}

    client_arrays = {}
    for cid in client_ids:
        data = client_data[cid]
        
        if isinstance(data, tuple):
            X_client, _ = data  
            client_arrays[cid] = X_client
        else:
            client_arrays[cid] = data

    distributions = {
        cid: compute_distribution(client_arrays[cid], bins=bins)
        for cid in client_ids
    }

    jsd_vals = []
    hd_vals = []
    mmd_vals = []

    for i, j in combinations(client_ids, 2):
        p = distributions[i]
        q = distributions[j]

        jsd_vals.append(jensenshannon(p, q)**2)

        hd_vals.append(hellinger_distance(p, q))

        mmd_vals.append(compute_mmd(client_arrays[i], client_arrays[j]))

    return {
        "jsd": float(np.mean(jsd_vals)),
        "hd": float(np.mean(hd_vals)),
        "mmd": float(np.mean(mmd_vals)),
    }