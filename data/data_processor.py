import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from collections import defaultdict
from scipy.spatial.distance import jensenshannon
from itertools import combinations

from k_means_constrained import KMeansConstrained

from .distance_computations import compute_pairwise_distances
from .cluster import kMean_constrained, kMean_rebalance, partition_by_influence, partition_by_anomaly_distance, partition_by_xgboost_score


def federated_split_clustered(
    X, y, 
    n_clients=5,
    n_clusters=5,
    feature_alpha=0.5,
    influence=None,
    random_state=42
):
    """
    Split dataset where clients are dominated by different clusters when possible.
    If n_clients > n_clusters, clusters are reused in a round-robin fashion.
    Ensures clusters are roughly equal in size.

    Args:
        X: Feature matrix
        y: Labels
        n_clients: Number of federated clients
        n_clusters: Number of clusters (can be < n_clients)
        feature_alpha: Dirichlet alpha controlling skew intensity
        random_state: Random seed

    Returns:
        tuple: (client_data dict, avg_jsd)
            client_data: {client_id: (X_client, y_client)}
            avg_jsd: Average pairwise JSD between clients
    """
    rng = np.random.default_rng(random_state)
    X_np = X.values if isinstance(X, pd.DataFrame) else X

    # Cluster and rebalance
    # if influence isinstance None :
    #     cluster_ids, _ = cluster_and_rebalance(X, n_clusters, random_state)
    # else:
    cluster_ids, _ = kMean_constrained(X, n_clusters)

    # Assign each client a dominant cluster
    cluster_assignments = rng.permutation(n_clusters).tolist()
    
    while len(cluster_assignments) < n_clients:
        cluster_assignments.extend(rng.permutation(n_clusters).tolist())
    
    cluster_assignments = cluster_assignments[:n_clients]

    # Build proportion matrix: proportions[cluster_id][client_id]
    proportions = np.zeros((n_clusters, n_clients))
    
    for cluster_id in range(n_clusters):
        # Sample from Dirichlet for this cluster's distribution across clients
        cluster_proportions = rng.dirichlet(alpha=np.ones(n_clients) * feature_alpha)
        
        # Find all clients that should be dominated by this cluster
        dominant_clients = [c for c in range(n_clients) if cluster_assignments[c] == cluster_id]
        
        if len(dominant_clients) > 0:
            # Get the top-k highest probabilities
            top_k_indices = np.argsort(cluster_proportions)[-len(dominant_clients):]
            
            # Swap these top probabilities to the dominant client positions
            for i, client_id in enumerate(dominant_clients):
                swap_idx = top_k_indices[i]
                cluster_proportions[client_id], cluster_proportions[swap_idx] = \
                    cluster_proportions[swap_idx], cluster_proportions[client_id]
        
        proportions[cluster_id] = cluster_proportions

    # Assign samples to clients based on cluster membership
    client_sample_indices = defaultdict(list)
    
    for cluster_id in range(n_clusters):
        samples_in_cluster = np.where(cluster_ids == cluster_id)[0]
        if len(samples_in_cluster) == 0:
            continue
        
        client_assignments = rng.choice(
            n_clients, 
            size=len(samples_in_cluster), 
            p=proportions[cluster_id]
        )
        for sample_idx, client_id in zip(samples_in_cluster, client_assignments):
            client_sample_indices[client_id].append(sample_idx)

    # Construct client datasets
    client_data = {}
    for client_id in range(n_clients):
        indices = np.array(client_sample_indices[client_id])
        if len(indices) > 0:
            rng.shuffle(indices)
        client_data[client_id] = (X_np[indices], y[indices])

    # Compute average pairwise JSD
    distances = compute_pairwise_distances(client_data)

    return client_data, distances


def federated_split_hist_dirichlet(
    X, y,
    n_clients=5,
    feature_alpha=0.5,
    n_bins=20,
    feature_idx='mean',
    random_state=42
):
    """
    Split dataset using Hist-Dirichlet method for feature-based attribute skew.
    
    Steps:
    1. Select a feature (or compute mean of all features)
    2. Bin the feature into quantiles
    3. Apply Dirichlet distribution to assign samples from each bin to clients
    
    Args:
        X: Feature matrix (numpy array or pandas DataFrame)
        y: Labels (numpy array or pandas Series)
        n_clients: Number of federated clients
        feature_alpha: Dirichlet concentration parameter (lower = more skew)
        n_bins: Number of quantile bins to create (default: 20 for ventiles)
        feature_idx: Which feature to use for binning
                     - 'mean': average of all features (default)
                     - int: specific feature index
        random_state: Random seed
    
    Returns:
        dict: {client_id: (X_client, y_client)}
    """
    rng = np.random.default_rng(random_state)
    
    X_np = X.values if isinstance(X, pd.DataFrame) else np.array(X)
    y_np = y.values if isinstance(y, pd.Series) else np.array(y)
    
    n_samples = len(X_np)
    
    if feature_idx == 'mean':
        feature_selected = np.mean(X_np.reshape(n_samples, -1), axis=1)
    else:
        feature_selected = X_np.reshape(n_samples, -1)[:, feature_idx]
    
    bin_labels = pd.qcut(
        feature_selected, 
        q=n_bins, 
        labels=False, 
        duplicates='drop'
    )
    
    n_actual_bins = len(np.unique(bin_labels))
    
    proportions = np.zeros((n_actual_bins, n_clients))
    
    for bin_id in range(n_actual_bins):
        proportions[bin_id] = rng.dirichlet(alpha=np.ones(n_clients) * feature_alpha)
    
    client_sample_indices = defaultdict(list)
    
    for bin_id in range(n_actual_bins):
        samples_in_bin = np.where(bin_labels == bin_id)[0]
        
        if len(samples_in_bin) == 0:
            continue
        
        client_assignments = rng.choice(
            n_clients,
            size=len(samples_in_bin),
            p=proportions[bin_id]
        )
        
        for sample_idx, client_id in zip(samples_in_bin, client_assignments):
            client_sample_indices[client_id].append(sample_idx)
    
    client_data = {}
    for client_id in range(n_clients):
        indices = np.array(client_sample_indices[client_id])
        if len(indices) > 0:
            rng.shuffle(indices)
        client_data[client_id] = (X_np[indices], y_np[indices])
        
    distances = compute_pairwise_distances(client_data)
    
    return client_data, distances

def federated_split_xgboost(
    X, y, X_test,y_test,
    n_clients=5,
    n_clusters=5,
    feature_alpha=0.5,
    random_state=42
):
    """
    Split dataset where clients are dominated by different clusters when possible.
    If n_clients > n_clusters, clusters are reused in a round-robin fashion.
    Ensures clusters are roughly equal in size.

    Args:
        X: Feature matrix
        y: Labels
        n_clients: Number of federated clients
        n_clusters: Number of clusters (can be < n_clients)
        feature_alpha: Dirichlet alpha controlling skew intensity
        random_state: Random seed

    Returns:
        tuple: (client_data dict, avg_jsd)
            client_data: {client_id: (X_client, y_client)}
            avg_jsd: Average pairwise JSD between clients
    """
    rng = np.random.default_rng(random_state)
    X_np = X.values if isinstance(X, pd.DataFrame) else X

    cluster_ids, anomaly_scores_test = partition_by_xgboost_score(X,X_test,y_test, n_clusters)

    cluster_assignments = rng.permutation(n_clusters).tolist()
    
    while len(cluster_assignments) < n_clients:
        cluster_assignments.extend(rng.permutation(n_clusters).tolist())
    
    cluster_assignments = cluster_assignments[:n_clients]

    proportions = np.zeros((n_clusters, n_clients))
    
    for cluster_id in range(n_clusters):
        cluster_proportions = rng.dirichlet(alpha=np.ones(n_clients) * feature_alpha)
        
        dominant_clients = [c for c in range(n_clients) if cluster_assignments[c] == cluster_id]
        
        if len(dominant_clients) > 0:
            top_k_indices = np.argsort(cluster_proportions)[-len(dominant_clients):]
            
            for i, client_id in enumerate(dominant_clients):
                swap_idx = top_k_indices[i]
                cluster_proportions[client_id], cluster_proportions[swap_idx] = \
                    cluster_proportions[swap_idx], cluster_proportions[client_id]
        
        proportions[cluster_id] = cluster_proportions

    client_sample_indices = defaultdict(list)
    
    for cluster_id in range(n_clusters):
        samples_in_cluster = np.where(cluster_ids == cluster_id)[0]
        if len(samples_in_cluster) == 0:
            continue
        
        client_assignments = rng.choice(
            n_clients, 
            size=len(samples_in_cluster), 
            p=proportions[cluster_id]
        )
        for sample_idx, client_id in zip(samples_in_cluster, client_assignments):
            client_sample_indices[client_id].append(sample_idx)

    client_data = {}
    for client_id in range(n_clients):
        indices = np.array(client_sample_indices[client_id])
        if len(indices) > 0:
            rng.shuffle(indices)
        client_data[client_id] = (X_np[indices], y[indices])

    distances = compute_pairwise_distances(client_data)

    return client_data, distances, anomaly_scores_test

def federated_split_anomalies_label_skew(
    X_anomalies,
    y_anomalies=None,
    n_clients=5,
    alpha=0.5,
    min_anomalies_per_client=1,
    random_state=42
):
    """
    Distribute anomaly data points across clients using Dirichlet distribution for label skew.
    Ensures each client gets at least min_anomalies_per_client anomalies.
    
    Args:
        X_anomalies: Feature matrix of anomaly samples only (numpy array)
        y_anomalies: Labels of anomaly samples only (optional, numpy array)
        n_clients: Number of federated clients
        alpha: Dirichlet alpha parameter (lower = more skew)
            - alpha < 1: High skew (some clients get many, others few)
            - alpha = 1: Moderate skew
            - alpha > 1: More uniform distribution
        min_anomalies_per_client: Minimum number of anomalies each client must receive
        random_state: Random seed
    
    Returns:
        tuple: (client_anomalies_dict, divergence_metrics_dict)
            - client_anomalies_dict: {client_id: (X_client, y_client)} or {client_id: X_client} if y is None
            - divergence_metrics_dict: {"jsd": float, "hd": float, "mmd": float}
    """
    rng = np.random.default_rng(random_state)
    
    # Convert to numpy arrays if needed
    X_np = np.array(X_anomalies) if not isinstance(X_anomalies, np.ndarray) else X_anomalies
    y_np = np.array(y_anomalies) if y_anomalies is not None and not isinstance(y_anomalies, np.ndarray) else y_anomalies
    
    n_anomalies = len(X_np)
    
    # Check minimum requirements
    min_required = n_clients * min_anomalies_per_client
    if n_anomalies < min_required:
        raise ValueError(
            f"Not enough anomalies! Need at least {min_required} anomalies "
            f"({min_anomalies_per_client} per client × {n_clients} clients), "
            f"but only have {n_anomalies}."
        )
    
    # Generate proportions using Dirichlet distribution
    proportions = rng.dirichlet(alpha=np.ones(n_clients) * alpha)
    
    # Calculate counts for each client
    counts = (proportions * n_anomalies).astype(int)
    
    # Ensure minimum anomalies per client
    for i in range(n_clients):
        if counts[i] < min_anomalies_per_client:
            counts[i] = min_anomalies_per_client
    
    # Adjust for rounding differences
    diff = n_anomalies - counts.sum()
    if diff > 0:
        top_clients = np.argsort(proportions)[-diff:]
        for client_id in top_clients:
            counts[client_id] += 1
    elif diff < 0:
        while diff < 0:
            eligible = counts > min_anomalies_per_client
            if not eligible.any():
                break
            client_id = np.where(eligible)[0][np.argmax(counts[eligible])]
            counts[client_id] -= 1
            diff += 1
    
    # Create shuffled indices for the anomaly data
    shuffled_indices = rng.permutation(n_anomalies)
    
    # Build client data with actual anomaly points
    client_anomalies = {}
    start_idx = 0
    for client_id in range(n_clients):
        end_idx = start_idx + counts[client_id]
        indices = shuffled_indices[start_idx:end_idx]
        
        # Extract actual anomaly data points for this client
        X_client = X_np[indices]
        if y_np is not None:
            y_client = y_np[indices]
            client_anomalies[client_id] = (X_client, y_client)
        else:
            client_anomalies[client_id] = X_client
        
        start_idx = end_idx
    
    # Calculate divergence metrics
    jsd_vals = []
    hd_vals = []
    
    for i in range(n_clients):
        for j in range(i + 1, n_clients):
            p_i = np.array([counts[i]]) / (counts[i] + counts[j])
            p_j = np.array([counts[j]]) / (counts[i] + counts[j])
            
            m = 0.5 * (p_i + p_j)
            jsd = 0.5 * np.sum(p_i * np.log(p_i / m + 1e-10)) + \
                  0.5 * np.sum(p_j * np.log(p_j / m + 1e-10))
            jsd_vals.append(jsd)
            
            # Hellinger Distance
            hd = np.sqrt(0.5 * np.sum((np.sqrt(p_i) - np.sqrt(p_j)) ** 2))
            hd_vals.append(hd)
    
    divergence_metrics = {
        "jsd": float(np.mean(jsd_vals)),
        "hd": float(np.mean(hd_vals)),
        "mmd": 0.0,
    }
    
    return client_anomalies, divergence_metrics