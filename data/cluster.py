import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from collections import defaultdict
from scipy.spatial.distance import jensenshannon
from itertools import combinations

from k_means_constrained import KMeansConstrained

def kMean_rebalance(X, n_clusters, random_state=42):
    """
    Cluster data and rebalance clusters to be roughly equal in size.
    
    Args:
        X: Feature matrix (numpy array or pandas DataFrame)
        n_clusters: Number of clusters
        random_state: Random seed
        
    Returns:
        tuple: (cluster_ids, kmeans)
            cluster_ids: Array of cluster assignments for each sample
            kmeans: Fitted KMeans model
    """
    X_np = X.values if isinstance(X, pd.DataFrame) else X
    n_samples = len(X_np)
    
    # Cluster samples in the full feature space
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init='auto')
    cluster_ids = kmeans.fit_predict(X_np)

    # Rebalance clusters to be roughly equal size
    target_cluster_size = n_samples // n_clusters
    remainder = n_samples % n_clusters
    
    # Get current cluster assignments
    cluster_indices = [np.where(cluster_ids == i)[0] for i in range(n_clusters)]
    
    # Rebalance by reassigning samples from large clusters to small ones
    rebalanced_cluster_ids = cluster_ids.copy()
    
    for iteration in range(10):  # Multiple passes to converge
        cluster_sizes = [len(cluster_indices[i]) for i in range(n_clusters)]
        
        # Find clusters that are too large or too small
        for cluster_id in range(n_clusters):
            current_size = cluster_sizes[cluster_id]
            max_size = target_cluster_size + (1 if cluster_id < remainder else 0)
            
            if current_size > max_size:
                # This cluster is too large, reassign some samples
                excess = current_size - max_size
                samples_in_cluster = np.where(rebalanced_cluster_ids == cluster_id)[0]
                
                # Find the furthest samples from this cluster center
                distances = np.linalg.norm(
                    X_np[samples_in_cluster] - kmeans.cluster_centers_[cluster_id], 
                    axis=1
                )
                furthest_indices = samples_in_cluster[np.argsort(distances)[-excess:]]
                
                # Reassign to nearest undersized cluster
                for sample_idx in furthest_indices:
                    sample_point = X_np[sample_idx:sample_idx+1]
                    distances_to_centers = np.linalg.norm(
                        kmeans.cluster_centers_ - sample_point, 
                        axis=1
                    )
                    
                    # Find undersized clusters
                    for nearest_cluster in np.argsort(distances_to_centers):
                        nearest_size = np.sum(rebalanced_cluster_ids == nearest_cluster)
                        nearest_max = target_cluster_size + (1 if nearest_cluster < remainder else 0)
                        
                        if nearest_size < nearest_max:
                            rebalanced_cluster_ids[sample_idx] = nearest_cluster
                            break
        
        # Update cluster indices
        cluster_indices = [np.where(rebalanced_cluster_ids == i)[0] for i in range(n_clusters)]
    
    return rebalanced_cluster_ids, kmeans

def kMean_constrained(X, n_clusters, random_state=42):
    """
    Cluster data and rebalance clusters to be roughly equal in size
    using KMeansConstrained (exact capacity or balanced clusters).
    
    Args:
        X: Feature matrix (numpy array or pandas DataFrame)
        n_clusters: Number of clusters
        random_state: Random seed
        
    Returns:
        tuple: (cluster_ids, kmeans)
            cluster_ids: Array of cluster assignments for each sample
            kmeans: Fitted KMeansConstrained model
    """
    # Convert input
    X_np = X.values if isinstance(X, pd.DataFrame) else X
    n_samples = len(X_np)

    # Compute equal-size target for balanced clusters
    base_size = n_samples // n_clusters
    remainder = n_samples % n_clusters
    
    # Size constraints per cluster
    # Some clusters will need (base_size + 1) to fit all samples
    size_min = base_size
    size_max = base_size + 1  # Allow one extra to handle remainder

    # Fit balanced K-Means
    kmeans = KMeansConstrained(
        n_clusters=n_clusters,
        size_min=size_min,
        size_max=size_max,
        random_state=random_state
    )

    cluster_ids = kmeans.fit_predict(X_np)

    return cluster_ids, kmeans

def partition_by_influence(X_train, avg_influence, n_clusters=3):
    """
    Partition training data into n_clusters balanced groups based on influence scores
    using percentiles.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training data of shape [N_train, D]
    avg_influence : np.ndarray
        Average influence scores of shape [N_train]
    n_clusters : int, default=3
        Number of disjoint partitions to create
    
    Returns:
    --------
    partitioned_data : np.ndarray
        Array of shape [n_clusters] containing the partitioned datasets.
        Each element is an array of shape [N_i, D] where N_i is the number 
        of samples in that partition.
    partitioned_influence : np.ndarray
        Array of shape [n_clusters] containing the influence scores for each partition.
        Each element is an array of shape [N_i] with influence scores.
    cluster_ids : np.ndarray
        Array of shape [N_train] containing cluster assignment for each sample (0 to n_clusters-1)
    partition_info : dict
        Dictionary with statistics for each partition
    """
    
    # Use percentiles to create balanced partitions
    percentiles = np.linspace(0, 100, n_clusters + 1)
    thresholds = np.percentile(avg_influence, percentiles)
    
    # Initialize cluster_ids array
    cluster_ids = np.zeros(len(X_train), dtype=int)
    partition_info = {}
    
    for i in range(n_clusters):
        if i == n_clusters - 1:
            # Last partition includes the upper bound
            mask = (avg_influence >= thresholds[i]) & (avg_influence <= thresholds[i + 1])
        else:
            mask = (avg_influence >= thresholds[i]) & (avg_influence < thresholds[i + 1])
        
        # Assign cluster IDs
        cluster_ids[mask] = i

    
    return cluster_ids, partition_info

def partition_by_anomaly_distance(X, X_test, y_test, n_clusters, dataset_name="33_skin", 
                                 cache_dir='./partition_cache', random_state=42):
    """
    Partition data into n_clusters disjoint parts based on distance to nearest anomaly.
    Creates balanced partitions by sorting points by their distance to anomalies
    and splitting into equal-sized groups (closest 10%, next 10%, etc.).
    
    Caches the training data X and anomaly distances for reuse.
    
    Args:
        X: Feature matrix for partitioning (numpy array or pandas DataFrame)
        X_test: Test features to identify anomalies (numpy array or pandas DataFrame)
        y_test: Labels for test set (1 for anomaly, 0 for normal)
        n_clusters: Number of partitions
        dataset_name: Optional name for caching results. If provided and cache exists,
                     will load X and distances from cache instead of recomputing.
        cache_dir: Directory to store cached partition results
        random_state: Random seed (for consistency, though partitioning is deterministic)
        
    Returns:
        tuple: (cluster_ids, min_distances)
            cluster_ids: Array of partition assignments for each sample in X
            min_distances: Minimum distance from each point in X to nearest anomaly
    """
    from sklearn.neighbors import NearestNeighbors
    import numpy as np
    import pandas as pd
    import os
    import pickle
    from pathlib import Path
    
    # Check cache if dataset_name is provided
    if dataset_name is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        
        cache_file = cache_path / f"{dataset_name}_data.pkl"
        
        if cache_file.exists():
            print(f"Loading cached data for '{dataset_name}' from {cache_file}")
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)
            
            X_np = cached_data['X']
            min_distances = cached_data['min_distances']
            n_samples = len(X_np)
            print(f"Cache hit! Loaded X ({n_samples} samples) and distances from cache.")
        else:
            print(f"No cache found for '{dataset_name}'. Computing from scratch...")
            # Convert inputs
            X_np = X.values if isinstance(X, pd.DataFrame) else X
            X_test_np = X_test.values if isinstance(X_test, pd.DataFrame) else X_test
            y_test_np = y_test.values if isinstance(y_test, pd.Series) else y_test
            
            n_samples = len(X_np)
            
            # Extract anomaly points
            anomaly_mask = (y_test_np == 1)
            X_anomalies = X_test_np[anomaly_mask]
            
            if len(X_anomalies) == 0:
                raise ValueError("No anomalies found in y_test. Cannot partition by anomaly distance.")
            
            print(f"Computing distances for {n_samples} samples based on {len(X_anomalies)} anomalies...")
            
            # Compute minimum distance from each point in X to nearest anomaly
            if len(X_anomalies) > 100 or n_samples > 10000:
                nn = NearestNeighbors(n_neighbors=1, algorithm='ball_tree', n_jobs=-1)
            else:
                nn = NearestNeighbors(n_neighbors=1, n_jobs=-1)
            
            nn.fit(X_anomalies)
            distances, indices = nn.kneighbors(X_np)
            min_distances = distances[:, 0]
            
            # Cache X and min_distances
            cache_data = {
                'X': X_np,
                'min_distances': min_distances
            }
            
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            print(f"Cached X and distances to {cache_file}")
    else:
        # No caching - compute directly
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        X_test_np = X_test.values if isinstance(X_test, pd.DataFrame) else X_test
        y_test_np = y_test.values if isinstance(y_test, pd.Series) else y_test
        
        n_samples = len(X_np)
        
        # Extract anomaly points
        anomaly_mask = (y_test_np == 1)
        X_anomalies = X_test_np[anomaly_mask]
        
        if len(X_anomalies) == 0:
            raise ValueError("No anomalies found in y_test. Cannot partition by anomaly distance.")
        
        print(f"Computing distances for {n_samples} samples based on {len(X_anomalies)} anomalies...")
        
        # Compute minimum distance from each point in X to nearest anomaly
        if len(X_anomalies) > 100 or n_samples > 10000:
            nn = NearestNeighbors(n_neighbors=1, algorithm='ball_tree', n_jobs=-1)
        else:
            nn = NearestNeighbors(n_neighbors=1, n_jobs=-1)
        
        nn.fit(X_anomalies)
        distances, indices = nn.kneighbors(X_np)
        min_distances = distances[:, 0]
    
    # Now partition based on the distances (always computed fresh based on n_clusters)
    sorted_indices = np.argsort(min_distances)
    
    # Partition into n_clusters equal-sized groups
    cluster_ids = np.zeros(n_samples, dtype=int)
    
    base_size = n_samples // n_clusters
    remainder = n_samples % n_clusters
    
    start_idx = 0
    for cluster in range(n_clusters):
        cluster_size = base_size + (1 if cluster < remainder else 0)
        end_idx = start_idx + cluster_size
        
        cluster_ids[sorted_indices[start_idx:end_idx]] = cluster
        
        start_idx = end_idx
    
    # Print partition statistics
    print(f"\nPartitioning {n_samples} points into {n_clusters} groups based on anomaly proximity\n")
    
    return cluster_ids, min_distances


def partition_by_xgboost_score(
    X, X_test, y_test, 
    n_clusters, 
    random_state=42, 
    xgb_params=None
):
    """
    Partition data into n_clusters disjoint parts based on XGBoost anomaly scores.
    Trains XGBoost on the test set, infers anomaly probabilities on training set,
    then creates balanced partitions by sorting points by anomaly probability.

    Returns:
        tuple: (cluster_ids, anomaly_scores_train, anomaly_scores_test, xgb_model)
    """
    import xgboost as xgb
    import numpy as np
    import pandas as pd
    
    # Convert inputs
    X_np = X.values if isinstance(X, pd.DataFrame) else X
    X_test_np = X_test.values if isinstance(X_test, pd.DataFrame) else X_test
    y_test_np = y_test.values if isinstance(y_test, pd.Series) else y_test
    
    n_samples = len(X_np)
    
    # Check anomaly availability
    n_anomalies = np.sum(y_test_np == 1)
    n_normal = np.sum(y_test_np == 0)
    
    if n_anomalies == 0:
        raise ValueError("No anomalies found in y_test. Cannot train XGBoost.")
    
    print(f"Training XGBoost on test set: {n_normal} normal, {n_anomalies} anomalies")
    
    # Default parameters
    if xgb_params is None:
        scale_pos_weight = n_normal / n_anomalies
        xgb_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': 5,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'scale_pos_weight': scale_pos_weight,
            'random_state': random_state,
            'n_jobs': -1
        }
    
    # Train model
    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(X_test_np, y_test_np)
    
    print(f"XGBoost trained. Inferring anomaly scores on {n_samples} training samples...")
    
    # Scores on training partition data
    anomaly_scores_train = xgb_model.predict_proba(X_np)[:, 1]
    
    # NEW: Scores on test set
    anomaly_scores_test = xgb_model.predict_proba(X_test_np)[:, 1]
    
    # Sort for partitioning
    sorted_indices = np.argsort(-anomaly_scores_train)
    
    cluster_ids = np.zeros(n_samples, dtype=int)
    
    base_size = n_samples // n_clusters
    remainder = n_samples % n_clusters
    
    start_idx = 0
    for cluster in range(n_clusters):
        cluster_size = base_size + (1 if cluster < remainder else 0)
        end_idx = start_idx + cluster_size
        
        cluster_ids[sorted_indices[start_idx:end_idx]] = cluster
        
        start_idx = end_idx
    
    # Print info
    print(f"\nPartitioning {n_samples} points into {n_clusters} groups based on XGBoost anomaly scores")
    print(f"Cluster 0 = highest anomaly scores, Cluster {n_clusters-1} = lowest anomaly scores\n")
    
    for cluster in range(n_clusters):
        cluster_mask = (cluster_ids == cluster)
        cluster_scores = anomaly_scores_train[cluster_mask]
        print(f"Cluster {cluster}: {np.sum(cluster_mask)} samples, "
              f"score range [{cluster_scores.min():.4f}, {cluster_scores.max():.4f}], "
              f"mean={cluster_scores.mean():.4f}")
    
    return cluster_ids,anomaly_scores_test
