"""
Public API for the `data` package.

This file re-exports:
- DataGenerator from data_generator.py
- federated_split_clustered, federated_split_clustered_overlapping from data_processor.py
"""

from .data_generator import DataGenerator
from .data_processor import (
    federated_split_clustered,
    federated_split_hist_dirichlet,
    federated_split_xgboost,
    federated_split_anomalies_label_skew
)

__all__ = [
    "DataGenerator",
    "federated_split_clustered",
    "federated_split_hist_dirichlet",
    "federated_split_xgboost",
    "federated_split_anomalies_label_skew"
]
