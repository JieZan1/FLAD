from typing import Any, Dict, List, Optional, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn import metrics as skm
import pandas as pd
import os
import numpy as np
import sklearn.metrics as skm



def low_density_anomalies(test_log_probs, num_anomalies):
    """Helper function for the F1-score, selects the num_anomalies lowest values of test_log_prob"""
    if num_anomalies == 0:
        return np.zeros(len(test_log_probs))
    anomaly_indices = np.argpartition(test_log_probs, num_anomalies-1)[:num_anomalies]
    preds = np.zeros(len(test_log_probs))
    preds[anomaly_indices] = 1
    return preds

class Scaffold:
    """Implementation of Scaffold for Federated Learning
    https://arxiv.org/abs/1910.06378
    """

    def __init__(
        self,
        dataset: str = '10_cover',
        n_clients: int = 5,
        n_rounds: int = 100,
        non_iid: int = 1,
        seed: int = 42,
        epochs: int = 500,
        batch_size: int = 128,
        lr: float = 5e-4,
        weight_decay: float = 5e-5,
        device: int = 0,
        root_model = None,
        model_name="none",
        client_epochs = 5,
        alpha=0.3,
        X_test=None,
        Y_test=None,
        influence=False,
        log=True,
        dataset_name="Unspecified",
        mu=None,
        moon_mu=None,
        moon_temperature=None
    ):
        self.dataset = dataset_name
        self.n_clients = n_clients
        self.n_rounds = n_rounds
        self.non_iid = non_iid
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay  # CHANGED: Now stored
        self.root_model = root_model
        self.model_name = model_name
        self.client_epochs = client_epochs
        self.alpha = alpha
        
        self.X_test = X_test
        self.Y_test = Y_test
        
        self.influence = influence
        
        self.device = torch.device(
            f"cuda:{device}" if torch.cuda.is_available() and device >= 0 else "cpu"
        )

        self.train_datasets = dataset
        self.c_global = None  
        self.c_clients = None  

    # CHANGED: NEW METHOD
    def _initialize_control_variates(self):
        """Initialize control variates for server and all clients"""
        state_dict = self.root_model.net.state_dict()
        self.c_global = {key: torch.zeros_like(param) for key, param in state_dict.items()}
        self.c_clients = [
            {key: torch.zeros_like(param) for key, param in state_dict.items()}
            for _ in range(self.n_clients)
        ]

    # CHANGED: MODIFIED METHOD - Now returns control variate delta
    def _train_client(self, root_model, data, client_idx, client_epochs=5):
        """Train client with Scaffold control variates"""
        model = copy.deepcopy(root_model)
        initial_weights = {
            key: param.clone().detach() 
            for key, param in model.net.state_dict().items()
        }
        
        c_i = self.c_clients[client_idx]
        c_global = self.c_global
        
        _, loss = model.fit_scaffold(
            data['X_train'], 
            data['y_train'],
            training_epochs=client_epochs, 
            batch_size=128,
            c_local=c_i,      
            c_global=c_global  
        )
        
        final_weights = model.net.state_dict()
        
        c_i_new = {}
        c_delta = {}
        
        K = client_epochs
        eta = self.lr
        
        for key in initial_weights.keys():
            x = initial_weights[key]
            y = final_weights[key]
            
            # c_i^+ = c - (y - x)/(K*η)
            c_i_new[key] = c_global[key] - (y - x) / (K * eta)
            c_delta[key] = c_i_new[key] - c_i[key]
        
        return model, loss, c_delta
        
    def train(self):
        """Train all clients and aggregate their models using Scaffold"""
        
        self.root_model.fed_root_prepare(self.train_datasets[0][0],self.train_datasets[0][1])
        
        self._initialize_control_variates()

        for round in range(self.n_rounds):
            print(f"\n{'='*50}")
            print(f"Round: {round + 1}/{self.n_rounds}")
            print(f"{'='*50}")
            
            clients_models = []
            losses = []
            c_deltas = []  
            
            np.random.seed(None)       
            m = max(int(0.3 * self.n_clients), 1)
            idx_clients = np.random.choice(range(self.n_clients), m, replace=False)
            np.random.seed(self.seed)
            
            for client_idx in idx_clients:
                dataset_tuple = self.train_datasets[client_idx]
                
                X_train = dataset_tuple[0]
                y_train = dataset_tuple[1]
                
                print(f"Client {client_idx}: Train size={len(X_train)}")
                
                data = {
                    "X_train": X_train,
                    "y_train": y_train,
                }
                
                client_model, client_loss, c_delta = self._train_client(
                    root_model=self.root_model,
                    data=data,
                    client_idx=client_idx,  
                    client_epochs=self.client_epochs
                )
                
                if client_model.net is not None:
                    clients_models.append(client_model.net.state_dict())
                losses.append(client_loss)
                c_deltas.append((client_idx, c_delta))  
        
            updated_weights = self.average_weights(clients_models, idx_clients)
            avg_loss = self.average_losses(losses, idx_clients)
            
            for client_idx, c_delta in c_deltas:
                for key in self.c_clients[client_idx].keys():
                    self.c_clients[client_idx][key] = self.c_clients[client_idx][key] + c_delta[key]
            
            for key in self.c_global.keys():
                c_delta_sum = sum(c_delta[key] for _, c_delta in c_deltas)
                self.c_global[key] = self.c_global[key] + c_delta_sum / self.n_clients
            
            self.root_model.net.load_state_dict(updated_weights)
        
            results = self.test(self.X_test, self.Y_test)
            
            file_path = (
                f"./result/run_log_scaffold/{self.model_name}_{self.n_clients}_{self.alpha}_{self.dataset}.csv"
            )
            if not os.path.exists("./result/run_log_scaffold"):
                os.makedirs("./result/run_log_scaffold")
            
            new_row = pd.DataFrame({
                'aucpr': results['auc_pr'],
                'aucroc': results['auc_roc'],
                'f1': results['f1_score'],
                "loss": avg_loss
            }, index=[round])
            
            if os.path.exists(file_path):
                new_row.to_csv(file_path, mode='a', header=False, index=False)
            else:
                new_row.to_csv(file_path, mode='w', header=True, index=False)
            
        return self.root_model, avg_loss
    
    def test(self, X_test, y_test):
        """Test the aggregated server model on the global test set.

        Returns:
            Dict[str, float]: test metrics
        """
        
        if self.root_model.net is None:
            print("Warning: Model has not been trained yet")
            return {"f1_score": 0.0, "auc_roc": 0.0, "auc_pr": 0.0}
        
        print("\nEvaluating aggregated model on global test set...")
        score = self.root_model.predict_score(X_test)
        
        indices = np.arange(len(y_test))
        num_anomalies = len(indices[y_test == 1])
        
        if num_anomalies > 0:
            p = low_density_anomalies(-score, num_anomalies)
            f1_score = skm.f1_score(y_test, p)
            aucroc = skm.roc_auc_score(y_test, score)
            auc_pr = skm.average_precision_score(y_test, score)
        else:
            print("Warning: Test set has no anomalies")
            f1_score = 0.0
            aucroc = 0.0
            auc_pr = 0.0
        
        metrics = {
            "f1_score": f1_score,
            "auc_roc": aucroc,
            "auc_pr": auc_pr
        }
        
        print(f"Global Test Results:")
        print(f"  F1: {f1_score:.4f}")
        print(f"  AUC-ROC: {aucroc:.4f}")
        print(f"  AUC-PR: {auc_pr:.4f}")
        
        return metrics
    
    def average_weights(self, state_dicts, idx_clients):
        """
        Average model weights from selected clients (standard aggregation for Scaffold)
        
        Args:
            state_dicts: List of state dictionaries from clients
            idx_clients: Indices of selected clients
        
        Returns:
            avg_state_dict: Aggregated state dictionary
        """
        
        data_sizes = [len(self.train_datasets[client_idx][0]) for client_idx in idx_clients]
        
        total_size = sum(data_sizes)
        
        if total_size == 0:
            raise ValueError("Total data size cannot be zero")
        
        weights = [size / total_size for size in data_sizes]
        
        avg_state_dict = {}
        for key in state_dicts[0].keys():
            avg_state_dict[key] = sum(w * sd[key] for w, sd in zip(weights, state_dicts))
        
        return avg_state_dict
    
    def average_losses(self, client_losses, idx_clients):
        """
        Average losses from selected clients weighted by their dataset sizes.
        
        Args:
            client_losses: List of loss values from clients
            idx_clients: Indices of selected clients
        
        Returns:
            avg_loss: Weighted average loss across clients
        """
        
        # Get data sizes only from selected clients
        data_sizes = [len(self.train_datasets[client_idx][0]) for client_idx in idx_clients]
        
        # Calculate total data size for normalization
        total_size = sum(data_sizes)
        
        if total_size == 0:
            raise ValueError("Total data size cannot be zero")
        
        # Calculate normalized weights
        weights = [size / total_size for size in data_sizes]
        
        # Weighted average of losses
        avg_loss = sum(w * loss for w, loss in zip(weights, client_losses))
        
        return avg_loss