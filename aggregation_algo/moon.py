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

class MOON:
    """Implementation of MOON (Model-Contrastive Federated Learning)
    Paper: Model-Contrastive Federated Learning (CVPR 2021)
    https://arxiv.org/abs/2103.16257
    
    MOON improves FedAvg by adding contrastive learning between:
    - Current local model
    - Previous local model
    - Global model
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
        device: int = 0,
        root_model = None,
        model_name="none",
        client_epochs = 5,
        alpha=0.3,
        X_test=None,
        Y_test=None,
        influence=False,
        dataset_name="Unspecified",
        log=True,
        feature=None,
        mu=None,
        moon_mu=1.0,  
        moon_temperature=0.5,  
    ):
        self.dataset = dataset_name
        self.n_clients = n_clients
        self.n_rounds = n_rounds
        self.non_iid = non_iid
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.root_model = root_model
        self.model_name = model_name
        self.client_epochs = client_epochs
        self.alpha = alpha
        
        self.X_test = X_test
        self.Y_test = Y_test
        
        self.influence = influence
        self.log = log
        self.feature = feature
        
        self.moon_mu = moon_mu  
        self.moon_temperature = moon_temperature  
        self.device = torch.device(
            f"cuda:{device}" if torch.cuda.is_available() and device >= 0 else "cpu"
        )

        self.train_datasets = dataset
        
        self.previous_local_nets = {}

        if self.root_model == None:
            raise Exception

    def _train_client(self, root_model, data, client_idx, client_epochs=5):
        """
        Train a client with MOON contrastive learning.
        
        Args:
            root_model: Global model
            data: Client's training data
            client_idx: Index of the client
            client_epochs: Number of local training epochs
            
        Returns:
            model: Trained local model
            loss: Training loss
        """
        model = copy.deepcopy(root_model)
        
        X_train = data['X_train']
        y_train = data['y_train']
        
        prev_net = self.previous_local_nets.get(client_idx, None)
        
        _, loss = model.fit_moon(
            X_train,
            y=y_train,
            training_epochs=client_epochs,
            batch_size=self.batch_size,
            moon_mu=self.moon_mu,
            moon_temperature=self.moon_temperature,
            global_net=root_model.net,  
            prev_net=prev_net  
        )
        
        self.previous_local_nets[client_idx] = copy.deepcopy(model.net)
        
        return model, loss
        
    def train(self):
        """Train all clients and aggregate their models across multiple epochs."""
        
        self.root_model.fed_root_prepare(self.train_datasets[0][0],self.train_datasets[0][1])

        for round in range(self.n_rounds):
            print(f"\n{'='*50}")
            print(f"Round: {round + 1}/{self.n_rounds}")
            print(f"{'='*50}")
            
            clients_models = []
            losses = []
            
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
                
                client_model, client_loss = self._train_client(
                    root_model=self.root_model,
                    data=data,
                    client_idx=client_idx,
                    client_epochs=self.client_epochs
                )
                
                if client_model.net is not None:
                    clients_models.append(client_model.net.state_dict())
                losses.append(client_loss)
        
            updated_weights = self.average_weights(clients_models, idx_clients)
            avg_loss = self.average_losses(losses, idx_clients)
            self.root_model.net.load_state_dict(updated_weights)

            results = self.test(self.X_test, self.Y_test)
            
            file_path = (
                f"./result/run_log_moon/{self.model_name}_{self.n_clients}_{self.alpha}_{self.moon_mu}_{self.dataset}.csv"
            )
            
            if not os.path.exists("./result/run_log_moon"):
                os.makedirs("./result/run_log_moon")
            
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
    
    def average_weights(self, state_dicts, idx_clients, server_lr=1.0):
        """
        Average model weights from selected clients with optional server learning rate.
        
        Args:
            state_dicts: List of state dictionaries from clients
            idx_clients: Indices of selected clients
            server_lr: Server learning rate for controlling aggregation step size (default: 1.0)
                    - 1.0 = full update (standard FedAvg)
                    - < 1.0 = partial update (momentum-like behavior)
                    - > 1.0 = amplified update (use with caution)
        
        Returns:
            avg_state_dict: Aggregated state dictionary
        """
        
        data_sizes = [len(self.train_datasets[client_idx][0]) for client_idx in idx_clients]
        total_size = sum(data_sizes)
        if total_size == 0:
            raise ValueError("Total data size cannot be zero")
        
        weights = [size / total_size for size in data_sizes]
        
        current_state_dict = self.root_model.net.state_dict()
        
        avg_state_dict = {}
        for key in state_dicts[0].keys():
            client_avg = sum(w * sd[key] for w, sd in zip(weights, state_dicts))
            avg_state_dict[key] = current_state_dict[key] + server_lr * (client_avg - current_state_dict[key])
        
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
        data_sizes = [len(self.train_datasets[client_idx][0]) for client_idx in idx_clients]
        total_size = sum(data_sizes)
        
        if total_size == 0:
            raise ValueError("Total data size cannot be zero")
        weights = [size / total_size for size in data_sizes]
        avg_loss = sum(w * loss for w, loss in zip(weights, client_losses))
        
        return avg_loss