
import torch.nn.functional as F
from torch import nn
import torch
import sklearn.metrics as skm
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader
import numpy as np
import scipy
import math
from sklearn.model_selection import KFold

import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.stats import iqr

from adbench.myutils import Utils
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch

from torch import Tensor
import random

utils = Utils()
ModuleType = Union[str, Callable[..., nn.Module]]

import numpy as np
from scipy.stats import kurtosis

from sklearn.neighbors import NearestNeighbors

import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.stats import kurtosis

def low_density_anomalies(test_log_probs, num_anomalies):
    """ Helper function for the F1-score, selects the num_anomalies lowest values of test_log_prob
    """
    anomaly_indices = np.argpartition(test_log_probs, num_anomalies-1)[:num_anomalies]
    preds = np.zeros(len(test_log_probs))
    # print(f"The net output: {anomaly_indices[:10]}")
    preds[anomaly_indices] = 1
    return preds

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

def reglu(x: Tensor) -> Tensor:
    """The ReGLU activation function from [1].
    References:
        [1] Noam Shazeer, "GLU Variants Improve Transformer", 2020
    """
    assert x.shape[-1] % 2 == 0
    a, b = x.chunk(2, dim=-1)
    return a * F.relu(b)


def geglu(x: Tensor) -> Tensor:
    """The GEGLU activation function from [1].
    References:
        [1] Noam Shazeer, "GLU Variants Improve Transformer", 2020
    """
    assert x.shape[-1] % 2 == 0
    a, b = x.chunk(2, dim=-1)
    return a * F.gelu(b)

class ReGLU(nn.Module):
    """The ReGLU activation function from [shazeer2020glu].

    Examples:
        .. testcode::

            module = ReGLU()
            x = torch.randn(3, 4)
            assert module(x).shape == (3, 2)

    References:
        * [shazeer2020glu] Noam Shazeer, "GLU Variants Improve Transformer", 2020
    """

    def forward(self, x: Tensor) -> Tensor:
        return reglu(x)


class GEGLU(nn.Module):
    """The GEGLU activation function from [shazeer2020glu].

    Examples:
        .. testcode::

            module = GEGLU()
            x = torch.randn(3, 4)
            assert module(x).shape == (3, 2)

    References:
        * [shazeer2020glu] Noam Shazeer, "GLU Variants Improve Transformer", 2020
    """

    def forward(self, x: Tensor) -> Tensor:
        return geglu(x)

def _make_nn_module(module_type: ModuleType, *args) -> nn.Module:
    return (
        (
            ReGLU()
            if module_type == 'ReGLU'
            else GEGLU()
            if module_type == 'GEGLU'
            else getattr(nn, module_type)(*args)
        )
        if isinstance(module_type, str)
        else module_type(*args)
    )

class FeedForward(nn.Module):
    """A simple feedforward neural network to replace ResNet.
    
    Architecture:
    Input -> Linear -> Norm -> Activation -> Dropout -> Linear -> ... -> Output
    """

    def __init__(
        self,
        *,
        d_in: int,
        d_emb: int,
        n_layers: int,
        d_hidden: int,
        dropout: float,
        normalization: ModuleType,
        activation: ModuleType,
        d_out: int,
    ) -> None:
        """
        Args:
            d_in: Input dimension
            d_emb: Embedding dimension (for time embedding compatibility)
            n_layers: Number of hidden layers
            d_hidden: Hidden layer dimension
            dropout: Dropout rate
            normalization: Normalization module type
            activation: Activation function type
            d_out: Output dimension
        """
        super().__init__()
        
        # Build the feedforward layers
        layers = []
        
        # First layer: input -> hidden
        layers.append(nn.Linear(d_in, d_hidden))
        if normalization is not None:
            layers.append(_make_nn_module(normalization, d_hidden))
        layers.append(_make_nn_module(activation))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        
        # Hidden layers
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(d_hidden, d_hidden))
            if normalization is not None:
                layers.append(_make_nn_module(normalization, d_hidden))
            layers.append(_make_nn_module(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        
        # Output layer
        layers.append(nn.Linear(d_hidden, d_out))
        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.network = nn.Sequential(*layers)
        self.apply(init_weights)
        
    

    @classmethod
    def make_baseline(
        cls: Type['FeedForward'],
        *,
        d_in: int,
        d_emb: int,
        n_layers: int,
        d_hidden: int,
        dropout: float,
        d_out: int,
    ) -> 'FeedForward':
        """Create a baseline feedforward network.
        
        Args:
            d_in: Input dimension
            d_emb: Embedding dimension
            n_layers: Number of hidden layers
            d_hidden: Hidden layer dimension
            dropout: Dropout rate
            d_out: Output dimension
        """
        return cls(
            d_in=d_in,
            d_emb=d_emb,
            n_layers=n_layers,
            d_hidden=d_hidden,
            dropout=dropout,
            normalization='BatchNorm1d',
            activation='SiLU',
            d_out=d_out,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x.float()
        return self.network(x)


class FeedForwardDiffusion(nn.Module):
    """Feedforward version of the diffusion net."""
    
    def __init__(self, d_in, num_classes, ff_params, sigma=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.sigma = sigma

        ff_params['d_in'] = d_in
        ff_params['d_out'] = d_in
        ff_params['d_emb'] = 128
        self.feedforward = FeedForward.make_baseline(**ff_params)
    
    def forward(self, x, y=None):
        return self.feedforward(x)

class ScoreMatching_dsm():
    def __init__(self, random_state=0, model_name = "ScoreMatching",  dataset="Not_specified", sigma=0.1,
                 epochs = 500, batch_size = 128, lr = 5e-4, weight_decay = 5e-5, n_splits=5, device = None,enable=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_splits = n_splits
        self.dataset = dataset
        if device is None:       
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.seed = random_state
        self.net = None     
        self.sigma = sigma
        self.base_sigma = sigma
        self.num_neighbors = 3
        self.annealed_sigma_list = [ self.sigma  for i in range(self.epochs)]
        self.enable = enable
    
    def loss_fn(self, score_model, x, current_sigma=0.1, num_noisy_samples=3):
        """
        Denoising Score Matching (DSM) loss with multiple noisy samples per input.

        Args:
            score_model: net predicting score vectors
            x: [batch_size, dim] clean data
            current_sigma: scalar (float/tensor) or vector of shape [dim]
            num_noisy_samples: how many noisy versions per x

        Returns:
            scalar DSM loss
        """
        batch_size, dim = x.shape

        # Make sure sigma is tensor
        if not torch.is_tensor(current_sigma):
            current_sigma = torch.tensor(current_sigma, dtype=x.dtype, device=x.device)
        else:
            current_sigma = current_sigma.to(x.device, dtype=x.dtype)

        # Reshape sigma for broadcasting
        if current_sigma.ndim == 0:        # scalar
            sigma = current_sigma.view(1, 1)
        elif current_sigma.ndim == 1:      # vector of length dim
            assert current_sigma.shape[0] == dim, \
                f"current_sigma length {current_sigma.shape[0]} != feature dim {dim}"
            sigma = current_sigma.view(1, dim)
        else:
            raise ValueError("current_sigma must be scalar or 1-D vector")

        sigma2 = sigma * sigma

        # Repeat each sample num_noisy_samples times
        x_expanded = x.unsqueeze(1).repeat(1, num_noisy_samples, 1).reshape(-1, dim)

        # Noise for each sample
        noise = torch.randn_like(x_expanded) * sigma  # broadcast over features
        x_tilde = x_expanded + noise

        # net predicts score at perturbed points
        score_pred = score_model(x_tilde)  # [batch_size * num_noisy_samples, dim]

        # Target: - (x_tilde - x) / sigma^2
        x_repeated = x.unsqueeze(1).repeat(1, num_noisy_samples, 1).reshape(-1, dim)
        target = - (x_tilde - x_repeated) /sigma#/ sigma2

        # DSM loss
        loss = 0.5 * ((score_pred - target) ** 2).sum(dim=1).mean()
        return loss
    
    def fed_root_prepare(self,X_train):
        if self.net is None:  # Initialize the net only once
            
            params = {
                    "n_layers": 2,        # Number of hidden layers
                    "d_hidden": 128,      # Hidden dimension
                    "dropout": 0.01,      # Dropout rate
            }
            self.net = FeedForwardDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)
        
    
    def fit(self, X_train, training_epochs, batch_size=10, mu=-1.0):

        train_losses = []
        val_losses = []

        sigma_vec_np = np.full(X_train.shape[1], fill_value=self.sigma, dtype=np.float32)

        self.sigma_pred = sigma_vec_np
        sigma_vec_t = torch.tensor(sigma_vec_np, dtype=torch.float32, device=self.device)
        self.sigma = np.mean(sigma_vec_np)  # if your net expects to read self.sigma later
        
        
        self.annealed_sigma_list = [
            torch.full_like(sigma_vec_t, 2.0) if e < int(0.0 * self.epochs) else sigma_vec_t.clone()
            for e in range(self.epochs)
        ]
            
        train_loader = DataLoader(torch.from_numpy(X_train).float(), batch_size=batch_size, shuffle=True, drop_last=False)

        if self.net is None:  # Initialize the net only once
            
            params = {
                    "n_layers": 2,        # Number of hidden layers
                    "d_hidden": 128,      # Hidden dimension
                    "dropout": 0.01,      # Dropout rate
            }
            self.net = FeedForwardDiffusion(X_train.shape[-1], 0, params, self.sigma).to(self.device)

        optimizer = Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        # Store initial local model parameters for FedProx proximal term
        if mu > 0.0:
            initial_params = {name: param.clone().detach() 
                            for name, param in self.net.named_parameters()}
        else:
            initial_params = None

        # Initialize tracking variables for direction changes
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        # Get both low and high density indices

        current_sigma = 0
        for i in range(training_epochs):
            
            self.net.train()
            fold_train_loss = []
        
            for x in train_loader:
                x = x.to(self.device)
                optimizer.zero_grad()
                
                # Standard loss computation
                loss = self.loss_fn(self.net, x, current_sigma=self.annealed_sigma_list[current_sigma])
                
                # Add FedProx proximal term: (mu/2) * ||w - w_initial||^2
                if mu > 0.0 and initial_params is not None:
                    proximal_term = 0.0
                    for name, param in self.net.named_parameters():
                        if name in initial_params:
                            proximal_term += torch.sum((param - initial_params[name]) ** 2)
                    loss += (mu / 2.0) * proximal_term
                
                loss.backward()
                optimizer.step()
                fold_train_loss.append(loss.item())
        
            
            train_losses.append(np.mean(fold_train_loss))

        total_loss = np.array(train_losses).mean()
        
        return self, total_loss

    @torch.no_grad()
    def predict_score(self, X):
        test_loader = DataLoader(torch.from_numpy(X).float(), batch_size=1000, shuffle=False, drop_last=False)
        preds = []
        self.net.eval()
        #sigma_vec_t = torch.tensor(self.sigma_pred, dtype=torch.float32, device=self.device)
        for x in test_loader:
            x = x.to(self.device)
            out = self.net(x)                           # shape: (batch, features)
            # out = out * sigma_vec_t                # broadcast division
            pred = torch.norm(out, dim=-1)
            #pred = torch.mean(pred, dim=1)

            preds.append(pred.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        return preds
