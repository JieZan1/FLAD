import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler


class VAEEncoder(nn.Module):
    def __init__(self, input_dim, encoder_neurons, latent_dim, hidden_activation, dropout_rate):
        super(VAEEncoder, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for neurons in encoder_neurons:
            layers.append(nn.Linear(prev_dim, neurons))
            layers.append(self._get_activation(hidden_activation))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = neurons
        
        self.encoder = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
    
    def _get_activation(self, name):
        activations = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'leaky_relu': nn.LeakyReLU()
        }
        return activations.get(name, nn.ReLU())
    
    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim, decoder_neurons, output_dim, hidden_activation, output_activation, dropout_rate):
        super(VAEDecoder, self).__init__()
        
        layers = []
        prev_dim = latent_dim
        
        for neurons in decoder_neurons:
            layers.append(nn.Linear(prev_dim, neurons))
            layers.append(self._get_activation(hidden_activation))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = neurons
        
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(self._get_activation(output_activation))
        
        self.decoder = nn.Sequential(*layers)
    
    def _get_activation(self, name):
        activations = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'leaky_relu': nn.LeakyReLU()
        }
        return activations.get(name, nn.ReLU())
    
    def forward(self, z):
        return self.decoder(z)


class VAEModule(nn.Module):
    def __init__(self, input_dim, encoder_neurons, decoder_neurons, latent_dim, 
                 hidden_activation, output_activation, dropout_rate):
        super(VAEModule, self).__init__()
        
        self.encoder = VAEEncoder(input_dim, encoder_neurons, latent_dim, hidden_activation, dropout_rate)
        self.decoder = VAEDecoder(latent_dim, decoder_neurons, input_dim, hidden_activation, output_activation, dropout_rate)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


class Vae():
    def __init__(self, seed=42, model_name="VAE", num_features=4,
                 latent_dim=2, hidden_activation='relu',
                 output_activation='sigmoid', optimizer='adam',
                 epochs=100, batch_size=32, dropout_rate=0.2,
                 l2_regularizer=0.1, validation_size=0.1, preprocessing=False,
                 verbose=1, random_state=None, contamination=0.1,
                 gamma=1.0, capacity=0.0, device=None):
        
        self.seed = seed
        self.model_name = model_name
        self.num_features = num_features
        self.latent_dim = latent_dim
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.optimizer_name = optimizer
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout_rate = dropout_rate
        self.l2_regularizer = l2_regularizer
        self.validation_size = validation_size
        self.preprocessing = preprocessing
        self.verbose = verbose
        self.contamination = contamination
        self.gamma = gamma  # beta-VAE weight
        self.capacity = capacity  # capacity for beta-VAE
        
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.model = None
        self.optimizer = None
        self.scaler = None
    
    def initialize_model(self, X_train):
        """Initialize the VAE model if not already initialized."""
        if self.model is None:
            input_dim = X_train.shape[1]
            encoder_neurons = [input_dim * 4, input_dim * 2, input_dim]
            decoder_neurons = [input_dim, input_dim * 2, input_dim * 4]
            
            self.model = VAEModule(
                input_dim=input_dim,
                encoder_neurons=encoder_neurons,
                decoder_neurons=decoder_neurons,
                latent_dim=self.latent_dim,
                hidden_activation=self.hidden_activation,
                output_activation=self.output_activation,
                dropout_rate=self.dropout_rate
            ).to(self.device)
            
            # Initialize optimizer
            if self.optimizer_name == 'adam':
                self.optimizer = optim.Adam(self.model.parameters(), weight_decay=self.l2_regularizer)
            elif self.optimizer_name == 'sgd':
                self.optimizer = optim.SGD(self.model.parameters(), lr=0.01, weight_decay=self.l2_regularizer)
            else:
                self.optimizer = optim.Adam(self.model.parameters(), weight_decay=self.l2_regularizer)
            
            if self.preprocessing:
                self.scaler = StandardScaler()
    
    def vae_loss(self, recon_x, x, mu, logvar):
        """Compute VAE loss with beta-VAE and capacity variants."""
        # Reconstruction loss
        recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum')
        
        # KL divergence
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Beta-VAE with capacity
        kl_div = self.gamma * torch.abs(kl_div - self.capacity)
        
        return recon_loss + kl_div
    
    def fit(self, X_train, y_train=None):
        # Initialize model
        self.initialize_model(X_train)
        
        # Preprocessing
        if self.preprocessing and self.scaler is not None:
            X_train = self.scaler.fit_transform(X_train)
        
        # Split validation set
        if self.validation_size > 0:
            n_val = int(len(X_train) * self.validation_size)
            indices = np.random.permutation(len(X_train))
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
            X_val = X_train[val_indices]
            X_train = X_train[train_indices]
        
        # Convert to tensors
        train_dataset = TensorDataset(torch.FloatTensor(X_train))
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        # Set random seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        
        # Training loop
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0
            for batch_idx, (data,) in enumerate(train_loader):
                data = data.to(self.device)
                
                self.optimizer.zero_grad()
                recon, mu, logvar = self.model(data)
                loss = self.vae_loss(recon, data, mu, logvar)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            if self.verbose > 0 and (epoch + 1) % 10 == 0:
                avg_loss = epoch_loss / len(train_loader.dataset)
                print(f'Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.4f}')
        
        return self
    
    def fit_one_step(self, X_train, epochs):
        """
        Train the VAE model for a specified number of epochs.
        
        Args:
            X_train: Training data (numpy array)
            epochs: Number of epochs to train
            
        Returns:
            self: The model instance
            train_losses: List of training losses per epoch
            val_losses: List of validation losses per epoch
        """
        # Initialize model if needed
        self.initialize_model(X_train)
        
        # Preprocessing
        X_processed = X_train
        if self.preprocessing:
            if self.scaler is None:
                self.scaler = StandardScaler()
                X_processed = self.scaler.fit_transform(X_train)
            else:
                X_processed = self.scaler.transform(X_train)
        
        # Convert to tensors
        train_dataset = TensorDataset(torch.FloatTensor(X_processed))
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        # Set random seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        
        train_losses = []
        val_losses = []
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_idx, (data,) in enumerate(train_loader):
                data = data.to(self.device)
                
                self.optimizer.zero_grad()
                recon, mu, logvar = self.model(data)
                loss = self.vae_loss(recon, data, mu, logvar)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader.dataset)
            train_losses.append(avg_loss)
            val_losses.append(avg_loss)  # No separate validation in this simplified version
        
        return self, train_losses, val_losses
    
    def predict_score(self, X_test):
        """Compute anomaly scores based on reconstruction error."""
        self.model.eval()
        
        # Preprocessing
        X_processed = X_test
        if self.preprocessing and self.scaler is not None:
            X_processed = self.scaler.transform(X_test)
        
        # Convert to tensor
        test_dataset = TensorDataset(torch.FloatTensor(X_processed))
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        scores = []
        with torch.no_grad():
            for (data,) in test_loader:
                data = data.to(self.device)
                recon, mu, logvar = self.model(data)
                
                # Reconstruction error as anomaly score
                recon_error = torch.mean((data - recon) ** 2, dim=1)
                scores.append(recon_error.cpu().numpy())
        
        return np.concatenate(scores)