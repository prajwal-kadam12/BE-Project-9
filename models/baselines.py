"""
Baseline models for comparison with PA-LSTM.

Includes simple LSTM, vanilla RNN, and Bayesian regression models
with fallback options for environments where certain packages are unavailable.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, Union
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import BayesianRidge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import logging
import warnings

# Try to import RVM, fallback to alternatives
try:
    from sklearn_rvm import EMRVR
    RVM_AVAILABLE = True
except ImportError:
    RVM_AVAILABLE = False
    warnings.warn("sklearn-rvm not available. Using Bayesian Ridge as fallback.")

logger = logging.getLogger(__name__)


class SimpleRNN(nn.Module):
    """
    Simple vanilla RNN baseline model.
    
    Basic recurrent neural network without attention or advanced features.
    """
    
    def __init__(self,
                 input_size: int,
                 hidden_size: int = 32,
                 num_layers: int = 1,
                 dropout: float = 0.1,
                 output_size: int = 1):
        """
        Initialize Simple RNN.
        
        Args:
            input_size: Number of input features
            hidden_size: Size of RNN hidden state
            num_layers: Number of RNN layers
            dropout: Dropout rate
            output_size: Size of output
        """
        super(SimpleRNN, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_size = output_size
        
        # RNN layer
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout_layer = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # RNN forward pass
        rnn_out, _ = self.rnn(x)  # (batch_size, seq_len, hidden_size)
        
        # Use last timestep output
        last_output = rnn_out[:, -1, :]  # (batch_size, hidden_size)
        
        # Apply dropout and output layer
        output = self.dropout_layer(last_output)
        output = self.fc(output)
        
        return output
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SimpleLSTM(nn.Module):
    """
    Simple LSTM baseline without attention mechanism.
    
    Standard LSTM for comparison with PA-LSTM.
    """
    
    def __init__(self,
                 input_size: int,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 output_size: int = 1,
                 bidirectional: bool = False):
        """
        Initialize Simple LSTM.
        
        Args:
            input_size: Number of input features
            hidden_size: Size of LSTM hidden state
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            output_size: Size of output
            bidirectional: Whether to use bidirectional LSTM
        """
        super(SimpleLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_size = output_size
        self.bidirectional = bidirectional
        
        # Calculate output size from LSTM
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size // 2, output_size)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif param.dim() > 1:
                nn.init.xavier_uniform_(param.data)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)  # (batch_size, seq_len, hidden_size * directions)
        
        # Use last timestep output
        last_output = lstm_out[:, -1, :]  # (batch_size, hidden_size * directions)
        
        # Apply output layers
        output = self.output_layers(last_output)
        
        return output
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BayesianBaseline(BaseEstimator, RegressorMixin):
    """
    Bayesian regression baseline with multiple algorithm options.
    
    Provides fallback mechanisms when RVM is unavailable.
    """
    
    def __init__(self,
                 method: str = 'auto',
                 window_size: int = 10,
                 **kwargs):
        """
        Initialize Bayesian baseline.
        
        Args:
            method: Regression method ('rvm', 'bayesian_ridge', 'svr', 'rf', 'auto')
            window_size: Size of input window for feature flattening
            **kwargs: Additional parameters for the chosen method
        """
        self.method = method
        self.window_size = window_size
        self.kwargs = kwargs
        
        # Select method
        if method == 'auto':
            self.method = self._select_best_method()
        
        # Initialize regressor
        self.regressor = self._create_regressor()
        self.is_fitted = False
        
        logger.info(f"Bayesian baseline initialized with method: {self.method}")
    
    def _select_best_method(self) -> str:
        """Select best available method."""
        if RVM_AVAILABLE:
            return 'rvm'
        else:
            return 'bayesian_ridge'
    
    def _create_regressor(self):
        """Create the appropriate regressor based on method."""
        if self.method == 'rvm':
            if not RVM_AVAILABLE:
                logger.warning("RVM not available, falling back to Bayesian Ridge")
                self.method = 'bayesian_ridge'
                return BayesianRidge(**self.kwargs)
            else:
                return EMRVR(**self.kwargs)
        
        elif self.method == 'bayesian_ridge':
            return BayesianRidge(
                alpha_1=self.kwargs.get('alpha_1', 1e-6),
                alpha_2=self.kwargs.get('alpha_2', 1e-6),
                lambda_1=self.kwargs.get('lambda_1', 1e-6),
                lambda_2=self.kwargs.get('lambda_2', 1e-6)
            )
        
        elif self.method == 'svr':
            return SVR(
                kernel=self.kwargs.get('kernel', 'rbf'),
                C=self.kwargs.get('C', 1.0),
                gamma=self.kwargs.get('gamma', 'scale'),
                epsilon=self.kwargs.get('epsilon', 0.1)
            )
        
        elif self.method == 'rf':
            return RandomForestRegressor(
                n_estimators=self.kwargs.get('n_estimators', 100),
                max_depth=self.kwargs.get('max_depth', None),
                random_state=self.kwargs.get('random_state', 42)
            )
        
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _flatten_sequences(self, X: np.ndarray) -> np.ndarray:
        """
        Flatten 3D sequences to 2D for traditional ML models.
        
        Args:
            X: 3D array (n_samples, seq_len, n_features)
            
        Returns:
            2D array (n_samples, seq_len * n_features)
        """
        if len(X.shape) == 3:
            return X.reshape(X.shape[0], -1)
        else:
            return X
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BayesianBaseline':
        """
        Fit the baseline model.
        
        Args:
            X: Input data (n_samples, seq_len, n_features) or (n_samples, n_features)
            y: Target values (n_samples,)
            
        Returns:
            Self
        """
        # Flatten sequences if necessary
        X_flat = self._flatten_sequences(X)
        
        # Fit regressor
        try:
            self.regressor.fit(X_flat, y)
            self.is_fitted = True
            logger.info(f"Baseline model fitted: {self.method}")
        except Exception as e:
            logger.error(f"Failed to fit {self.method}: {e}")
            # Try fallback method
            if self.method != 'bayesian_ridge':
                logger.info("Trying Bayesian Ridge fallback...")
                self.method = 'bayesian_ridge'
                self.regressor = self._create_regressor()
                self.regressor.fit(X_flat, y)
                self.is_fitted = True
            else:
                raise
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input data
            
        Returns:
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Flatten sequences
        X_flat = self._flatten_sequences(X)
        
        # Make predictions
        predictions = self.regressor.predict(X_flat)
        return predictions
    
    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        """
        Get prediction uncertainties if available.
        
        Args:
            X: Input data
            
        Returns:
            Prediction uncertainties (if supported by method)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X_flat = self._flatten_sequences(X)
        
        # Only certain methods support uncertainty estimation
        if hasattr(self.regressor, 'predict_proba'):
            return self.regressor.predict_proba(X_flat)
        elif self.method == 'bayesian_ridge':
            # Bayesian Ridge provides uncertainty through std prediction
            pred_mean, pred_std = self.regressor.predict(X_flat, return_std=True)
            return pred_std
        else:
            logger.warning(f"Method {self.method} does not support uncertainty estimation")
            return None
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute R² score."""
        predictions = self.predict(X)
        return r2_score(y, predictions)
    
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get parameters."""
        params = {
            'method': self.method,
            'window_size': self.window_size
        }
        if deep and hasattr(self.regressor, 'get_params'):
            regressor_params = self.regressor.get_params(deep=True)
            for key, value in regressor_params.items():
                params[f'regressor__{key}'] = value
        return params
    
    def set_params(self, **params) -> 'BayesianBaseline':
        """Set parameters."""
        regressor_params = {}
        for key, value in params.items():
            if key.startswith('regressor__'):
                regressor_params[key[11:]] = value
            elif key in ['method', 'window_size']:
                setattr(self, key, value)
        
        if regressor_params and hasattr(self.regressor, 'set_params'):
            self.regressor.set_params(**regressor_params)
        
        return self


class BaselineEvaluator:
    """Evaluate and compare baseline models."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.results = {}
    
    def evaluate_model(self,
                      model: Union[nn.Module, BaseEstimator],
                      X_test: np.ndarray,
                      y_test: np.ndarray,
                      model_name: str,
                      device: torch.device = None) -> Dict[str, float]:
        """
        Evaluate a single model.
        
        Args:
            model: Model to evaluate
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            device: Device for PyTorch models
            
        Returns:
            Dictionary with evaluation metrics
        """
        try:
            # Make predictions
            if isinstance(model, nn.Module):
                # PyTorch model
                model.eval()
                device = device or torch.device('cpu')
                X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
                
                with torch.no_grad():
                    predictions = model(X_tensor).cpu().numpy().flatten()
            else:
                # Scikit-learn model
                predictions = model.predict(X_test)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, predictions)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, predictions)
            
            # Mean absolute error
            mae = np.mean(np.abs(y_test - predictions))
            
            # Mean absolute percentage error
            mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
            
            metrics = {
                'mse': float(mse),
                'rmse': float(rmse),
                'mae': float(mae),
                'mape': float(mape),
                'r2': float(r2)
            }
            
            self.results[model_name] = metrics
            logger.info(f"Evaluated {model_name}: RMSE={rmse:.4f}, R²={r2:.4f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            return {'error': str(e)}
    
    def compare_models(self) -> pd.DataFrame:
        """Compare all evaluated models."""
        if not self.results:
            logger.warning("No models have been evaluated yet")
            return pd.DataFrame()
        
        df_results = pd.DataFrame(self.results).T
        df_results = df_results.sort_values('rmse', ascending=True)
        
        return df_results
    
    def get_best_model(self, metric: str = 'rmse') -> str:
        """Get name of best model based on specified metric."""
        if not self.results:
            return None
        
        df = self.compare_models()
        if df.empty:
            return None
        
        if metric in ['mse', 'rmse', 'mae', 'mape']:
            return df.index[0]  # Lowest is best
        elif metric in ['r2']:
            return df.sort_values(metric, ascending=False).index[0]  # Highest is best
        else:
            logger.warning(f"Unknown metric: {metric}")
            return df.index[0]


def create_baseline_models(input_size: int,
                          window_size: int = 10,
                          device: torch.device = None) -> Dict[str, Any]:
    """
    Factory function to create all baseline models.
    
    Args:
        input_size: Number of input features
        window_size: Window size for sequence models
        device: Device for PyTorch models
        
    Returns:
        Dictionary of baseline models
    """
    models = {}
    
    # Simple RNN
    models['SimpleRNN'] = SimpleRNN(
        input_size=input_size,
        hidden_size=32,
        num_layers=1,
        dropout=0.1
    )
    
    # Simple LSTM
    models['SimpleLSTM'] = SimpleLSTM(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.1
    )
    
    # Bayesian baseline
    models['BayesianBaseline'] = BayesianBaseline(
        method='auto',
        window_size=window_size
    )
    
    # Move PyTorch models to device
    if device:
        for name, model in models.items():
            if isinstance(model, nn.Module):
                model.to(device)
    
    logger.info(f"Created {len(models)} baseline models")
    return models


if __name__ == "__main__":
    # Example usage and testing
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Test data
    batch_size = 16
    seq_len = 10
    input_size = 8
    n_samples = 100
    
    # Create test data
    X = np.random.randn(n_samples, seq_len, input_size)
    y = np.random.randn(n_samples)
    
    # Split data
    split_idx = int(0.8 * n_samples)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Create baseline models
    device = torch.device('cpu')
    models = create_baseline_models(input_size, window_size=seq_len, device=device)
    
    # Train and evaluate models
    evaluator = BaselineEvaluator()
    
    for name, model in models.items():
        print(f"\nTesting {name}...")
        
        try:
            if isinstance(model, nn.Module):
                # Simple training for PyTorch models
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                
                # Convert to tensors
                X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
                y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
                
                # Simple training loop
                for epoch in range(10):
                    optimizer.zero_grad()
                    predictions = model(X_train_tensor).squeeze()
                    loss = criterion(predictions, y_train_tensor)
                    loss.backward()
                    optimizer.step()
                
                print(f"Trained {name}, final loss: {loss.item():.4f}")
                
            else:
                # Scikit-learn models
                model.fit(X_train, y_train)
                print(f"Trained {name}")
            
            # Evaluate
            metrics = evaluator.evaluate_model(model, X_test, y_test, name, device)
            print(f"Metrics: {metrics}")
            
        except Exception as e:
            print(f"Error with {name}: {e}")
    
    # Compare results
    results_df = evaluator.compare_models()
    print(f"\nComparison results:\n{results_df}")
    
    best_model = evaluator.get_best_model('rmse')
    print(f"\nBest model (RMSE): {best_model}")
