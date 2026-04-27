"""
Particle Swarm Optimization (PSO) for hyperparameter tuning of PA-LSTM models.

Implements PSO-based hyperparameter search with configurable search spaces,
logging, and early stopping mechanisms.
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Any, Optional, Callable, Union
import json
from pathlib import Path
import time
from dataclasses import dataclass, asdict
import warnings

try:
    import pyswarms as ps
    from pyswarms.utils.functions import single_obj as fx
    PYSWARMS_AVAILABLE = True
except ImportError:
    PYSWARMS_AVAILABLE = False
    warnings.warn("pyswarms not available. PSO optimization will be disabled.")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error

from ..models.palstm import PALSTM

logger = logging.getLogger(__name__)


@dataclass
class PSOConfig:
    """Configuration for PSO hyperparameter optimization."""
    
    # PSO parameters
    n_particles: int = 20
    max_iterations: int = 30
    c1: float = 0.5  # cognitive parameter
    c2: float = 0.3  # social parameter
    w: float = 0.9   # inertia weight
    
    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_delta: float = 0.001
    
    # Training parameters for evaluation
    max_epochs_per_eval: int = 20
    batch_size: int = 32
    learning_rate: float = 0.001
    
    # Search space bounds (will be defined by PSOTuner)
    bounds: Optional[Tuple[List[float], List[float]]] = None
    
    # Logging
    log_dir: str = "logs/pso"
    save_best_model: bool = True
    verbose: bool = True


class PSOTuner:
    """
    Particle Swarm Optimization tuner for PA-LSTM hyperparameters.
    
    Optimizes hyperparameters including:
    - hidden_size: LSTM hidden units
    - window_size: input sequence length  
    - batch_size: training batch size
    - learning_rate: optimizer learning rate
    - dropout: regularization dropout rate
    - num_layers: number of LSTM layers
    """
    
    def __init__(self, 
                 config: PSOConfig = None,
                 device: torch.device = None):
        """
        Initialize PSO tuner.
        
        Args:
            config: PSO configuration
            device: Device for model training (CPU/CUDA)
        """
        self.config = config or PSOConfig()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Check pyswarms availability
        if not PYSWARMS_AVAILABLE:
            raise ImportError("pyswarms is required for PSO optimization. Please install: pip install pyswarms")
        
        # Initialize search space
        self.param_names = []
        self.bounds = None
        self._setup_search_space()
        
        # Logging setup
        self.log_dir = Path(self.config.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Optimization tracking
        self.best_params = None
        self.best_score = float('inf')
        self.optimization_history = []
        self.evaluation_count = 0
        
        logger.info(f"PSO Tuner initialized with {len(self.param_names)} parameters")
        logger.info(f"Search bounds: {dict(zip(self.param_names, zip(self.bounds[0], self.bounds[1])))}")
    
    def _setup_search_space(self):
        """Setup hyperparameter search space with bounds."""
        
        # Parameter definitions: (name, min_value, max_value, integer_flag)
        param_defs = [
            ('hidden_size', 16, 128, True),      # LSTM hidden units
            ('num_layers', 1, 4, True),          # Number of LSTM layers  
            ('dropout', 0.0, 0.5, False),        # Dropout rate
            ('learning_rate', 1e-4, 1e-2, False), # Learning rate (log scale)
            ('batch_size', 8, 64, True),         # Batch size
        ]
        
        # Extract parameter names and bounds
        self.param_names = [p[0] for p in param_defs]
        min_bounds = []
        max_bounds = []
        self.param_types = {}
        
        for name, min_val, max_val, is_int in param_defs:
            if name == 'learning_rate':
                # Use log scale for learning rate
                min_bounds.append(np.log10(min_val))
                max_bounds.append(np.log10(max_val))
            else:
                min_bounds.append(min_val)
                max_bounds.append(max_val)
            
            self.param_types[name] = 'int' if is_int else 'float'
        
        self.bounds = (min_bounds, max_bounds)
        self.config.bounds = self.bounds
    
    def _decode_parameters(self, particle: np.ndarray) -> Dict[str, Any]:
        """
        Decode particle position to hyperparameter dictionary.
        
        Args:
            particle: Particle position vector
            
        Returns:
            Dictionary of hyperparameters
        """
        params = {}
        
        for i, name in enumerate(self.param_names):
            value = particle[i]
            
            if name == 'learning_rate':
                # Convert back from log scale
                value = 10 ** value
            
            if self.param_types[name] == 'int':
                value = int(round(value))
            
            params[name] = value
        
        # Ensure reasonable constraints
        params['hidden_size'] = max(8, min(256, params['hidden_size']))
        params['num_layers'] = max(1, min(5, params['num_layers']))
        params['batch_size'] = max(4, min(128, params['batch_size']))
        params['dropout'] = max(0.0, min(0.8, params['dropout']))
        params['learning_rate'] = max(1e-5, min(1e-1, params['learning_rate']))
        
        return params
    
    def _objective_function(self, particles: np.ndarray, 
                          X_train: np.ndarray, y_train: np.ndarray,
                          X_val: np.ndarray, y_val: np.ndarray,
                          input_size: int) -> np.ndarray:
        """
        Objective function for PSO optimization.
        
        Args:
            particles: Array of particle positions (n_particles, n_dimensions)
            X_train: Training features
            y_train: Training targets  
            X_val: Validation features
            y_val: Validation targets
            input_size: Number of input features
            
        Returns:
            Array of objective values (validation RMSE) for each particle
        """
        objectives = []
        
        for particle in particles:
            try:
                # Decode hyperparameters
                params = self._decode_parameters(particle)
                
                # Evaluate hyperparameter configuration
                score = self._evaluate_configuration(
                    params, X_train, y_train, X_val, y_val, input_size
                )
                
                objectives.append(score)
                self.evaluation_count += 1
                
                # Update best parameters if this is the best score
                if score < self.best_score:
                    self.best_score = score
                    self.best_params = params.copy()
                    
                    if self.config.verbose:
                        logger.info(f"New best score: {score:.4f} with params: {params}")
                
                # Log progress
                if self.config.verbose and self.evaluation_count % 10 == 0:
                    logger.info(f"Evaluation {self.evaluation_count}: Current score {score:.4f}")
                    
            except Exception as e:
                logger.error(f"Error evaluating particle {particle}: {e}")
                objectives.append(float('inf'))  # Penalty for failed evaluations
        
        return np.array(objectives)
    
    def _evaluate_configuration(self, 
                              params: Dict[str, Any],
                              X_train: np.ndarray, y_train: np.ndarray,
                              X_val: np.ndarray, y_val: np.ndarray,
                              input_size: int) -> float:
        """
        Evaluate a single hyperparameter configuration.
        
        Args:
            params: Hyperparameter dictionary
            X_train: Training features
            y_train: Training targets
            X_val: Validation features  
            y_val: Validation targets
            input_size: Number of input features
            
        Returns:
            Validation RMSE score
        """
        try:
            # Create model with current hyperparameters
            model = PALSTM(
                input_size=input_size,
                hidden_size=params['hidden_size'],
                num_layers=params['num_layers'],
                dropout=params['dropout'],
                output_size=1
            ).to(self.device)
            
            # Setup training
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'])
            
            # Create data loaders
            train_dataset = TensorDataset(
                torch.tensor(X_train, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.float32)
            )
            train_loader = DataLoader(
                train_dataset, 
                batch_size=params['batch_size'], 
                shuffle=True
            )
            
            val_dataset = TensorDataset(
                torch.tensor(X_val, dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.float32)
            )
            val_loader = DataLoader(val_dataset, batch_size=params['batch_size'], shuffle=False)
            
            # Training loop with early stopping
            best_val_loss = float('inf')
            patience_count = 0
            
            for epoch in range(self.config.max_epochs_per_eval):
                # Training
                model.train()
                train_loss = 0.0
                
                for batch_X, batch_y in train_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = model(batch_X).squeeze()
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    train_loss += loss.item()
                
                # Validation
                model.eval()
                val_loss = 0.0
                
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                        outputs = model(batch_X).squeeze()
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                
                val_loss /= len(val_loader)
                
                # Early stopping check
                if val_loss < best_val_loss - self.config.early_stopping_delta:
                    best_val_loss = val_loss
                    patience_count = 0
                else:
                    patience_count += 1
                
                if patience_count >= self.config.early_stopping_patience:
                    break
            
            # Return RMSE
            return np.sqrt(best_val_loss)
            
        except Exception as e:
            logger.error(f"Error in configuration evaluation: {e}")
            return float('inf')
    
    def optimize(self, 
                X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray,
                input_size: int) -> Dict[str, Any]:
        """
        Run PSO optimization to find best hyperparameters.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            input_size: Number of input features
            
        Returns:
            Dictionary containing optimization results
        """
        logger.info("Starting PSO hyperparameter optimization...")
        start_time = time.time()
        
        # Reset optimization state
        self.best_params = None
        self.best_score = float('inf')
        self.optimization_history = []
        self.evaluation_count = 0
        
        try:
            # Create PSO optimizer
            optimizer_pso = ps.single.GlobalBestPSO(
                n_particles=self.config.n_particles,
                dimensions=len(self.param_names),
                options={
                    'c1': self.config.c1,
                    'c2': self.config.c2, 
                    'w': self.config.w
                },
                bounds=self.config.bounds
            )
            
            # Define objective function with data binding
            def objective_wrapper(particles):
                return self._objective_function(
                    particles, X_train, y_train, X_val, y_val, input_size
                )
            
            # Run optimization
            best_cost, best_pos = optimizer_pso.optimize(
                objective_wrapper, 
                iters=self.config.max_iterations,
                verbose=self.config.verbose
            )
            
            # Decode final best parameters
            final_best_params = self._decode_parameters(best_pos)
            
            optimization_time = time.time() - start_time
            
            # Prepare results
            results = {
                'best_parameters': final_best_params,
                'best_score': float(best_cost),
                'optimization_time': optimization_time,
                'total_evaluations': self.evaluation_count,
                'pso_history': optimizer_pso.cost_history.tolist(),
                'search_space': {
                    'parameter_names': self.param_names,
                    'bounds': {
                        'min': self.bounds[0],
                        'max': self.bounds[1]
                    }
                }
            }
            
            # Save results
            self._save_optimization_results(results)
            
            logger.info(f"PSO optimization completed in {optimization_time:.2f}s")
            logger.info(f"Best score: {best_cost:.4f}")
            logger.info(f"Best parameters: {final_best_params}")
            
            return results
            
        except Exception as e:
            logger.error(f"PSO optimization failed: {e}")
            raise
    
    def _save_optimization_results(self, results: Dict[str, Any]):
        """Save optimization results to JSON file."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_file = self.log_dir / f"pso_results_{timestamp}.json"
        
        try:
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            logger.info(f"Optimization results saved to {results_file}")
            
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
    
    def create_optimized_model(self, input_size: int) -> PALSTM:
        """
        Create PA-LSTM model with optimized hyperparameters.
        
        Args:
            input_size: Number of input features
            
        Returns:
            PA-LSTM model with optimal hyperparameters
        """
        if self.best_params is None:
            raise ValueError("No optimization has been run yet. Call optimize() first.")
        
        model = PALSTM(
            input_size=input_size,
            hidden_size=self.best_params['hidden_size'],
            num_layers=self.best_params['num_layers'],
            dropout=self.best_params['dropout'],
            output_size=1
        )
        
        logger.info(f"Created optimized PA-LSTM model with parameters: {self.best_params}")
        return model
    
    def get_optimization_summary(self) -> Dict[str, Any]:
        """Get summary of optimization results."""
        if self.best_params is None:
            return {"status": "No optimization run yet"}
        
        return {
            "best_parameters": self.best_params,
            "best_score": self.best_score,
            "total_evaluations": self.evaluation_count,
            "parameter_space_size": len(self.param_names)
        }


class SimplePSOFallback:
    """
    Simple fallback PSO implementation when pyswarms is unavailable.
    
    Basic grid search as a replacement for PSO optimization.
    """
    
    def __init__(self, config: PSOConfig = None):
        self.config = config or PSOConfig()
        logger.warning("Using fallback grid search instead of PSO")
    
    def optimize(self, X_train, y_train, X_val, y_val, input_size):
        """Fallback optimization using grid search."""
        
        # Define a small grid of reasonable hyperparameters
        param_grid = [
            {'hidden_size': 32, 'num_layers': 1, 'dropout': 0.1, 'learning_rate': 0.001, 'batch_size': 16},
            {'hidden_size': 64, 'num_layers': 2, 'dropout': 0.1, 'learning_rate': 0.001, 'batch_size': 32},
            {'hidden_size': 64, 'num_layers': 2, 'dropout': 0.2, 'learning_rate': 0.005, 'batch_size': 16},
            {'hidden_size': 128, 'num_layers': 2, 'dropout': 0.1, 'learning_rate': 0.001, 'batch_size': 32},
        ]
        
        best_score = float('inf')
        best_params = param_grid[0]  # Default fallback
        
        tuner = PSOTuner.__new__(PSOTuner)  # Create instance without __init__
        tuner.config = self.config
        tuner.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info("Running fallback grid search...")
        
        for i, params in enumerate(param_grid):
            try:
                score = tuner._evaluate_configuration(params, X_train, y_train, X_val, y_val, input_size)
                logger.info(f"Config {i+1}/{len(param_grid)}: Score={score:.4f}, Params={params}")
                
                if score < best_score:
                    best_score = score
                    best_params = params
                    
            except Exception as e:
                logger.error(f"Error evaluating config {i+1}: {e}")
        
        return {
            'best_parameters': best_params,
            'best_score': float(best_score),
            'optimization_time': 0,
            'total_evaluations': len(param_grid),
            'method': 'grid_search_fallback'
        }


def create_pso_tuner(config: Dict[str, Any] = None, 
                    device: torch.device = None) -> Union[PSOTuner, SimplePSOFallback]:
    """
    Factory function to create PSO tuner with fallback.
    
    Args:
        config: PSO configuration dictionary
        device: Device for training
        
    Returns:
        PSOTuner or fallback implementation
    """
    pso_config = PSOConfig()
    
    if config:
        # Update config with provided values
        for key, value in config.items():
            if hasattr(pso_config, key):
                setattr(pso_config, key, value)
    
    try:
        if PYSWARMS_AVAILABLE:
            return PSOTuner(config=pso_config, device=device)
        else:
            return SimplePSOFallback(config=pso_config)
    except Exception as e:
        logger.warning(f"Failed to create PSO tuner: {e}. Using fallback.")
        return SimplePSOFallback(config=pso_config)


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Generate sample data
    n_train, n_val = 100, 30
    seq_len, input_size = 10, 8
    
    X_train = np.random.randn(n_train, seq_len, input_size)
    y_train = np.random.randn(n_train)
    X_val = np.random.randn(n_val, seq_len, input_size)
    y_val = np.random.randn(n_val)
    
    # Create PSO tuner
    config = {
        'n_particles': 5,
        'max_iterations': 3,
        'max_epochs_per_eval': 5,
        'verbose': True
    }
    
    tuner = create_pso_tuner(config)
    
    # Run optimization
    results = tuner.optimize(X_train, y_train, X_val, y_val, input_size)
    
    print(f"Optimization Results:")
    print(f"Best parameters: {results['best_parameters']}")
    print(f"Best score: {results['best_score']:.4f}")
    print(f"Total evaluations: {results['total_evaluations']}")
