"""
Training pipeline for battery health monitoring models.

Supports PA-LSTM training with PSO optimization, incremental learning,
and comprehensive model checkpointing with CLI interface.
"""

import argparse
import os
import sys
import logging
import time
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import yaml
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from data.loader import BatteryDataLoader
from preprocessing.preprocessing import create_battery_dataset
from models.palstm import PALSTM, PALSTMTrainer
from models.baselines import create_baseline_models, BaselineEvaluator
from optimization.pso_tuner import create_pso_tuner, PSOConfig
from utils.logger import setup_logger
from utils.config import load_config, save_config

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    
    # Data parameters
    data_path: str = "data/raw/sample_battery.csv"
    battery_names: list = None  # For NASA datasets: ['B0005', 'B0006', 'B0018']
    window_size: int = 15
    test_size: float = 0.2
    validation_size: float = 0.1
    
    # Preprocessing
    use_ceemdan: bool = True
    scaler_type: str = 'minmax'
    
    # Model parameters
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    attention_type: str = 'additive'
    bidirectional: bool = False
    
    # Training parameters
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    gradient_clip_norm: float = 1.0
    
    # Optimization
    use_pso: bool = False
    pso_iterations: int = 20
    pso_particles: int = 15
    
    # Early stopping
    patience: int = 15
    min_delta: float = 0.001
    
    # Checkpointing
    save_dir: str = "models_saved"
    save_best_only: bool = True
    save_frequency: int = 10
    
    # Device
    device: str = 'auto'  # 'auto', 'cpu', 'cuda'
    
    # Logging
    log_level: str = 'INFO'
    log_dir: str = 'logs'
    
    # Random seed
    random_seed: int = 42
    
    def __post_init__(self):
        """Post-initialization processing."""
        if self.battery_names is None:
            self.battery_names = []


class ModelTrainer:
    """
    Comprehensive model trainer for battery health monitoring.
    
    Supports PA-LSTM training, baseline comparison, PSO optimization,
    and incremental learning capabilities.
    """
    
    def __init__(self, config: TrainingConfig):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        
        # Set random seeds for reproducibility
        self._set_random_seeds(config.random_seed)
        
        # Setup device
        self.device = self._setup_device(config.device)
        
        # Setup logging
        self.logger = setup_logger(
            name='trainer',
            level=config.log_level,
            log_dir=config.log_dir
        )
        
        # Create directories
        self.save_dir = Path(config.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize training state
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.best_val_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': [],
            'epochs': []
        }
        
        self.logger.info(f"ModelTrainer initialized with device: {self.device}")
    
    def _set_random_seeds(self, seed: int):
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    
    def _setup_device(self, device_str: str) -> torch.device:
        """Setup computation device."""
        if device_str == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(device_str)
        
        if device.type == 'cuda':
            self.logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
        else:
            self.logger.info("Using CPU device")
        
        return device
    
    def load_and_preprocess_data(self) -> Dict[str, Any]:
        """
        Load and preprocess battery data.
        
        Returns:
            Dictionary containing processed datasets
        """
        self.logger.info("Loading and preprocessing data...")
        
        # Initialize data loader
        loader = BatteryDataLoader()
        
        # Load data based on configuration
        if self.config.battery_names:
            # Load NASA datasets
            datasets = loader.load_multiple_batteries(self.config.battery_names)
            # Combine datasets
            import pandas as pd
            df_list = []
            for name, df in datasets.items():
                df_copy = df.copy()
                df_copy['battery_id'] = name
                df_list.append(df_copy)
            df = pd.concat(df_list, ignore_index=True)
        else:
            # Load from file path
            if self.config.data_path.endswith('.csv'):
                df = loader.load_csv_data(self.config.data_path)
            else:
                df = loader.load_mat_data(self.config.data_path)
        
        self.logger.info(f"Loaded data: {df.shape[0]} samples, {df.shape[1]} features")
        
        # Create processed dataset
        dataset = create_battery_dataset(
            df=df,
            window_size=self.config.window_size,
            test_size=self.config.test_size,
            validation_size=self.config.validation_size,
            use_ceemdan=self.config.use_ceemdan,
            scaler_type=self.config.scaler_type,
            random_state=self.config.random_seed
        )
        
        self.logger.info("Data preprocessing completed")
        self.logger.info(f"Train: {dataset['X_train'].shape}, Val: {dataset['X_val'].shape}, Test: {dataset['X_test'].shape}")
        
        return dataset
    
    def optimize_hyperparameters(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """
        Optimize hyperparameters using PSO.
        
        Args:
            dataset: Processed dataset dictionary
            
        Returns:
            Optimization results
        """
        if not self.config.use_pso:
            self.logger.info("PSO optimization disabled")
            return None
        
        self.logger.info("Starting PSO hyperparameter optimization...")
        
        # Create PSO configuration
        pso_config = {
            'n_particles': self.config.pso_particles,
            'max_iterations': self.config.pso_iterations,
            'max_epochs_per_eval': 15,
            'early_stopping_patience': 5,
            'log_dir': str(Path(self.config.log_dir) / 'pso'),
            'verbose': True
        }
        
        # Create PSO tuner
        tuner = create_pso_tuner(config=pso_config, device=self.device)
        
        # Run optimization
        input_size = dataset['X_train'].shape[2]
        results = tuner.optimize(
            X_train=dataset['X_train'],
            y_train=dataset['y_train'],
            X_val=dataset['X_val'],
            y_val=dataset['y_val'],
            input_size=input_size
        )
        
        # Update configuration with optimized parameters
        best_params = results['best_parameters']
        self.config.hidden_size = best_params['hidden_size']
        self.config.num_layers = best_params['num_layers']
        self.config.dropout = best_params['dropout']
        self.config.learning_rate = best_params['learning_rate']
        self.config.batch_size = best_params['batch_size']
        
        self.logger.info(f"PSO optimization completed. Best score: {results['best_score']:.4f}")
        self.logger.info(f"Optimized parameters: {best_params}")
        
        return results
    
    def create_model(self, input_size: int) -> PALSTM:
        """
        Create PA-LSTM model.
        
        Args:
            input_size: Number of input features
            
        Returns:
            PA-LSTM model
        """
        model = PALSTM(
            input_size=input_size,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
            attention_type=self.config.attention_type,
            output_size=1,
            bidirectional=self.config.bidirectional
        )
        
        model.to(self.device)
        
        self.logger.info(f"Created PA-LSTM model with {model.count_parameters()} parameters")
        return model
    
    def create_data_loaders(self, dataset: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create PyTorch data loaders.
        
        Args:
            dataset: Processed dataset dictionary
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Training data loader
        train_dataset = TensorDataset(
            torch.tensor(dataset['X_train'], dtype=torch.float32),
            torch.tensor(dataset['y_train'], dtype=torch.float32)
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,  # Set to 0 for compatibility
            pin_memory=self.device.type == 'cuda'
        )
        
        # Validation data loader
        val_dataset = TensorDataset(
            torch.tensor(dataset['X_val'], dtype=torch.float32),
            torch.tensor(dataset['y_val'], dtype=torch.float32)
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == 'cuda'
        )
        
        # Test data loader
        test_dataset = TensorDataset(
            torch.tensor(dataset['X_test'], dtype=torch.float32),
            torch.tensor(dataset['y_test'], dtype=torch.float32)
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == 'cuda'
        )
        
        return train_loader, val_loader, test_loader
    
    def train_model(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train PA-LSTM model.
        
        Args:
            dataset: Processed dataset dictionary
            
        Returns:
            Training results
        """
        self.logger.info("Starting model training...")
        
        # Create model
        input_size = dataset['X_train'].shape[2]
        self.model = self.create_model(input_size)
        
        # Create data loaders
        train_loader, val_loader, test_loader = self.create_data_loaders(dataset)
        
        # Setup training components
        criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=self.config.patience // 3,
            factor=0.5,
            verbose=True
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        start_time = time.time()
        
        for epoch in range(self.config.epochs):
            # Training phase
            train_loss = self._train_epoch(train_loader, criterion)
            
            # Validation phase
            val_loss = self._validate_epoch(val_loader, criterion)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update training history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['learning_rates'].append(current_lr)
            self.training_history['epochs'].append(epoch + 1)
            
            # Check for improvement
            if val_loss < best_val_loss - self.config.min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                
                # Save best model
                if self.config.save_best_only:
                    self._save_checkpoint(epoch, is_best=True)
            else:
                patience_counter += 1
            
            # Periodic saving
            if (epoch + 1) % self.config.save_frequency == 0:
                self._save_checkpoint(epoch, is_best=False)
            
            # Logging
            if (epoch + 1) % 10 == 0 or epoch == 0:
                self.logger.info(
                    f"Epoch {epoch+1}/{self.config.epochs}: "
                    f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                    f"LR: {current_lr:.6f}, Patience: {patience_counter}/{self.config.patience}"
                )
            
            # Early stopping
            if patience_counter >= self.config.patience:
                self.logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        
        # Final evaluation on test set
        test_loss = self._validate_epoch(test_loader, criterion)
        
        self.logger.info(f"Training completed in {training_time:.2f}s")
        self.logger.info(f"Best validation loss: {best_val_loss:.4f}")
        self.logger.info(f"Test loss: {test_loss:.4f}")
        
        # Prepare results
        results = {
            'training_time': training_time,
            'best_val_loss': best_val_loss,
            'test_loss': test_loss,
            'final_epoch': epoch + 1,
            'training_history': self.training_history,
            'model_config': self.model.get_model_info()
        }
        
        return results
    
    def _train_epoch(self, train_loader: DataLoader, criterion: nn.Module) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config.gradient_clip_norm
                )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def _validate_epoch(self, val_loader: DataLoader, criterion: nn.Module) -> float:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'training_history': self.training_history,
            'config': asdict(self.config),
            'model_info': self.model.get_model_info()
        }
        
        if is_best:
            checkpoint_path = self.save_dir / 'best_model.pth'
        else:
            checkpoint_path = self.save_dir / f'checkpoint_epoch_{epoch+1}.pth'
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def train_baselines(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train baseline models for comparison.
        
        Args:
            dataset: Processed dataset dictionary
            
        Returns:
            Baseline training results
        """
        self.logger.info("Training baseline models...")
        
        input_size = dataset['X_train'].shape[2]
        baseline_models = create_baseline_models(
            input_size=input_size,
            window_size=self.config.window_size,
            device=self.device
        )
        
        evaluator = BaselineEvaluator()
        results = {}
        
        for name, model in baseline_models.items():
            self.logger.info(f"Training {name}...")
            
            try:
                if isinstance(model, nn.Module):
                    # Train PyTorch baseline models
                    results[name] = self._train_pytorch_baseline(
                        model, dataset, name
                    )
                else:
                    # Train scikit-learn baseline models
                    results[name] = self._train_sklearn_baseline(
                        model, dataset, name
                    )
                    
            except Exception as e:
                self.logger.error(f"Error training {name}: {e}")
                results[name] = {'error': str(e)}
        
        self.logger.info("Baseline training completed")
        return results
    
    def _train_pytorch_baseline(self, model: nn.Module, dataset: Dict[str, Any], name: str) -> Dict[str, Any]:
        """Train PyTorch baseline model."""
        # Simple training setup
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        train_loader, val_loader, _ = self.create_data_loaders(dataset)
        
        best_val_loss = float('inf')
        
        # Train for fewer epochs
        for epoch in range(min(50, self.config.epochs // 2)):
            # Training
            model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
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
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # Save best baseline model
                torch.save(model.state_dict(), self.save_dir / f'{name}_best.pth')
        
        return {
            'best_val_loss': best_val_loss,
            'parameters': model.count_parameters() if hasattr(model, 'count_parameters') else 0
        }
    
    def _train_sklearn_baseline(self, model, dataset: Dict[str, Any], name: str) -> Dict[str, Any]:
        """Train scikit-learn baseline model."""
        # Fit model
        model.fit(dataset['X_train'], dataset['y_train'])
        
        # Evaluate
        val_score = model.score(dataset['X_val'], dataset['y_val'])
        val_predictions = model.predict(dataset['X_val'])
        val_mse = np.mean((dataset['y_val'] - val_predictions) ** 2)
        
        return {
            'val_score': val_score,
            'val_mse': val_mse,
            'method': getattr(model, 'method', 'unknown')
        }


class IncrementalTrainer:
    """
    Incremental learning trainer for updating models with new battery data.
    
    Allows fine-tuning pre-trained models with new cycle data using
    low learning rates and optional replay buffers.
    """
    
    def __init__(self, model_path: str, device: torch.device = None):
        """
        Initialize incremental trainer.
        
        Args:
            model_path: Path to pre-trained model checkpoint
            device: Device for training
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained model
        self.checkpoint = torch.load(model_path, map_location=self.device)
        self.model = self._recreate_model()
        
        # Training components
        self.optimizer = None
        self.criterion = nn.MSELoss()
        
        # Replay buffer for old data
        self.replay_buffer = None
        
        logger.info(f"Incremental trainer initialized with model from {model_path}")
    
    def _recreate_model(self) -> PALSTM:
        """Recreate model from checkpoint."""
        model_info = self.checkpoint['model_info']
        
        model = PALSTM(
            input_size=model_info['input_size'],
            hidden_size=model_info['hidden_size'],
            num_layers=model_info['num_layers'],
            dropout=model_info['dropout'],
            output_size=model_info['output_size'],
            bidirectional=model_info['bidirectional']
        )
        
        model.load_state_dict(self.checkpoint['model_state_dict'])
        model.to(self.device)
        
        return model
    
    def update_with_new_cycles(self,
                              new_X: np.ndarray,
                              new_y: np.ndarray,
                              lr: float = 1e-4,
                              epochs: int = 5,
                              use_replay: bool = True,
                              replay_ratio: float = 0.3) -> Dict[str, Any]:
        """
        Update model with new battery cycle data.
        
        Args:
            new_X: New input sequences (n_samples, seq_len, features)
            new_y: New target values (n_samples,)
            lr: Learning rate for fine-tuning
            epochs: Number of fine-tuning epochs
            use_replay: Whether to use replay buffer
            replay_ratio: Ratio of replay data to new data
            
        Returns:
            Update results
        """
        logger.info(f"Starting incremental update with {len(new_X)} new samples")
        
        # Setup optimizer with low learning rate
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=1e-5
        )
        
        # Prepare training data
        if use_replay and self.replay_buffer is not None:
            # Combine new data with replay buffer
            n_replay = int(len(new_X) * replay_ratio)
            replay_indices = np.random.choice(
                len(self.replay_buffer['X']),
                size=min(n_replay, len(self.replay_buffer['X'])),
                replace=False
            )
            
            combined_X = np.concatenate([
                new_X,
                self.replay_buffer['X'][replay_indices]
            ], axis=0)
            combined_y = np.concatenate([
                new_y,
                self.replay_buffer['y'][replay_indices]
            ], axis=0)
            
            logger.info(f"Using {len(replay_indices)} replay samples")
        else:
            combined_X = new_X
            combined_y = new_y
        
        # Create data loader
        dataset = TensorDataset(
            torch.tensor(combined_X, dtype=torch.float32),
            torch.tensor(combined_y, dtype=torch.float32)
        )
        data_loader = DataLoader(dataset, batch_size=16, shuffle=True)
        
        # Fine-tuning loop
        initial_loss = self._evaluate_loss(new_X, new_y)
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            self.model.train()
            for batch_X, batch_y in data_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(batch_X).squeeze()
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                
                # Light gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches
            logger.info(f"Incremental epoch {epoch+1}/{epochs}: Loss = {avg_loss:.4f}")
        
        final_loss = self._evaluate_loss(new_X, new_y)
        
        # Update replay buffer
        if use_replay:
            self._update_replay_buffer(new_X, new_y)
        
        results = {
            'initial_loss': initial_loss,
            'final_loss': final_loss,
            'improvement': initial_loss - final_loss,
            'epochs': epochs,
            'new_samples': len(new_X)
        }
        
        logger.info(f"Incremental update completed. Loss: {initial_loss:.4f} -> {final_loss:.4f}")
        return results
    
    def _evaluate_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Evaluate current model loss on given data."""
        self.model.eval()
        
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
            y_tensor = torch.tensor(y, dtype=torch.float32).to(self.device)
            
            outputs = self.model(X_tensor).squeeze()
            loss = self.criterion(outputs, y_tensor)
            
        return loss.item()
    
    def _update_replay_buffer(self, new_X: np.ndarray, new_y: np.ndarray):
        """Update replay buffer with new data."""
        if self.replay_buffer is None:
            self.replay_buffer = {'X': new_X.copy(), 'y': new_y.copy()}
        else:
            # Add new data to replay buffer
            self.replay_buffer['X'] = np.concatenate([self.replay_buffer['X'], new_X], axis=0)
            self.replay_buffer['y'] = np.concatenate([self.replay_buffer['y'], new_y], axis=0)
            
            # Limit replay buffer size
            max_size = 1000
            if len(self.replay_buffer['X']) > max_size:
                # Keep most recent samples
                self.replay_buffer['X'] = self.replay_buffer['X'][-max_size:]
                self.replay_buffer['y'] = self.replay_buffer['y'][-max_size:]
        
        logger.info(f"Replay buffer updated: {len(self.replay_buffer['X'])} samples")
    
    def save_updated_model(self, save_path: str):
        """Save updated model."""
        # Update checkpoint with new model state
        self.checkpoint['model_state_dict'] = self.model.state_dict()
        if self.optimizer:
            self.checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()
        
        torch.save(self.checkpoint, save_path)
        logger.info(f"Updated model saved to {save_path}")


def main():
    """Main training script with CLI interface."""
    parser = argparse.ArgumentParser(description='Train battery health monitoring models')
    
    # Mode selection
    parser.add_argument('--mode', type=str, choices=['quick', 'full', 'pso'], default='quick',
                       help='Training mode: quick (fast demo), full (complete training), pso (with optimization)')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, default='data/raw/sample_battery.csv',
                       help='Path to battery data file')
    parser.add_argument('--battery_names', nargs='+', default=None,
                       help='NASA battery names to load (e.g., B0005 B0006 B0018)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    
    # Model parameters
    parser.add_argument('--hidden_size', type=int, default=64,
                       help='LSTM hidden size')
    parser.add_argument('--num_layers', type=int, default=2,
                       help='Number of LSTM layers')
    parser.add_argument('--window_size', type=int, default=15,
                       help='Sliding window size')
    
    # Other options
    parser.add_argument('--no_ceemdan', action='store_true',
                       help='Disable CEEMDAN denoising')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--save_dir', type=str, default='models_saved',
                       help='Directory to save models')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_dict = yaml.safe_load(f)
        config = TrainingConfig(**config_dict)
    else:
        config = TrainingConfig()
    
    # Override config with command line arguments
    if args.data_path:
        config.data_path = args.data_path
    if args.battery_names:
        config.battery_names = args.battery_names
    if args.epochs:
        config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.hidden_size = args.hidden_size
    config.num_layers = args.num_layers
    config.window_size = args.window_size
    config.use_ceemdan = not args.no_ceemdan
    config.device = args.device
    config.save_dir = args.save_dir
    
    # Set mode-specific parameters
    if args.mode == 'quick':
        config.epochs = 10
        config.use_pso = False
        config.patience = 5
        logger.info("Quick training mode: 10 epochs, no PSO")
    elif args.mode == 'full':
        config.epochs = 100
        config.use_pso = False
        logger.info("Full training mode: 100 epochs")
    elif args.mode == 'pso':
        config.use_pso = True
        config.epochs = 50
        logger.info("PSO optimization mode enabled")
    
    try:
        # Initialize trainer
        trainer = ModelTrainer(config)
        
        # Load and preprocess data
        dataset = trainer.load_and_preprocess_data()
        
        # PSO optimization if enabled
        pso_results = None
        if config.use_pso:
            pso_results = trainer.optimize_hyperparameters(dataset)
        
        # Train main model
        training_results = trainer.train_model(dataset)
        
        # Train baselines
        baseline_results = trainer.train_baselines(dataset)
        
        # Save configuration and results
        results_summary = {
            'config': asdict(config),
            'training_results': training_results,
            'baseline_results': baseline_results,
            'pso_results': pso_results
        }
        
        # Save results
        results_path = Path(config.save_dir) / 'training_results.json'
        with open(results_path, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            def convert_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            json.dump(results_summary, f, indent=2, default=convert_types)
        
        # Save configuration
        config_path = Path(config.save_dir) / 'training_config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(asdict(config), f, indent=2)
        
        logger.info(f"Training completed successfully!")
        logger.info(f"Results saved to: {results_path}")
        logger.info(f"Configuration saved to: {config_path}")
        
        # Create a symlink to the best model for easy access
        best_model_path = Path(config.save_dir) / 'best_model.pth'
        if best_model_path.exists():
            quick_access_path = Path(config.save_dir) / f'palstm_{args.mode}.pth'
            try:
                if quick_access_path.exists():
                    quick_access_path.unlink()
                import shutil
                shutil.copy2(best_model_path, quick_access_path)
                logger.info(f"Model also saved as: {quick_access_path}")
            except Exception as e:
                logger.warning(f"Could not create quick access copy: {e}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
