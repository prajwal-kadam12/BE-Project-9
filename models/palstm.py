"""
PA-LSTM: Particle Swarm Optimization + Attention + LSTM

Implementation of attention-based LSTM for battery SOH prediction
with comprehensive attention mechanism and configurable architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, Any, Union
import logging

logger = logging.getLogger(__name__)


class AttentionLayer(nn.Module):
    """
    Attention mechanism for weighting timesteps and features in LSTM output.
    
    Computes attention weights across the temporal dimension and optionally
    across features to focus on the most relevant information for prediction.
    """
    
    def __init__(self, 
                 hidden_size: int,
                 attention_type: str = 'additive',
                 temperature: float = 1.0):
        """
        Initialize attention layer.
        
        Args:
            hidden_size: Size of LSTM hidden state
            attention_type: Type of attention ('additive', 'multiplicative', 'scaled_dot')
            temperature: Temperature parameter for attention softmax
        """
        super(AttentionLayer, self).__init__()
        
        self.hidden_size = hidden_size
        self.attention_type = attention_type
        self.temperature = temperature
        
        if attention_type == 'additive':
            self.attention_weights = nn.Linear(hidden_size, 1, bias=False)
            self.tanh = nn.Tanh()
        elif attention_type == 'multiplicative':
            self.attention_weights = nn.Linear(hidden_size, hidden_size, bias=False)
        elif attention_type == 'scaled_dot':
            self.scale = np.sqrt(hidden_size)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
    
    def forward(self, lstm_output: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention-weighted context vector.
        
        Args:
            lstm_output: LSTM output tensor (batch_size, seq_len, hidden_size)
            mask: Optional attention mask (batch_size, seq_len)
            
        Returns:
            Tuple of (context_vector, attention_weights)
        """
        batch_size, seq_len, hidden_size = lstm_output.size()
        
        # Compute attention scores
        if self.attention_type == 'additive':
            # e_ij = tanh(W * h_j)
            scores = self.tanh(lstm_output)  # (batch_size, seq_len, hidden_size)
            scores = self.attention_weights(scores).squeeze(-1)  # (batch_size, seq_len)
            
        elif self.attention_type == 'multiplicative':
            # e_ij = h_j^T W h_j
            transformed = self.attention_weights(lstm_output)  # (batch_size, seq_len, hidden_size)
            scores = torch.bmm(lstm_output, transformed.transpose(-2, -1))  # (batch_size, seq_len, seq_len)
            scores = scores.mean(dim=-1)  # Average across last dimension
            
        elif self.attention_type == 'scaled_dot':
            # Self-attention: e_ij = (h_i^T h_j) / sqrt(d_k)
            scores = torch.bmm(lstm_output, lstm_output.transpose(-2, -1)) / self.scale
            scores = scores.mean(dim=-1)  # Average across last dimension
        
        # Apply temperature scaling
        scores = scores / self.temperature
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Compute attention weights
        attention_weights = F.softmax(scores, dim=-1)  # (batch_size, seq_len)
        
        # Compute weighted context vector
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_output)  # (batch_size, 1, hidden_size)
        context = context.squeeze(1)  # (batch_size, hidden_size)
        
        return context, attention_weights


class PALSTM(nn.Module):
    """
    PA-LSTM: Particle Swarm Optimization + Attention + LSTM
    
    Multi-layer LSTM with attention mechanism for battery SOH prediction.
    Supports configurable architecture and device selection.
    """
    
    def __init__(self,
                 input_size: int,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 attention_type: str = 'additive',
                 attention_temperature: float = 1.0,
                 output_size: int = 1,
                 bidirectional: bool = False):
        """
        Initialize PA-LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Size of LSTM hidden state
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            attention_type: Type of attention mechanism
            attention_temperature: Temperature for attention softmax
            output_size: Size of output (typically 1 for SOH prediction)
            bidirectional: Whether to use bidirectional LSTM
        """
        super(PALSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.output_size = output_size
        
        # Calculate actual LSTM hidden size (bidirectional doubles it)
        lstm_hidden_size = hidden_size * (2 if bidirectional else 1)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        # Attention mechanism
        self.attention = AttentionLayer(
            hidden_size=lstm_hidden_size,
            attention_type=attention_type,
            temperature=attention_temperature
        )
        
        # Dropout layer
        self.dropout_layer = nn.Dropout(dropout)
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(lstm_hidden_size, lstm_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_size // 2, output_size)
        )
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"PA-LSTM initialized: input={input_size}, hidden={hidden_size}, layers={num_layers}")
    
    def _init_weights(self):
        """Initialize model weights using Xavier/Glorot initialization."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif param.dim() > 1:
                nn.init.xavier_uniform_(param.data)
    
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through PA-LSTM.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_size)
            return_attention: Whether to return attention weights
            
        Returns:
            Model output, optionally with attention weights
        """
        batch_size, seq_len, _ = x.size()
        
        # LSTM forward pass
        lstm_output, (h_n, c_n) = self.lstm(x)  # (batch_size, seq_len, hidden_size * directions)
        
        # Apply dropout
        lstm_output = self.dropout_layer(lstm_output)
        
        # Apply attention mechanism
        context_vector, attention_weights = self.attention(lstm_output)
        
        # Final prediction
        output = self.output_layers(context_vector)
        
        if return_attention:
            return output, attention_weights
        else:
            return output
    
    def predict_sequence(self, x: torch.Tensor, steps: int) -> torch.Tensor:
        """
        Predict multiple steps ahead using iterative prediction.
        
        Args:
            x: Input sequence (batch_size, seq_len, input_size)
            steps: Number of steps to predict ahead
            
        Returns:
            Predicted sequence (batch_size, steps)
        """
        self.eval()
        predictions = []
        current_input = x.clone()
        
        with torch.no_grad():
            for _ in range(steps):
                pred = self.forward(current_input)
                predictions.append(pred)
                
                # Update input sequence for next prediction
                # Remove first timestep and append prediction
                if current_input.size(1) > 1:
                    # Create new input with prediction as last timestep
                    new_timestep = torch.zeros_like(current_input[:, -1:, :])
                    new_timestep[:, 0, 0] = pred.squeeze(-1)  # Assume first feature is capacity
                    current_input = torch.cat([current_input[:, 1:, :], new_timestep], dim=1)
                else:
                    # Single timestep case
                    current_input[:, 0, 0] = pred.squeeze(-1)
        
        return torch.cat(predictions, dim=1)
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Get attention weights for input sequence."""
        self.eval()
        with torch.no_grad():
            _, attention_weights = self.forward(x, return_attention=True)
        return attention_weights
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information."""
        return {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'bidirectional': self.bidirectional,
            'output_size': self.output_size,
            'total_parameters': self.count_parameters(),
            'attention_type': self.attention.attention_type,
            'attention_temperature': self.attention.temperature
        }


class PALSTMTrainer:
    """Training utilities for PA-LSTM model."""
    
    def __init__(self, model: PALSTM, device: torch.device = None):
        """
        Initialize trainer.
        
        Args:
            model: PA-LSTM model to train
            device: Device to train on (CPU/CUDA)
        """
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self, 
                   train_loader: torch.utils.data.DataLoader,
                   optimizer: torch.optim.Optimizer,
                   criterion: nn.Module) -> float:
        """Train model for one epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output.squeeze(), target)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        return total_loss / n_batches
    
    def validate(self, 
                val_loader: torch.utils.data.DataLoader,
                criterion: nn.Module) -> float:
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = criterion(output.squeeze(), target)
                total_loss += loss.item()
                n_batches += 1
        
        return total_loss / n_batches
    
    def save_model(self, filepath: str, optimizer: torch.optim.Optimizer = None):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'model_config': self.model.get_model_info(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        if optimizer:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        torch.save(checkpoint, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str, device: torch.device = None) -> 'PALSTMTrainer':
        """Load model from checkpoint."""
        checkpoint = torch.load(filepath, map_location=device)
        model_config = checkpoint['model_config']
        
        # Recreate model
        model = PALSTM(
            input_size=model_config['input_size'],
            hidden_size=model_config['hidden_size'],
            num_layers=model_config['num_layers'],
            dropout=model_config['dropout'],
            output_size=model_config['output_size'],
            bidirectional=model_config['bidirectional']
        )
        
        # Load state
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Create trainer
        trainer = cls(model, device)
        trainer.train_losses = checkpoint.get('train_losses', [])
        trainer.val_losses = checkpoint.get('val_losses', [])
        
        return trainer


def create_palstm_model(input_size: int, 
                       config: Dict[str, Any] = None,
                       device: torch.device = None) -> PALSTM:
    """
    Factory function to create PA-LSTM model with configuration.
    
    Args:
        input_size: Number of input features
        config: Model configuration dictionary
        device: Device to create model on
        
    Returns:
        Configured PA-LSTM model
    """
    default_config = {
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.1,
        'attention_type': 'additive',
        'attention_temperature': 1.0,
        'output_size': 1,
        'bidirectional': False
    }
    
    if config:
        default_config.update(config)
    
    model = PALSTM(input_size=input_size, **default_config)
    
    if device:
        model.to(device)
    
    return model


if __name__ == "__main__":
    # Example usage and testing
    torch.manual_seed(42)
    
    # Model parameters
    batch_size = 16
    seq_len = 10
    input_size = 8
    
    # Create model
    model = create_palstm_model(
        input_size=input_size,
        config={'hidden_size': 32, 'num_layers': 2, 'dropout': 0.1}
    )
    
    # Test forward pass
    x = torch.randn(batch_size, seq_len, input_size)
    output, attention = model(x, return_attention=True)
    
    print(f"Model info: {model.get_model_info()}")
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attention shape: {attention.shape}")
    print(f"Parameters: {model.count_parameters()}")
    
    # Test sequence prediction
    pred_seq = model.predict_sequence(x[:1], steps=5)
    print(f"Predicted sequence shape: {pred_seq.shape}")
