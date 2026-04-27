"""
Comprehensive evaluation system for battery health monitoring models.

Provides metrics calculation, RUL estimation, visualization generation,
and model comparison capabilities.
"""

import argparse
import os
import sys
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo

import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from data.loader import BatteryDataLoader
from preprocessing.preprocessing import create_battery_dataset
from models.palstm import PALSTM
from models.baselines import create_baseline_models, BaselineEvaluator
from utils.logger import setup_logger

logger = logging.getLogger(__name__)


class BatteryEvaluator:
    """
    Comprehensive evaluator for battery health monitoring models.
    
    Provides evaluation metrics, RUL prediction, attention analysis,
    and comprehensive visualizations for battery health models.
    """
    
    def __init__(self, 
                 figures_dir: str = "figures",
                 device: torch.device = None):
        """
        Initialize evaluator.
        
        Args:
            figures_dir: Directory to save generated figures
            device: Device for model evaluation
        """
        self.figures_dir = Path(figures_dir)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Results storage
        self.results = {}
        
        logger.info(f"BatteryEvaluator initialized with device: {self.device}")
    
    def load_model(self, model_path: str) -> PALSTM:
        """
        Load trained PA-LSTM model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint
            
        Returns:
            Loaded PA-LSTM model
        """
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            model_info = checkpoint['model_info']
            
            # Recreate model
            model = PALSTM(
                input_size=model_info['input_size'],
                hidden_size=model_info['hidden_size'],
                num_layers=model_info['num_layers'],
                dropout=model_info['dropout'],
                output_size=model_info['output_size'],
                bidirectional=model_info.get('bidirectional', False)
            )
            
            # Load state
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            logger.info(f"Model loaded from {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {e}")
            raise
    
    def evaluate_model(self,
                      model: torch.nn.Module,
                      X_test: np.ndarray,
                      y_test: np.ndarray,
                      model_name: str) -> Dict[str, float]:
        """
        Evaluate model performance with comprehensive metrics.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating {model_name}...")
        
        try:
            # Make predictions
            if isinstance(model, nn.Module):
                model.eval()
                with torch.no_grad():
                    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(self.device)
                    predictions = model(X_tensor).cpu().numpy().flatten()
            else:
                # Scikit-learn model
                predictions = model.predict(X_test)
            
            # Calculate comprehensive metrics
            metrics = self._calculate_metrics(y_test, predictions)
            
            # Store results
            self.results[model_name] = {
                'metrics': metrics,
                'predictions': predictions,
                'targets': y_test
            }
            
            logger.info(f"Evaluation completed for {model_name}: RMSE={metrics['rmse']:.4f}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            return {'error': str(e)}
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            metrics = {
                # Basic regression metrics
                'mse': float(mean_squared_error(y_true, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
                'mae': float(mean_absolute_error(y_true, y_pred)),
                'r2': float(r2_score(y_true, y_pred)),
                
                # Percentage errors
                'mape': float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-8))) * 100),
                'smape': float(np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100),
                
                # Additional metrics
                'max_error': float(np.max(np.abs(y_true - y_pred))),
                'std_error': float(np.std(y_true - y_pred)),
                
                # Directional accuracy (for trend prediction)
                'directional_accuracy': self._calculate_directional_accuracy(y_true, y_pred)
            }
            
        return metrics
    
    def _calculate_directional_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate directional accuracy for trend prediction."""
        if len(y_true) < 2:
            return 0.0
        
        # Calculate direction changes
        true_directions = np.sign(np.diff(y_true))
        pred_directions = np.sign(np.diff(y_pred))
        
        # Ignore zero directions
        valid_mask = (true_directions != 0) & (pred_directions != 0)
        if np.sum(valid_mask) == 0:
            return 0.0
        
        correct_directions = true_directions[valid_mask] == pred_directions[valid_mask]
        return float(np.mean(correct_directions) * 100)
    
    def estimate_rul(self,
                    model: PALSTM,
                    initial_sequence: np.ndarray,
                    nominal_capacity: float = 2.0,
                    failure_threshold: float = 0.7,
                    max_predictions: int = 200) -> Dict[str, Any]:
        """
        Estimate Remaining Useful Life (RUL) using iterative prediction.
        
        Args:
            model: Trained PA-LSTM model
            initial_sequence: Initial sequence for prediction (1, seq_len, features)
            nominal_capacity: Nominal battery capacity
            failure_threshold: Failure threshold as fraction of nominal capacity
            max_predictions: Maximum number of prediction steps
            
        Returns:
            Dictionary with RUL estimation results
        """
        logger.info("Estimating Remaining Useful Life (RUL)...")
        
        model.eval()
        failure_capacity = nominal_capacity * failure_threshold
        
        predictions = []
        current_sequence = initial_sequence.copy()
        
        with torch.no_grad():
            for step in range(max_predictions):
                # Make prediction
                X_tensor = torch.tensor(current_sequence, dtype=torch.float32).to(self.device)
                pred_capacity = model(X_tensor).cpu().numpy()[0, 0]
                
                predictions.append(pred_capacity)
                
                # Check if failure threshold reached
                if pred_capacity <= failure_capacity:
                    rul_cycles = step + 1
                    break
                
                # Update sequence for next prediction
                # Create new timestep with predicted capacity
                new_timestep = current_sequence[0, -1:, :].copy()
                new_timestep[0, 0] = pred_capacity  # Assume first feature is capacity
                
                # Slide window: remove first timestep, add new prediction
                current_sequence = np.concatenate([
                    current_sequence[:, 1:, :],
                    new_timestep.reshape(1, 1, -1)
                ], axis=1)
            else:
                # Maximum predictions reached without failure
                rul_cycles = max_predictions
                logger.warning(f"RUL estimation reached maximum predictions ({max_predictions}) without failure")
        
        # Calculate additional RUL metrics
        rul_results = {
            'rul_cycles': rul_cycles,
            'predicted_trajectory': predictions,
            'failure_threshold': failure_capacity,
            'nominal_capacity': nominal_capacity,
            'final_predicted_capacity': predictions[-1] if predictions else None,
            'capacity_at_failure': predictions[rul_cycles - 1] if rul_cycles <= len(predictions) else None,
            'degradation_rate': self._calculate_degradation_rate(predictions)
        }
        
        logger.info(f"RUL estimation completed: {rul_cycles} cycles")
        return rul_results
    
    def _calculate_degradation_rate(self, predictions: List[float]) -> float:
        """Calculate average degradation rate from predictions."""
        if len(predictions) < 2:
            return 0.0
        
        # Linear fit to estimate degradation rate
        cycles = np.arange(len(predictions))
        coeffs = np.polyfit(cycles, predictions, 1)
        return float(coeffs[0])  # Slope (capacity change per cycle)
    
    def calculate_rul_error(self,
                           predicted_rul: int,
                           actual_rul: int) -> Dict[str, float]:
        """Calculate RUL prediction error metrics."""
        absolute_error = abs(predicted_rul - actual_rul)
        relative_error = absolute_error / max(actual_rul, 1) * 100
        
        return {
            'absolute_error': float(absolute_error),
            'relative_error': float(relative_error),
            'predicted_rul': float(predicted_rul),
            'actual_rul': float(actual_rul)
        }
    
    def get_attention_weights(self,
                            model: PALSTM,
                            X_sample: np.ndarray) -> np.ndarray:
        """
        Extract attention weights from PA-LSTM model.
        
        Args:
            model: PA-LSTM model
            X_sample: Input sample (batch_size, seq_len, features)
            
        Returns:
            Attention weights (batch_size, seq_len)
        """
        model.eval()
        
        with torch.no_grad():
            X_tensor = torch.tensor(X_sample, dtype=torch.float32).to(self.device)
            _, attention_weights = model(X_tensor, return_attention=True)
            
        return attention_weights.cpu().numpy()
    
    def create_soh_prediction_plot(self,
                                  y_true: np.ndarray,
                                  y_pred: np.ndarray,
                                  model_name: str,
                                  save: bool = True) -> go.Figure:
        """
        Create SOH prediction comparison plot.
        
        Args:
            y_true: True SOH values
            y_pred: Predicted SOH values
            model_name: Name of the model
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        cycles = np.arange(len(y_true))
        
        fig = go.Figure()
        
        # True SOH
        fig.add_trace(go.Scatter(
            x=cycles,
            y=y_true,
            mode='lines+markers',
            name='True SOH',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=4)
        ))
        
        # Predicted SOH
        fig.add_trace(go.Scatter(
            x=cycles,
            y=y_pred,
            mode='lines+markers',
            name='Predicted SOH',
            line=dict(color='#ff7f0e', width=2, dash='dash'),
            marker=dict(size=4)
        ))
        
        # Failure threshold line
        if len(y_true) > 0:
            failure_threshold = 0.7 * np.max(y_true)
            fig.add_hline(
                y=failure_threshold,
                line_dash="dot",
                line_color="red",
                annotation_text=f"Failure Threshold ({failure_threshold:.2f})"
            )
        
        fig.update_layout(
            title=f'SOH Prediction Comparison - {model_name}',
            xaxis_title='Cycle',
            yaxis_title='State of Health (Ah)',
            template='plotly_white',
            width=800,
            height=500,
            hovermode='x unified'
        )
        
        if save:
            save_path = self.figures_dir / f'soh_prediction_{model_name.lower().replace(" ", "_")}.html'
            fig.write_html(save_path)
            logger.info(f"SOH prediction plot saved: {save_path}")
        
        return fig
    
    def create_rul_scatter_plot(self,
                               predicted_ruls: List[int],
                               actual_ruls: List[int],
                               model_names: List[str],
                               save: bool = True) -> go.Figure:
        """
        Create RUL prediction scatter plot.
        
        Args:
            predicted_ruls: List of predicted RUL values
            actual_ruls: List of actual RUL values
            model_names: List of model names
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        # Perfect prediction line
        max_rul = max(max(predicted_ruls), max(actual_ruls))
        fig.add_trace(go.Scatter(
            x=[0, max_rul],
            y=[0, max_rul],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash'),
            showlegend=True
        ))
        
        # Model predictions
        colors = px.colors.qualitative.Set1
        for i, (pred, actual, name) in enumerate(zip(predicted_ruls, actual_ruls, model_names)):
            fig.add_trace(go.Scatter(
                x=[actual],
                y=[pred],
                mode='markers',
                name=name,
                marker=dict(
                    size=10,
                    color=colors[i % len(colors)],
                    opacity=0.8
                ),
                text=[f'Model: {name}<br>Predicted: {pred}<br>Actual: {actual}'],
                hovertemplate='%{text}<extra></extra>'
            ))
        
        fig.update_layout(
            title='RUL Prediction Accuracy',
            xaxis_title='Actual RUL (cycles)',
            yaxis_title='Predicted RUL (cycles)',
            template='plotly_white',
            width=600,
            height=600,
            showlegend=True
        )
        
        if save:
            save_path = self.figures_dir / 'rul_scatter_plot.html'
            fig.write_html(save_path)
            logger.info(f"RUL scatter plot saved: {save_path}")
        
        return fig
    
    def create_attention_heatmap(self,
                               attention_weights: np.ndarray,
                               feature_names: Optional[List[str]] = None,
                               save: bool = True) -> go.Figure:
        """
        Create attention weights heatmap.
        
        Args:
            attention_weights: Attention weights (batch_size, seq_len)
            feature_names: Names of features (optional)
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        # Average attention weights across batch
        if len(attention_weights.shape) > 1:
            avg_attention = np.mean(attention_weights, axis=0)
        else:
            avg_attention = attention_weights
        
        # Create timestep labels
        timesteps = [f'T-{i}' for i in range(len(avg_attention)-1, -1, -1)]
        
        fig = go.Figure(data=go.Heatmap(
            z=avg_attention.reshape(1, -1),
            x=timesteps,
            y=['Attention Weight'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Weight")
        ))
        
        fig.update_layout(
            title='Attention Weights Heatmap',
            xaxis_title='Time Steps',
            yaxis_title='',
            template='plotly_white',
            width=800,
            height=200
        )
        
        if save:
            save_path = self.figures_dir / 'attention_heatmap.html'
            fig.write_html(save_path)
            logger.info(f"Attention heatmap saved: {save_path}")
        
        return fig
    
    def create_model_comparison_plot(self, save: bool = True) -> go.Figure:
        """
        Create comprehensive model comparison plot.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        if not self.results:
            logger.warning("No evaluation results available for comparison")
            return go.Figure()
        
        # Extract metrics for comparison
        models = list(self.results.keys())
        metrics_to_compare = ['rmse', 'mae', 'r2', 'mape']
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f'{metric.upper()}' for metric in metrics_to_compare],
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Plot each metric
        for i, metric in enumerate(metrics_to_compare):
            row = i // 2 + 1
            col = i % 2 + 1
            
            values = []
            for model in models:
                if 'error' not in self.results[model]:
                    values.append(self.results[model]['metrics'].get(metric, 0))
                else:
                    values.append(0)
            
            # Determine if lower is better
            color_scale = 'Reds' if metric != 'r2' else 'Greens'
            
            fig.add_trace(
                go.Bar(
                    x=models,
                    y=values,
                    name=metric.upper(),
                    marker_color=px.colors.sequential.Viridis[::len(models)][:len(models)],
                    showlegend=False
                ),
                row=row, col=col
            )
            
            # Update axes
            fig.update_xaxes(tickangle=45, row=row, col=col)
        
        fig.update_layout(
            title='Model Performance Comparison',
            template='plotly_white',
            width=1000,
            height=700,
            showlegend=False
        )
        
        if save:
            save_path = self.figures_dir / 'model_comparison.html'
            fig.write_html(save_path)
            logger.info(f"Model comparison plot saved: {save_path}")
        
        return fig
    
    def create_training_history_plot(self,
                                   training_history: Dict[str, List],
                                   save: bool = True) -> go.Figure:
        """
        Create training history visualization.
        
        Args:
            training_history: Training history dictionary
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=['Training/Validation Loss', 'Learning Rate'],
            vertical_spacing=0.15
        )
        
        epochs = training_history.get('epochs', [])
        
        # Loss plot
        if 'train_loss' in training_history:
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=training_history['train_loss'],
                    mode='lines',
                    name='Training Loss',
                    line=dict(color='#1f77b4')
                ),
                row=1, col=1
            )
        
        if 'val_loss' in training_history:
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=training_history['val_loss'],
                    mode='lines',
                    name='Validation Loss',
                    line=dict(color='#ff7f0e')
                ),
                row=1, col=1
            )
        
        # Learning rate plot
        if 'learning_rates' in training_history:
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=training_history['learning_rates'],
                    mode='lines',
                    name='Learning Rate',
                    line=dict(color='#2ca02c'),
                    yaxis='y2'
                ),
                row=2, col=1
            )
        
        fig.update_layout(
            title='Training History',
            template='plotly_white',
            width=800,
            height=600,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Epoch", row=2, col=1)
        fig.update_yaxes(title_text="Loss", row=1, col=1)
        fig.update_yaxes(title_text="Learning Rate", row=2, col=1)
        
        if save:
            save_path = self.figures_dir / 'training_history.html'
            fig.write_html(save_path)
            logger.info(f"Training history plot saved: {save_path}")
        
        return fig
    
    def generate_evaluation_report(self, output_path: str = None) -> str:
        """
        Generate comprehensive evaluation report.
        
        Args:
            output_path: Path to save the report
            
        Returns:
            Report as string
        """
        if not self.results:
            return "No evaluation results available."
        
        report_lines = []
        report_lines.append("# Battery Health Monitoring - Evaluation Report")
        report_lines.append("=" * 50)
        report_lines.append("")
        
        # Model comparison table
        report_lines.append("## Model Performance Comparison")
        report_lines.append("")
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, result in self.results.items():
            if 'error' not in result:
                metrics = result['metrics']
                comparison_data.append({
                    'Model': model_name,
                    'RMSE': f"{metrics['rmse']:.4f}",
                    'MAE': f"{metrics['mae']:.4f}",
                    'R²': f"{metrics['r2']:.4f}",
                    'MAPE': f"{metrics['mape']:.2f}%",
                    'Max Error': f"{metrics['max_error']:.4f}"
                })
        
        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            report_lines.append(df_comparison.to_string(index=False))
        
        report_lines.append("")
        report_lines.append("## Detailed Results")
        report_lines.append("")
        
        # Detailed results for each model
        for model_name, result in self.results.items():
            report_lines.append(f"### {model_name}")
            
            if 'error' in result:
                report_lines.append(f"Error: {result['error']}")
            else:
                metrics = result['metrics']
                report_lines.append(f"- RMSE: {metrics['rmse']:.4f}")
                report_lines.append(f"- MAE: {metrics['mae']:.4f}")
                report_lines.append(f"- R²: {metrics['r2']:.4f}")
                report_lines.append(f"- MAPE: {metrics['mape']:.2f}%")
                report_lines.append(f"- Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
            
            report_lines.append("")
        
        # Combine report
        report = "\n".join(report_lines)
        
        # Save report if path provided
        if output_path:
            report_path = Path(output_path)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(report_path, 'w') as f:
                f.write(report)
            
            logger.info(f"Evaluation report saved: {report_path}")
        
        return report
    
    def save_results_csv(self, output_path: str):
        """Save evaluation results to CSV file."""
        if not self.results:
            logger.warning("No results to save")
            return
        
        # Prepare data for CSV
        csv_data = []
        
        for model_name, result in self.results.items():
            if 'error' not in result:
                metrics = result['metrics']
                row = {'Model': model_name}
                row.update(metrics)
                csv_data.append(row)
        
        if csv_data:
            df = pd.DataFrame(csv_data)
            df.to_csv(output_path, index=False)
            logger.info(f"Results saved to CSV: {output_path}")


def main():
    """Main evaluation script with CLI interface."""
    parser = argparse.ArgumentParser(description='Evaluate battery health monitoring models')
    
    # Model parameters
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--data_path', type=str, default='data/raw/sample_battery.csv',
                       help='Path to test data')
    
    # Evaluation options
    parser.add_argument('--include_baselines', action='store_true',
                       help='Include baseline model evaluation')
    parser.add_argument('--estimate_rul', action='store_true',
                       help='Perform RUL estimation')
    parser.add_argument('--attention_analysis', action='store_true',
                       help='Perform attention weight analysis')
    
    # Output options
    parser.add_argument('--figures_dir', type=str, default='figures',
                       help='Directory to save figures')
    parser.add_argument('--output_report', type=str, default='evaluation_report.md',
                       help='Path to save evaluation report')
    parser.add_argument('--output_csv', type=str, default='evaluation_results.csv',
                       help='Path to save results CSV')
    
    # Data processing
    parser.add_argument('--window_size', type=int, default=15,
                       help='Sliding window size')
    parser.add_argument('--use_ceemdan', action='store_true',
                       help='Use CEEMDAN denoising')
    
    args = parser.parse_args()
    
    try:
        # Setup logging
        logger = setup_logger('evaluator', level='INFO')
        
        # Initialize evaluator
        evaluator = BatteryEvaluator(figures_dir=args.figures_dir)
        
        # Load and preprocess test data
        logger.info("Loading test data...")
        loader = BatteryDataLoader()
        
        if args.data_path.endswith('.csv'):
            df = loader.load_csv_data(args.data_path)
        else:
            df = loader.load_mat_data(args.data_path)
        
        # Create dataset
        dataset = create_battery_dataset(
            df=df,
            window_size=args.window_size,
            use_ceemdan=args.use_ceemdan,
            test_size=0.3,
            validation_size=0.1
        )
        
        # Load main model
        logger.info(f"Loading model from {args.model_path}...")
        model = evaluator.load_model(args.model_path)
        
        # Evaluate main model
        main_metrics = evaluator.evaluate_model(
            model, dataset['X_test'], dataset['y_test'], 'PA-LSTM'
        )
        
        # Create SOH prediction plot
        evaluator.create_soh_prediction_plot(
            dataset['y_test'],
            evaluator.results['PA-LSTM']['predictions'],
            'PA-LSTM'
        )
        
        # Attention analysis
        if args.attention_analysis:
            logger.info("Performing attention analysis...")
            sample_input = dataset['X_test'][:5]  # First 5 test samples
            attention_weights = evaluator.get_attention_weights(model, sample_input)
            evaluator.create_attention_heatmap(attention_weights)
        
        # RUL estimation
        if args.estimate_rul:
            logger.info("Estimating RUL...")
            # Use last sequence from test set
            last_sequence = dataset['X_test'][-1:] 
            rul_results = evaluator.estimate_rul(model, last_sequence)
            logger.info(f"Estimated RUL: {rul_results['rul_cycles']} cycles")
        
        # Baseline evaluation
        if args.include_baselines:
            logger.info("Evaluating baseline models...")
            
            input_size = dataset['X_train'].shape[2]
            baseline_models = create_baseline_models(
                input_size=input_size,
                window_size=args.window_size
            )
            
            # Quick training for baselines (simplified)
            for name, baseline_model in baseline_models.items():
                if isinstance(baseline_model, nn.Module):
                    # Skip PyTorch baselines for quick evaluation
                    # (would need proper training which takes time)
                    logger.info(f"Skipping {name} (requires training)")
                    continue
                else:
                    # Evaluate sklearn models
                    try:
                        baseline_model.fit(dataset['X_train'], dataset['y_train'])
                        evaluator.evaluate_model(
                            baseline_model, dataset['X_test'], dataset['y_test'], name
                        )
                    except Exception as e:
                        logger.error(f"Error with {name}: {e}")
        
        # Create comparison plots
        evaluator.create_model_comparison_plot()
        
        # Generate and save report
        report = evaluator.generate_evaluation_report(args.output_report)
        print("\n" + report)
        
        # Save results to CSV
        evaluator.save_results_csv(args.output_csv)
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
