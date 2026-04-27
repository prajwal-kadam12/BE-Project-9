"""
Battery data preprocessing utilities including normalization, 
sliding window generation, and feature engineering.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, List, Union
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
import logging

from .ceemdan import CEEMDANProcessor

logger = logging.getLogger(__name__)


class BatteryPreprocessor:
    """
    Comprehensive battery data preprocessing pipeline.
    
    Features:
    - CEEMDAN denoising
    - Multiple scaling options
    - Feature engineering
    - Data validation
    """
    
    def __init__(self, 
                 scaler_type: str = 'minmax',
                 use_ceemdan: bool = True,
                 ceemdan_method: str = 'auto',
                 random_state: int = 42):
        """
        Initialize preprocessor.
        
        Args:
            scaler_type: Type of scaler ('minmax', 'standard', 'robust')
            use_ceemdan: Whether to apply CEEMDAN denoising
            ceemdan_method: CEEMDAN method to use
            random_state: Random seed for reproducibility
        """
        self.scaler_type = scaler_type
        self.use_ceemdan = use_ceemdan
        self.random_state = random_state
        
        # Initialize scaler
        if scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        
        # Initialize CEEMDAN processor
        if use_ceemdan:
            self.ceemdan_processor = CEEMDANProcessor(method=ceemdan_method)
        else:
            self.ceemdan_processor = None
        
        self.is_fitted = False
        self.feature_columns = None
        self.preprocessing_stats = {}
        
    def fit_transform(self, df: pd.DataFrame, target_column: str = 'capacity') -> pd.DataFrame:
        """
        Fit preprocessor and transform data.
        
        Args:
            df: Input DataFrame with battery data
            target_column: Column to use as target variable
            
        Returns:
            Preprocessed DataFrame
        """
        df_processed = df.copy()
        
        # Validate input data
        self._validate_input(df_processed, target_column)
        
        # Apply CEEMDAN denoising if enabled
        if self.use_ceemdan and self.ceemdan_processor:
            logger.info("Applying CEEMDAN denoising...")
            denoised_series, ceemdan_metadata = self.ceemdan_processor.denoise_capacity_signal(
                df_processed[target_column]
            )
            df_processed[f'{target_column}_denoised'] = denoised_series
            self.preprocessing_stats['ceemdan'] = ceemdan_metadata
        else:
            df_processed[f'{target_column}_denoised'] = df_processed[target_column]
        
        # Feature engineering
        df_processed = self._engineer_features(df_processed, target_column)
        
        # Prepare features for scaling
        feature_columns = self._get_feature_columns(df_processed, target_column)
        self.feature_columns = feature_columns
        
        # Fit and transform scaler
        df_processed[feature_columns] = self.scaler.fit_transform(df_processed[feature_columns])
        
        self.is_fitted = True
        
        # Store preprocessing statistics
        self.preprocessing_stats.update({
            'scaler_type': self.scaler_type,
            'feature_columns': feature_columns,
            'n_samples': len(df_processed),
            'target_column': target_column
        })
        
        logger.info(f"Preprocessing complete. Features: {len(feature_columns)}, Samples: {len(df_processed)}")
        return df_processed
    
    def transform(self, df: pd.DataFrame, target_column: str = 'capacity') -> pd.DataFrame:
        """
        Transform new data using fitted preprocessor.
        
        Args:
            df: Input DataFrame
            target_column: Target column name
            
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        df_processed = df.copy()
        
        # Apply CEEMDAN denoising if enabled
        if self.use_ceemdan and self.ceemdan_processor:
            denoised_series, _ = self.ceemdan_processor.denoise_capacity_signal(
                df_processed[target_column]
            )
            df_processed[f'{target_column}_denoised'] = denoised_series
        else:
            df_processed[f'{target_column}_denoised'] = df_processed[target_column]
        
        # Feature engineering
        df_processed = self._engineer_features(df_processed, target_column)
        
        # Transform features
        if self.feature_columns:
            available_features = [col for col in self.feature_columns if col in df_processed.columns]
            df_processed[available_features] = self.scaler.transform(df_processed[available_features])
        
        return df_processed
    
    def _validate_input(self, df: pd.DataFrame, target_column: str):
        """Validate input data."""
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found")
        
        if df[target_column].isna().all():
            raise ValueError("Target column contains only NaN values")
        
        # Check for minimum number of samples
        if len(df) < 5:
            raise ValueError("Insufficient data: need at least 5 samples")
    
    def _engineer_features(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """
        Engineer additional features from raw data.
        
        Args:
            df: Input DataFrame
            target_column: Target column name
            
        Returns:
            DataFrame with additional features
        """
        df_features = df.copy()
        
        # Capacity-based features
        denoised_col = f'{target_column}_denoised'
        if denoised_col in df_features.columns:
            capacity = df_features[denoised_col]
            
            # Capacity degradation rate (first difference)
            df_features['capacity_diff'] = capacity.diff().fillna(0)
            
            # Cumulative capacity loss
            if len(capacity) > 0:
                initial_capacity = capacity.iloc[0]
                df_features['capacity_loss'] = initial_capacity - capacity
                df_features['capacity_retention'] = capacity / initial_capacity
            
            # Rolling statistics
            window_size = min(5, len(df_features) // 3)
            if window_size >= 2:
                df_features['capacity_rolling_mean'] = capacity.rolling(window_size, min_periods=1).mean()
                df_features['capacity_rolling_std'] = capacity.rolling(window_size, min_periods=1).std().fillna(0)
        
        # Cycle-based features
        if 'cycle' in df_features.columns:
            df_features['cycle_normalized'] = df_features['cycle'] / df_features['cycle'].max()
            df_features['cycle_squared'] = df_features['cycle'] ** 2
        
        # Additional sensor features if available
        for col in ['voltage_mean', 'current_mean', 'temperature']:
            if col in df_features.columns:
                # Deviation from mean
                col_mean = df_features[col].mean()
                df_features[f'{col}_deviation'] = df_features[col] - col_mean
                
                # Rolling statistics
                if window_size >= 2:
                    df_features[f'{col}_rolling_mean'] = df_features[col].rolling(
                        window_size, min_periods=1).mean()
        
        # Fill any remaining NaN values
        df_features = df_features.fillna(method='forward').fillna(method='backward').fillna(0)
        
        return df_features
    
    def _get_feature_columns(self, df: pd.DataFrame, target_column: str) -> List[str]:
        """Get list of feature columns to scale."""
        exclude_cols = [target_column, 'cycle']  # Don't scale original target and cycle
        
        # Include all numeric columns except excluded ones
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        feature_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        return feature_cols
    
    def get_preprocessing_info(self) -> Dict:
        """Get information about preprocessing steps."""
        return self.preprocessing_stats.copy()


class SlidingWindowGenerator:
    """
    Generate sliding window sequences for time-series supervised learning.
    
    Creates (X, y) pairs where X is a sequence of features and y is the target value.
    """
    
    def __init__(self, 
                 window_size: int = 10,
                 step_size: int = 1,
                 forecast_horizon: int = 1):
        """
        Initialize sliding window generator.
        
        Args:
            window_size: Number of timesteps in each window
            step_size: Step size between windows
            forecast_horizon: Number of steps ahead to predict
        """
        self.window_size = window_size
        self.step_size = step_size
        self.forecast_horizon = forecast_horizon
        
    def generate_sequences(self, 
                          df: pd.DataFrame, 
                          target_column: str = 'capacity_denoised',
                          feature_columns: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate sliding window sequences.
        
        Args:
            df: Input DataFrame with time-series data
            target_column: Column to predict
            feature_columns: Columns to use as features (if None, uses all numeric)
            
        Returns:
            Tuple of (X, y) where X is (n_samples, window_size, n_features) and y is (n_samples,)
        """
        if len(df) < self.window_size + self.forecast_horizon:
            raise ValueError(f"Insufficient data: need at least {self.window_size + self.forecast_horizon} samples")
        
        # Determine feature columns
        if feature_columns is None:
            feature_columns = [col for col in df.select_dtypes(include=[np.number]).columns 
                             if col != target_column]
        
        # Validate target column
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found")
        
        # Extract data
        feature_data = df[feature_columns].values
        target_data = df[target_column].values
        
        X_sequences = []
        y_sequences = []
        
        # Generate sliding windows
        for i in range(0, len(df) - self.window_size - self.forecast_horizon + 1, self.step_size):
            # Input sequence (window_size timesteps)
            X_seq = feature_data[i:i + self.window_size]
            
            # Target value (forecast_horizon steps ahead)
            y_val = target_data[i + self.window_size + self.forecast_horizon - 1]
            
            X_sequences.append(X_seq)
            y_sequences.append(y_val)
        
        X = np.array(X_sequences)
        y = np.array(y_sequences)
        
        logger.info(f"Generated {len(X)} sequences: X{X.shape}, y{y.shape}")
        return X, y
    
    def train_test_split(self, 
                        X: np.ndarray, 
                        y: np.ndarray, 
                        test_size: float = 0.2,
                        validation_size: float = 0.1,
                        random_state: int = 42) -> Tuple[np.ndarray, ...]:
        """
        Split sequences into train/validation/test sets.
        
        Args:
            X: Input sequences
            y: Target values
            test_size: Proportion of data for testing
            validation_size: Proportion of remaining data for validation
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=False
        )
        
        # Second split: separate train and validation
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, shuffle=False
        )
        
        logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def get_config(self) -> Dict:
        """Get generator configuration."""
        return {
            'window_size': self.window_size,
            'step_size': self.step_size,
            'forecast_horizon': self.forecast_horizon
        }


def create_battery_dataset(df: pd.DataFrame, 
                          window_size: int = 10,
                          test_size: float = 0.2,
                          validation_size: float = 0.1,
                          use_ceemdan: bool = True,
                          scaler_type: str = 'minmax',
                          random_state: int = 42) -> Dict:
    """
    Create complete battery dataset for training.
    
    Args:
        df: Raw battery DataFrame
        window_size: Sliding window size
        test_size: Test set proportion
        validation_size: Validation set proportion
        use_ceemdan: Whether to use CEEMDAN denoising
        scaler_type: Type of scaler to use
        random_state: Random seed
        
    Returns:
        Dictionary containing processed datasets and metadata
    """
    # Initialize preprocessor
    preprocessor = BatteryPreprocessor(
        scaler_type=scaler_type,
        use_ceemdan=use_ceemdan,
        random_state=random_state
    )
    
    # Preprocess data
    df_processed = preprocessor.fit_transform(df)
    
    # Initialize sliding window generator
    window_gen = SlidingWindowGenerator(
        window_size=window_size,
        step_size=1,
        forecast_horizon=1
    )
    
    # Generate sequences
    X, y = window_gen.generate_sequences(df_processed, target_column='capacity_denoised')
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = window_gen.train_test_split(
        X, y, test_size=test_size, validation_size=validation_size, random_state=random_state
    )
    
    # Prepare dataset
    dataset = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'preprocessor': preprocessor,
        'window_generator': window_gen,
        'raw_data': df,
        'processed_data': df_processed,
        'feature_columns': preprocessor.feature_columns,
        'preprocessing_stats': preprocessor.get_preprocessing_info()
    }
    
    logger.info("Battery dataset creation complete")
    return dataset


if __name__ == "__main__":
    # Example usage
    from ..data.loader import BatteryDataLoader
    
    # Load sample data
    loader = BatteryDataLoader()
    df = loader.load_nasa_battery('B0005')
    
    # Create dataset
    dataset = create_battery_dataset(
        df, 
        window_size=15,
        use_ceemdan=True,
        scaler_type='minmax'
    )
    
    print("Dataset shapes:")
    for key, value in dataset.items():
        if isinstance(value, np.ndarray):
            print(f"{key}: {value.shape}")
        elif hasattr(value, 'shape'):
            print(f"{key}: {value.shape}")
    
    print(f"\nFeatures: {dataset['feature_columns']}")
    print(f"Preprocessing stats: {dataset['preprocessing_stats']}")
