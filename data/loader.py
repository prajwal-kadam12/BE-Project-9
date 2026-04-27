"""
NASA Battery Dataset Loader

Supports loading NASA Lithium-Ion Battery datasets (B0005, B0006, B0018)
from both MAT and CSV formats with robust error handling.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import h5py
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class BatteryDataLoader:
    """
    Robust battery dataset loader supporting NASA datasets and custom formats.
    
    Supports:
    - NASA MAT file format (B0005, B0006, B0018)
    - CSV format with configurable column mapping
    - Data validation and cleaning
    - Multiple battery loading and merging
    """
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # NASA dataset metadata
        self.nasa_batteries = {
            'B0005': {'nominal_capacity': 2.0, 'end_of_life_cycle': 168},
            'B0006': {'nominal_capacity': 2.0, 'end_of_life_cycle': 168},
            'B0018': {'nominal_capacity': 1.85, 'end_of_life_cycle': 132}
        }
        
    def load_csv_data(self, 
                     file_path: Union[str, Path],
                     column_mapping: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """
        Load battery data from CSV file.
        
        Args:
            file_path: Path to CSV file
            column_mapping: Optional mapping of CSV columns to standard names
            
        Returns:
            DataFrame with standardized columns
        """
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded CSV data: {file_path}, shape: {df.shape}")
            
            # Default column mapping
            default_mapping = {
                'cycle': 'cycle',
                'capacity': 'capacity',
                'voltage_mean': 'voltage_mean',
                'current_mean': 'current_mean',
                'temperature': 'temperature'
            }
            
            if column_mapping:
                default_mapping.update(column_mapping)
            
            # Rename columns to standard format
            available_cols = set(df.columns)
            mapping_to_use = {k: v for k, v in default_mapping.items() 
                            if k in available_cols}
            
            df = df.rename(columns={v: k for k, v in mapping_to_use.items()})
            
            # Ensure required columns exist
            required_cols = ['cycle', 'capacity']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            return self._validate_and_clean_data(df)
            
        except Exception as e:
            logger.error(f"Error loading CSV data from {file_path}: {e}")
            raise
    
    def load_mat_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load NASA battery data from MAT file.
        
        Args:
            file_path: Path to MAT file
            
        Returns:
            DataFrame with battery cycle data
        """
        try:
            with h5py.File(file_path, 'r') as f:
                # NASA MAT files have specific structure
                battery_name = Path(file_path).stem
                
                # Navigate the MAT file structure
                if battery_name in f:
                    battery_data = f[battery_name]
                    cycle_data = battery_data['cycle']
                    
                    cycles = []
                    capacities = []
                    voltages = []
                    currents = []
                    temperatures = []
                    
                    for i in range(len(cycle_data)):
                        cycle_ref = cycle_data[i][0]
                        cycle_obj = f[cycle_ref]
                        
                        # Extract capacity (discharge capacity)
                        if 'data' in cycle_obj:
                            data_ref = cycle_obj['data'][0][0]
                            data_obj = f[data_ref]
                            
                            if 'summary' in data_obj:
                                summary_ref = data_obj['summary'][0][0]
                                summary_obj = f[summary_ref]
                                
                                # Capacity is typically in summary
                                if 'QDischarge' in summary_obj:
                                    capacity = summary_obj['QDischarge'][0][0]
                                    capacities.append(capacity)
                                    cycles.append(i + 1)
                                    
                                    # Extract other measurements if available
                                    voltages.append(summary_obj.get('V_mean', [3.7])[0][0] if 'V_mean' in summary_obj else 3.7)
                                    currents.append(summary_obj.get('I_mean', [1.5])[0][0] if 'I_mean' in summary_obj else 1.5)
                                    temperatures.append(summary_obj.get('T_mean', [25])[0][0] if 'T_mean' in summary_obj else 25)
                    
                    df = pd.DataFrame({
                        'cycle': cycles,
                        'capacity': capacities,
                        'voltage_mean': voltages,
                        'current_mean': currents,
                        'temperature': temperatures
                    })
                    
                    logger.info(f"Loaded MAT data: {file_path}, shape: {df.shape}")
                    return self._validate_and_clean_data(df)
                    
                else:
                    raise ValueError(f"Battery {battery_name} not found in MAT file")
                    
        except Exception as e:
            logger.error(f"Error loading MAT data from {file_path}: {e}")
            # Fallback: try loading as CSV if MAT fails
            logger.info("Attempting to load as CSV fallback...")
            try:
                return self.load_csv_data(file_path)
            except:
                raise ValueError(f"Could not load {file_path} as MAT or CSV format")
    
    def load_nasa_battery(self, battery_name: str) -> pd.DataFrame:
        """
        Load specific NASA battery dataset.
        
        Args:
            battery_name: Name of battery (B0005, B0006, B0018)
            
        Returns:
            DataFrame with battery data
        """
        if battery_name not in self.nasa_batteries:
            raise ValueError(f"Unknown battery: {battery_name}. Available: {list(self.nasa_batteries.keys())}")
        
        # Try different file extensions
        for ext in ['.mat', '.csv']:
            file_path = self.data_dir / f"{battery_name}{ext}"
            if file_path.exists():
                if ext == '.mat':
                    return self.load_mat_data(file_path)
                else:
                    return self.load_csv_data(file_path)
        
        # If no file found, generate sample data for demo
        logger.warning(f"No data file found for {battery_name}. Generating sample data...")
        return self._generate_sample_data(battery_name)
    
    def load_multiple_batteries(self, battery_names: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Load multiple battery datasets.
        
        Args:
            battery_names: List of battery names to load
            
        Returns:
            Dictionary mapping battery names to DataFrames
        """
        results = {}
        for battery_name in battery_names:
            try:
                results[battery_name] = self.load_nasa_battery(battery_name)
                logger.info(f"Successfully loaded {battery_name}")
            except Exception as e:
                logger.error(f"Failed to load {battery_name}: {e}")
        
        return results
    
    def _validate_and_clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean battery data.
        
        Args:
            df: Raw battery DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Remove duplicates
        df = df.drop_duplicates(subset=['cycle'])
        
        # Sort by cycle
        df = df.sort_values('cycle').reset_index(drop=True)
        
        # Remove invalid capacities
        df = df[df['capacity'] > 0].copy()
        
        # Fill missing values with interpolation
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
        
        # Ensure cycle starts from 1
        if df['cycle'].min() != 1:
            df['cycle'] = df['cycle'] - df['cycle'].min() + 1
        
        logger.info(f"Data validation complete. Final shape: {df.shape}")
        return df
    
    def _generate_sample_data(self, battery_name: str) -> pd.DataFrame:
        """
        Generate sample battery data for demonstration.
        
        Args:
            battery_name: Name of battery to generate data for
            
        Returns:
            Sample DataFrame
        """
        np.random.seed(42)
        metadata = self.nasa_batteries.get(battery_name, {'nominal_capacity': 2.0, 'end_of_life_cycle': 150})
        
        cycles = np.arange(1, metadata['end_of_life_cycle'] + 1)
        nominal_capacity = metadata['nominal_capacity']
        
        # Simulate realistic capacity degradation
        degradation_rate = 0.002
        capacity = nominal_capacity * (1 - degradation_rate * cycles)
        
        # Add noise and realistic patterns
        noise = np.random.normal(0, 0.02, len(cycles))
        capacity += noise
        
        # Add periodic drops to simulate real battery behavior
        for i in range(10, len(capacity)):
            if i % 25 == 0:
                capacity[i] *= 0.98
        
        # Ensure capacity doesn't go below threshold
        capacity = np.maximum(capacity, 0.5)
        
        df = pd.DataFrame({
            'cycle': cycles,
            'capacity': capacity,
            'voltage_mean': 3.7 + np.random.normal(0, 0.1, len(cycles)),
            'current_mean': 1.5 + np.random.normal(0, 0.2, len(cycles)),
            'temperature': 25 + np.random.normal(0, 5, len(cycles))
        })
        
        logger.info(f"Generated sample data for {battery_name}: {df.shape}")
        return df
    
    def get_battery_metadata(self, battery_name: str) -> Dict:
        """Get metadata for specific battery."""
        return self.nasa_batteries.get(battery_name, {})
    
    def save_processed_data(self, df: pd.DataFrame, filename: str):
        """Save processed data to CSV."""
        output_path = self.data_dir.parent / "processed" / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Saved processed data to {output_path}")


if __name__ == "__main__":
    # Example usage
    loader = BatteryDataLoader()
    
    # Load single battery
    try:
        data = loader.load_nasa_battery('B0005')
        print(f"Loaded B0005 data: {data.shape}")
        print(data.head())
    except Exception as e:
        print(f"Error: {e}")
    
    # Load multiple batteries
    batteries = loader.load_multiple_batteries(['B0005', 'B0006', 'B0018'])
    for name, df in batteries.items():
        print(f"{name}: {len(df)} cycles")
