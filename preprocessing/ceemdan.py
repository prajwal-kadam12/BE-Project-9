"""
CEEMDAN (Complete Ensemble Empirical Mode Decomposition with Adaptive Noise) 
preprocessing for battery SOH signal denoising.

Includes fallback mechanisms for environments where PyEMD is unavailable.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
import logging
from scipy import signal
import warnings

# Try to import PyEMD, fallback to alternatives if unavailable
try:
    from PyEMD import CEEMDAN, EEMD
    PYEMD_AVAILABLE = True
except ImportError:
    PYEMD_AVAILABLE = False
    warnings.warn("PyEMD not available. Using fallback denoising methods.")

logger = logging.getLogger(__name__)


class CEEMDANProcessor:
    """
    CEEMDAN-based signal denoising processor with fallback mechanisms.
    
    Provides multiple denoising strategies:
    1. CEEMDAN (preferred) - Complete EEMD with Adaptive Noise
    2. EEMD (fallback) - Ensemble Empirical Mode Decomposition
    3. Savitzky-Golay (fallback) - Polynomial smoothing
    4. Moving average (last resort) - Simple smoothing
    """
    
    def __init__(self, 
                 method: str = 'auto',
                 trials: int = 50,
                 epsilon: float = 0.005,
                 ext_EMD: Optional[dict] = None):
        """
        Initialize CEEMDAN processor.
        
        Args:
            method: Denoising method ('ceemdan', 'eemd', 'savgol', 'moving_avg', 'auto')
            trials: Number of trials for EMD methods
            epsilon: Noise standard deviation for EMD methods
            ext_EMD: Additional parameters for EMD methods
        """
        self.method = method
        self.trials = trials
        self.epsilon = epsilon
        self.ext_EMD = ext_EMD or {}
        
        # Automatically select best available method
        if method == 'auto':
            self.method = self._select_best_method()
        
        logger.info(f"Initialized CEEMDAN processor with method: {self.method}")
    
    def _select_best_method(self) -> str:
        """Select the best available denoising method."""
        if PYEMD_AVAILABLE:
            return 'ceemdan'
        else:
            return 'savgol'
    
    def decompose_signal(self, signal_data: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Decompose signal using selected method.
        
        Args:
            signal_data: 1D array of signal values
            
        Returns:
            Tuple of (denoised_signal, components)
        """
        if len(signal_data) < 10:
            logger.warning("Signal too short for decomposition. Returning original signal.")
            return signal_data.copy(), [signal_data.copy()]
        
        try:
            if self.method == 'ceemdan':
                return self._ceemdan_decompose(signal_data)
            elif self.method == 'eemd':
                return self._eemd_decompose(signal_data)
            elif self.method == 'savgol':
                return self._savgol_denoise(signal_data)
            elif self.method == 'moving_avg':
                return self._moving_average_denoise(signal_data)
            else:
                raise ValueError(f"Unknown denoising method: {self.method}")
                
        except Exception as e:
            logger.error(f"Decomposition failed with {self.method}: {e}")
            # Fall back to simpler method
            logger.info("Falling back to moving average denoising...")
            return self._moving_average_denoise(signal_data)
    
    def _ceemdan_decompose(self, signal_data: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """CEEMDAN decomposition."""
        if not PYEMD_AVAILABLE:
            raise ImportError("PyEMD not available for CEEMDAN")
        
        try:
            ceemdan = CEEMDAN(trials=self.trials, epsilon=self.epsilon, ext_EMD=self.ext_EMD)
            imfs = ceemdan(signal_data)
            
            # Reconstruct signal without high-frequency noise
            # Keep first few IMFs and residue, discard noisy high-frequency components
            n_imfs_to_keep = min(3, len(imfs) - 1)  # Keep low-frequency components
            denoised = np.sum(imfs[:n_imfs_to_keep], axis=0) + imfs[-1]  # Add residue
            
            logger.info(f"CEEMDAN decomposition complete: {len(imfs)} IMFs")
            return denoised, imfs
            
        except Exception as e:
            logger.error(f"CEEMDAN failed: {e}")
            raise
    
    def _eemd_decompose(self, signal_data: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """EEMD decomposition (fallback)."""
        if not PYEMD_AVAILABLE:
            raise ImportError("PyEMD not available for EEMD")
        
        try:
            eemd = EEMD(trials=self.trials, noise_width=self.epsilon, ext_EMD=self.ext_EMD)
            eIMFs = eemd(signal_data)
            
            # Reconstruct without noise
            n_imfs_to_keep = min(3, len(eIMFs) - 1)
            denoised = np.sum(eIMFs[:n_imfs_to_keep], axis=0) + eIMFs[-1]
            
            logger.info(f"EEMD decomposition complete: {len(eIMFs)} eIMFs")
            return denoised, eIMFs
            
        except Exception as e:
            logger.error(f"EEMD failed: {e}")
            raise
    
    def _savgol_denoise(self, signal_data: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Savitzky-Golay filter denoising."""
        try:
            # Determine appropriate window length (must be odd and < signal length)
            window_length = min(11, len(signal_data) // 4)
            if window_length % 2 == 0:
                window_length += 1
            window_length = max(window_length, 3)
            
            # Apply Savitzky-Golay filter
            denoised = signal.savgol_filter(signal_data, window_length, polyorder=2)
            
            # Create pseudo-components for consistency
            residual = signal_data - denoised
            components = [denoised, residual]
            
            logger.info(f"Savitzky-Golay denoising complete: window={window_length}")
            return denoised, components
            
        except Exception as e:
            logger.error(f"Savitzky-Golay failed: {e}")
            raise
    
    def _moving_average_denoise(self, signal_data: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Simple moving average denoising."""
        try:
            window_size = min(5, len(signal_data) // 4)
            window_size = max(window_size, 1)
            
            # Apply moving average
            denoised = np.convolve(signal_data, np.ones(window_size) / window_size, mode='same')
            
            # Create pseudo-components
            residual = signal_data - denoised
            components = [denoised, residual]
            
            logger.info(f"Moving average denoising complete: window={window_size}")
            return denoised, components
            
        except Exception as e:
            logger.error(f"Moving average failed: {e}")
            # Last resort: return original signal
            return signal_data.copy(), [signal_data.copy()]
    
    def denoise_capacity_signal(self, capacity_data: pd.Series) -> Tuple[pd.Series, dict]:
        """
        Denoise battery capacity signal.
        
        Args:
            capacity_data: Pandas Series of capacity values
            
        Returns:
            Tuple of (denoised_series, metadata)
        """
        # Convert to numpy array
        signal_array = capacity_data.values
        
        # Decompose signal
        denoised_signal, components = self.decompose_signal(signal_array)
        
        # Create denoised series with original index
        denoised_series = pd.Series(denoised_signal, index=capacity_data.index, name='capacity_denoised')
        
        # Prepare metadata
        metadata = {
            'method': self.method,
            'original_std': np.std(signal_array),
            'denoised_std': np.std(denoised_signal),
            'noise_reduction': 1 - (np.std(denoised_signal) / np.std(signal_array)),
            'n_components': len(components)
        }
        
        logger.info(f"Denoising complete. Noise reduction: {metadata['noise_reduction']:.2%}")
        return denoised_series, metadata
    
    def get_noise_analysis(self, original: np.ndarray, denoised: np.ndarray) -> dict:
        """
        Analyze noise reduction performance.
        
        Args:
            original: Original signal
            denoised: Denoised signal
            
        Returns:
            Dictionary with noise analysis metrics
        """
        noise = original - denoised
        
        analysis = {
            'snr_improvement': 20 * np.log10(np.std(original) / np.std(noise)),
            'mse': np.mean((original - denoised) ** 2),
            'correlation': np.corrcoef(original, denoised)[0, 1],
            'noise_power': np.var(noise),
            'signal_power': np.var(denoised)
        }
        
        return analysis


def demo_ceemdan_processor():
    """Demonstration of CEEMDAN processor functionality."""
    import matplotlib.pyplot as plt
    
    # Generate synthetic battery capacity signal with noise
    np.random.seed(42)
    cycles = np.arange(1, 101)
    true_capacity = 2.0 * (1 - 0.003 * cycles)  # Linear degradation
    noise = np.random.normal(0, 0.05, len(cycles))  # Measurement noise
    observed_capacity = true_capacity + noise
    
    # Create processor
    processor = CEEMDANProcessor(method='auto')
    
    # Denoise signal
    capacity_series = pd.Series(observed_capacity, index=cycles, name='capacity')
    denoised_series, metadata = processor.denoise_capacity_signal(capacity_series)
    
    # Print results
    print("CEEMDAN Denoising Results:")
    print(f"Method used: {metadata['method']}")
    print(f"Noise reduction: {metadata['noise_reduction']:.2%}")
    print(f"Components: {metadata['n_components']}")
    
    # Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(cycles, observed_capacity, 'b-', alpha=0.7, label='Noisy Signal')
    plt.plot(cycles, denoised_series.values, 'r-', linewidth=2, label='Denoised Signal')
    plt.plot(cycles, true_capacity, 'g--', linewidth=2, label='True Signal')
    plt.xlabel('Cycle')
    plt.ylabel('Capacity (Ah)')
    plt.title('CEEMDAN Denoising Example')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    demo_ceemdan_processor()
