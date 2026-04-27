# Battery Health Monitoring System - Replit Configuration

## Overview

This is a production-ready system for monitoring the State of Health (SOH) and predicting the Remaining Useful Life (RUL) of Lithium-Ion batteries using advanced neural networks. The system implements a PA-LSTM (Particle Swarm Optimization + Attention + LSTM) architecture with CEEMDAN signal denoising, providing both a training pipeline and an interactive web interface for battery health analysis.

The system processes NASA Lithium-Ion Battery datasets (B0005, B0006, B0018) and can handle custom battery data through CSV imports. It uses sophisticated signal processing techniques to denoise battery health signals and employs attention mechanisms to focus on the most relevant temporal patterns for accurate predictions.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Data Layer
- **Data Loading**: Modular loader supporting both NASA MAT files and CSV formats with configurable column mapping
- **Storage Structure**: Raw data in `data/raw/`, processed datasets cached for performance
- **Validation**: Robust error handling and data validation to ensure data quality before processing

### Signal Processing Pipeline
- **CEEMDAN Denoising**: Primary denoising using Complete Ensemble Empirical Mode Decomposition with Adaptive Noise (PyEMD library)
- **Fallback Strategy**: Multi-tier fallback system (CEEMDAN → EEMD → Savitzky-Golay → Moving Average) for environments where PyEMD is unavailable
- **Rationale**: Battery SOH signals are noisy; CEEMDAN separates signal from noise effectively without losing critical temporal patterns
- **Normalization**: Supports MinMax, Standard, and Robust scaling to prepare data for neural network training

### Feature Engineering
- **Sliding Window Generator**: Converts time-series SOH data into supervised learning format with configurable window sizes
- **Input Shape**: (batch_size, window_size, num_features) suitable for LSTM processing
- **Design Decision**: Sliding windows capture temporal dependencies essential for predicting future battery degradation

### Neural Network Architecture (PA-LSTM)

**Core Model Components**:
1. **Multi-layer LSTM Encoder**: Extracts sequential features from windowed battery data
2. **Attention Mechanism**: Weights timesteps and features to identify critical degradation patterns
   - Supports additive, multiplicative, and scaled dot-product attention
   - Provides interpretability through attention weight visualization
3. **Regression Head**: Linear layer outputting single SOH prediction value

**Architecture Rationale**: 
- LSTMs capture long-term battery degradation patterns
- Attention improves accuracy by focusing on critical degradation events
- The combination outperforms simpler RNN/LSTM baselines

**Baseline Models** (for comparison):
- Simple LSTM without attention
- Vanilla RNN
- Bayesian Ridge Regression (fallback for RVM when sklearn-rvm unavailable)

### Optimization Strategy

**Particle Swarm Optimization (PSO)**:
- Automatically tunes hyperparameters: hidden_size, window_size, batch_size, learning_rate
- Uses pyswarms library with configurable swarm size and iterations
- Minimizes validation RMSE as objective function
- **Rationale**: PSO efficiently explores hyperparameter space without exhaustive grid search, finding near-optimal configurations faster

**Training Configuration**:
- Adam optimizer with ReduceLROnPlateau scheduler
- Early stopping to prevent overfitting
- Model checkpointing saves best performing models
- Supports both CPU and CUDA device execution

### Incremental Learning System

**Purpose**: Allows fine-tuning on newly collected battery cycle data without full retraining

**Implementation**:
- Low learning rate fine-tuning
- Optional experience replay buffer to prevent catastrophic forgetting
- Incremental data appending with validation
- **Use Case**: Battery monitoring systems receive new data continuously; incremental learning maintains accuracy without expensive retraining

### RUL Prediction Logic

**Algorithm**:
1. Start from most recent battery cycle
2. Iteratively predict next-cycle SOH using trained model
3. Continue until predicted SOH ≤ 0.7 × nominal_capacity (end-of-life threshold)
4. Count prediction steps = estimated RUL in cycles

**Evaluation Metrics**:
- RMSE for SOH predictions (primary accuracy metric)
- RUL Error: |predicted_RUL - actual_RUL| in cycles
- R² score for model fit quality

### Web Interface (Streamlit)

**Architecture**: Multi-page application with interactive components
- Battery data upload and selection
- Real-time SOH prediction with visualization
- CEEMDAN denoising visualization showing decomposed IMFs
- Attention weight heatmaps for model interpretability
- Plotly-based interactive plots for exploration
- **Battery Health Check Guide**: Comprehensive step-by-step guide for checking battery health on Windows/macOS/Linux

**Design Pattern**: Modular callback-based UI with session state management for multi-step workflows

**Battery Health Guide Features** (Added Oct 2025):
- 8-step comprehensive guide for battery health checking
- OS-specific instructions for Windows, macOS, and Linux
- Data collection templates and best practices
- External tool recommendations and resource links
- Integration instructions for using collected data with the prediction system
- Battery maintenance tips and optimization advice

**Analysis Section Enhancements** (Added Oct 2025):
- Battery Health % calculation: (Current Capacity / Design Capacity) × 100
- Wear Level calculation: 100 - Battery Health %
- Discharge Rate analysis: Δ% / ΔTime per cycle
- Trend visualizations:
  - Battery Health % vs Cycle with threshold indicators (Good: 80%, Fair: 70%)
  - Discharge Rate vs Cycle with fill visualization
  - Capacity vs Cycle trend analysis
- Real-time health status indicators (Good/Fair/Poor with color coding)

**Mobile Diagnostics — USB-only Workflow** (Updated Apr 2026):
- The Mobile Diagnostics page is now USB-only (Manual Entry and Demo modes removed at user request).
- Cloud servers cannot reach USB devices, so the page guides the user to run a self-contained companion script on their own laptop: `tools/fetch_mobile_battery.py`.
- The script is fully standalone (no project imports required). It uses `adb` for Android and `pymobiledevice3` for iPhone; it handles both sync and async pymobiledevice3 versions, returns clean error JSON when no device is found, and saves to `battery.json` with `-o`.
- Two tabs (Android USB / iPhone USB) each show platform-specific setup steps, a download button for the script, and paste/upload widgets that parse the JSON and feed it into the lifespan estimator with brand, age and daily-cycle context.
- The status-aware battery care guidance still auto-renders below every check.

**Predictions Section Enhancements** (Added Oct 2025):
- Linear Regression prediction: Health = m × Cycle + c
- Polynomial Regression options (Degree 2 and 3) for non-linear degradation patterns
- Interactive regression model selection with R² and RMSE metrics
- Future health prediction with configurable forecast horizon (10-200 cycles)
- RUL estimation using regression models with failure threshold detection
- Runtime prediction formula: Time Remaining = (Current% - Threshold%) / Discharge Rate
- Visual comparison of actual data, fitted model, and future predictions
- Integration with PA-LSTM model for advanced neural network predictions

### Logging and Monitoring

**Structure**: Centralized logging utility with configurable levels
- Console output for development
- File logging for production tracking
- Separate logs for training, evaluation, and PSO tuning
- **Location**: `logs/` directory with timestamped files

### Configuration Management

**Format**: YAML/JSON configuration files with dataclass validation
- Separate configs for: Database, Model, Preprocessing, Training
- Environment variable support for sensitive data (database credentials)
- Type-safe configuration loading with validation
- **Rationale**: Separates configuration from code, enabling easy experimentation and deployment customization

### Module Organization

**Structure**:
```
/data - Data loading and dataset management
/preprocessing - CEEMDAN, normalization, windowing
/models - PA-LSTM, attention layers, baseline models
/optimization - PSO hyperparameter tuning
/training - Training loops, incremental learning
/evaluation - Metrics calculation, RUL estimation, visualization
/app - Streamlit web interface
/utils - Logging, configuration, shared utilities
```

**Design Philosophy**: Clear separation of concerns with minimal inter-module dependencies, facilitating testing and maintenance

## External Dependencies

### Core Machine Learning Libraries
- **PyTorch**: Neural network framework for PA-LSTM implementation
- **NumPy/Pandas**: Data manipulation and numerical computations
- **scikit-learn**: Preprocessing (scalers), baseline models (Bayesian Ridge), metrics

### Signal Processing
- **PyEMD**: CEEMDAN/EEMD implementation for signal denoising
  - Fallback: SciPy signal processing if PyEMD unavailable
- **SciPy**: Savitzky-Golay filtering, signal utilities

### Optimization
- **pyswarms**: Particle Swarm Optimization for hyperparameter tuning
  - Falls back to random/grid search if unavailable

### Visualization
- **Plotly**: Interactive plots for web interface (SOH curves, attention heatmaps)
- **Matplotlib/Seaborn**: Static plots for training reports
- **Plotly Express**: Simplified plotting API

### Web Interface
- **Streamlit**: Web application framework for interactive battery monitoring dashboard

### Data Formats
- **h5py**: Loading NASA MAT files (HDF5 format)
- **PyYAML**: Configuration file parsing

### Optional Dependencies
- **sklearn-rvm**: Relevance Vector Machine baseline (optional, has Bayesian Ridge fallback)

### Development/Logging
- **Python logging**: Built-in logging with custom formatters
- **pathlib**: Cross-platform path handling

### Database (Future Extension)
- Configuration includes database settings (PostgreSQL-ready) for storing historical predictions and battery metadata, though not currently implemented in core functionality