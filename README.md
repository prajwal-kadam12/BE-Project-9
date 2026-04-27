# Neural Network-based SOH Monitoring and RUL Prediction of Lithium-Ion Batteries

A production-ready system for battery State of Health (SOH) monitoring and Remaining Useful Life (RUL) prediction using advanced neural networks with attention mechanisms and particle swarm optimization.

## 🎯 Project Overview

This project implements a comprehensive battery health monitoring system that:
- Loads NASA Lithium-Ion Battery datasets (B0005, B0006, B0018)
- Denoises SOH signals using CEEMDAN (Complete Ensemble Empirical Mode Decomposition with Adaptive Noise)
- Trains a PA-LSTM model (Particle Swarm Optimization + Attention + LSTM)
- Provides hyperparameter optimization using PSO
- Supports incremental learning for new battery cycle data
- Offers interactive web interface for predictions and visualizations

## 🔬 Technical Features

### Signal Processing
- **CEEMDAN Denoising**: Advanced signal decomposition for noise reduction
- **Sliding Window**: Time-series preparation for supervised learning
- **Normalization**: MinMax/Standard scaling options

### Neural Network Architecture
- **PA-LSTM**: Multi-layer LSTM with attention mechanism
- **Attention Layer**: Weights timesteps and features for better predictions
- **Regression Head**: Direct SOH prediction output

### Optimization
- **PSO Tuning**: Automated hyperparameter optimization (hidden units, window size, batch size)
- **Incremental Learning**: Fine-tuning with new cycle data

### Baseline Models
- Simple LSTM (without attention)
- Vanilla RNN
- Bayesian Ridge Regression (fallback for RVM)

## 📊 Evaluation Metrics

- **RMSE**: Root Mean Square Error for SOH predictions
- **RUL Error**: Absolute error in remaining useful life estimation
- **Visualizations**: Actual vs predicted curves, attention heatmaps

## 🚀 Quick Start

### Installation
```bash
pip install -r requirements.txt
