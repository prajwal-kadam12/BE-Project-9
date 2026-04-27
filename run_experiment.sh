#!/bin/bash

# Neural Network-based SOH Monitoring Demo Script
echo "🔋 Starting Battery Health Monitoring Demo..."

# Create necessary directories
mkdir -p logs models_saved figures data/raw data/processed

echo "📁 Created directory structure"

# Download sample data (if not exists)
if [ ! -f "data/raw/sample_battery.csv" ]; then
    echo "📊 Generating sample battery data..."
    python -c "
import pandas as pd
import numpy as np

# Generate sample battery cycle data
np.random.seed(42)
cycles = np.arange(1, 201)
nominal_capacity = 2.0
degradation_rate = 0.002

# Simulate capacity degradation with noise
capacity = nominal_capacity * (1 - degradation_rate * cycles) + np.random.normal(0, 0.02, len(cycles))
capacity = np.maximum(capacity, 0.5)  # Minimum capacity

# Add some realistic noise patterns
for i in range(10, len(capacity)):
    if i % 20 == 0:
        capacity[i] *= 0.98  # Periodic drops

df = pd.DataFrame({
    'cycle': cycles,
    'capacity': capacity,
    'voltage_mean': 3.7 + np.random.normal(0, 0.1, len(cycles)),
    'current_mean': 1.5 + np.random.normal(0, 0.2, len(cycles)),
    'temperature': 25 + np.random.normal(0, 5, len(cycles))
})

df.to_csv('data/raw/sample_battery.csv', index=False)
print('Sample data generated: data/raw/sample_battery.csv')
"
fi

# Run quick training
echo "🚀 Starting quick training mode..."
python training/train.py --mode quick --epochs 5 --data_path data/raw/sample_battery.csv

# Run evaluation
echo "📊 Evaluating models..."
python evaluation/eval.py --model_path models_saved/palstm_quick.pth --data_path data/raw/sample_battery.csv

# Start Streamlit app
echo "🌐 Launching Streamlit web interface..."
echo "📱 Open your browser to view the application"
echo "🔗 Local URL: http://localhost:5001"

streamlit run app/streamlit_app.py --server.port 5001 --server.address 0.0.0.0
