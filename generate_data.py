import pandas as pd
import numpy as np
import os

# Create necessary directories
directories = [
    "logs",
    "models_saved",
    "figures",
    "data/raw",
    "data/processed"
]

for directory in directories:
    os.makedirs(directory, exist_ok=True)
    print(f"Directory verified/created: {directory}")

# Generate sample battery cycle data
if not os.path.exists("data/raw/sample_battery.csv"):
    print("generating sample data...")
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
else:
    print("Sample data already exists.")
