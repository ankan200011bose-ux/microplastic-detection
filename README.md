Python
"""
Proof-of-Concept (PoC) Pipeline: Predictive Modeling of Microplastic Release
Note: In the absence of empirical laboratory datasets, synthetic data generation 
is utilized strictly to validate the machine learning architecture, feature 
encoding, and preprocessing pipeline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# 1. SYNTHETIC DATA GENERATION (Pipeline Validation)
# ==========================================
# Generates a simulated distribution based on literature heuristics to test pipeline mechanics.
# Heuristics derived from literature (e.g.,):
# - Temperature increases release exponentially.
# - pH extremes drive polymer degradation.
# - PC demonstrates higher stability (Tg) vs PP/PE/PET.

def generate_synthetic_data(n_samples=2000):
    np.random.seed(42)
    
    temps = np.random.randint(20, 100, n_samples) 
    ph_levels = np.random.uniform(3, 11, n_samples) 
    plastic_types = np.random.choice(['PP', 'PE', 'PET', 'PC'], n_samples)
    solutes = np.random.choice(['None', 'NaCl', 'Glucose'], n_samples)

    release_counts = []

    for t, ph, p_type, sol in zip(temps, ph_levels, plastic_types, solutes):
        temp_factor = (t / 20) ** 2.5 
        ph_factor = 1 + (abs(ph - 7) * 0.5)
        
        mat_factor = 0.5 if p_type == 'PC' else (1.2 if p_type == 'PP' else 1.0)
        sol_factor = 1.4 if sol == 'Glucose' else (1.1 if sol == 'NaCl' else 1.0)
            
        release = (50 * temp_factor * ph_factor * mat_factor * sol_factor) + np.random.normal(0, 50)
        release_counts.append(max(0, int(release)))

    return pd.DataFrame({
        'Temperature_C': temps,
        'pH_Level': ph_levels,
        'Plastic_Type': plastic_types,
        'Solute_Added': solutes,
        'Simulated_MP_Release': release_counts
    })

df = generate_synthetic_data()

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================
# Vectorize categorical variables for regression compatibility
df_processed = pd.get_dummies(df, columns=['Plastic_Type', 'Solute_Added'])

X = df_processed.drop('Simulated_MP_Release', axis=1)
y = df_processed['Simulated_MP_Release']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. ALGORITHM SELECTION & TRAINING
# ==========================================
# Utilizing a baseline Random Forest to capture non-linear interactions.
# Note for empirical deployment: Implement GridSearchCV/RandomizedSearchCV 
# for hyperparameter tuning and k-fold cross-validation.

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ==========================================
# 4. EVALUATION
# ==========================================
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"PoC Model Variance Explained (R2): {r2:.2f}")
print(f"PoC Mean Absolute Error: {mae:.2f} particles")

# ==========================================
# 5. INFERENCE & EXPOSURE CATEGORIZATION
# ==========================================

def predict_exposure_potential(temp, ph, plastic_type, solute):
    input_data = pd.DataFrame({
        'Temperature_C': [temp],
        'pH_Level': [ph],
        'Plastic_Type': [plastic_type],
        'Solute_Added': [solute]
    })
    
    input_processed = pd.get_dummies(input_data, columns=['Plastic_Type', 'Solute_Added'])
    input_processed = input_processed.reindex(columns=X.columns, fill_value=0)
    
    prediction = model.predict(input_processed)[0]
    
    # Exposure tiers assigned heuristically for demonstration; 
    # empirical thresholds require toxicological validation.
    if prediction < 500:
        exposure_tier = "BASELINE EXPOSURE"
    elif prediction < 1500:
        exposure_tier = "MODERATE EXPOSURE POTENTIAL"
    else:
        exposure_tier = "ELEVATED EXPOSURE POTENTIAL"
        
    return prediction, exposure_tier

case_temp, case_ph, case_plastic, case_solute = 85, 5.5, "PP", "NaCl"
pred_count, exposure = predict_exposure_potential(case_temp, case_ph, case_plastic, case_solute)

print("-" * 50)
print(f"Scenario: {case_solute} solution at {case_temp}°C (pH {case_ph}) in {case_plastic}")
print(f"Predicted MP Release: {int(pred_count)} particles/Liter")
print(f"Assessment: {exposure}")
