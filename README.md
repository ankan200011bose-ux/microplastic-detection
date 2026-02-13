# microplastic-detection
Since we do not have the raw dataset file from the researchers, this code includes a Synthetic Data Generator step. This generator creates a dataset based on the specific relationships found in a research paper(e.g., higher temperature = higher release, alkaline/acidic pH = higher degradation).
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder

# ==========================================
# 1. SYNTHETIC DATA GENERATION (Based on Research Paper Logic)
# ==========================================
# The paper [cite: 74-545] states:
# - Temperature (20-95C) increases release significantly.
# - pH extremes (Acidic < 7, Alkaline > 7) increase degradation.
# - PP, PE, PET degrade more than PC (PC has high Tg).
# - Glucose/Salt accelerates degradation.

def generate_synthetic_data(n_samples=2000):
    np.random.seed(42)
    
    # Random Inputs
    temps = np.random.randint(20, 100, n_samples) # Temperature 20C to 100C
    ph_levels = np.random.uniform(3, 11, n_samples) # pH 3 to 11
    plastic_types = np.random.choice(['PP', 'PE', 'PET', 'PC'], n_samples)
    solutes = np.random.choice(['None', 'NaCl', 'Glucose'], n_samples)
    
    release_counts = []
    
    # Logic to calculate "Release" based on paper findings
    for t, ph, p_type, sol in zip(temps, ph_levels, plastic_types, solutes):
        base_release = 0
        
        # Temperature Factor (Exponential increase)
        # Paper: 25C -> 95C caused massive increase
        temp_factor = (t / 20) ** 2.5 
        
        # pH Factor (U-shaped curve)
        # Paper[cite: 351]: Deviating from pH 7 increases charge/degradation
        ph_diff = abs(ph - 7)
        ph_factor = 1 + (ph_diff * 0.5)
        
        # Material Factor
        # Paper: PC is more stable due to high Tg. PP/PE/PET degrade faster.
        if p_type == 'PC':
            mat_factor = 0.5 # Low release
        elif p_type == 'PP':
            mat_factor = 1.2 # High release [cite: 294]
        else:
            mat_factor = 1.0
            
        # Solute Factor
        # Paper[cite: 418]: Glucose intensifies degradation
        if sol == 'Glucose':
            sol_factor = 1.4
        elif sol == 'NaCl':
            sol_factor = 1.1 # [cite: 404] Synergistic effect
        else:
            sol_factor = 1.0
            
        # Calculate final synthetic "MP Release Count" (particles/Liter)
        # Base random noise included
        release = (50 * temp_factor * ph_factor * mat_factor * sol_factor) + np.random.normal(0, 50)
        release_counts.append(max(0, int(release))) # Ensure no negative numbers

    # Create DataFrame
    df = pd.DataFrame({
        'Temperature_C': temps,
        'pH_Level': ph_levels,
        'Plastic_Type': plastic_types,
        'Solute_Added': solutes,
        'Predicted_MP_Release_Count': release_counts
    })
    
    return df

# Generate the dataset
df = generate_synthetic_data()
print("Sample of Generated Data (First 5 rows):")
print(df.head())
print("-" * 50)

# ==========================================
# 2. DATA PREPROCESSING (Vectorization)
# ==========================================

# Convert categorical text data (PP, Glucose) into numbers (Vectors) using One-Hot Encoding
df_processed = pd.get_dummies(df, columns=['Plastic_Type', 'Solute_Added'])

# Define Features (X) and Target (y)
X = df_processed.drop('Predicted_MP_Release_Count', axis=1)
y = df_processed['Predicted_MP_Release_Count']

# Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. ALGORITHM SELECTION & TRAINING
# ==========================================

# Using Random Forest Regressor (Handles non-linear relationships well)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model Training Completed.")
print("-" * 50)

# ==========================================
# 4. EVALUATION
# ==========================================

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate Metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Model Accuracy (R-Squared Score): {r2:.2f} (1.0 is perfect)")
print(f"Mean Absolute Error: {mae:.2f} particles")

# Visualization: Predicted vs Actual
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2) # Perfect prediction line
plt.xlabel("Actual MP Release (Synthetic Ground Truth)")
plt.ylabel("AI Predicted MP Release")
plt.title("Evaluation: Actual vs Predicted Microplastic Release")
plt.show()

# ==========================================
# 5. PREDICTION INTERFACE (User Input)
# ==========================================

def predict_release(temp, ph, plastic_type, solute):
    # Create a dataframe for the single input
    input_data = pd.DataFrame({
        'Temperature_C': [temp],
        'pH_Level': [ph],
        'Plastic_Type': [plastic_type],
        'Solute_Added': [solute]
    })
    
    # Process the input exactly like training data (One-Hot Encoding)
    input_processed = pd.get_dummies(input_data, columns=['Plastic_Type', 'Solute_Added'])
    
    # Align columns with the training data (fill missing columns with 0)
    input_processed = input_processed.reindex(columns=X.columns, fill_value=0)
    
    # Predict
    prediction = model.predict(input_processed)[0]
    
    # Risk Classification
    if prediction < 500:
        risk = "LOW RISK"
    elif prediction < 1500:
        risk = "MODERATE RISK"
    else:
        risk = "HIGH CARCINOGENIC RISK"
        
    return prediction, risk

print("-" * 50)
print("LIVE PREDICTION TEST:")
# Example Case: Heating Soup (Salt + Acidic) in a PP container
case_temp = 85
case_ph = 5.5
case_plastic = "PP"
case_solute = "NaCl"

pred_count, risk_level = predict_release(case_temp, case_ph, case_plastic, case_solute)

print(f"Scenario: Heating {case_solute} solution at {case_temp}°C (pH {case_ph}) in {case_plastic}")
print(f"Predicted Microplastic Release: {int(pred_count)} particles/Liter")
print(f"Safety Assessment: {risk_level}")
