# =====================================================
# Flask Application for Revenue Prediction with Q-Learning
# =====================================================
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from collections import defaultdict
from flask import Flask, request, jsonify
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for trained models
models = {}
panel_data = None
# Store the bin edges from training for consistent discretization
training_bin_edges = {}

# =====================================================
# Custom discretization function
# =====================================================
def discretize_value(value, bin_edges):
    """Discretize a single value using pre-computed bin edges"""
    if pd.isna(value):
        return 0
    
    for i in range(len(bin_edges) - 1):
        if bin_edges[i] <= value < bin_edges[i + 1]:
            return i
    return len(bin_edges) - 2  # Return last bin if value >= last edge

# =====================================================
# Load and prepare data on startup
# =====================================================
def load_and_prepare_data():
    global models, panel_data, training_bin_edges
    
    print("Loading and preparing data...")
    
    # Load data
    df = pd.read_csv("data_revenue.csv")
    df["county_id"] = df.index
    
    # Reshape to panel (2019–2022)
    years = range(2019, 2023)
    records = []
    
    for _, row in df.iterrows():
        for y in years:
            records.append({
                "county_id": row["county_id"],
                "year": y,
                "geo_size": row["geo_size"],
                "population": row[f"pop{str(y)[-2:]}"],
                "poverty": row[f"pov{str(y)[-2:]}"],
                "y": row[f"y_{str(y)[-2:]}"]
            })
    
    panel = pd.DataFrame(records)
    
    # Rule-based state variables
    osr_cols = [f"OSR{i}" for i in range(14, 26)]
    dev_cols = [f"Dev{i}" for i in range(14, 26)]
    
    df["OSR_avg"] = df[osr_cols].mean(axis=1)
    df["DEV_avg"] = df[dev_cols].mean(axis=1)
    
    panel = panel.merge(
        df[["county_id", "OSR_avg", "DEV_avg"]],
        on="county_id",
        how="left"
    )
    
    # Poverty dynamics
    panel["poverty_prev"] = panel.groupby("county_id")["poverty"].shift(1)
    panel["delta_poverty"] = panel["poverty_prev"] - panel["poverty"]
    panel["delta_poverty"] = panel["delta_poverty"].fillna(0)
    
    # Equal share (alpha)
    panel["y"] = panel["y"].astype(float)
    alpha = np.log1p(panel["y"]).mean()
    panel["alpha"] = alpha
    
    X = panel[["population", "poverty", "geo_size"]]
    y = np.log1p(panel["y"])
    y_star = y - alpha
    
    # Train–test split
    X_train, X_test, y_train, y_test, ystar_train, ystar_test = train_test_split(
        X, y, y_star,
        test_size=0.20,
        random_state=42
    )
    
    # Scaling
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # STAGE 1 — Linear baseline
    lin = LinearRegression()
    lin.fit(X_train_s, ystar_train)
    
    # STAGE 3 — Hybrid ML (MLP residuals)
    mlp = MLPRegressor(
        hidden_layer_sizes=(50, 50),
        max_iter=1000,
        random_state=42,
        early_stopping=True
    )
    mlp.fit(X_train_s, ystar_train - lin.predict(X_train_s))
    
    # Store test data for Q-learning
    y_pred_lin = alpha + lin.predict(X_test_s)
    panel_test = panel.loc[X_test.index].copy()
    panel_test["y_linear"] = y_pred_lin
    
    # Hybrid predictions
    resid_pred = mlp.predict(X_test_s)
    panel_test["y_hybrid"] = y_pred_lin + resid_pred
    
    # Q-learning setup
    actions = [-0.05, 0.0, 0.05]
    alpha_rl = 0.1
    gamma = 0.9
    episodes = 30
    action_idx = {a: i for i, a in enumerate(actions)}
    
    # Store bin edges from training data for consistent discretization
    training_bin_edges["OSR"] = pd.qcut(panel_test["OSR_avg"], 3, retbins=True)[1]
    training_bin_edges["DEV"] = pd.qcut(panel_test["DEV_avg"], 3, retbins=True)[1]
    training_bin_edges["POV"] = pd.qcut(panel_test["delta_poverty"], 3, retbins=True)[1]
    
    # Discretized state variables using training bin edges
    panel_test["OSR_bin"] = pd.cut(panel_test["OSR_avg"], 
                                   bins=training_bin_edges["OSR"], 
                                   labels=False, include_lowest=True)
    panel_test["DEV_bin"] = pd.cut(panel_test["DEV_avg"], 
                                   bins=training_bin_edges["DEV"], 
                                   labels=False, include_lowest=True)
    panel_test["POV_bin"] = pd.cut(panel_test["delta_poverty"], 
                                   bins=training_bin_edges["POV"], 
                                   labels=False, include_lowest=True)
    
    state_cols = ["OSR_bin", "DEV_bin", "POV_bin"]
    
    # Reward function
    panel_test["reward"] = (
        0.4 * panel_test["delta_poverty"]
        + 0.3 * panel_test["OSR_avg"]
        + 0.3 * panel_test["DEV_avg"]
    )
    
    # Q-table
    Q = defaultdict(lambda: np.zeros(len(actions)))
    
    # Training loop
    for _ in range(episodes):
        for _, row in panel_test.iterrows():
            state = tuple([int(row[col]) for col in state_cols])
            action = np.random.choice(actions)
            a_idx = action_idx[action]
            
            reward = row["reward"]
            next_state = state
            
            Q[state][a_idx] += alpha_rl * (
                reward + gamma * np.max(Q[next_state]) - Q[state][a_idx]
            )
    
    # Store models and data
    models = {
        'scaler': scaler,
        'linear_model': lin,
        'mlp_model': mlp,
        'alpha': alpha,
        'q_table': Q,
        'actions': actions,
        'state_cols': state_cols,
        'bin_edges': training_bin_edges
    }
    
    panel_data = panel_test
    
    print("Data preparation complete!")
    print(f"Alpha value: {alpha:.4f}")
    print(f"Q-table size: {len(Q)}")
    return True

# =====================================================
# Helper function to get best action from Q-table
# =====================================================
def get_best_action(state_tuple):
    """Get best action from Q-table for given state"""
    Q = models['q_table']
    actions = models['actions']
    
    # Ensure state tuple is hashable and exists
    state = tuple(int(x) for x in state_tuple)
    
    if state in Q:
        return actions[np.argmax(Q[state])]
    else:
        # Find closest state in Q-table
        min_distance = float('inf')
        best_action = 0.0
        
        for existing_state in Q.keys():
            if len(existing_state) == len(state):
                distance = sum((a - b) ** 2 for a, b in zip(state, existing_state))
                if distance < min_distance:
                    min_distance = distance
                    best_action = actions[np.argmax(Q[existing_state])]
        
        return best_action

# =====================================================
# Discretize new values using training bin edges
# =====================================================
def discretize_new_value(value, feature_name):
    """Discretize a single value for prediction"""
    if feature_name not in models.get('bin_edges', {}):
        return 0
    
    bin_edges = models['bin_edges'][feature_name]
    
    # Handle edge cases
    if pd.isna(value):
        return 0
    
    # Find which bin the value falls into
    for i in range(len(bin_edges) - 1):
        if bin_edges[i] <= value <= bin_edges[i + 1]:
            return i
    
    # If value is outside bins, return closest bin
    if value < bin_edges[0]:
        return 0
    else:
        return len(bin_edges) - 2

# =====================================================
# Safe prediction function
# =====================================================
def safe_expm1(value):
    """Safe version of expm1 that handles edge cases"""
    try:
        result = np.expm1(value)
        # Ensure non-negative revenue
        return max(result, 0.0)
    except:
        return 0.0

# =====================================================
# API Endpoints
# =====================================================
@app.route('/')
def home():
    return jsonify({
        "message": "Revenue Prediction API with Q-Learning",
        "endpoints": {
            "predict": "/predict (POST)",
            "q_learning_action": "/q_action (POST)",
            "full_pipeline": "/full_pipeline (POST)",
            "model_info": "/model_info (GET)"
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction for a single county"""
    try:
        data = request.get_json()
        
        # Extract features with validation
        required_fields = ['population', 'poverty', 'geo_size']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        population = float(data['population'])
        poverty = float(data['poverty'])
        geo_size = float(data['geo_size'])
        
        # Validate inputs
        if population <= 0 or poverty < 0 or geo_size <= 0:
            return jsonify({"error": "Input values must be positive"}), 400
        
        # Prepare input
        X = np.array([[population, poverty, geo_size]])
        X_scaled = models['scaler'].transform(X)
        
        # Make predictions
        alpha = models['alpha']
        
        # Linear prediction
        y_linear = alpha + models['linear_model'].predict(X_scaled)[0]
        
        # Hybrid prediction (linear + MLP)
        residual = models['mlp_model'].predict(X_scaled)[0]
        y_hybrid = y_linear + residual
        
        # Convert from log scale back to original (with safety)
        revenue_linear = safe_expm1(y_linear)
        revenue_hybrid = safe_expm1(y_hybrid)
        
        return jsonify({
            "linear_prediction": float(revenue_linear),
            "hybrid_prediction": float(revenue_hybrid),
            "log_linear": float(y_linear),
            "log_hybrid": float(y_hybrid),
            "alpha_used": float(alpha),
            "residual": float(residual)
        })
    
    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 400

@app.route('/q_action', methods=['POST'])
def get_q_learning_action():
    """Get Q-learning recommended action for a state"""
    try:
        data = request.get_json()
        
        # Extract state variables
        osr_avg = float(data.get('osr_avg', 0))
        dev_avg = float(data.get('dev_avg', 0))
        delta_poverty = float(data.get('delta_poverty', 0))
        
        # Discretize state using training bin edges
        osr_bin = discretize_new_value(osr_avg, "OSR")
        dev_bin = discretize_new_value(dev_avg, "DEV")
        pov_bin = discretize_new_value(delta_poverty, "POV")
        
        # Get best action from Q-table
        state_tuple = (osr_bin, dev_bin, pov_bin)
        action = get_best_action(state_tuple)
        
        # Calculate reward for this state
        reward = 0.4 * delta_poverty + 0.3 * osr_avg + 0.3 * dev_avg
        
        return jsonify({
            "recommended_action": float(action),
            "action_explanation": f"Adjust revenue prediction by {action*100:.1f}%",
            "state": {
                "osr_bin": int(osr_bin),
                "dev_bin": int(dev_bin),
                "pov_bin": int(pov_bin),
                "original_values": {
                    "osr_avg": float(osr_avg),
                    "dev_avg": float(dev_avg),
                    "delta_poverty": float(delta_poverty)
                }
            },
            "state_reward": float(reward)
        })
    
    except Exception as e:
        return jsonify({"error": f"Q-learning error: {str(e)}"}), 400

@app.route('/full_pipeline', methods=['POST'])
def full_pipeline():
    """Complete pipeline: prediction + Q-learning action"""
    try:
        data = request.get_json()
        
        # Step 1: Make revenue prediction
        required_fields = ['population', 'poverty', 'geo_size']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        population = float(data['population'])
        poverty = float(data['poverty'])
        geo_size = float(data['geo_size'])
        
        # Validate inputs
        if population <= 0 or poverty < 0 or geo_size <= 0:
            return jsonify({"error": "Input values must be positive"}), 400
        
        X = np.array([[population, poverty, geo_size]])
        X_scaled = models['scaler'].transform(X)
        
        # Hybrid prediction
        alpha = models['alpha']
        y_linear = alpha + models['linear_model'].predict(X_scaled)[0]
        residual = models['mlp_model'].predict(X_scaled)[0]
        y_hybrid = y_linear + residual
        revenue_hybrid = safe_expm1(y_hybrid)
        
        # Step 2: Get Q-learning action (if state variables provided)
        osr_avg = float(data.get('osr_avg', 0))
        dev_avg = float(data.get('dev_avg', 0))
        delta_poverty = float(data.get('delta_poverty', 0))
        
        # Discretize state
        osr_bin = discretize_new_value(osr_avg, "OSR")
        dev_bin = discretize_new_value(dev_avg, "DEV")
        pov_bin = discretize_new_value(delta_poverty, "POV")
        
        # Get action
        state_tuple = (osr_bin, dev_bin, pov_bin)
        action = get_best_action(state_tuple)
        
        # Step 3: Apply action to prediction
        revenue_adjusted = revenue_hybrid * (1 + action)
        
        # Determine action reason
        action_reason = "No adjustment"
        if action > 0:
            action_reason = "Increase due to favorable conditions"
        elif action < 0:
            action_reason = "Decrease due to unfavorable conditions"
        
        return jsonify({
            "initial_prediction": float(revenue_hybrid),
            "q_learning_action": float(action),
            "adjusted_prediction": float(revenue_adjusted),
            "adjustment_percent": float(action * 100),
            "state_analysis": {
                "osr_level": ["low", "medium", "high"][min(osr_bin, 2)],
                "dev_level": ["low", "medium", "high"][min(dev_bin, 2)],
                "poverty_trend": ["worsening", "stable", "improving"][min(pov_bin, 2)],
                "action_reason": action_reason
            },
            "model_details": {
                "alpha": float(alpha),
                "log_prediction": float(y_hybrid),
                "residual": float(residual)
            }
        })
    
    except Exception as e:
        return jsonify({"error": f"Pipeline error: {str(e)}"}), 400

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get information about trained models"""
    try:
        q_table = models.get('q_table', {})
        bin_edges = models.get('bin_edges', {})
        
        # Get sample states from Q-table
        sample_states = list(q_table.keys())[:5] if q_table else []
        
        info = {
            "models_trained": list(models.keys()),
            "q_table_size": len(q_table),
            "alpha_value": float(models.get('alpha', 0)),
            "available_actions": models.get('actions', []),
            "bin_edges_info": {
                feature: {
                    "min": float(edges[0]),
                    "max": float(edges[-1]),
                    "num_bins": len(edges) - 1
                }
                for feature, edges in bin_edges.items()
            },
            "sample_states": [list(state) for state in sample_states],
            "status": "ready"
        }
        return jsonify(info)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# =====================================================
# Health check endpoint
# =====================================================
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "models_loaded": len(models) > 0,
        "timestamp": pd.Timestamp.now().isoformat()
    })

# =====================================================
# Initialize application
# =====================================================
if __name__ == '__main__':
    print("Initializing Revenue Prediction API...")
    
    # Load data and train models
    if os.path.exists("data_revenue.csv"):
        try:
            load_and_prepare_data()
            print("✅ Models trained successfully!")
        except Exception as e:
            print(f"❌ Error during model training: {e}")
            print("Starting with demo mode...")
            # Initialize with dummy models for demo
            models = {
                'scaler': StandardScaler(),
                'linear_model': LinearRegression(),
                'mlp_model': MLPRegressor(),
                'alpha': 10.0,
                'q_table': {},
                'actions': [-0.05, 0.0, 0.05],
                'state_cols': [],
                'bin_edges': {
                    'OSR': [0, 10, 20, 30],
                    'DEV': [0, 20, 40, 60],
                    'POV': [-10, 0, 10, 20]
                }
            }
    else:
        print("⚠️ Warning: data_revenue.csv not found.")
        print("Starting in demo mode with dummy models...")
        # Initialize with dummy models
        models = {
            'scaler': StandardScaler(),
            'linear_model': LinearRegression(),
            'mlp_model': MLPRegressor(),
            'alpha': 10.0,
            'q_table': {},
            'actions': [-0.05, 0.0, 0.05],
            'state_cols': [],
            'bin_edges': {
                'OSR': [0, 10, 20, 30],
                'DEV': [0, 20, 40, 60],
                'POV': [-10, 0, 10, 20]
            }
        }
    
    # Run the application
    print("\n" + "="*50)
    print("🚀 API Server Ready!")
    print("="*50)
    print("Available endpoints:")
    print("  GET  /           - API documentation")
    print("  GET  /health     - Health check")
    print("  GET  /model_info - Model information")
    print("  POST /predict    - Make revenue prediction")
    print("  POST /q_action   - Get Q-learning action")
    print("  POST /full_pipeline - Complete prediction pipeline")
    print("\nStarting server on http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)