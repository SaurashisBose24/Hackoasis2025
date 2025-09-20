from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
from flask_cors import CORS
import google.generativeai as genai
from geopy.geocoders import Nominatim

app = Flask(__name__)
CORS(app)

# ---------------- Google Generative AI Setup ----------------
genai.configure(api_key="AIzaSyAK0IOGO-DPoxlY3okjiaW47oAZUMTrqjA")  # Replace with your key
chat_model = genai.GenerativeModel("gemini-1.5-flash")

# ---------------- Load LightGBM Model ----------------
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "lgb_irrigation_yearly_core.pkl")
PRED_FILE = os.path.join(BASE_DIR, "pred_irrigation_next_year_by_state.csv")

try:
    lgb_model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    raise FileNotFoundError(f"❌ Could not find model file at {MODEL_PATH}.")

# Preload prediction CSV for fast lookup
pred_df = pd.read_csv(PRED_FILE) if os.path.exists(PRED_FILE) else None

# ---------------- Helper Functions ----------------
def make_yearly_lags(df, lags=[1,2,3]):
    df = df.sort_values(['state','year']).copy()
    for col in ['LST','Rainfall','soil_moisture','NDVI','Irrigation_mm','Nutrient_Status']:
        for lag in lags:
            df[f'{col}_lag{lag}'] = df.groupby('state')[col].shift(lag)
    df['Rainfall_3y_mean'] = df.groupby('state')['Rainfall'].rolling(3, min_periods=1).mean().reset_index(0, drop=True)
    df['year_idx'] = df['year'] - df['year'].min()
    df['state_id'] = df['state'].astype('category').cat.codes
    return df

def prepare_supervised(df, target, forecast_horizon_years=1):
    df = df.copy()
    df = df.sort_values(['state','year'])
    df[f'{target}_tplus{forecast_horizon_years}'] = df.groupby('state')[target].shift(-forecast_horizon_years)
    return df

def preprocess_input(df):
    if 'system:index' in df.columns:
        df = df.drop(columns=['system:index'])
    df['Nutrient_Status'] = df['Nutrient_Status'].map({'low':0,'medium':1,'high':2})
    df_feats = make_yearly_lags(df)
    for col in ['Nutrient_Status_lag1','Nutrient_Status_lag2','Nutrient_Status_lag3']:
        if col in df_feats.columns:
            df_feats[col] = df_feats[col].map({'low':0,'medium':1,'high':2})
    df_feats = prepare_supervised(df_feats, target='Irrigation_mm')
    exclude = ['state','year','Irrigation_mm','Irrigation_mm_tplus1']
    features = [c for c in df_feats.columns if c not in exclude and not c.startswith('Irrigation_mm_tplus')]
    df_feats[features] = df_feats[features].fillna(0).apply(pd.to_numeric)
    return df_feats, features

def get_state_from_coords(lat, lon):
    geolocator = Nominatim(user_agent="farm_app")
    location = geolocator.reverse((lat, lon), exactly_one=True)
    if location and "state" in location.raw.get("address", {}):
        return location.raw["address"]["state"]
    return 1779.875

# ---------------- Routes ----------------
@app.route('/')
def index():
    return "🌱 Irrigation Prediction API is running."

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json() or request.files.get('file')
    if data and hasattr(data, 'read'):
        df_input = pd.read_csv(data)
    elif data:
        df_input = pd.DataFrame(data)
    else:
        return jsonify({'error':'No data provided'}), 400

    df_feats, features = preprocess_input(df_input)
    latest = df_feats.sort_values(['state','year']).groupby('state').tail(1).copy()
    X_next = latest[features].apply(pd.to_numeric)

    next_preds = lgb_model.predict(X_next, num_iteration=lgb_model.best_iteration)
    results_next_year = latest[['state','year']].copy()
    results_next_year['pred_irrigation_next_year'] = next_preds
    results_next_year['pred_year'] = results_next_year['year'] + 1

    return results_next_year.to_json(orient='records')

@app.route('/state-predict', methods=['POST'])
def state_predict():
    """
    Receives JSON {latitude, longitude} and returns irrigation prediction for that state
    from CSV.
    """
    data = request.get_json()
    lat = data.get("latitude")
    lon = data.get("longitude")
    if lat is None or lon is None:
        return jsonify({'error':'latitude and longitude required'}), 400

    state_name = get_state_from_coords(lat, lon)
    if not state_name:
        return jsonify({'error':'Could not detect state from coordinates'}), 404

    if pred_df is None:
        return jsonify({'error':'Prediction CSV not found on server'}), 500

    row = pred_df[pred_df['state'].str.lower() == state_name.lower()]
    if row.empty:
        return jsonify({'state':state_name,'message':'State not found in dataset'}), 404

    pred_value = float(row.iloc[0,2])  # assuming 3rd column is prediction
    pred_year = int(row.iloc[0,-1])    # last column as year

    return jsonify({
        'state': state_name,
        'predicted_irrigation_next_year': pred_value,
        'pred_year': pred_year
    })

@app.route("/api/ai/chat", methods=["POST"])
def chat_with_ai():
    data = request.get_json()
    message = data.get("message")
    if not message:
        return jsonify({"error":"Message required"}), 400
    try:
        response = chat_model.generate_content(message)
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------- Run App ----------------
if __name__ == '__main__':
    app.run(debug=True)
