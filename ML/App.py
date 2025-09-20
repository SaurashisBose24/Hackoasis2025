from flask import Flask, request, jsonify
import pandas as pd
import joblib
import os
from geopy.geocoders import Nominatim
from model import train_and_save, make_yearly_lags, prepare_supervised  # reuse functions

MODEL_PATH = "lgb_irrigation_yearly_core.pkl"
PRED_FILE = "pred_irrigation_next_year_by_state.csv"

app = Flask(__name__)

# Load or train model at startup
if not os.path.exists(MODEL_PATH):
    print("⚠️ Model not found. Training now...")
    train_and_save()

model = joblib.load(MODEL_PATH)

# Preload predictions CSV for faster lookups
pred_df = pd.read_csv(PRED_FILE) if os.path.exists(PRED_FILE) else None


# ---------------- Helper functions ----------------
def preprocess_input(df):
    if 'system:index' in df.columns:
        df = df.drop(columns=['system:index'])
    df['Nutrient_Status'] = df['Nutrient_Status'].map({'low': 0, 'medium': 1, 'high': 2})
    df_feats = make_yearly_lags(df)
    for col in ['Nutrient_Status_lag1', 'Nutrient_Status_lag2', 'Nutrient_Status_lag3']:
        if col in df_feats.columns:
            df_feats[col] = df_feats[col].map({'low': 0, 'medium': 1, 'high': 2})
    df_feats = prepare_supervised(df_feats, target='Irrigation_mm')
    exclude = ['state', 'year', 'Irrigation_mm', 'Irrigation_mm_tplus1']
    features = [c for c in df_feats.columns if c not in exclude and not c.startswith('Irrigation_mm_tplus')]
    df_feats[features] = df_feats[features].fillna(0).apply(pd.to_numeric)
    return df_feats, features


def get_state_from_coords(lat, lon):
    geolocator = Nominatim(user_agent="hackoasis_api")
    location = geolocator.reverse((lat, lon), exactly_one=True)
    if location is not None:
        address = location.raw.get('address', {})
        return address.get('state', None)
    return None


# ---------------- Routes ----------------
@app.route('/')
def index():
    return "Irrigation Prediction API is running."


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts JSON or CSV with new data and returns predicted irrigation for next year.
    """
    data = request.get_json() or request.files.get('file')
    if data and hasattr(data, 'read'):
        df_input = pd.read_csv(data)
    elif data:
        df_input = pd.DataFrame(data)
    else:
        return jsonify({'error': 'No data provided'}), 400

    df_feats, features = preprocess_input(df_input)
    latest = df_feats.sort_values(['state', 'year']).groupby('state').tail(1)
    X_next = latest[features]
    next_preds = model.predict(X_next, num_iteration=model.best_iteration)

    results = latest[['state', 'year']].copy()
    results['pred_irrigation_next_year'] = next_preds
    results['pred_year'] = results['year'] + 1
    return results.to_json(orient='records')


@app.route('/state-predict', methods=['GET'])
def state_predict():
    """
    Query example:
    /state-predict?lat=25.6&lon=85.1
    Returns the irrigation prediction for the detected state from saved CSV.
    """
    lat = request.args.get('lat', type=float)
    lon = request.args.get('lon', type=float)
    if lat is None or lon is None:
        return jsonify({'error': 'lat and lon query parameters are required'}), 400

    state_name = get_state_from_coords(lat, lon)
    if not state_name:
        return jsonify({'error': 'Could not detect state from coordinates'}), 404

    if pred_df is None:
        return jsonify({'error': 'Prediction CSV not found on server'}), 500

    row = pred_df[pred_df['state'].str.lower() == state_name.lower()]
    if row.empty:
        return jsonify({'state': state_name, 'message': 'State not found in dataset'}), 404

    # Adjust column index to match your CSV (example: column 2 for predicted value)
    pred_value = row.iloc[0, 2]  # assuming 3rd column is prediction
    pred_year = row.iloc[0, -1]  # adjust if needed
    return jsonify({
        'state': state_name,
        'predicted_irrigation_next_year': float(pred_value),
        'pred_year': int(pred_year)
    })


if __name__ == '__main__':
    app.run(debug=True)