from flask import Flask, request, jsonify
import joblib, json, numpy as np, pandas as pd

app = Flask(__name__)

scaler = joblib.load('scaler.pkl')
pca    = joblib.load('pca.pkl')
model  = joblib.load('model.pkl')

with open('feature_columns.json') as f:
    feature_cols = json.load(f)

@app.route('/')
def home():
    return "House Price Predictor is live!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    df = pd.DataFrame([data])
    df = df.reindex(columns=feature_cols, fill_value=0)
    scaled = scaler.transform(df)
    pca_transformed = pca.transform(scaled)[:, :62]
    log_price = model.predict(pca_transformed)[0]
    price = round(float(np.exp(log_price)), 2)
    return jsonify({'predicted_price': price})

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=8000)