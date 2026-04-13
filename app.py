from flask import Flask, request, jsonify, render_template_string
import joblib, json, numpy as np, pandas as pd

app = Flask(__name__)

scaler = joblib.load('scaler.pkl')
pca    = joblib.load('pca.pkl')
model  = joblib.load('model.pkl')

with open('feature_columns.json') as f:
    feature_cols = json.load(f)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>House Price Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --cream: #f5f0e8;
    --dark: #1a1a1a;
    --gold: #c9a84c;
    --gold-light: #e8d5a3;
    --muted: #6b6560;
    --card: #ffffff;
    --border: #e2ddd6;
  }

  body {
    background: var(--cream);
    font-family: 'DM Sans', sans-serif;
    color: var(--dark);
    min-height: 100vh;
    background-image: radial-gradient(ellipse at 20% 20%, #ede8dc 0%, transparent 60%),
                      radial-gradient(ellipse at 80% 80%, #e8e0d0 0%, transparent 60%);
  }

  header {
    text-align: center;
    padding: 60px 20px 40px;
    animation: fadeDown 0.8s ease both;
  }

  header .eyebrow {
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 16px;
  }

  header h1 {
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.2rem, 5vw, 3.5rem);
    font-weight: 700;
    color: var(--dark);
    line-height: 1.15;
  }

  header p {
    margin-top: 14px;
    font-size: 15px;
    color: var(--muted);
    font-weight: 300;
    max-width: 440px;
    margin-left: auto;
    margin-right: auto;
    line-height: 1.6;
  }

  .divider {
    width: 60px;
    height: 2px;
    background: linear-gradient(90deg, var(--gold), var(--gold-light));
    margin: 24px auto 0;
    border-radius: 2px;
  }

  .container {
    max-width: 760px;
    margin: 0 auto;
    padding: 0 20px 80px;
  }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 44px;
    box-shadow: 0 4px 40px rgba(0,0,0,0.06);
    animation: fadeUp 0.9s ease 0.2s both;
  }

  .section-label {
    font-size: 10px;
    font-weight: 500;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 20px;
  }

  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 28px;
  }

  @media (max-width: 540px) { .grid { grid-template-columns: 1fr; } }

  .field {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  label {
    font-size: 12px;
    font-weight: 500;
    color: var(--muted);
    letter-spacing: 0.5px;
  }

  input, select {
    padding: 12px 16px;
    border: 1.5px solid var(--border);
    border-radius: 10px;
    font-family: 'DM Sans', sans-serif;
    font-size: 14px;
    color: var(--dark);
    background: #faf8f4;
    transition: border-color 0.2s, box-shadow 0.2s;
    outline: none;
    -webkit-appearance: none;
  }

  input:focus, select:focus {
    border-color: var(--gold);
    box-shadow: 0 0 0 3px rgba(201,168,76,0.12);
    background: #fff;
  }

  .btn {
    width: 100%;
    padding: 16px;
    background: var(--dark);
    color: #fff;
    border: none;
    border-radius: 12px;
    font-family: 'DM Sans', sans-serif;
    font-size: 14px;
    font-weight: 500;
    letter-spacing: 1px;
    text-transform: uppercase;
    cursor: pointer;
    transition: background 0.2s, transform 0.15s;
    margin-top: 8px;
  }

  .btn:hover { background: #333; transform: translateY(-1px); }
  .btn:active { transform: translateY(0); }
  .btn:disabled { background: #aaa; cursor: not-allowed; transform: none; }

  .result {
    display: none;
    margin-top: 32px;
    background: linear-gradient(135deg, var(--dark) 0%, #2d2a24 100%);
    border-radius: 16px;
    padding: 36px;
    text-align: center;
    animation: popIn 0.5s cubic-bezier(0.34, 1.56, 0.64, 1) both;
  }

  .result .label {
    font-size: 11px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--gold-light);
    opacity: 0.7;
    margin-bottom: 10px;
  }

  .result .price {
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.4rem, 6vw, 3.8rem);
    font-weight: 700;
    color: var(--gold);
    line-height: 1;
  }

  .result .sub {
    font-size: 13px;
    color: rgba(255,255,255,0.4);
    margin-top: 10px;
  }

  .error {
    display: none;
    margin-top: 20px;
    padding: 14px 18px;
    background: #fff0f0;
    border: 1px solid #ffd0d0;
    border-radius: 10px;
    color: #c0392b;
    font-size: 13px;
    text-align: center;
  }

  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #f0ece3;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 32px;
  }

  .badge span { color: var(--gold); font-weight: 600; }

  @keyframes fadeDown {
    from { opacity: 0; transform: translateY(-20px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(24px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  @keyframes popIn {
    from { opacity: 0; transform: scale(0.92); }
    to   { opacity: 1; transform: scale(1); }
  }
</style>
</head>
<body>

<header>
  <p class="eyebrow">ML Deployment — Ames Housing Dataset</p>
  <h1>House Price<br/>Predictor</h1>
  <p>PCA + Linear Regression pipeline. Enter property details to get an estimated sale price.</p>
  <div class="divider"></div>
</header>

<div class="container">
  <div class="card">
    <div class="badge">Model: <span>PCA · Linear Regression · R² 0.82</span></div>

    <p class="section-label">Property Details</p>
    <div class="grid">
      <div class="field">
        <label>Overall Quality (1–10)</label>
        <input type="number" id="OverallQual" min="1" max="10" value="7" placeholder="e.g. 7"/>
      </div>
      <div class="field">
        <label>Above Ground Living Area (sq ft)</label>
        <input type="number" id="GrLivArea" value="1500" placeholder="e.g. 1500"/>
      </div>
      <div class="field">
        <label>Garage Capacity (cars)</label>
        <input type="number" id="GarageCars" min="0" max="5" value="2" placeholder="e.g. 2"/>
      </div>
      <div class="field">
        <label>Total Basement Area (sq ft)</label>
        <input type="number" id="TotalBsmtSF" value="800" placeholder="e.g. 800"/>
      </div>
      <div class="field">
        <label>Year Built</label>
        <input type="number" id="YearBuilt" value="2000" placeholder="e.g. 2000"/>
      </div>
      <div class="field">
        <label>Number of Bathrooms</label>
        <input type="number" id="FullBath" min="0" max="5" value="2" placeholder="e.g. 2"/>
      </div>
    </div>

    <button class="btn" id="predictBtn" onclick="predict()">Estimate Price</button>

    <div class="result" id="result">
      <p class="label">Estimated Sale Price</p>
      <p class="price" id="priceDisplay">—</p>
      <p class="sub">Based on PCA-reduced Linear Regression model</p>
    </div>

    <div class="error" id="errorBox"></div>
  </div>
</div>

<script>
async function predict() {
  const btn = document.getElementById('predictBtn');
  const result = document.getElementById('result');
  const errorBox = document.getElementById('errorBox');
  const priceDisplay = document.getElementById('priceDisplay');

  result.style.display = 'none';
  errorBox.style.display = 'none';
  btn.disabled = true;
  btn.textContent = 'Estimating...';

  const payload = {
    OverallQual: parseFloat(document.getElementById('OverallQual').value),
    GrLivArea: parseFloat(document.getElementById('GrLivArea').value),
    GarageCars: parseFloat(document.getElementById('GarageCars').value),
    TotalBsmtSF: parseFloat(document.getElementById('TotalBsmtSF').value),
    YearBuilt: parseFloat(document.getElementById('YearBuilt').value),
    FullBath: parseFloat(document.getElementById('FullBath').value),
  };

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (data.predicted_price) {
      const formatted = '$' + data.predicted_price.toLocaleString('en-US', { maximumFractionDigits: 0 });
      priceDisplay.textContent = formatted;
      result.style.display = 'block';
    } else {
      throw new Error(data.error || 'Unexpected response');
    }
  } catch (err) {
    errorBox.textContent = 'Something went wrong: ' + err.message;
    errorBox.style.display = 'block';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Estimate Price';
  }
}
</script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        df = pd.DataFrame([data])
        df = df.reindex(columns=feature_cols, fill_value=0)
        scaled = scaler.transform(df)
        pca_transformed = pca.transform(scaled)[:, :62]
        log_price = model.predict(pca_transformed)[0]
        price = round(float(np.exp(log_price)), 2)
        return jsonify({'predicted_price': price})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=8000)