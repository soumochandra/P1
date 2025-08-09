from flask import Flask, request, jsonify
import pickle
import numpy as np
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)

MODEL_FILES = {
    "1_month": "model1_months.pkl",
    "3_month": "model3_months.pkl",
    "6_month": "model6_months.pkl",
    "1_year": "model1_years.pkl",
    "2_year": "model2_years.pkl",
    "5_year": "model5_years.pkl",
    "default": "model.pkl"
}

def load_model(model_key):
    filename = MODEL_FILES.get(model_key, MODEL_FILES["default"])
    filepath = os.path.join(os.path.dirname(__file__), filename)
    try:
        with open(filepath, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading model {filename}: {e}")
        return None

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    required_fields = ["id", "open", "high", "low", "volume", "model"]

    if not data or not all(field in data for field in required_fields):
        return jsonify({"error": "Missing required fields"}), 400

    model_key = data["model"]
    model = load_model(model_key)
    if model is None:
        return jsonify({"error": f"Model '{model_key}' not loaded"}), 500

    try:
        id_value = float(data["id"])
        open_price = float(data["open"])
        high_price = float(data["high"])
        low_price = float(data["low"])
        volume = float(data["volume"])
        features = np.array([[id_value, open_price, high_price, low_price, volume]])
        prediction = model.predict(features)
        return jsonify({"prediction": float(prediction[0])})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
