import os
from flask import Flask, request, jsonify, render_template
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_model.pkl")

model = joblib.load(MODEL_PATH)

app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    # Serve the HTML page
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Please provide 'text' in JSON body"}), 400

    text = data["text"]
    prediction = model.predict([text])[0]

    return jsonify({
        "text": text,
        "sentiment": prediction
    })

if __name__ == "__main__":
    app.run(debug=True)
