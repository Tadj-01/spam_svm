import joblib
from flask import Flask, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
vectorizer = joblib.load("vectorizer.joblib")
models = {"linear": joblib.load("model_linear.joblib"),
          "rbf": joblib.load("model_rbf.joblib")}

@app.get("/")
def home():
    return app.send_static_file("index.html")

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    text = data.get("message") if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="Type a message first."), 400
    choice = data.get("model", "linear")
    if choice not in ("linear", "rbf"):
        return jsonify(error="Unknown model."), 400
    score = float(models[choice].decision_function(vectorizer.transform([text]))[0])
    return jsonify(label="spam" if score > 0 else "ham", score=round(score, 2))

if __name__ == "__main__":
    app.run(port=5000)
