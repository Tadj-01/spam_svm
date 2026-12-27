import joblib
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
vectorizer = joblib.load("vectorizer.joblib")
models = joblib.load("models.joblib")     # name -> (vectorizer, model)

@app.get("/")
def home():
    return app.send_static_file("index.html")

@app.get("/report")
def report():
    return app.send_static_file("report.html")

@app.get("/test")
def test_page():
    return app.send_static_file("test.html")

@app.get("/results")
def results():
    return app.send_static_file("results.html")

# plots and table created by train.py
@app.get("/output/<name>")
def output(name):
    if name != "summary.html" and not name.endswith(".png"):
        return "Not found", 404
    return send_from_directory(app.root_path, name)

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    text = data.get("message") if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="Type a message first."), 400
    results = []
    for name, (vectorizer, model) in models.items():
        score = float(model.decision_function(vectorizer.transform([text]))[0])
        results.append({"name": name, "label": "spam" if score > 0 else "ham",
                        "score": round(score, 2)})
    return jsonify(results=results)

if __name__ == "__main__":
    app.run(port=5000)
