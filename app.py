from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("SVM.pkl", "rb"))
vectorizer = pickle.load(open("Feature_extraction.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        message = request.form["message"]
        features = vectorizer.transform([message])
        prediction = model.predict(features)[0]
        result = "Spam ❌" if prediction == 0 else "Ham ✅"
    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
