from flask import Flask, render_template, request
import pickle

# Create Flask app
app = Flask(__name__)

# Load the trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction
@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]

    # Convert text into numbers
    data = vectorizer.transform([news])

    # Predict
    prediction = model.predict(data)

    if prediction[0] == 0:
        result = "Fake News"
    else:
        result = "Real News"

    return render_template("index.html", prediction=result)

# Run the application
if __name__ == "__main__":
    app.run(debug=True)