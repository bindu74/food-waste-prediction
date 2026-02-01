from flask import Flask, request
import pickle

app = Flask(__name__)
model = pickle.load(open("food_model.pkl", "rb"))

@app.route("/")
def home():
    return "Food Waste Prediction System Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    prepared = data['prepared']
    sold = data['sold']

    surplus = model.predict([[prepared, sold]])[0]
    return {"Predicted Surplus": round(surplus, 2)}

app.run(debug=True)
