import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pickle

data = pd.read_csv("food_waste.csv")

X = data[['prepared', 'sold']]
y = data['surplus']

model = RandomForestRegressor()
model.fit(X, y)

pickle.dump(model, open("food_model.pkl", "wb"))
print("Model trained successfully")
