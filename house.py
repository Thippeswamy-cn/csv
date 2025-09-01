import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np
import os

base_path = os.path.dirname(__file__)
csv_file = os.path.join(base_path, "linear_house.csv")

data = {
    "Size_sqft": [600, 800, 1000, 1200, 1500, 1800, 2000],
    "Price": [120, 150, 180, 210, 260, 300, 330]
}

df = pd.DataFrame(data)
df.to_csv(csv_file, index=False)
print(f" CSV file created at: {csv_file}")

df = pd.read_csv(csv_file)
print("CSV file read successfully!")
print(df)


X = df[["Size_sqft"]]  
y = df["Price"]    

model = LinearRegression()
model.fit(X, y)

predicted_price = model.predict(np.array([[1700]]))[0]
print(f"💰 Predicted price for 1700 sqft = {predicted_price:.2f}")
