import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np
import os


data = {
    "Engine_Size": [1.3, 1.6, 2.0, 2.2, 2.5, 3.0, 3.5],
    "Horsepower": [75, 100, 150, 160, 200, 250, 300],
    "Age": [8, 7, 5, 4, 3, 2, 1],
    "Price": [6, 8, 12, 14, 18, 25, 30]   
}


base_path = os.path.dirname(__file__)
csv_file = os.path.join(base_path, "multi_car.csv")

df = pd.DataFrame(data)
df.to_csv(csv_file, index=False)
print(f"CSV file created at: {csv_file}")

df = pd.read_csv(csv_file)
print("Dataset Loaded:")
print(df)

X = df[["Engine_Size", "Horsepower", "Age"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)


new_data = np.array([[2.4, 180, 4]])  
predicted_price = model.predict(new_data)[0]

print(f" Predicted Price = {predicted_price:.2f} (in thousands)")
