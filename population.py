import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

df = pd.read_csv("year.csv")


X = df[["Year"]]
y = df["Population"]


poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)


year_to_predict = np.array([[2030]])
year_poly = poly.transform(year_to_predict)
predicted_population = model.predict(year_poly)

print(f"Predicted Population in 2030: {predicted_population[0]:.2f}")

# Plot
plt.scatter(X, y, color="blue", label="Data")
plt.plot(X, model.predict(X_poly), color="red", label="Polynomial Regression")
plt.xlabel("Year")
plt.ylabel("Population")
plt.title("Population Prediction using Polynomial Regression")
plt.legend()
plt.show()
