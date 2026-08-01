import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Read dataset
data = pd.read_csv("weather_data.csv")

# Display dataset
print("Weather Dataset:")
print(data)

# Prepare data
X = data[["Day"]]
y = data["Temperature"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict temperature for Day 21
future_days = pd.DataFrame({"Day": [21, 22, 23, 24, 25]})
predictions = model.predict(future_days)

print("\nPredicted Temperatures:")
for day, temp in zip(future_days["Day"], predictions):
    print(f"Day {day}: {temp:.2f}°C")
# Plot graph
plt.plot(data["Day"], data["Temperature"], marker="o", label="Actual Temperature")

plt.scatter(future_days["Day"], predictions, color="red", label="Predicted Temperature")

plt.title("Weather Data Analysis and Prediction")
plt.xlabel("Day")
plt.ylabel("Temperature")
plt.legend()
plt.grid(True)
prediction_data = pd.DataFrame({"Day": future_days["Day"], "Predicted Temperature": predictions})
prediction_data.to_csv("predicted_weather.csv", index=False)

print("\nPredicted temperatures saved to predicted_weather.csv")
plt.show()
