form sklearn.liner_model import LinearRegression
improt joblib

# Training data
X = [[500], [1000], [1500], [2000], [2500]]
y = [10, 20, 30, 40, 50]

# Training data
X = [[500], [1000], [1500], [2000], [2500]]
y = [10, 20, 30, 40, 50]


# Create model
model = LinearRegression()

# Train model
model.fit(X, y)
# Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved successfully!")