import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing

# 1. Load the dataset
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target  # Target is the house price in units of $100,000

# 2. Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Feature Scaling (Crucial for Neural Networks)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Build the ANN Model
model = Sequential([
    # Input layer and first hidden layer
    Dense(units=64, activation='relu', input_shape=(X_train.shape[1],)),
    # Dropout to prevent overfitting
    Dropout(0.2),
    # Second hidden layer
    Dense(units=32, activation='relu'),
    # Output layer (1 neuron for regression)
    Dense(units=1)
])

# 5. Compile the Model
model.compile(optimizer='adam', loss='mean_squared_error')

# 6. Train the Model
history = model.fit(
    X_train, y_train, 
    epochs=30, 
    batch_size=32, 
    validation_split=0.2,
    verbose=1
)

# 7. Evaluate and Predict
loss = model.evaluate(X_test, y_test)
predictions = model.predict(X_test)

print(f"\nModel Mean Squared Error on Test Set: {loss:.4f}")
# 1. Create data for one single house (Example values)
# [Income, Age, Rooms, Bedrooms, Population, Occupancy, Lat, Long]
new_house = np.array([[3.5, 15, 6, 1, 800, 3, 34.05, -118.24]])

# 2. You MUST scale this new data using the SAME scaler used for training
new_house_scaled = scaler.transform(new_house)

# 3. Predict!
single_prediction = model.predict(new_house_scaled)

# 4. Display result (Multiplying by 100,000 because of the dataset scale)
print(f"Predicted Price for this house: ${single_prediction[0][0] * 100000:.2f}")
