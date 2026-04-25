import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

print("--- House Price Prediction Project (Beginner Version) ---")

print("\nStep 1: Downloading dataset...")
# Load the exact Kaggle House Prices dataset
house_prices = fetch_openml(name='house_prices', as_frame=True, version=1, parser='auto')
data = house_prices.frame

print("\n--- Step 2: Looking at the data ---")
# The user wants to see the data after loading!
print(data.head())
print("\nTotal rows and columns:", data.shape)

# Step 3: Clean the data
print("\nStep 3: Cleaning the data...")
# We don't need the ID column to predict price
data = data.drop('Id', axis=1)

# Machine Learning models hate missing values (NaNs). Let's fill them in.
for col in data.columns:
    if pd.api.types.is_numeric_dtype(data[col]):
        # If it's a number column, fill missing values with the median number
        data[col] = data[col].fillna(data[col].median())
    else:
        # If it's a text/category column, fill missing values with the word "missing"
        data[col] = data[col].fillna("missing")

# Step 4: Separate Features (X) and Target (y)
y = data['SalePrice'] # This is what we want to predict
X = data.drop('SalePrice', axis=1) # These are the clues to predict the price

# Machine Learning models only understand numbers, not text.
# get_dummies converts text categories into separate 1s and 0s columns
X = pd.get_dummies(X)

# Step 5: Split the data into Training and Testing sets
# We train on 80% of data, and test on 20% to see if the model is smart
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining on {X_train.shape[0]} houses.")
print(f"Testing on {X_test.shape[0]} houses.")

# Step 6: Train the Model
print("\nStep 6: Training the Random Forest model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 7: Make Predictions and Evaluate
print("\nStep 7: Making predictions on test data...")
predictions = model.predict(X_test)

# Calculate how wrong we are on average (Root Mean Squared Error)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
accuracy = r2_score(y_test, predictions)

print(f"\n[RESULT] Model Accuracy (R-squared): {accuracy * 100:.2f}%")
print(f"[RESULT] On average, our predictions are off by: ${rmse:,.2f}")

print("\n--- Here are 5 actual vs predicted values ---")
results_df = pd.DataFrame({'Actual Price': y_test, 'Predicted Price': predictions})
# We use round() to make the predicted prices look cleaner
results_df['Predicted Price'] = results_df['Predicted Price'].round(2)
print(results_df.head().to_string(index=False))

# Step 8: Plotting
print("\nStep 8: Saving a plot of our results...")
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.5, color='blue')
# Draw a red line showing perfect predictions
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Actual vs Predicted House Prices')
plt.xlabel('Actual Prices ($)')
plt.ylabel('Predicted Prices ($)')

plt.savefig('actual_vs_predicted_basic.png')
print("Saved plot to actual_vs_predicted_basic.png!")
