
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

# Load the food delivery dataset
data = pd.read_csv("food_delivery.csv")

# Display first five records
print("FOOD DELIVERY DATASET")
print(data.head())

# Display dataset information
print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns)

print("\nDataset Information:")
print(data.info())

print("\nMissing Values:")
print(data.isnull().sum())

# STEP 9: DATA CLEANING

# Check duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Check missing values
print("\nMissing Values Before Cleaning:")
print(data.isnull().sum())

# Remove rows containing missing values
data = data.dropna()

# Display cleaned dataset
print("\nCleaned Dataset:")
print(data.head())

print("\nFinal Dataset Shape:")
print(data.shape)


# Graph 1: Delivery Time Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data["Delivery_Time_min"], bins=10, kde=True)
plt.title("Delivery Time Distribution")
plt.xlabel("Delivery Time (Minutes)")
plt.ylabel("Number of Orders")
plt.show()

# Graph 2: Distance vs Delivery Time
plt.figure(figsize=(7, 4))
sns.scatterplot(
    x="Distance_km",
    y="Delivery_Time_min",
    data=data
)
plt.title("Distance vs Delivery Time")
plt.show()

# Graph 3: Traffic vs Delivery Time
plt.figure(figsize=(7, 4))
sns.boxplot(
    x="Traffic_Level",
    y="Delivery_Time_min",
    data=data
)
plt.title("Traffic vs Delivery Time")
plt.show()

# FOOD DELIVERY TIME PREDICTION USING MACHINE LEARNING

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("FOOD DELIVERY TIME PREDICTION PROJECT")
print("--------------------------------------")

# 2. Load Dataset
data = pd.read_csv("food_delivery.csv")

print("\nOriginal Dataset:")
print(data.head())

print("\nDataset Shape:", data.shape)

print("\nColumn Names:")
print(data.columns.tolist())

# 3. Data Cleaning
print("\nDuplicate Records:")
print(data.duplicated().sum())

data = data.drop_duplicates()

print("\nMissing Values Before Cleaning:")
print(data.isnull().sum())

data = data.dropna()

print("\nCleaned Dataset:")
print(data.head())

print("\nFinal Dataset Shape:", data.shape)

# 4. Exploratory Data Analysis (EDA)

# Graph 1: Delivery Time Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data["Delivery_Time_min"], bins=10, kde=True)
plt.title("Delivery Time Distribution")
plt.xlabel("Delivery Time (Minutes)")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.show()

# Graph 2: Distance vs Delivery Time
plt.figure(figsize=(7, 4))
sns.scatterplot(
    x="Distance_km",
    y="Delivery_Time_min",
    data=data
)
plt.title("Distance vs Delivery Time")
plt.xlabel("Distance (KM)")
plt.ylabel("Delivery Time (Minutes)")
plt.tight_layout()
plt.show()

# Graph 3: Traffic vs Delivery Time
plt.figure(figsize=(7, 4))
sns.boxplot(
    x="Traffic_Level",
    y="Delivery_Time_min",
    data=data
)
plt.title("Traffic vs Delivery Time")
plt.xlabel("Traffic Level")
plt.ylabel("Delivery Time (Minutes)")
plt.tight_layout()
plt.show()

# 5. Select Input and Output Variables
X = data.drop("Delivery_Time_min", axis=1)
y = data["Delivery_Time_min"]

# Identify Numerical and Categorical Columns
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(include="object").columns.tolist()

# 6. Data Preprocessing
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

# 7. Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 8. Define Machine Learning Algorithms
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

# 9. Train and Evaluate Models
results = []
trained_models = {}

for name, algorithm in models.items():

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("algorithm", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 2)
    })

    trained_models[name] = model

# 10. Display Model Comparison
results_df = pd.DataFrame(results)

print("\nMACHINE LEARNING MODEL COMPARISON")
print("--------------------------------------")
print(results_df.to_string(index=False))

# 11. Compare Models Using a Graph
results_df.set_index("Model")[["MAE", "RMSE"]].plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Error in Minutes")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# 12. Select Best Model Based on Lowest MAE
best_name = results_df.sort_values("MAE").iloc[0]["Model"]

best_model = trained_models[best_name]

print("\nBest Performing Model:", best_name)

# 13. Save Best Model
joblib.dump(best_model, "delivery_model.pkl")

print("\nModel saved successfully as delivery_model.pkl")

# 14. Predict Delivery Time for a Sample Order
sample_order = pd.DataFrame([{
    "Distance_km": 4.0,
    "Weather": "Clear",
    "Traffic_Level": "Medium",
    "Time_of_Day": "Afternoon",
    "Vehicle_Type": "Bike",
    "Preparation_Time_min": 12,
    "Courier_Experience_yrs": 3
}])

predicted_time = best_model.predict(sample_order)

print("\nSAMPLE DELIVERY PREDICTION")
print("--------------------------------------")
print("Estimated Delivery Time:",
      round(predicted_time[0], 2), "minutes")

print("\nPROJECT EXECUTION COMPLETED!")

