
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Project folder
folder = Path(__file__).resolve().parent

# Load dataset
data = pd.read_csv(folder / "food_delivery.csv")

# Remove duplicates and missing values
data = data.drop_duplicates()
data = data.dropna()

# Input and output
X = data.drop("Delivery_Time_min", axis=1)
y = data["Delivery_Time_min"]

# Identify columns
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(include="object").columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("algorithm", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)

print("Model Training Completed!")
print("Mean Absolute Error:", round(mae, 2), "minutes")

# Save model
joblib.dump(model, folder / "delivery_model.pkl")

print("delivery_model.pkl created successfully!")
