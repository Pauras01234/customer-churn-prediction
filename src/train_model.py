# Radhe Radhe — train_model.py
# This script trains a logistic regression model to predict customer churn.

# -----------------------------
# 1️⃣ Import libraries
# -----------------------------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import warnings

# Ignore warnings for cleaner output
warnings.filterwarnings("ignore")

# -----------------------------
# 2️⃣ Load dataset
# -----------------------------
# Radhe Radhe — using a raw string to avoid file path warnings
df = pd.read_csv(r"data/processed/churn_clean.csv")

print("First 5 rows of the dataset:")
print(df.head())

print("\nDataset shape:", df.shape)

# -----------------------------
# 3️⃣ Separate features and target
# -----------------------------
y = df["Churn"]         # Target column
X = df.drop(columns=["Churn"])  # All other columns as features

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

# -----------------------------
# 4️⃣ Split dataset into training and testing
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining set size:", X_train.shape, y_train.shape)
print("Testing set size:", X_test.shape, y_test.shape)

# -----------------------------
# 5️⃣ Scale features (important for logistic regression)
# -----------------------------
scaler = StandardScaler()

# Fit the scaler on training data, then transform both train and test sets
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 6️⃣ Initialize and train logistic regression
# -----------------------------
# Radhe Radhe — max_iter increased to ensure convergence
model = LogisticRegression(max_iter=5000)
model.fit(X_train_scaled, y_train)

# -----------------------------
# 7️⃣ Predict on test set
# -----------------------------
y_pred = model.predict(X_test_scaled)

# -----------------------------
# 8️⃣ Evaluate model
# -----------------------------
acc = accuracy_score(y_test, y_pred)
print("\nTest Accuracy:", acc)


import joblib

# Radhe Radhe — create models folder if it doesn't exist
import os
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(model, "models/churn_model.joblib")

# Save scaler
joblib.dump(scaler, "models/preprocessor.joblib")
