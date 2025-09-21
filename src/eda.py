# Radhe Radhe — eda.py
# Explore Customer Churn dataset with separate windows for each plot

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1️⃣ Load processed CSV
# -----------------------------
df = pd.read_csv(r"data/processed/churn_clean.csv")

# Show first 5 rows
print("First 5 rows:")
print(df.head())

# Dataset info
print("\nDataset info:")
print(df.info())

# Missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# -----------------------------
# 2️⃣ Churn distribution
# -----------------------------
plt.figure()  # new window
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.xticks([0,1], ["No Churn", "Churn"])
plt.show()

# -----------------------------
# 3️⃣ Numeric feature histograms
# -----------------------------
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
numeric_cols.remove("Churn")  # exclude target

for col in numeric_cols:
    plt.figure()  # new window for each histogram
    sns.histplot(df[col], bins=15, kde=True)
    plt.title(f"Histogram of {col}")
    plt.show()

# -----------------------------
# 4️⃣ Correlation heatmap
# -----------------------------
plt.figure()  # new window
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()
