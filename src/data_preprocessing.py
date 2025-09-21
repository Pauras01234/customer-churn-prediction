import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load the raw dataset
df = pd.read_csv("data/raw/churn-bigml-80.csv")

# Show first 5 rows
print(df.head())

df["Churn"] = df["Churn"].map({True:1 , False:0})

print(df[["Churn"]].head())

df["International plan"] = df["International plan"].map({"Yes": 1, "No": 0})
df["Voice mail plan"] = df["Voice mail plan"].map({"Yes": 1, "No": 0})

print(df[["International plan"]].head())
print(df[["Voice mail plan"]].head())

le = LabelEncoder()
df["State"] = le.fit_transform(df["State"])
print(df[["State"]].head())


print("Missing values per column:")
print(df.isnull().sum())


df.to_csv("data/processed/churn_clean.csv", index=False)
print("\n Cleaned dataset saved at data/processed/churn_clean.csv")


