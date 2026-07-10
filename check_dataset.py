import pandas as pd

df = pd.read_csv("heart.csv")

print("Shape:", df.shape)
print("\nColumns:\n", df.columns)
print("\nFirst 5 rows:\n", df.head())