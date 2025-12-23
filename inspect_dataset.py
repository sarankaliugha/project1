# inspect_dataset.py
import pandas as pd
from pathlib import Path

p = Path.home() / "honeypot" / "project1" / "ml_dataset.csv"
print("Path:", p)
df = pd.read_csv(p)
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nColumn dtypes:\n", df.dtypes)
print("\nTop value counts for attack_type:\n", df['attack_type'].value_counts(dropna=False).head(20))
print("\nSample rows:")
print(df.head(10))
