# Task 1
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3

from scipy import stats

base_dir = Path(__file__).resolve().parent

data_path = base_dir / "data"/ "recipe_reviews.csv"
output_path = base_dir / "output"
figures_path = output_path / "figures"
tables_path = output_path / "tables"

figures_path.mkdir(parents=True, exist_ok=True)
tables_path.mkdir(parents=True, exist_ok=True)

print("Current Working directory:", Path.cwd())
print("CSV file exists:", data_path.exists())



# Task 2
df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns)

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nDataset info:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nDuplicate comment IDs:")
print(df["comment_id"].duplicated().sum())

print("\nUnique comment ids:")
print(df["comment_id"].nunique())


recipe_names = df.groupby("recipe_code")["recipe_name"].nunique()
print("\nRecipe codes with multiple names:")
print((recipe_names > 1).sum())

recipe_numbers = df.groupby("recipe_code")["recipe_number"].nunique()
print("\nRecipe codes with multiple recipe numbers:")
print((recipe_numbers > 1).sum())

user_names = df.groupby("user_id")["user_name"].nunique()
print("\nUser IDs with multiple names:")
print((user_names > 1).sum())

user_review_counts = df.groupby("user_id").size()
print("\nUsers with more than one review:")
print((user_review_counts > 1).sum())

id_columns = ["comment_id", "recipe_name", "recipe_code", "recipe_number", "user_id", "user_name"]

print("\nMissing identifier values:")
print(df[id_columns].isnull().sum())

print("\nNumerical summary:")
print(df.describe())

print("\nCategorical summary:")
print(df.describe(include="object"))

print("\nRating counts:")
print(df["stars"].value_counts().sort_index())



# Task 3
clean_df = df.copy()

for col in clean_df.columns:
    clean_df.rename(columns={col: col.strip().lower().replace(" ", "_")}, inplace=True)

print("\nCleaned column names:")
print(clean_df.columns.tolist())

clean_df["created_at"] = pd.to_datetime(clean_df["created_at"], unit="s", errors="coerce")
print(clean_df["created_at"].head())

numeric_columns = ["stars", "reply_count", "thumbs_up", "thumbs_down", "user_reputation", "best_score", "recipe_number"]

for col in numeric_columns:
    clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    
print("\nUpdated data typeS:")
print(clean_df.dtypes)

print("\nMissing values after conversion:")
print(clean_df.isnull().sum())

print("\nExact duplicates:", clean_df.duplicated().sum())

clean_df = clean_df.drop_duplicates()

print("\nDuplicate comment IDs:", clean_df["comment_id"].duplicated().sum())

duplicate_ids = clean_df[clean_df["comment_id"].duplicated(keep=False)]

print(duplicate_ids.sort_values("comment_ids"))

print("Rows after removing exact duplicates:", len(clean_df))
print("Remaining exact duplicates:", clean_df.duplicated().sum())