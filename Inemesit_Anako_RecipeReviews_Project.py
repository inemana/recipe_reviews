
# Task 1
# required imports
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3

from scipy import stats

# machine learning
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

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
print(df.describe(include="str"))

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

print(duplicate_ids.sort_values("comment_id"))

print("Rows after removing exact duplicates:", len(clean_df))
print("Remaining exact duplicates:", clean_df.duplicated().sum())

# task 3 step 6
rated_reviews = clean_df[(clean_df["stars"] >= 1) & (clean_df["stars"] <= 5)].copy()

print("\nTotal reviews:", len(clean_df))
print("Rated reviews:", len(rated_reviews))
print("Unrated reviews:", (clean_df["stars"] == 0).sum())

# task 3 step 7
engagement_columns = ["reply_count", "thumbs_up", "thumbs_down", "user_reputation", "best_score"]

for col in engagement_columns:
    print(col, "negative values:", (clean_df[col] < 0).sum())
    
print("\nMissing engagment values:")
print(clean_df[engagement_columns].isnull().sum())

required_ids = ["comment_id", "recipe_code", "user_id"]

print("\nMissing required identifiers:")
print(clean_df[required_ids].isnull().sum())

# task 3 step 8
clean_df = clean_df.dropna(subset=["comment_id", "recipe_code", "user_id"])

clean_df = clean_df[clean_df["stars"].between(0,5).copy()]

for col in engagement_columns:
    clean_df.loc[clean_df[col] < 0, col] = np.nan

rated_reviews = clean_df[clean_df["stars"].between(1,5)].copy()

assert clean_df["stars"].between(0,5).all()

assert clean_df["comment_id"].notna().all()
assert clean_df["recipe_code"].notna().all()
assert clean_df["user_id"].notna().all()

assert clean_df.duplicated().sum() == 0

assert rated_reviews["stars"].between(1, 5).all()

print("Basic validation checks passed!")

# task 3 step 9
print("\nDuplicate comment ids:")
print(clean_df["comment_id"].duplicated().sum())

duplicate_ids = clean_df[clean_df["comment_id"].duplicated(keep=False)]

print(duplicate_ids.sort_values("comment_id"))

recipe_names = clean_df.groupby("recipe_code")["recipe_name"].nunique(dropna=False)

recipe_numbers = clean_df.groupby("recipe_code")["recipe_number"].nunique(dropna=False)

print("Inconsistent recipe names:", (recipe_names > 1).sum())
print("Inconsistent recipe numbers:", (recipe_numbers > 1).sum())

user_names = clean_df.groupby("user_id")["user_name"].nunique(dropna=False)

print("Inconsistent user names:", (user_names > 1).sum())

assert clean_df["comment_id"].is_unique
assert (recipe_names <= 1).all()
assert (recipe_numbers <= 1).all()
assert (user_names <= 1).all()

print("Identifier validation passed!")

print("\nRemaining missing values:")
print(clean_df.isnull().sum())


# task 4
#step 1
recipes = clean_df[["recipe_code", "recipe_name", "recipe_number"]].drop_duplicates()

print("\nRecipes table:")
print(recipes.head())

print("Number of recipes:", len(recipes))

# task 4 step 2
users = clean_df[["user_id", "user_name"]].drop_duplicates()

print("\nUsers table:")
print(users.head())

print("Number of users:", len(users))

review_columns = [
    "comment_id",
    "recipe_code",
    "user_id",
    "user_reputation",
    "created_at",
    "reply_count",
    "thumbs_up",
    "thumbs_down",
    "stars",
    "best_score",
    "text"
]

reviews = clean_df[review_columns].copy()

print("\nReviews table:")
print(reviews.head())

print("Number of reviews:", len(reviews))

assert recipes["recipe_code"].is_unique
assert users["user_id"].is_unique
assert reviews["comment_id"].is_unique

print("\nAll primary keys are unique!")

assert reviews["recipe_code"].isin(recipes["recipe_code"]).all()
assert reviews["user_id"].isin(users["user_id"]).all()

print("All foreign keys are valid!")

print("\nTable sizes:")
print("Recipes:", len(recipes))
print("Users:", len(users))
print("Reviews:", len(reviews))

# task 4 step 3
analysis_df = pd.merge(reviews, recipes, on="recipe_code", how="inner", validate="many_to_one")

print("Rows after joining recipes:", len(analysis_df))

analysis_df = pd.merge(analysis_df, users, on="user_id", how="inner", validate="many_to_one")

print("Rows after joining users:", len(analysis_df))

assert len(analysis_df) == len(reviews)
assert analysis_df["comment_id"].is_unique

print("\nAll reviews preserved!")
print("Analysis-ready shape:", analysis_df.shape)

analysis_path = output_path / "recipe_reviews_analysis_ready.csv"
analysis_df.to_csv(analysis_path, index=False)
print("\nSaved analysis dataset")

saved_df = pd.read_csv(analysis_path)

assert saved_df.shape == analysis_df.shape
assert set(saved_df.columns) == set(analysis_df.columns)

print("Saved dataset verified!")
print("Shape:", saved_df.shape)

assert saved_df.columns.tolist() == analysis_df.columns.tolist()

# task 5

db_path = output_path / "recipe_reviews_project.db"

conn = sqlite3.connect(db_path)

print("\nDatabase created")

recipes.to_sql("recipes", conn, if_exists="replace", index=False)
users.to_sql("users", conn, if_exists="replace", index=False)
reviews.to_sql("reviews", conn, if_exists="replace", index=False)

print("Tables added to database")

query = "SELECT name FROM sqlite_master WHERE type='table';"

tables = pd.read_sql_query(query, conn)

print("\nDatabase tables:")
print(tables)

query = """
SELECT 'recipes' AS table_name, COUNT(*) AS total FROM recipes
UNION ALL
SELECT 'users', COUNT(*) FROM users
UNION ALL
SELECT 'reviews', COUNT(*) FROM reviews;
"""

counts = pd.read_sql_query(query, conn)

print("\nTable record counts:")
print(counts)

# task 5 step 2
query2 = """
SELECT comment_id, recipe_code, stars
FROM reviews
WHERE stars = 5
LIMIT 10;
"""

five_star_reviews = pd.read_sql_query(query2, conn)

print("\nFive-star reviews:")
print(five_star_reviews)

query3 = """
SELECT recipe_code,
       AVG(stars) AS average_rating,
       COUNT(*) AS total_reviews
FROM reviews
WHERE stars BETWEEN 1 AND 5
GROUP BY recipe_code
ORDER BY average_rating DESC;
"""

average_ratings = pd.read_sql_query(query3, conn)

print("\nAverage ratings by recipe:")
print(average_ratings.head(10))

query4 = """
SELECT recipes.recipe_name,
       AVG(reviews.stars) AS average_rating,
       COUNT(*) AS total_reviews
FROM reviews
INNER JOIN recipes
ON reviews.recipe_code = recipes.recipe_code
WHERE reviews.stars BETWEEN 1 AND 5
GROUP BY recipes.recipe_code, recipes.recipe_name
ORDER BY average_rating DESC
LIMIT 10;
"""

top_recipes = pd.read_sql_query(query4, conn)

print("\nTop 10 recipes by average rating:")
print(top_recipes)

top_recipes.to_csv(
    tables_path / "top_recipes.csv",
    index=False
)

print("Top recipes table saved!")


# task 5 step 3
query5 = """
SELECT recipes.recipe_name,
       COUNT(*) AS total_reviews,
       AVG(reviews.stars) AS average_rating
FROM reviews
INNER JOIN recipes
ON reviews.recipe_code = recipes.recipe_code
WHERE reviews.stars BETWEEN 1 AND 5
GROUP BY recipes.recipe_code, recipes.recipe_name
HAVING COUNT(*) >= 50
ORDER BY average_rating DESC;
"""

popular_recipes = pd.read_sql_query(query5, conn)

print("\nRecipes with at least 50 rated reviews:")
print(popular_recipes)

popular_recipes.to_csv(
    tables_path / "popular_recipes.csv",
    index=False
)

print("Popular recipes table saved!")

query6 = """
SELECT reviews.comment_id,
       recipes.recipe_name,
       reviews.user_id,
       reviews.stars,
       reviews.created_at
FROM reviews
INNER JOIN recipes
ON reviews.recipe_code = recipes.recipe_code
INNER JOIN users
ON reviews.user_id = users.user_id
LIMIT 10;
"""

combined_reviews = pd.read_sql_query(query6, conn)

print("\nCombined review information:")
print(combined_reviews)


# task 5 step 4
query7 = """
SELECT strftime('%Y-%m', created_at) AS review_month,
       COUNT(*) AS total_reviews
FROM reviews
GROUP BY review_month
ORDER BY review_month;
"""

monthly_reviews = pd.read_sql_query(query7, conn)

print("\nMonthly review activity:")
print(monthly_reviews)

monthly_reviews.to_csv(
    tables_path / "monthly_reviews.csv",
    index=False
)

conn.close()
print("\nDatabase connection closed")

# task 6
#step 1
rated_reviews["high_rating"] = (rated_reviews["stars"] >= 4).astype(int)

high_rating_probability = rated_reviews["high_rating"].mean()

print("\nProbability of a high rating:", high_rating_probability)
print("Percentage:", round(high_rating_probability * 100, 2), "%")

# task 6 step 2
# probability of high rating given thumbs up
thumbs_up_reviews = rated_reviews[rated_reviews["thumbs_up"] > 0]

prob_high_with_thumbs = thumbs_up_reviews["stars"].isin([4,5]).mean()

print("\nP(High rating | Thumbs Up):", prob_high_with_thumbs)

no_thumbs_reviews = rated_reviews[rated_reviews["thumbs_up"] == 0]
prob_high_without_thumbs = no_thumbs_reviews["stars"].isin([4,5]).mean()
print("P(High Rating | No Thumbs Up):", prob_high_without_thumbs)

print("\nConditional Probability comparison:")
print("With thumbs-up:", round(prob_high_with_thumbs * 100, 2), "%")
print("Without thumbs-up:", round(prob_high_without_thumbs * 100, 2), "%")

print("\nReviews with thumbs up:", len(thumbs_up_reviews))
print("Reviews without thumbs up", len(no_thumbs_reviews))

# task 6 step 3
rated_reviews["review_length"] = rated_reviews["text"].fillna("").str.split().str.len()
print(rated_reviews[["stars", "review_length"]].head())

descriptive_stats = rated_reviews[["stars", "review_length"]].describe()

print("\nDescriptive Stats:")
print(descriptive_stats)

descriptive_stats.to_csv(tables_path / "descriptive_stats.csv")


# task 6 step 4
ratings = rated_reviews["stars"]

mean_rating = ratings.mean()
std_rating = ratings.std()
n = len(ratings)

standard_error = std_rating / np.sqrt(n)

print("\nMean rating:", mean_rating)
print("Standard error:", standard_error)

confidence_interval = stats.t.interval(confidence=0.95, df=n-1, loc=mean_rating, scale=standard_error)

print("\n95% confidene interval:")
print(confidence_interval)


print("\nAverage star rating:", round(mean_rating, 3))
print("95% CI Lower Bound:", round(confidence_interval[0], 3))
print("95% CI Upper Bound:", round(confidence_interval[1], 3))


# task 6 step 5
correlation = rated_reviews["review_length"].corr(rated_reviews["stars"])

print("\nCorrelation between review length and rating:", correlation)

correlation_columns = [
    "stars",
    "review_length",
    "thumbs_up",
    "thumbs_down",
    "reply_count"
]

correlation_matrix = rated_reviews[correlation_columns].corr()
print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

correlation_matrix.to_csv(tables_path / "correlation_natrix.csv")

r, p_value = stats.pearsonr(
    rated_reviews["review_length"],
    rated_reviews["stars"]
)

print("\nPearson correlation:", round(r, 4))
print("P-value:", p_value)


# task 6 step 6
high_reviews = rated_reviews[rated_reviews["stars"] >= 4]["review_length"]
low_reviews = rated_reviews[rated_reviews["stars"] <= 3]["review_length"]

print("\nHigh rated reviews:", len(high_reviews))
print("Lower rated reviews:", len(low_reviews))

print("Average length of high-rated reviews:", high_reviews.mean())
print("Average length of lower raterd reviews:", low_reviews.mean())

t_stat, p_value = stats.ttest_ind(
    high_reviews,
    low_reviews,
    equal_var=False
)

print("\nT-stat:", t_stat)
print("P-value:", p_value)

#cohen's d
mean_difference = high_reviews.mean() - low_reviews.mean()

pooled_std = np.sqrt(
     ((len(high_reviews) - 1) * high_reviews.var() +
     (len(low_reviews) - 1) * low_reviews.var()) /
    (len(high_reviews) + len(low_reviews) - 2)
)

cohens_d = mean_difference / pooled_std

print("\nCohen's d:", cohens_d)

if p_value < 0.05:
    print("\nThere is a statistically significant difference in review length")
else:
    print("\nThere is no statistically significant evidence of a difference in review length")
    
print("Mean difference in words:", round(mean_difference, 2))
print("Cohen's d:", round(cohens_d, 3))


# task 7
# step 1
feature_df = rated_reviews.copy()

feature_df["high_rating"] = (feature_df["stars"] >= 4).astype(int)
print("\nHigh-rating counts:")
print(feature_df["high_rating"].value_counts())

feature_df["review_length"] = feature_df["text"].fillna("").str.len()
feature_df["review_word_count"] = feature_df["text"].fillna("").str.split().str.len()

print("\nReview length summary:")
print(feature_df["review_length"].describe())

feature_df["total_engagement"] = (
    feature_df["thumbs_up"] + feature_df["thumbs_down"] + feature_df["reply_count"]
)

feature_df["total_votes"] = feature_df["thumbs_up"] + feature_df["thumbs_down"]
feature_df["net_votes"] = feature_df["thumbs_up"] - feature_df["thumbs_down"]
feature_df["has_reply"] = (feature_df["reply_count"] > 0).astype(int)

print("\nEngagement summary:")
print(feature_df["total_engagement"].describe())

print("\nEngineered features:")
print(feature_df[[
    "stars",
    "high_rating",
    "review_length",
    "total_engagement"
]].head())


# task 7 step 2
feature_df["created_at"] = pd.to_datetime(feature_df["created_at"])

feature_df["review_year"] = feature_df["created_at"].dt.year
feature_df["review_month"] = feature_df["created_at"].dt.month

print("\nDate-based features:")
print(feature_df[["created_at", "review_year", "review_month"]].head())

feature_df["year_month"] = feature_df["created_at"].dt.strftime("%Y-%m")

print("\nYear-month values:")
print(feature_df["year_month"].head())

yearly_reviews = feature_df.groupby("review_year").size()

print("\nReview by year:")
print(yearly_reviews)

print("\nEngineered features:")
print(feature_df[[
    "high_rating",
    "review_length",
    "total_engagement",
    "review_year",
    "review_month",
    "year_month"
]].head())


# task 7 step 3
feature_columns = [
    "high_rating",
    "review_length",
    "review_word_count",
    "review_year",
    "review_month",
    "total_votes",
    "net_votes",
    "has_reply",
    "total_engagement",
    "year_month"
]

print("\nMissing values:")
print(feature_df[feature_columns].isnull().sum())

assert feature_df["high_rating"].isin([0,1]).all()
assert (feature_df["review_length"] >= 0).all()
assert (feature_df["total_engagement"] >= 0).all()
assert feature_df["review_month"].between(1,12).all()
assert feature_df["review_year"].notna().all()
assert feature_df["year_month"].notna().all()
assert (feature_df["review_word_count"] >= 0).all()
assert (feature_df["total_votes"] >= 0).all()
assert feature_df["has_reply"].isin([0, 1]).all()
assert (
    feature_df["net_votes"] ==
    feature_df["thumbs_up"] - feature_df["thumbs_down"]
).all()

print("\nAll feature validations passed")

assert (feature_df["review_length"] >= 0).all()

feature_path = output_path / "recipe_reviews_features.csv"

feature_df.to_csv(feature_path, index=False)

print("\nFeature-engineered dataset saved!")

saved_features = pd.read_csv(feature_path)

assert saved_features.shape == feature_df.shape
assert saved_features.columns.tolist() == feature_df.columns.tolist()

print("\nSaved dataset verified!")
print("Rows:", saved_features.shape[0])
print("Columns:", saved_features.shape[1])


# task 8
# req 1 bar chart of stars
plt.figure(figsize=(8,5))

sns.countplot(
    data=rated_reviews,
    x="stars",
    color="steelblue"
)

plt.title("Distribution of recipe ratings")
plt.xlabel("Star rating")
plt.ylabel("Number of reviews")

plt.tight_layout()
plt.savefig(figures_path / "rating_distribution.png")
plt.show()

# task 8 req 4 line chart of review activity
plt.figure(figsize=(10,5))

sns.lineplot(
    data=monthly_reviews,
    x="review_month",
    y="total_reviews",
    marker="o"
)

plt.title("Number of recipe reviews over time")
plt.xlabel("Month")
plt.ylabel("Number of reviews (log scale)")

plt.xticks(rotation=45)
plt.yscale("log")
plt.tight_layout()

plt.savefig(figures_path / "monthly_review_trend.png")
plt.show()

# task 8 req 2 average ratings by recipe 
plt.figure(figsize=(10,5))

sns.barplot(
    data=top_recipes,
    x="average_rating",
    y="recipe_name",
    color="steelblue"
)

plt.title("Top 10 recipes by average rating")
plt.xlabel("Avergae star rating")
plt.ylabel("Recipe name")
plt.xlim(0,5)

plt.tight_layout()
plt.savefig(figures_path / "top_recipe_ratings.png")
plt.show()

# task 8 req 3 review length across star ratings
plt.figure(figsize=(9,5))

sns.boxplot(
    data=rated_reviews,
    x="stars",
    y="review_length",
    color="steelblue",
    showfliers=False
)

plt.title("Review length by star rating")
plt.xlabel("Star Rating")
plt.ylabel("Review length (word count)")

plt.tight_layout()
plt.savefig(figures_path / "review_length_boxplot.png")
plt.show()

# task 8 req 5 scatter plot
plt.figure(figsize=(9,5))

sns.scatterplot(
    data=rated_reviews,
    x="review_length",
    y="stars",
    alpha=0.3
)

plt.title("Relationship between review length and star rating")
plt.xlabel("Review length (word count)")
plt.ylabel("Star rating")

plt.tight_layout()
plt.savefig(figures_path / "review_length_scatterplot.png")
plt.show()

# task 8 req 6 correlation heatmap
plt.figure(figsize=(8,6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.title("Correlation between review variables")

plt.tight_layout()
plt.savefig(figures_path / "correlation_heatmap.png")
plt.show()


# task 9
# 1 define x and y

X = feature_df[[
    "review_length",
    "review_word_count",
    "user_reputation",
    "recipe_number",
    "review_year",
    "review_month"
]].copy()

X["review_month"] = X["review_month"].astype(str)

y = feature_df["high_rating"]


print("Features:")
print(X.head())

print("\nTarget:")
print(y.head())

print("\nMissing feature values:")
print(X.isnull().sum())

print("\nTarget distribution:")
print(y.value_counts())

# 2 split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# 3, 4, 5 numerical preprocessing
numerical_features = [
    "review_length",
    "review_word_count",
    "user_reputation",
    "recipe_number",
    "review_year"
]


numerical_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 6, 7  categorical preprocessing
categorical_features = ["review_month"]
categorical_preprocessor = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer([
    ("num", numerical_preprocessor, numerical_features),
    ("cat", categorical_preprocessor, categorical_features)
])

# 8, 9 preprocessing & modeling
dummy_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", DummyClassifier(strategy="most_frequent"))
])

logistic_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

# 9, 10 training models
dummy_pipeline.fit(X_train, y_train)
logistic_pipeline.fit(X_train, y_train)

print("Both models trained successfully")

dummy_predictions = dummy_pipeline.predict(X_test)
logistic_predictions = logistic_pipeline.predict(X_test)


print("\nFirst 10 dummy predictions:")
print(dummy_predictions[:10])

print("\nFirst 10 Logistic Regression predictions:")
print(logistic_predictions[:10])

print("\nFirst 10 actial values:")
print(y_test.head(10).values)

# 11, 12

# dummy classifier
print("\nDummy Classifier Results:")
print("Accuracy:", accuracy_score(y_test, dummy_predictions))
print("Precision:", precision_score(y_test, dummy_predictions, zero_division=0))
print("Recall:", recall_score(y_test, dummy_predictions, zero_division=0))
print("F1-score:", f1_score(y_test, dummy_predictions, zero_division=0))

# logistic regression
print("\nLogistic Regression Results:")
print("Accuracy:", accuracy_score(y_test, logistic_predictions))
print("Precision:", precision_score(y_test, logistic_predictions, zero_division=0))
print("Recall:", recall_score(y_test, logistic_predictions, zero_division=0))
print("F1-score:", f1_score(y_test, logistic_predictions, zero_division=0))

# confusion matrix
dummy_cm = confusion_matrix(y_test, dummy_predictions)
logistic_cm = confusion_matrix(y_test, logistic_predictions)

print("\nDummy classifier confusion matrix:")
print(dummy_cm)

print("\nLogistic regression confusion matrix:")
print(logistic_cm)

plt.figure(figsize=(6,5))

sns.heatmap(
    logistic_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Low rating", "High rating"],
    yticklabels=["Low rating", "High rating"]
)

plt.title("logistic regression confusion matrix")
plt.xlabel("Predicted rating")
plt.ylabel("Actual rating")

plt.tight_layout()
plt.savefig(figures_path / "logistic_confusion_matrix.png")
plt.show()

# task 10
# step 1 rechecks
print("\nFINAL DATA VALIDATION")

print("\nDataset shape:")
print(feature_df.shape)

print("\nData types:")
print(feature_df.dtypes)

print("\nMissing values:")
print(feature_df.isnull().sum())

print("\nDuplicate rows:")
print(feature_df.duplicated().sum())

# task 10 step 2 assertions
assert len(feature_df) > 0, "Dataset is empty"
assert feature_df["stars"].between(1, 5).all(), "Invalid star ratings found"
assert feature_df["high_rating"].isin([0, 1]).all(), "Invalid target values found"
assert (feature_df["review_length"] >= 0).all(), "Negative review lengths found"
assert (feature_df["total_engagement"] >= 0).all(), "Negative engagement values found"
assert len(X_train) + len(X_test) == len(feature_df), "Incorrect train-test split"

print("\nAll validation assertions passed!")

# task 10 step 3 save cleaned dataset
feature_df.to_csv(tables_path / "analysis_ready_reviews.csv", index=False)
print("\nAnalysis-ready dataset saved successfully!")

# step 4 verify saved figs, tables
print("\nSaved Figures:")
for file in sorted(figures_path.glob("*.png")):
    print(file.name)

print("\nSaved Tables:")
for file in sorted(tables_path.glob("*.csv")):
    print(file.name)

assert (tables_path / "analysis_ready_reviews.csv").exists(), "Analysis-ready dataset missing"
assert (figures_path / "logistic_confusion_matrix.png").exists(), "Confusion matrix missing"

print("\nRequired final files found!")

# task 10 step 5
saved_data = pd.read_csv(tables_path / "analysis_ready_reviews.csv")

saved_stats = pd.read_csv(tables_path / "descriptive_stats.csv")

assert saved_data.shape == feature_df.shape, "Saved dataset shape does not match"
assert len(saved_stats) > 0, "Descriptive statistics table is empty"

print("\nSaved dataset shape:", saved_data.shape)
print("Descriptive statistics table shape:", saved_stats.shape)

print("\nSaved files successfully verified!")

# completion summary

print("\nCompletion Summary")

print("\nFinal dataset:", feature_df.shape)

print("\nOutput Files:")

print("\nFigures:")
for file in sorted(figures_path.glob("*.png")):
    print("-", file.name)

print("\nTables:")
for file in sorted(tables_path.glob("*.csv")):
    print("-", file.name)

print("\nTotal figures:", len(list(figures_path.glob("*.png"))))
print("Total tables:", len(list(tables_path.glob("*.csv"))))

print("\nAll tasks completed!")
