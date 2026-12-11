-- Query 1
SELECT 'recipes' AS table_name, COUNT(*) AS total
FROM recipes
UNION ALL
SELECT 'users', COUNT(*) FROM users
UNION ALL
SELECT 'reviews', COUNT(*) FROM reviews;

--Query 2
SELECT comment_id, recipe_code, stars
FROM reviews
WHERE stars = 5
LIMIT 10;

-- Query 3
SELECT recipe_code,
AVG(stars) AS average_rating,
COUNT(*) AS total_reviews
FROM reviews
WHERE stars BETWEEN 1 AND 5
GROUP BY recipe_code
ORDER BY average_rating DESC;

--Query 4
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

--Query 5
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


--Query 6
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

--Query 7
SELECT strftime('%Y-%m', created_at) AS review_month,
COUNT(*) AS total_reviews
FROM reviews
GROUP BY review_month
ORDER BY review_month;