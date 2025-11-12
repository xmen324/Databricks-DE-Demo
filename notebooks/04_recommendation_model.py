# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Product Recommendation Model
# MAGIC
# MAGIC ## Overview
# MAGIC Build a **collaborative filtering** recommendation system using **Alternating Least Squares (ALS)**.
# MAGIC
# MAGIC **What is Collaborative Filtering?**
# MAGIC - Predicts user preferences based on similar users' behavior
# MAGIC - "Customers who bought X also bought Y"
# MAGIC - Works without needing product features
# MAGIC
# MAGIC **This notebook:**
# MAGIC 1. Loads user-item interaction data from Gold layer
# MAGIC 2. Prepares training data
# MAGIC 3. Trains ALS model
# MAGIC 4. Evaluates model performance
# MAGIC 5. Generates product recommendations
# MAGIC 6. Saves recommendations to Gold layer
# MAGIC
# MAGIC **Key Concepts:** MLlib, collaborative filtering, model evaluation

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Configuration and Libraries

# COMMAND ----------

# MAGIC %run ../config/config

# COMMAND ----------

from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col, explode, count, avg, collect_list, array, struct, lit
from pyspark.sql.window import Window
import matplotlib.pyplot as plt
import pandas as pd

print("Libraries loaded successfully!")
print(f"\nML Configuration:")
print(f"  ALS Rank: {ML_CONFIGS['als_rank']}")
print(f"  Max Iterations: {ML_CONFIGS['als_max_iter']}")
print(f"  Regularization: {ML_CONFIGS['als_reg_param']}")
print(f"  Recommendations per user: {ML_CONFIGS['recommendation_count']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load and Prepare Data

# COMMAND ----------

print("Loading user-item interaction matrix...")

# Load user-item matrix from Gold layer
user_item_df = spark.table(TABLES['gold']['user_item_matrix'])

print(f"Total interactions: {user_item_df.count():,}")
print(f"Unique customers: {user_item_df.select('customer_id').distinct().count():,}")
print(f"Unique products: {user_item_df.select('product_id').distinct().count():,}")

display(user_item_df.limit(10))

# COMMAND ----------

# Data statistics
print("Interaction Statistics:")
user_item_df.select('implicit_rating', 'purchase_count', 'total_spent').summary().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Split Data (Train/Test)

# COMMAND ----------

print("Splitting data into training and test sets...")

# Split: 80% training, 20% test
train_data, test_data = user_item_df.randomSplit([0.8, 0.2], seed=42)

print(f"Training set: {train_data.count():,} interactions")
print(f"Test set: {test_data.count():,} interactions")

# Cache for better performance
train_data.cache()
test_data.cache()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train ALS Model

# COMMAND ----------

print("Training ALS collaborative filtering model...")
print("This may take 2-3 minutes...")

# Initialize ALS model
als = ALS(
    rank=ML_CONFIGS['als_rank'],
    maxIter=ML_CONFIGS['als_max_iter'],
    regParam=ML_CONFIGS['als_reg_param'],
    userCol="customer_id",
    itemCol="product_id",
    ratingCol="implicit_rating",
    coldStartStrategy="drop",  # Drop users/items with no training data
    implicitPrefs=True,  # Use implicit feedback (purchase counts)
    nonnegative=True  # Non-negative latent factors
)

# Train the model
model = als.fit(train_data)

print("✓ Model training complete!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Evaluate Model

# COMMAND ----------

print("Evaluating model on test set...")

# Generate predictions on test data
predictions = model.transform(test_data)

# Show some predictions
print("\nSample Predictions:")
display(
    predictions
    .select("customer_id", "product_id", "implicit_rating", "prediction")
    .limit(10)
)

# COMMAND ----------

# Calculate RMSE (Root Mean Square Error)
evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="implicit_rating",
    predictionCol="prediction"
)

rmse = evaluator.evaluate(predictions)
print(f"\n📊 Model Performance:")
print(f"  Root Mean Square Error (RMSE): {rmse:.4f}")
print(f"  Lower RMSE is better (closer predictions to actual)")

# Calculate MAE (Mean Absolute Error)
evaluator_mae = RegressionEvaluator(
    metricName="mae",
    labelCol="implicit_rating",
    predictionCol="prediction"
)

mae = evaluator_mae.evaluate(predictions)
print(f"  Mean Absolute Error (MAE): {mae:.4f}")

# COMMAND ----------

# Distribution of predictions vs actuals
print("\nPrediction Statistics:")
predictions.select("prediction").summary().show()

print("\nActual Rating Statistics:")
predictions.select("implicit_rating").summary().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Generate Recommendations

# COMMAND ----------

print("Generating product recommendations for all customers...")

# Generate top N recommendations for each customer
customer_recommendations = model.recommendForAllUsers(ML_CONFIGS['recommendation_count'])

print(f"Generated recommendations for {customer_recommendations.count():,} customers")

# Show sample recommendations
print("\nSample Recommendations:")
display(customer_recommendations.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Transform Recommendations for Storage

# COMMAND ----------

print("Transforming recommendations into tabular format...")

# Explode recommendations array into separate rows
recommendations_exploded = (
    customer_recommendations
    .select(
        col("customer_id"),
        explode(col("recommendations")).alias("recommendation")
    )
    .select(
        col("customer_id"),
        col("recommendation.product_id").alias("recommended_product_id"),
        col("recommendation.rating").alias("recommendation_score")
    )
    # Add rank within each customer
    .withColumn("recommendation_rank",
        row_number().over(
            Window.partitionBy("customer_id")
            .orderBy(col("recommendation_score").desc())
        )
    )
)

print(f"Total recommendation rows: {recommendations_exploded.count():,}")
display(recommendations_exploded.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Enrich Recommendations with Product Details

# COMMAND ----------

print("Enriching recommendations with product information...")

# Load product data
products = spark.table(TABLES['silver']['products'])

# Join recommendations with product details
recommendations_enriched = (
    recommendations_exploded
    .join(
        products.select("product_id", "product_name", "category", "subcategory", "price"),
        recommendations_exploded.recommended_product_id == products.product_id,
        "inner"
    )
    # Add metadata
    .withColumn("model_version", lit("als_v1"))
    .withColumn("generated_timestamp", current_timestamp())

    .select(
        "customer_id",
        "recommendation_rank",
        "recommended_product_id",
        "product_name",
        "category",
        "subcategory",
        "price",
        "recommendation_score",
        "model_version",
        "generated_timestamp"
    )
)

print(f"Enriched recommendations count: {recommendations_enriched.count():,}")
display(recommendations_enriched.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Save Recommendations to Gold Layer

# COMMAND ----------

print(f"Writing recommendations to {TABLES['gold']['product_recommendations']}...")

(
    recommendations_enriched.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['gold']['product_recommendations'])
)

print("✓ Recommendations saved to Gold layer!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Recommendation Quality Analysis

# COMMAND ----------

print("Analyzing recommendation quality...")

# Check recommendation diversity (how many unique products recommended)
unique_recommended = recommendations_enriched.select("recommended_product_id").distinct().count()
total_products = products.count()

print(f"\n📊 Recommendation Diversity:")
print(f"  Unique products recommended: {unique_recommended:,}")
print(f"  Total products available: {total_products:,}")
print(f"  Coverage: {(unique_recommended/total_products)*100:.2f}%")

# COMMAND ----------

# Most frequently recommended products
print("\nMost Frequently Recommended Products:")
display(
    recommendations_enriched
    .groupBy("product_name", "category")
    .agg(count("customer_id").alias("times_recommended"))
    .orderBy(col("times_recommended").desc())
    .limit(10)
)

# COMMAND ----------

# Recommendations by category
print("\nRecommendations by Category:")
display(
    recommendations_enriched
    .groupBy("category")
    .agg(count("customer_id").alias("recommendation_count"))
    .orderBy(col("recommendation_count").desc())
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Example: Get Recommendations for Specific Customer

# COMMAND ----------

# Example: Get recommendations for customer 100
example_customer_id = 100

print(f"Recommendations for Customer {example_customer_id}:")

customer_recs = (
    spark.table(TABLES['gold']['product_recommendations'])
    .filter(col("customer_id") == example_customer_id)
    .orderBy("recommendation_rank")
)

display(customer_recs)

# COMMAND ----------

# Show what this customer has already purchased
print(f"\nCustomer {example_customer_id}'s Purchase History:")

purchase_history = (
    spark.table(TABLES['gold']['user_item_matrix'])
    .filter(col("customer_id") == example_customer_id)
    .join(
        products.select("product_id", "product_name", "category"),
        "product_id",
        "inner"
    )
    .orderBy(col("purchase_count").desc())
    .select("product_name", "category", "purchase_count", "total_spent")
)

display(purchase_history)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Model Insights & Visualization

# COMMAND ----------

# Get recommendation score distribution
print("Recommendation Score Distribution:")

score_stats = recommendations_enriched.select("recommendation_score").summary()
display(score_stats)

# COMMAND ----------

# Sample visualization (convert to Pandas for plotting)
print("Creating recommendation score distribution plot...")

score_sample = (
    recommendations_enriched
    .select("recommendation_score")
    .sample(0.1)  # Sample 10% for visualization
    .toPandas()
)

plt.figure(figsize=(10, 6))
plt.hist(score_sample['recommendation_score'], bins=50, edgecolor='black')
plt.xlabel('Recommendation Score')
plt.ylabel('Frequency')
plt.title('Distribution of Recommendation Scores')
plt.grid(True, alpha=0.3)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

print("="*60)
print("RECOMMENDATION MODEL SUMMARY")
print("="*60)

print(f"\n🤖 Model Details:")
print(f"  Algorithm: Alternating Least Squares (ALS)")
print(f"  Type: Collaborative Filtering (Implicit Feedback)")
print(f"  Rank: {ML_CONFIGS['als_rank']}")
print(f"  Iterations: {ML_CONFIGS['als_max_iter']}")
print(f"  Regularization: {ML_CONFIGS['als_reg_param']}")

print(f"\n📊 Performance Metrics:")
print(f"  RMSE: {rmse:.4f}")
print(f"  MAE: {mae:.4f}")

print(f"\n🎯 Recommendations Generated:")
total_recs = recommendations_enriched.count()
total_customers = recommendations_enriched.select("customer_id").distinct().count()
print(f"  Total recommendations: {total_recs:,}")
print(f"  Customers with recommendations: {total_customers:,}")
print(f"  Recommendations per customer: {ML_CONFIGS['recommendation_count']}")

print(f"\n✅ Output:")
print(f"  Table: {TABLES['gold']['product_recommendations']}")
print(f"  Columns: customer_id, product_name, category, score, rank")

print(f"\n💡 Use Cases:")
print(f"  ✓ Personalized product recommendations")
print(f"  ✓ 'Customers who bought X also bought Y'")
print(f"  ✓ Email marketing campaigns")
print(f"  ✓ Website product suggestions")
print(f"  ✓ Cross-selling opportunities")

print("\n" + "="*60)
print("🎉 Medallion Architecture Demo Complete!")
print("="*60)

print("\nAll Layers:")
print(f"  Bronze: Raw data ingestion ✓")
print(f"  Silver: Data cleansing & validation ✓")
print(f"  Gold: Business aggregations ✓")
print(f"  ML: Recommendation model ✓")

print("\n" + "="*60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sample Queries

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Get top 5 recommendations for a specific customer
# MAGIC SELECT
# MAGIC   customer_id,
# MAGIC   recommendation_rank,
# MAGIC   product_name,
# MAGIC   category,
# MAGIC   price,
# MAGIC   recommendation_score
# MAGIC FROM ${GOLD_SCHEMA}.product_recommendations
# MAGIC WHERE customer_id = 100
# MAGIC ORDER BY recommendation_rank
# MAGIC LIMIT 5

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Most recommended products overall
# MAGIC SELECT
# MAGIC   product_name,
# MAGIC   category,
# MAGIC   COUNT(DISTINCT customer_id) as recommended_to_customers,
# MAGIC   AVG(recommendation_score) as avg_score
# MAGIC FROM ${GOLD_SCHEMA}.product_recommendations
# MAGIC GROUP BY product_name, category
# MAGIC ORDER BY recommended_to_customers DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## Next Steps for Students
# MAGIC
# MAGIC **To extend this demo:**
# MAGIC
# MAGIC 1. **Try different ML algorithms:**
# MAGIC    - Matrix Factorization variations
# MAGIC    - Content-based filtering
# MAGIC    - Hybrid approaches
# MAGIC
# MAGIC 2. **Improve model:**
# MAGIC    - Tune hyperparameters (rank, iterations, regularization)
# MAGIC    - Add time decay (recent purchases weighted more)
# MAGIC    - Incorporate product features
# MAGIC
# MAGIC 3. **Add features:**
# MAGIC    - A/B testing framework
# MAGIC    - Real-time recommendations with Structured Streaming
# MAGIC    - Recommendation explanations
# MAGIC
# MAGIC 4. **Create dashboards:**
# MAGIC    - Build visualizations in Databricks SQL
# MAGIC    - Track recommendation click-through rates
# MAGIC    - Monitor model performance over time
# MAGIC
# MAGIC 5. **Production deployment:**
# MAGIC    - Set up MLflow for model tracking
# MAGIC    - Create model serving endpoint
# MAGIC    - Schedule retraining with Databricks Workflows
