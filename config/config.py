# Databricks notebook source
# MAGIC %md
# MAGIC # Configuration Settings
# MAGIC
# MAGIC Centralized configuration for the E-commerce Medallion Architecture demo.

# COMMAND ----------

# Database and Schema Configuration
CATALOG_NAME = "main"  # Use 'main' for Databricks Community Edition
DATABASE_PREFIX = "ecommerce_demo"

# Schema names
BRONZE_SCHEMA = f"{DATABASE_PREFIX}_bronze"
SILVER_SCHEMA = f"{DATABASE_PREFIX}_silver"
GOLD_SCHEMA = f"{DATABASE_PREFIX}_gold"

# File paths
RAW_DATA_PATH = "/FileStore/ecommerce_demo/raw/"
CHECKPOINT_PATH = "/FileStore/ecommerce_demo/checkpoints/"
DELTA_PATH = "/FileStore/ecommerce_demo/delta/"

# Table names
TABLES = {
    'bronze': {
        'customers': f"{BRONZE_SCHEMA}.customers_raw",
        'products': f"{BRONZE_SCHEMA}.products_raw",
        'orders': f"{BRONZE_SCHEMA}.orders_raw",
        'order_items': f"{BRONZE_SCHEMA}.order_items_raw"
    },
    'silver': {
        'customers': f"{SILVER_SCHEMA}.customers",
        'products': f"{SILVER_SCHEMA}.products",
        'orders': f"{SILVER_SCHEMA}.orders",
        'order_items': f"{SILVER_SCHEMA}.order_items"
    },
    'gold': {
        'customer_metrics': f"{GOLD_SCHEMA}.customer_metrics",
        'product_performance': f"{GOLD_SCHEMA}.product_performance",
        'daily_sales': f"{GOLD_SCHEMA}.daily_sales",
        'user_item_matrix': f"{GOLD_SCHEMA}.user_item_matrix",
        'product_recommendations': f"{GOLD_SCHEMA}.product_recommendations"
    }
}

# Spark Configuration
SPARK_CONFIGS = {
    'spark.sql.adaptive.enabled': 'true',
    'spark.sql.adaptive.coalescePartitions.enabled': 'true',
    'spark.databricks.delta.optimizeWrite.enabled': 'true',
    'spark.databricks.delta.autoCompact.enabled': 'true'
}

# ML Configuration
ML_CONFIGS = {
    'als_rank': 10,
    'als_max_iter': 10,
    'als_reg_param': 0.1,
    'recommendation_count': 10,
    'train_test_split': 0.8
}

# Data Quality Thresholds
DATA_QUALITY = {
    'max_null_percentage': 0.05,  # 5% max nulls allowed
    'min_completeness': 0.95,     # 95% min completeness
    'max_duplicate_percentage': 0.01  # 1% max duplicates
}

print("Configuration loaded successfully!")
print(f"Bronze Schema: {BRONZE_SCHEMA}")
print(f"Silver Schema: {SILVER_SCHEMA}")
print(f"Gold Schema: {GOLD_SCHEMA}")
