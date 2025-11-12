# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Bronze Layer (Raw Data Ingestion)
# MAGIC
# MAGIC ## Overview
# MAGIC The **Bronze layer** stores raw data as-is from source systems with minimal transformation.
# MAGIC
# MAGIC **Purpose:**
# MAGIC - Preserve source data in original format
# MAGIC - Enable data lineage and auditing
# MAGIC - Support reprocessing if needed
# MAGIC
# MAGIC **This notebook:**
# MAGIC 1. Reads CSV files from raw data directory
# MAGIC 2. Adds metadata columns (ingestion timestamp, source file)
# MAGIC 3. Saves as Delta tables in Bronze schema
# MAGIC 4. Implements idempotent loading
# MAGIC
# MAGIC **Key Concepts:** Raw data preservation, Delta Lake, schema inference

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Configuration and Utilities

# COMMAND ----------

# MAGIC %run ../config/config

# COMMAND ----------

from pyspark.sql.functions import current_timestamp, input_file_name, lit
from pyspark.sql.types import *
from datetime import datetime

print("Libraries and configuration loaded!")
print(f"Bronze Schema: {BRONZE_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load Customers Data

# COMMAND ----------

print("Loading customers data from CSV...")

# Define schema explicitly for better control
customers_schema = StructType([
    StructField("customer_id", IntegerType(), False),
    StructField("first_name", StringType(), True),
    StructField("last_name", StringType(), True),
    StructField("email", StringType(), True),
    StructField("phone", StringType(), True),
    StructField("city", StringType(), True),
    StructField("state", StringType(), True),
    StructField("zip_code", StringType(), True),
    StructField("registration_date", StringType(), True),
    StructField("customer_segment", StringType(), True)
])

# Read CSV file
customers_raw_df = (
    spark.read
    .format("csv")
    .option("header", "true")
    .schema(customers_schema)
    .load(f"{RAW_DATA_PATH}customers.csv")
)

# Add metadata columns
customers_bronze_df = (
    customers_raw_df
    .withColumn("ingestion_timestamp", current_timestamp())
    .withColumn("source_file", input_file_name())
    .withColumn("bronze_layer_date", lit(datetime.now().strftime("%Y-%m-%d")))
)

# Display sample
print(f"Loaded {customers_bronze_df.count():,} customer records")
display(customers_bronze_df.limit(5))

# COMMAND ----------

# Write to Bronze Delta table
print(f"Writing to {TABLES['bronze']['customers']}...")

(
    customers_bronze_df.write
    .format("delta")
    .mode("overwrite")  # Use "append" for incremental loads
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['bronze']['customers'])
)

print(f"✓ Customers data loaded to Bronze layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load Products Data

# COMMAND ----------

print("Loading products data from CSV...")

products_schema = StructType([
    StructField("product_id", IntegerType(), False),
    StructField("product_name", StringType(), True),
    StructField("category", StringType(), True),
    StructField("subcategory", StringType(), True),
    StructField("price", DoubleType(), True),
    StructField("cost", DoubleType(), True),
    StructField("stock_quantity", IntegerType(), True),
    StructField("supplier", StringType(), True),
    StructField("weight_kg", DoubleType(), True)
])

products_raw_df = (
    spark.read
    .format("csv")
    .option("header", "true")
    .schema(products_schema)
    .load(f"{RAW_DATA_PATH}products.csv")
)

products_bronze_df = (
    products_raw_df
    .withColumn("ingestion_timestamp", current_timestamp())
    .withColumn("source_file", input_file_name())
    .withColumn("bronze_layer_date", lit(datetime.now().strftime("%Y-%m-%d")))
)

print(f"Loaded {products_bronze_df.count():,} product records")
display(products_bronze_df.limit(5))

# COMMAND ----------

# Write to Bronze Delta table
print(f"Writing to {TABLES['bronze']['products']}...")

(
    products_bronze_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['bronze']['products'])
)

print(f"✓ Products data loaded to Bronze layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Load Orders Data

# COMMAND ----------

print("Loading orders data from CSV...")

orders_schema = StructType([
    StructField("order_id", IntegerType(), False),
    StructField("customer_id", IntegerType(), True),
    StructField("order_date", StringType(), True),
    StructField("order_status", StringType(), True),
    StructField("payment_method", StringType(), True),
    StructField("shipping_cost", DoubleType(), True)
])

orders_raw_df = (
    spark.read
    .format("csv")
    .option("header", "true")
    .schema(orders_schema)
    .load(f"{RAW_DATA_PATH}orders.csv")
)

orders_bronze_df = (
    orders_raw_df
    .withColumn("ingestion_timestamp", current_timestamp())
    .withColumn("source_file", input_file_name())
    .withColumn("bronze_layer_date", lit(datetime.now().strftime("%Y-%m-%d")))
)

print(f"Loaded {orders_bronze_df.count():,} order records")
display(orders_bronze_df.limit(5))

# COMMAND ----------

# Write to Bronze Delta table
print(f"Writing to {TABLES['bronze']['orders']}...")

(
    orders_bronze_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['bronze']['orders'])
)

print(f"✓ Orders data loaded to Bronze layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Load Order Items Data

# COMMAND ----------

print("Loading order items data from CSV...")

order_items_schema = StructType([
    StructField("order_item_id", IntegerType(), False),
    StructField("order_id", IntegerType(), True),
    StructField("product_id", IntegerType(), True),
    StructField("quantity", IntegerType(), True),
    StructField("unit_price", DoubleType(), True),
    StructField("discount", DoubleType(), True),
    StructField("line_total", DoubleType(), True)
])

order_items_raw_df = (
    spark.read
    .format("csv")
    .option("header", "true")
    .schema(order_items_schema)
    .load(f"{RAW_DATA_PATH}order_items.csv")
)

order_items_bronze_df = (
    order_items_raw_df
    .withColumn("ingestion_timestamp", current_timestamp())
    .withColumn("source_file", input_file_name())
    .withColumn("bronze_layer_date", lit(datetime.now().strftime("%Y-%m-%d")))
)

print(f"Loaded {order_items_bronze_df.count():,} order item records")
display(order_items_bronze_df.limit(5))

# COMMAND ----------

# Write to Bronze Delta table
print(f"Writing to {TABLES['bronze']['order_items']}...")

(
    order_items_bronze_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['bronze']['order_items'])
)

print(f"✓ Order items data loaded to Bronze layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Verify Bronze Layer Tables

# COMMAND ----------

print("Verifying Bronze layer tables...")

# List all tables in Bronze schema
bronze_tables = spark.sql(f"SHOW TABLES IN {BRONZE_SCHEMA}").toPandas()
print(f"\nTables in {BRONZE_SCHEMA}:")
display(bronze_tables)

# COMMAND ----------

# Get row counts for all Bronze tables
print("\nBronze Layer Row Counts:")
print("-" * 50)

for table_name, full_table_name in TABLES['bronze'].items():
    count = spark.table(full_table_name).count()
    print(f"{table_name:20s}: {count:,} rows")

print("-" * 50)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Delta Lake Features Demo

# COMMAND ----------

# MAGIC %md
# MAGIC ### Show Table History (Time Travel)

# COMMAND ----------

# Show table history
print("Table History for Customers:")
display(spark.sql(f"DESCRIBE HISTORY {TABLES['bronze']['customers']} LIMIT 5"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Show Table Details

# COMMAND ----------

# Show detailed table information
print("Table Details for Customers:")
display(spark.sql(f"DESCRIBE DETAIL {TABLES['bronze']['customers']}"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

print("="*60)
print("BRONZE LAYER INGESTION SUMMARY")
print("="*60)

print(f"\n✓ Data loaded from: {RAW_DATA_PATH}")
print(f"✓ Tables created in: {BRONZE_SCHEMA}")

print(f"\n📊 Tables Created:")
for table_name in TABLES['bronze'].keys():
    count = spark.table(TABLES['bronze'][table_name]).count()
    print(f"  {table_name}: {count:,} records")

print(f"\n🔑 Key Features:")
print(f"  ✓ Raw data preserved in Delta format")
print(f"  ✓ Metadata columns added (ingestion_timestamp, source_file)")
print(f"  ✓ ACID transactions enabled")
print(f"  ✓ Time travel capability available")

print("\n⚠️ Bronze Layer Characteristics:")
print("  - Minimal transformation")
print("  - Source data preserved as-is")
print("  - Schema enforced")
print("  - Ready for Silver layer processing")

print("\n" + "="*60)
print("Next Step: Run notebook 02_silver_layer.py")
print("="*60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sample Queries

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Sample query: Top 10 customers by registration date
# MAGIC SELECT customer_id, first_name, last_name, email, registration_date, customer_segment
# MAGIC FROM ${BRONZE_SCHEMA}.customers_raw
# MAGIC ORDER BY registration_date
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Sample query: Products by category
# MAGIC SELECT category, COUNT(*) as product_count, AVG(price) as avg_price
# MAGIC FROM ${BRONZE_SCHEMA}.products_raw
# MAGIC GROUP BY category
# MAGIC ORDER BY product_count DESC
