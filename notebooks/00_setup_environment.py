# Databricks notebook source
# MAGIC %md
# MAGIC # 00 - Setup Environment
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook sets up the environment for the E-commerce Medallion Architecture demo.
# MAGIC
# MAGIC **What this notebook does:**
# MAGIC 1. Creates databases/schemas for Bronze, Silver, and Gold layers
# MAGIC 2. Configures Spark settings for optimal performance
# MAGIC 3. Verifies data files are available
# MAGIC 4. Sets up necessary paths and permissions
# MAGIC
# MAGIC **Run this notebook first!**

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Configuration

# COMMAND ----------

# MAGIC %run ../config/config

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Databases/Schemas

# COMMAND ----------

print("Creating databases for Medallion Architecture...")

# Create Bronze schema
spark.sql(f"CREATE DATABASE IF NOT EXISTS {BRONZE_SCHEMA}")
print(f"✓ Created database: {BRONZE_SCHEMA}")

# Create Silver schema
spark.sql(f"CREATE DATABASE IF NOT EXISTS {SILVER_SCHEMA}")
print(f"✓ Created database: {SILVER_SCHEMA}")

# Create Gold schema
spark.sql(f"CREATE DATABASE IF NOT EXISTS {GOLD_SCHEMA}")
print(f"✓ Created database: {GOLD_SCHEMA}")

# COMMAND ----------

# Verify databases were created
print("\nVerifying databases...")
databases = spark.sql("SHOW DATABASES").filter(
    f"databaseName LIKE '{DATABASE_PREFIX}%'"
).collect()

for db in databases:
    print(f"  ✓ {db.databaseName}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configure Spark Settings

# COMMAND ----------

print("Configuring Spark settings for optimal performance...")

# Apply Spark configurations
for key, value in SPARK_CONFIGS.items():
    spark.conf.set(key, value)
    print(f"  ✓ {key} = {value}")

# COMMAND ----------

# Display current Spark configuration
print("\nCurrent Spark Configuration:")
print(f"  Adaptive Query Execution: {spark.conf.get('spark.sql.adaptive.enabled')}")
print(f"  Delta Optimize Write: {spark.conf.get('spark.databricks.delta.optimizeWrite.enabled')}")
print(f"  Delta Auto Compact: {spark.conf.get('spark.databricks.delta.autoCompact.enabled')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify Data Files

# COMMAND ----------

print("Verifying raw data files...")

import os

raw_data_path = f"/dbfs{RAW_DATA_PATH}"
expected_files = ['customers.csv', 'products.csv', 'orders.csv', 'order_items.csv']

if os.path.exists(raw_data_path):
    existing_files = os.listdir(raw_data_path)
    print(f"\nFiles found in {RAW_DATA_PATH}:")

    all_found = True
    for file in expected_files:
        if file in existing_files:
            file_size = os.path.getsize(os.path.join(raw_data_path, file))
            print(f"  ✓ {file} ({file_size:,} bytes)")
        else:
            print(f"  ✗ {file} NOT FOUND")
            all_found = False

    if all_found:
        print("\n✓ All required data files are present!")
    else:
        print("\n⚠ Warning: Some data files are missing. Run generate_data.py first!")
else:
    print(f"\n⚠ Warning: Directory {RAW_DATA_PATH} does not exist!")
    print("Run the data generation notebook first: data/generate_data.py")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Directory Structure

# COMMAND ----------

print("Creating directory structure...")

# Create directories for checkpoints and delta files
dbutils.fs.mkdirs(CHECKPOINT_PATH)
print(f"✓ Created: {CHECKPOINT_PATH}")

dbutils.fs.mkdirs(DELTA_PATH)
print(f"✓ Created: {DELTA_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Environment Summary

# COMMAND ----------

print("="*60)
print("ENVIRONMENT SETUP SUMMARY")
print("="*60)

print(f"\n📁 Databases Created:")
print(f"  Bronze: {BRONZE_SCHEMA}")
print(f"  Silver: {SILVER_SCHEMA}")
print(f"  Gold: {GOLD_SCHEMA}")

print(f"\n📂 Paths Configured:")
print(f"  Raw Data: {RAW_DATA_PATH}")
print(f"  Checkpoints: {CHECKPOINT_PATH}")
print(f"  Delta Tables: {DELTA_PATH}")

print(f"\n⚙️ Spark Configuration:")
print(f"  Adaptive Execution: Enabled")
print(f"  Delta Optimization: Enabled")
print(f"  Auto Compaction: Enabled")

print(f"\n✅ Environment setup complete!")
print("="*60)

print("\nNext Steps:")
print("1. Verify data files exist (run generate_data.py if needed)")
print("2. Run notebook: 01_bronze_layer.py")
print("="*60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test Query (Optional)

# COMMAND ----------

# Test that we can query the databases
print("Testing database access...")

try:
    # List all tables in bronze schema
    bronze_tables = spark.sql(f"SHOW TABLES IN {BRONZE_SCHEMA}").collect()
    print(f"\nTables in {BRONZE_SCHEMA}: {len(bronze_tables)}")

    silver_tables = spark.sql(f"SHOW TABLES IN {SILVER_SCHEMA}").collect()
    print(f"Tables in {SILVER_SCHEMA}: {len(silver_tables)}")

    gold_tables = spark.sql(f"SHOW TABLES IN {GOLD_SCHEMA}").collect()
    print(f"Tables in {GOLD_SCHEMA}: {len(gold_tables)}")

    print("\n✓ Database access test successful!")
except Exception as e:
    print(f"✗ Error testing database access: {e}")
