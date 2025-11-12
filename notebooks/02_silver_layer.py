# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Silver Layer (Data Cleansing & Validation)
# MAGIC
# MAGIC ## Overview
# MAGIC The **Silver layer** contains validated, cleaned, and enriched business data.
# MAGIC
# MAGIC **Purpose:**
# MAGIC - Validate data quality
# MAGIC - Remove duplicates
# MAGIC - Standardize formats
# MAGIC - Enforce business rules
# MAGIC - Create conformed dimensions
# MAGIC
# MAGIC **This notebook:**
# MAGIC 1. Reads data from Bronze layer
# MAGIC 2. Applies data quality checks
# MAGIC 3. Cleanses and transforms data
# MAGIC 4. Saves to Silver layer Delta tables
# MAGIC
# MAGIC **Key Concepts:** Data quality, deduplication, joins, business rules

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Configuration and Utilities

# COMMAND ----------

# MAGIC %run ../config/config

# COMMAND ----------

# MAGIC %run ../utils/data_quality

# COMMAND ----------

from pyspark.sql.functions import (
    col, to_date, trim, upper, lower, regexp_replace,
    when, coalesce, concat, lit, datediff, current_date,
    row_number, count, sum as sql_sum
)
from pyspark.sql.window import Window
from datetime import datetime

print("Libraries and configuration loaded!")
print(f"Silver Schema: {SILVER_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Process Customers Data

# COMMAND ----------

print("Processing customers data...")

# Read from Bronze layer
customers_bronze = spark.table(TABLES['bronze']['customers'])

print(f"Bronze customers count: {customers_bronze.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Data Quality Checks

# COMMAND ----------

# Check for nulls
print("Checking for null values...")
null_check = check_null_counts(customers_bronze, ['customer_id', 'email', 'first_name', 'last_name'])
display(null_check)

# COMMAND ----------

# Check for duplicates
print("Checking for duplicates...")
dup_check = check_duplicates(customers_bronze, ['customer_id'])
print(f"Duplicate customer_ids: {dup_check['duplicate_count']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Data Cleansing & Transformation

# COMMAND ----------

# Cleanse and transform customers data
customers_silver = (
    customers_bronze
    # Remove duplicates (keep latest by ingestion timestamp)
    .withColumn("row_num", row_number().over(
        Window.partitionBy("customer_id").orderBy(col("ingestion_timestamp").desc())
    ))
    .filter(col("row_num") == 1)
    .drop("row_num")

    # Standardize text fields
    .withColumn("first_name", trim(col("first_name")))
    .withColumn("last_name", trim(col("last_name")))
    .withColumn("email", lower(trim(col("email"))))
    .withColumn("state", upper(trim(col("state"))))

    # Convert date strings to date type
    .withColumn("registration_date", to_date(col("registration_date"), "yyyy-MM-dd"))

    # Add derived columns
    .withColumn("full_name", concat(col("first_name"), lit(" "), col("last_name")))
    .withColumn("customer_tenure_days", datediff(current_date(), col("registration_date")))

    # Clean phone numbers (remove formatting)
    .withColumn("phone_cleaned", regexp_replace(col("phone"), "[^0-9]", ""))

    # Add data quality flag
    .withColumn("is_valid",
        when(
            (col("customer_id").isNotNull()) &
            (col("email").isNotNull()) &
            (col("first_name").isNotNull()) &
            (col("last_name").isNotNull()) &
            (col("registration_date").isNotNull()),
            lit(True)
        ).otherwise(lit(False))
    )

    # Add processing metadata
    .withColumn("silver_processed_timestamp", current_timestamp())
    .withColumn("silver_layer_date", lit(datetime.now().strftime("%Y-%m-%d")))

    # Select and order columns
    .select(
        "customer_id",
        "first_name",
        "last_name",
        "full_name",
        "email",
        "phone",
        "phone_cleaned",
        "city",
        "state",
        "zip_code",
        "registration_date",
        "customer_tenure_days",
        "customer_segment",
        "is_valid",
        "silver_processed_timestamp",
        "ingestion_timestamp"
    )
)

print(f"Silver customers count: {customers_silver.count():,}")
display(customers_silver.limit(5))

# COMMAND ----------

# Write to Silver Delta table
print(f"Writing to {TABLES['silver']['customers']}...")

(
    customers_silver.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['silver']['customers'])
)

print(f"✓ Customers data written to Silver layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Process Products Data

# COMMAND ----------

print("Processing products data...")

products_bronze = spark.table(TABLES['bronze']['products'])
print(f"Bronze products count: {products_bronze.count():,}")

# COMMAND ----------

# Cleanse and transform products data
products_silver = (
    products_bronze
    # Remove duplicates
    .withColumn("row_num", row_number().over(
        Window.partitionBy("product_id").orderBy(col("ingestion_timestamp").desc())
    ))
    .filter(col("row_num") == 1)
    .drop("row_num")

    # Standardize text fields
    .withColumn("product_name", trim(col("product_name")))
    .withColumn("category", trim(col("category")))
    .withColumn("subcategory", trim(col("subcategory")))

    # Calculate profit margin
    .withColumn("profit_margin",
        when(col("price") > 0,
            ((col("price") - col("cost")) / col("price")) * 100
        ).otherwise(0)
    )

    # Categorize stock status
    .withColumn("stock_status",
        when(col("stock_quantity") == 0, "Out of Stock")
        .when(col("stock_quantity") < 50, "Low Stock")
        .when(col("stock_quantity") < 200, "In Stock")
        .otherwise("Well Stocked")
    )

    # Add price category
    .withColumn("price_category",
        when(col("price") < 20, "Budget")
        .when(col("price") < 100, "Mid-Range")
        .when(col("price") < 500, "Premium")
        .otherwise("Luxury")
    )

    # Data quality checks
    .withColumn("is_valid",
        when(
            (col("product_id").isNotNull()) &
            (col("product_name").isNotNull()) &
            (col("category").isNotNull()) &
            (col("price") > 0) &
            (col("cost") >= 0) &
            (col("price") >= col("cost")),
            lit(True)
        ).otherwise(lit(False))
    )

    # Add processing metadata
    .withColumn("silver_processed_timestamp", current_timestamp())

    # Select columns
    .select(
        "product_id",
        "product_name",
        "category",
        "subcategory",
        "price",
        "cost",
        "profit_margin",
        "stock_quantity",
        "stock_status",
        "price_category",
        "supplier",
        "weight_kg",
        "is_valid",
        "silver_processed_timestamp",
        "ingestion_timestamp"
    )
)

print(f"Silver products count: {products_silver.count():,}")
display(products_silver.limit(5))

# COMMAND ----------

# Write to Silver Delta table
print(f"Writing to {TABLES['silver']['products']}...")

(
    products_silver.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['silver']['products'])
)

print(f"✓ Products data written to Silver layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Process Orders Data

# COMMAND ----------

print("Processing orders data...")

orders_bronze = spark.table(TABLES['bronze']['orders'])
customers_silver_ref = spark.table(TABLES['silver']['customers'])

print(f"Bronze orders count: {orders_bronze.count():,}")

# COMMAND ----------

# Check referential integrity
print("Checking referential integrity with customers...")
ref_check = check_referential_integrity(
    orders_bronze,
    customers_silver_ref,
    "customer_id",
    "customer_id"
)
print(f"Orphaned orders (no matching customer): {ref_check['orphaned_records']}")

# COMMAND ----------

# Cleanse and transform orders data
orders_silver = (
    orders_bronze
    # Remove duplicates
    .withColumn("row_num", row_number().over(
        Window.partitionBy("order_id").orderBy(col("ingestion_timestamp").desc())
    ))
    .filter(col("row_num") == 1)
    .drop("row_num")

    # Convert date string to date type
    .withColumn("order_date", to_date(col("order_date"), "yyyy-MM-dd"))

    # Standardize status
    .withColumn("order_status", lower(trim(col("order_status"))))

    # Extract date components for partitioning and analysis
    .withColumn("order_year", year(col("order_date")))
    .withColumn("order_month", month(col("order_date")))
    .withColumn("order_quarter", quarter(col("order_date")))
    .withColumn("order_day_of_week", dayofweek(col("order_date")))
    .withColumn("order_week", weekofyear(col("order_date")))

    # Calculate days since order
    .withColumn("days_since_order", datediff(current_date(), col("order_date")))

    # Add is_completed flag
    .withColumn("is_completed",
        when(col("order_status") == "completed", lit(True))
        .otherwise(lit(False))
    )

    # Data quality validation
    .withColumn("is_valid",
        when(
            (col("order_id").isNotNull()) &
            (col("customer_id").isNotNull()) &
            (col("order_date").isNotNull()) &
            (col("order_status").isNotNull()) &
            (col("shipping_cost") >= 0),
            lit(True)
        ).otherwise(lit(False))
    )

    # Filter out orders with invalid customer references
    .join(customers_silver_ref.select("customer_id"), "customer_id", "inner")

    # Add processing metadata
    .withColumn("silver_processed_timestamp", current_timestamp())

    # Select columns
    .select(
        "order_id",
        "customer_id",
        "order_date",
        "order_year",
        "order_month",
        "order_quarter",
        "order_week",
        "order_day_of_week",
        "days_since_order",
        "order_status",
        "is_completed",
        "payment_method",
        "shipping_cost",
        "is_valid",
        "silver_processed_timestamp",
        "ingestion_timestamp"
    )
)

# Need to import year, month, quarter, dayofweek, weekofyear
from pyspark.sql.functions import year, month, quarter, dayofweek, weekofyear

orders_silver = (
    orders_bronze
    # Remove duplicates
    .withColumn("row_num", row_number().over(
        Window.partitionBy("order_id").orderBy(col("ingestion_timestamp").desc())
    ))
    .filter(col("row_num") == 1)
    .drop("row_num")

    # Convert date string to date type
    .withColumn("order_date", to_date(col("order_date"), "yyyy-MM-dd"))

    # Standardize status
    .withColumn("order_status", lower(trim(col("order_status"))))

    # Extract date components for partitioning and analysis
    .withColumn("order_year", year(col("order_date")))
    .withColumn("order_month", month(col("order_date")))
    .withColumn("order_quarter", quarter(col("order_date")))
    .withColumn("order_day_of_week", dayofweek(col("order_date")))
    .withColumn("order_week", weekofyear(col("order_date")))

    # Calculate days since order
    .withColumn("days_since_order", datediff(current_date(), col("order_date")))

    # Add is_completed flag
    .withColumn("is_completed",
        when(col("order_status") == "completed", lit(True))
        .otherwise(lit(False))
    )

    # Data quality validation
    .withColumn("is_valid",
        when(
            (col("order_id").isNotNull()) &
            (col("customer_id").isNotNull()) &
            (col("order_date").isNotNull()) &
            (col("order_status").isNotNull()) &
            (col("shipping_cost") >= 0),
            lit(True)
        ).otherwise(lit(False))
    )

    # Filter out orders with invalid customer references
    .join(customers_silver_ref.select("customer_id"), "customer_id", "inner")

    # Add processing metadata
    .withColumn("silver_processed_timestamp", current_timestamp())

    # Select columns
    .select(
        "order_id",
        "customer_id",
        "order_date",
        "order_year",
        "order_month",
        "order_quarter",
        "order_week",
        "order_day_of_week",
        "days_since_order",
        "order_status",
        "is_completed",
        "payment_method",
        "shipping_cost",
        "is_valid",
        "silver_processed_timestamp",
        "ingestion_timestamp"
    )
)

print(f"Silver orders count: {orders_silver.count():,}")
display(orders_silver.limit(5))

# COMMAND ----------

# Write to Silver Delta table
print(f"Writing to {TABLES['silver']['orders']}...")

(
    orders_silver.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['silver']['orders'])
)

print(f"✓ Orders data written to Silver layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Process Order Items Data

# COMMAND ----------

print("Processing order items data...")

order_items_bronze = spark.table(TABLES['bronze']['order_items'])
orders_silver_ref = spark.table(TABLES['silver']['orders'])
products_silver_ref = spark.table(TABLES['silver']['products'])

print(f"Bronze order items count: {order_items_bronze.count():,}")

# COMMAND ----------

# Cleanse and transform order items data
order_items_silver = (
    order_items_bronze
    # Remove duplicates
    .withColumn("row_num", row_number().over(
        Window.partitionBy("order_item_id").orderBy(col("ingestion_timestamp").desc())
    ))
    .filter(col("row_num") == 1)
    .drop("row_num")

    # Calculate total discount amount
    .withColumn("discount_amount", col("unit_price") * col("quantity") * col("discount"))

    # Recalculate line total for validation
    .withColumn("calculated_line_total",
        col("unit_price") * col("quantity") * (1 - col("discount"))
    )

    # Add validation flag
    .withColumn("is_valid",
        when(
            (col("order_item_id").isNotNull()) &
            (col("order_id").isNotNull()) &
            (col("product_id").isNotNull()) &
            (col("quantity") > 0) &
            (col("unit_price") >= 0) &
            (col("discount") >= 0) &
            (col("discount") < 1) &
            (abs(col("line_total") - col("calculated_line_total")) < 0.01),  # Allow 1 cent rounding
            lit(True)
        ).otherwise(lit(False))
    )

    # Filter for referential integrity
    .join(orders_silver_ref.select("order_id"), "order_id", "inner")
    .join(products_silver_ref.select("product_id"), "product_id", "inner")

    # Add processing metadata
    .withColumn("silver_processed_timestamp", current_timestamp())

    # Select columns
    .select(
        "order_item_id",
        "order_id",
        "product_id",
        "quantity",
        "unit_price",
        "discount",
        "discount_amount",
        "line_total",
        "is_valid",
        "silver_processed_timestamp",
        "ingestion_timestamp"
    )
)

# Need to import abs function
from pyspark.sql.functions import abs

order_items_silver = (
    order_items_bronze
    # Remove duplicates
    .withColumn("row_num", row_number().over(
        Window.partitionBy("order_item_id").orderBy(col("ingestion_timestamp").desc())
    ))
    .filter(col("row_num") == 1)
    .drop("row_num")

    # Calculate total discount amount
    .withColumn("discount_amount", col("unit_price") * col("quantity") * col("discount"))

    # Recalculate line total for validation
    .withColumn("calculated_line_total",
        col("unit_price") * col("quantity") * (1 - col("discount"))
    )

    # Add validation flag
    .withColumn("is_valid",
        when(
            (col("order_item_id").isNotNull()) &
            (col("order_id").isNotNull()) &
            (col("product_id").isNotNull()) &
            (col("quantity") > 0) &
            (col("unit_price") >= 0) &
            (col("discount") >= 0) &
            (col("discount") < 1) &
            (abs(col("line_total") - col("calculated_line_total")) < 0.01),  # Allow 1 cent rounding
            lit(True)
        ).otherwise(lit(False))
    )

    # Filter for referential integrity
    .join(orders_silver_ref.select("order_id"), "order_id", "inner")
    .join(products_silver_ref.select("product_id"), "product_id", "inner")

    # Add processing metadata
    .withColumn("silver_processed_timestamp", current_timestamp())

    # Select columns
    .select(
        "order_item_id",
        "order_id",
        "product_id",
        "quantity",
        "unit_price",
        "discount",
        "discount_amount",
        "line_total",
        "is_valid",
        "silver_processed_timestamp",
        "ingestion_timestamp"
    )
)

print(f"Silver order items count: {order_items_silver.count():,}")
display(order_items_silver.limit(5))

# COMMAND ----------

# Write to Silver Delta table
print(f"Writing to {TABLES['silver']['order_items']}...")

(
    order_items_silver.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['silver']['order_items'])
)

print(f"✓ Order items data written to Silver layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Data Quality Summary

# COMMAND ----------

print("Generating data quality summary...")

# Check validity across all silver tables
print("\nData Validity Check:")
print("-" * 50)

for table_name, full_table_name in TABLES['silver'].items():
    df = spark.table(full_table_name)
    total = df.count()
    valid = df.filter(col("is_valid") == True).count()
    invalid = total - valid
    validity_pct = (valid / total * 100) if total > 0 else 0

    print(f"{table_name:20s}: {valid:,}/{total:,} valid ({validity_pct:.2f}%)")

print("-" * 50)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

print("="*60)
print("SILVER LAYER PROCESSING SUMMARY")
print("="*60)

print(f"\n📊 Tables Processed:")
for table_name in TABLES['silver'].keys():
    count = spark.table(TABLES['silver'][table_name]).count()
    print(f"  {table_name}: {count:,} records")

print(f"\n🔍 Data Quality Improvements:")
print(f"  ✓ Duplicates removed")
print(f"  ✓ Text fields standardized")
print(f"  ✓ Date fields converted to proper types")
print(f"  ✓ Derived columns added")
print(f"  ✓ Referential integrity enforced")
print(f"  ✓ Data validation flags added")

print(f"\n✨ Transformations Applied:")
print(f"  ✓ Customer: Full name, tenure, phone cleanup")
print(f"  ✓ Product: Profit margin, stock status, price category")
print(f"  ✓ Orders: Date components, completion flags")
print(f"  ✓ Order Items: Discount amounts, validation")

print("\n" + "="*60)
print("Next Step: Run notebook 03_gold_layer.py")
print("="*60)
