# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Gold Layer (Business Aggregations & Analytics)
# MAGIC
# MAGIC ## Overview
# MAGIC The **Gold layer** contains business-level aggregates optimized for analytics and ML.
# MAGIC
# MAGIC **Purpose:**
# MAGIC - Create business KPIs and metrics
# MAGIC - Build aggregated fact tables
# MAGIC - Generate features for machine learning
# MAGIC - Enable fast analytical queries
# MAGIC
# MAGIC **This notebook creates:**
# MAGIC 1. Customer Metrics (CLV, RFM, purchase patterns)
# MAGIC 2. Product Performance (sales, revenue, trends)
# MAGIC 3. Daily Sales Aggregations (time-series data)
# MAGIC 4. User-Item Matrix (for recommendations)
# MAGIC
# MAGIC **Key Concepts:** Window functions, aggregations, feature engineering

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Configuration

# COMMAND ----------

# MAGIC %run ../config/config

# COMMAND ----------

from pyspark.sql.functions import (
    col, sum as sql_sum, count, avg, max, min, stddev,
    datediff, current_date, concat_ws, collect_list,
    row_number, rank, dense_rank, ntile, percent_rank,
    year, month, dayofmonth, when, lit, round as sql_round,
    countDistinct, first, last
)
from pyspark.sql.window import Window
from datetime import datetime

print("Libraries and configuration loaded!")
print(f"Gold Schema: {GOLD_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Silver Layer Data

# COMMAND ----------

# Read Silver tables
customers = spark.table(TABLES['silver']['customers'])
products = spark.table(TABLES['silver']['products'])
orders = spark.table(TABLES['silver']['orders'])
order_items = spark.table(TABLES['silver']['order_items'])

print("Silver tables loaded:")
print(f"  Customers: {customers.count():,}")
print(f"  Products: {products.count():,}")
print(f"  Orders: {orders.count():,}")
print(f"  Order Items: {order_items.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Customer Metrics (Customer 360)

# COMMAND ----------

print("Building customer metrics...")

# Join orders with order_items to get order totals
order_totals = (
    orders
    .join(order_items, "order_id", "inner")
    .filter(col("is_completed") == True)  # Only completed orders
    .groupBy("order_id", "customer_id", "order_date")
    .agg(
        sql_sum("line_total").alias("order_total"),
        sql_sum("quantity").alias("total_items")
    )
)

# Calculate customer metrics
customer_metrics = (
    order_totals
    .groupBy("customer_id")
    .agg(
        # Purchase metrics
        count("order_id").alias("order_count"),
        sql_sum("order_total").alias("total_spent"),
        avg("order_total").alias("avg_order_value"),
        min("order_total").alias("min_order_value"),
        max("order_total").alias("max_order_value"),
        sql_sum("total_items").alias("total_items_purchased"),

        # Recency, Frequency, Monetary (RFM)
        max("order_date").alias("last_order_date"),
        min("order_date").alias("first_order_date"),
        datediff(current_date(), max("order_date")).alias("days_since_last_order"),
        datediff(max("order_date"), min("order_date")).alias("customer_lifespan_days")
    )
    # Join with customers to get customer details
    .join(customers.select("customer_id", "full_name", "email", "city", "state",
                            "customer_segment", "registration_date", "customer_tenure_days"),
          "customer_id", "inner")

    # Calculate additional metrics
    .withColumn("avg_days_between_orders",
        when(col("order_count") > 1,
            col("customer_lifespan_days") / (col("order_count") - 1)
        ).otherwise(None)
    )

    # Customer Lifetime Value (simple calculation)
    .withColumn("customer_lifetime_value",
        sql_round(col("total_spent"), 2)
    )

    # RFM Scores (using percentile ranking)
    .withColumn("recency_score",
        ntile(5).over(Window.orderBy(col("days_since_last_order").desc()))
    )
    .withColumn("frequency_score",
        ntile(5).over(Window.orderBy(col("order_count")))
    )
    .withColumn("monetary_score",
        ntile(5).over(Window.orderBy(col("total_spent")))
    )
    .withColumn("rfm_score",
        col("recency_score") + col("frequency_score") + col("monetary_score")
    )

    # Customer segment based on RFM
    .withColumn("value_segment",
        when(col("rfm_score") >= 12, "Champion")
        .when(col("rfm_score") >= 9, "Loyal")
        .when(col("rfm_score") >= 6, "Potential")
        .otherwise("At Risk")
    )

    # Add metadata
    .withColumn("gold_processed_timestamp", current_timestamp())

    # Select final columns
    .select(
        "customer_id",
        "full_name",
        "email",
        "city",
        "state",
        "customer_segment",
        "registration_date",
        "customer_tenure_days",
        "order_count",
        "total_spent",
        "avg_order_value",
        "min_order_value",
        "max_order_value",
        "total_items_purchased",
        "first_order_date",
        "last_order_date",
        "days_since_last_order",
        "customer_lifespan_days",
        "avg_days_between_orders",
        "customer_lifetime_value",
        "recency_score",
        "frequency_score",
        "monetary_score",
        "rfm_score",
        "value_segment",
        "gold_processed_timestamp"
    )
)

print(f"Customer metrics count: {customer_metrics.count():,}")
display(customer_metrics.limit(10))

# COMMAND ----------

# Write to Gold Delta table
print(f"Writing to {TABLES['gold']['customer_metrics']}...")

(
    customer_metrics.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['gold']['customer_metrics'])
)

print(f"✓ Customer metrics written to Gold layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Product Performance Metrics

# COMMAND ----------

print("Building product performance metrics...")

# Join order_items with orders and products
product_sales = (
    order_items
    .join(orders.select("order_id", "order_date", "order_year", "order_month", "is_completed"),
          "order_id", "inner")
    .join(products.select("product_id", "product_name", "category", "subcategory", "price", "cost"),
          "product_id", "inner")
    .filter(col("is_completed") == True)
)

# Calculate product metrics
product_performance = (
    product_sales
    .groupBy("product_id", "product_name", "category", "subcategory", "price", "cost")
    .agg(
        # Sales metrics
        count("order_item_id").alias("times_ordered"),
        countDistinct("order_id").alias("unique_orders"),
        sql_sum("quantity").alias("units_sold"),
        sql_sum("line_total").alias("total_revenue"),
        avg("line_total").alias("avg_revenue_per_order"),

        # Discount metrics
        avg("discount").alias("avg_discount_rate"),
        sql_sum("discount_amount").alias("total_discount_given"),

        # Date metrics
        min("order_date").alias("first_sale_date"),
        max("order_date").alias("last_sale_date")
    )

    # Calculate derived metrics
    .withColumn("total_cost", col("cost") * col("units_sold"))
    .withColumn("total_profit", col("total_revenue") - col("total_cost"))
    .withColumn("profit_margin_pct",
        when(col("total_revenue") > 0,
            (col("total_profit") / col("total_revenue")) * 100
        ).otherwise(0)
    )
    .withColumn("avg_units_per_order",
        when(col("unique_orders") > 0,
            col("units_sold") / col("unique_orders")
        ).otherwise(0)
    )

    # Rank products by revenue
    .withColumn("revenue_rank",
        rank().over(Window.orderBy(col("total_revenue").desc()))
    )
    .withColumn("units_sold_rank",
        rank().over(Window.orderBy(col("units_sold").desc()))
    )

    # Performance category
    .withColumn("performance_tier",
        when(col("revenue_rank") <= 50, "Top 50")
        .when(col("revenue_rank") <= 100, "Top 100")
        .when(col("revenue_rank") <= 200, "Top 200")
        .otherwise("Long Tail")
    )

    # Add metadata
    .withColumn("gold_processed_timestamp", current_timestamp())

    .select(
        "product_id",
        "product_name",
        "category",
        "subcategory",
        "price",
        "cost",
        "times_ordered",
        "unique_orders",
        "units_sold",
        "total_revenue",
        "total_cost",
        "total_profit",
        "profit_margin_pct",
        "avg_revenue_per_order",
        "avg_units_per_order",
        "avg_discount_rate",
        "total_discount_given",
        "first_sale_date",
        "last_sale_date",
        "revenue_rank",
        "units_sold_rank",
        "performance_tier",
        "gold_processed_timestamp"
    )
)

print(f"Product performance count: {product_performance.count():,}")
display(product_performance.orderBy(col("total_revenue").desc()).limit(10))

# COMMAND ----------

# Write to Gold Delta table
print(f"Writing to {TABLES['gold']['product_performance']}...")

(
    product_performance.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['gold']['product_performance'])
)

print(f"✓ Product performance written to Gold layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Daily Sales Aggregations (Time Series)

# COMMAND ----------

print("Building daily sales aggregations...")

# Aggregate sales by date
daily_sales = (
    order_items
    .join(orders.select("order_id", "order_date", "order_year", "order_month",
                        "order_quarter", "order_day_of_week", "is_completed"),
          "order_id", "inner")
    .filter(col("is_completed") == True)
    .groupBy("order_date", "order_year", "order_month", "order_quarter", "order_day_of_week")
    .agg(
        count("order_id").alias("order_count"),
        countDistinct("order_id").alias("unique_orders"),
        sql_sum("quantity").alias("total_units_sold"),
        sql_sum("line_total").alias("total_revenue"),
        avg("line_total").alias("avg_order_item_value"),
        sql_sum("discount_amount").alias("total_discounts")
    )

    # Add cumulative metrics
    .withColumn("cumulative_revenue",
        sql_sum("total_revenue").over(Window.orderBy("order_date").rowsBetween(Window.unboundedPreceding, 0))
    )
    .withColumn("cumulative_orders",
        sql_sum("unique_orders").over(Window.orderBy("order_date").rowsBetween(Window.unboundedPreceding, 0))
    )

    # Add moving averages (7-day)
    .withColumn("revenue_7day_ma",
        avg("total_revenue").over(Window.orderBy("order_date").rowsBetween(-6, 0))
    )
    .withColumn("orders_7day_ma",
        avg("unique_orders").over(Window.orderBy("order_date").rowsBetween(-6, 0))
    )

    # Add year-month for easy filtering
    .withColumn("year_month",
        concat_ws("-",
            col("order_year"),
            when(col("order_month") < 10, concat(lit("0"), col("order_month")))
            .otherwise(col("order_month"))
        )
    )

    # Day name
    .withColumn("day_name",
        when(col("order_day_of_week") == 1, "Sunday")
        .when(col("order_day_of_week") == 2, "Monday")
        .when(col("order_day_of_week") == 3, "Tuesday")
        .when(col("order_day_of_week") == 4, "Wednesday")
        .when(col("order_day_of_week") == 5, "Thursday")
        .when(col("order_day_of_week") == 6, "Friday")
        .otherwise("Saturday")
    )

    # Add metadata
    .withColumn("gold_processed_timestamp", current_timestamp())

    .select(
        "order_date",
        "year_month",
        "order_year",
        "order_month",
        "order_quarter",
        "order_day_of_week",
        "day_name",
        "unique_orders",
        "total_units_sold",
        "total_revenue",
        "total_discounts",
        "avg_order_item_value",
        "cumulative_revenue",
        "cumulative_orders",
        "revenue_7day_ma",
        "orders_7day_ma",
        "gold_processed_timestamp"
    )
)

print(f"Daily sales count: {daily_sales.count():,}")
display(daily_sales.orderBy(col("order_date").desc()).limit(10))

# COMMAND ----------

# Write to Gold Delta table
print(f"Writing to {TABLES['gold']['daily_sales']}...")

(
    daily_sales.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['gold']['daily_sales'])
)

print(f"✓ Daily sales written to Gold layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. User-Item Matrix (For Recommendations)

# COMMAND ----------

print("Building user-item interaction matrix...")

# Create user-item matrix with purchase counts
user_item_matrix = (
    order_items
    .join(orders.select("order_id", "customer_id", "is_completed"), "order_id", "inner")
    .filter(col("is_completed") == True)
    .groupBy("customer_id", "product_id")
    .agg(
        count("order_item_id").alias("purchase_count"),
        sql_sum("quantity").alias("total_quantity"),
        sql_sum("line_total").alias("total_spent"),
        max("ingestion_timestamp").alias("last_purchase_timestamp")
    )

    # Calculate implicit rating (for collaborative filtering)
    # Higher purchase count and total spent = higher rating
    .withColumn("implicit_rating",
        when(col("purchase_count") >= 3, 5.0)
        .when(col("purchase_count") == 2, 4.0)
        .otherwise(3.0)
    )

    # Normalize spending (for alternative rating approach)
    .withColumn("spending_score",
        ntile(5).over(Window.orderBy(col("total_spent")))
    )

    # Add metadata
    .withColumn("gold_processed_timestamp", current_timestamp())

    .select(
        "customer_id",
        "product_id",
        "purchase_count",
        "total_quantity",
        "total_spent",
        "implicit_rating",
        "spending_score",
        "last_purchase_timestamp",
        "gold_processed_timestamp"
    )
)

print(f"User-item matrix count: {user_item_matrix.count():,}")
display(user_item_matrix.limit(10))

# COMMAND ----------

# Write to Gold Delta table
print(f"Writing to {TABLES['gold']['user_item_matrix']}...")

(
    user_item_matrix.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLES['gold']['user_item_matrix'])
)

print(f"✓ User-item matrix written to Gold layer")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Gold Layer Summary

# COMMAND ----------

print("="*60)
print("GOLD LAYER SUMMARY")
print("="*60)

print(f"\n📊 Gold Tables Created:")

tables_info = [
    ("customer_metrics", "Customer 360 with RFM analysis"),
    ("product_performance", "Product sales and profitability"),
    ("daily_sales", "Time-series sales aggregations"),
    ("user_item_matrix", "User-product interactions for ML")
]

for table_name, description in tables_info:
    if table_name in TABLES['gold']:
        count = spark.table(TABLES['gold'][table_name]).count()
        print(f"\n  {table_name}:")
        print(f"    Records: {count:,}")
        print(f"    Purpose: {description}")

print(f"\n💡 Business Insights Available:")
print(f"  ✓ Customer Lifetime Value (CLV)")
print(f"  ✓ RFM Segmentation (Recency, Frequency, Monetary)")
print(f"  ✓ Product Revenue & Profit Rankings")
print(f"  ✓ Time-Series Sales Trends")
print(f"  ✓ Customer Purchase Patterns")

print(f"\n🎯 Use Cases:")
print(f"  ✓ Customer segmentation for targeted marketing")
print(f"  ✓ Product inventory optimization")
print(f"  ✓ Sales forecasting")
print(f"  ✓ Personalized product recommendations")
print(f"  ✓ Churn prediction")

print("\n" + "="*60)
print("Next Step: Run notebook 04_recommendation_model.py")
print("="*60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sample Analytical Queries

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Top 10 customers by lifetime value
# MAGIC SELECT
# MAGIC   customer_id,
# MAGIC   full_name,
# MAGIC   email,
# MAGIC   value_segment,
# MAGIC   customer_lifetime_value,
# MAGIC   order_count,
# MAGIC   rfm_score
# MAGIC FROM ${GOLD_SCHEMA}.customer_metrics
# MAGIC ORDER BY customer_lifetime_value DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Top 10 products by revenue
# MAGIC SELECT
# MAGIC   product_name,
# MAGIC   category,
# MAGIC   units_sold,
# MAGIC   total_revenue,
# MAGIC   total_profit,
# MAGIC   profit_margin_pct,
# MAGIC   performance_tier
# MAGIC FROM ${GOLD_SCHEMA}.product_performance
# MAGIC ORDER BY total_revenue DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Revenue trend by month
# MAGIC SELECT
# MAGIC   year_month,
# MAGIC   SUM(total_revenue) as monthly_revenue,
# MAGIC   SUM(unique_orders) as monthly_orders,
# MAGIC   AVG(avg_order_item_value) as avg_order_value
# MAGIC FROM ${GOLD_SCHEMA}.daily_sales
# MAGIC GROUP BY year_month
# MAGIC ORDER BY year_month
