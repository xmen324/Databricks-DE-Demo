# Databricks E-commerce Medallion Architecture Demo

A comprehensive data engineering demonstration showcasing the **Medallion Architecture** (Bronze/Silver/Gold) on Databricks, featuring an e-commerce recommendation system.

## Overview

This project demonstrates modern data engineering practices using Databricks and Delta Lake. It processes e-commerce transaction data through three layers of refinement and builds a collaborative filtering recommendation system.

### What You'll Learn

- **Medallion Architecture**: Bronze → Silver → Gold data layers
- **Delta Lake**: ACID transactions, time travel, schema evolution
- **Data Quality**: Validation, cleansing, and deduplication
- **PySpark**: Distributed data processing
- **ML Pipeline**: Building recommendation systems with real data

## Architecture

```
Raw Data → [Bronze Layer] → [Silver Layer] → [Gold Layer] → [ML Models]
           (Raw Ingestion)   (Cleansed)      (Aggregated)   (Recommendations)
```

### 📊 Data Layers

| Layer | Description | Key Operations |
|-------|-------------|----------------|
| **Bronze** | Raw data ingestion from source systems | - Load CSV/JSON files<br>- Preserve source data<br>- Add metadata timestamps |
| **Silver** | Cleaned and validated business data | - Data quality checks<br>- Deduplication<br>- Type conversions<br>- Join dimensions |
| **Gold** | Business-level aggregates and features | - Customer metrics<br>- Product analytics<br>- User-item matrices<br>- KPIs |

## Dataset

The demo uses a synthetic e-commerce dataset with:

- **Customers**: 10,000 customers with demographics
- **Products**: 500 products across multiple categories
- **Orders**: 50,000+ transactions over 2 years
- **Order Items**: Detailed line items with quantities and prices

## Project Structure

```
Databricks-DE-Demo/
├── README.md                          # This file
├── config/
│   └── config.py                      # Configuration settings
├── data/
│   ├── raw/                           # Sample CSV files (source data)
│   │   ├── customers.csv
│   │   ├── products.csv
│   │   ├── orders.csv
│   │   └── order_items.csv
│   └── generate_data.py               # Data generation script
├── notebooks/
│   ├── 00_setup_environment.py        # Initial setup
│   ├── 01_bronze_layer.py             # Raw data ingestion
│   ├── 02_silver_layer.py             # Data cleansing
│   ├── 03_gold_layer.py               # Business aggregations
│   └── 04_recommendation_model.py     # ML recommendation system
└── utils/
    └── data_quality.py                # Reusable quality functions
```

## Quick Start Guide

### Prerequisites

- Databricks Community Edition (FREE) or Databricks workspace
- Cluster with DBR 13.0+ (includes PySpark and Delta Lake)

### Setup Instructions

#### Step 1: Clone or Upload to Databricks

**Option A: Using Databricks Repos (Recommended)**
1. In Databricks, go to **Repos** → **Add Repo**
2. Paste this repository URL
3. Click **Create Repo**

**Option B: Manual Upload**
1. Download this repository as ZIP
2. In Databricks, create a folder in your workspace
3. Upload all files to the folder

#### Step 2: Create a Cluster

1. Go to **Compute** → **Create Cluster**
2. Choose:
   - **Cluster name**: `de-demo-cluster`
   - **Runtime**: DBR 13.3 LTS or higher
   - **Node type**: Smallest available (for Community Edition)
3. Click **Create Cluster**

#### Step 3: Generate Sample Data

1. Open `data/generate_data.py` notebook
2. Run all cells to generate CSV files
3. This creates ~50,000 transactions with realistic patterns

#### Step 4: Run the Medallion Pipeline

Execute notebooks in order:

1. **00_setup_environment.py** - Creates databases and schemas
2. **01_bronze_layer.py** - Ingests raw CSV data into Bronze tables
3. **02_silver_layer.py** - Cleanses and validates data into Silver tables
4. **03_gold_layer.py** - Creates business aggregations in Gold tables
5. **04_recommendation_model.py** - Builds collaborative filtering model

### Expected Runtime

- Data Generation: ~2 minutes
- Bronze Layer: ~1 minute
- Silver Layer: ~2 minutes
- Gold Layer: ~2 minutes
- ML Model: ~3 minutes
- **Total: ~10 minutes**

## Notebooks Deep Dive

### 00 - Setup Environment
- Creates catalog and schemas for bronze/silver/gold
- Sets up directory structure
- Configures Spark settings for optimal performance

### 01 - Bronze Layer (Raw Ingestion)
- Reads CSV files from source
- Saves as Delta tables with minimal transformation
- Adds ingestion timestamp and source file metadata
- Demonstrates idempotent loads

**Key Concepts**: Raw data preservation, Delta format, schema inference

### 02 - Silver Layer (Cleansed Data)
- Validates data quality (nulls, duplicates, referential integrity)
- Standardizes data types and formats
- Enriches with derived columns
- Implements slowly changing dimensions (SCD Type 1)

**Key Concepts**: Data quality, deduplication, joins, business rules

### 03 - Gold Layer (Business Aggregations)
- Customer lifetime value (CLV) calculation
- Product performance metrics
- Time-series aggregations (daily/monthly sales)
- User-item interaction matrix for ML

**Key Concepts**: Window functions, aggregations, feature engineering

### 04 - Recommendation Model
- Alternating Least Squares (ALS) collaborative filtering
- Implicit feedback from purchase history
- Model training and evaluation (RMSE)
- Generate top-N product recommendations per customer

**Key Concepts**: MLlib, collaborative filtering, model evaluation

## Key Databricks Features Demonstrated

✅ **Delta Lake**: ACID transactions, time travel, schema enforcement
✅ **Delta Live Tables**: Ready to convert to DLT pipelines
✅ **Spark SQL**: Complex queries and transformations
✅ **MLlib**: Scalable machine learning
✅ **Data Quality**: Expectations and validations
✅ **Performance**: Partitioning, Z-ordering, caching

## Teaching Points for Students

### 1. Why Medallion Architecture?

- **Separation of Concerns**: Each layer has a clear purpose
- **Data Quality**: Progressive refinement ensures trustworthy data
- **Flexibility**: Different teams can work on different layers
- **Debugging**: Easy to trace data lineage and fix issues
- **Performance**: Optimize each layer independently

### 2. Delta Lake Benefits

- **ACID Transactions**: Reliable reads/writes even with concurrent operations
- **Time Travel**: Query historical versions (`VERSION AS OF`)
- **Schema Evolution**: Safely add/modify columns
- **Performance**: 10-100x faster than Parquet on certain queries

### 3. Real-World Applications

- **E-commerce**: Product recommendations, inventory optimization
- **Finance**: Fraud detection, risk analysis
- **Healthcare**: Patient analytics, treatment effectiveness
- **IoT**: Sensor data processing, predictive maintenance

## Sample Queries

After running the pipeline, try these queries in Databricks SQL:

```sql
-- Top 10 customers by total spend
SELECT customer_id, total_spent, order_count
FROM gold.customer_metrics
ORDER BY total_spent DESC
LIMIT 10;

-- Best selling products this month
SELECT product_name, units_sold, revenue
FROM gold.product_performance
WHERE year_month = '2024-01'
ORDER BY revenue DESC;

-- Get recommendations for customer 100
SELECT customer_id, recommended_product_id, score
FROM gold.product_recommendations
WHERE customer_id = 100
ORDER BY score DESC
LIMIT 5;
```

## Extending the Demo

### Ideas for Students

1. **Add Data Sources**: Social media sentiment, web clickstream
2. **Implement DLT**: Convert notebooks to Delta Live Tables
3. **Real-time Processing**: Add streaming with Spark Structured Streaming
4. **Advanced ML**: Try deep learning with TensorFlow/PyTorch
5. **Dashboards**: Create visualizations with Databricks SQL Dashboards
6. **Orchestration**: Schedule with Databricks Workflows

## Troubleshooting

### Issue: File not found errors
**Solution**: Ensure you ran `generate_data.py` first to create CSV files

### Issue: Cluster out of memory
**Solution**: Use smaller data sample or increase cluster size

### Issue: Delta table not found
**Solution**: Run notebooks in sequence (00 → 01 → 02 → 03 → 04)

### Issue: Permission errors
**Solution**: Check catalog/schema permissions in Unity Catalog

## Additional Resources

- [Databricks Documentation](https://docs.databricks.com/)
- [Delta Lake Guide](https://docs.delta.io/)
- [Medallion Architecture](https://www.databricks.com/glossary/medallion-architecture)
- [PySpark API Docs](https://spark.apache.org/docs/latest/api/python/)

## University of Washington - Getting Started

1. Visit [Databricks Community Edition](https://community.cloud.databricks.com/login.html)
2. Sign up with your UW email (FREE)
3. Complete the quick start tutorial
4. Import this project and start learning!

## License

This project is for educational purposes. Feel free to use and modify for teaching and learning.

## Questions?

This demo was created to teach data engineering fundamentals. For questions or improvements, please reach out!

---

**Built with ❤️ for University of Washington students**

*Learn Data Engineering • Build Real Projects • Launch Your Career*
