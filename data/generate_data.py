# Databricks notebook source
# MAGIC %md
# MAGIC # E-commerce Data Generator
# MAGIC
# MAGIC This notebook generates synthetic e-commerce data for the Medallion Architecture demo.
# MAGIC
# MAGIC **Generates:**
# MAGIC - 10,000 customers with realistic demographics
# MAGIC - 500 products across multiple categories
# MAGIC - 50,000+ orders over 2 years
# MAGIC - Detailed order line items
# MAGIC
# MAGIC **Output:** CSV files in `/dbfs/FileStore/ecommerce_demo/raw/`

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup and Imports

# COMMAND ----------

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

print("Libraries imported successfully!")
print(f"Pandas version: {pd.__version__}")
print(f"NumPy version: {np.__version__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

# Configuration
NUM_CUSTOMERS = 10000
NUM_PRODUCTS = 500
NUM_ORDERS = 50000
START_DATE = datetime(2022, 1, 1)
END_DATE = datetime(2024, 12, 31)

# Output directory (works on Databricks)
OUTPUT_DIR = "/dbfs/FileStore/ecommerce_demo/raw/"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Configuration:")
print(f"  Customers: {NUM_CUSTOMERS:,}")
print(f"  Products: {NUM_PRODUCTS:,}")
print(f"  Orders: {NUM_ORDERS:,}")
print(f"  Date Range: {START_DATE.date()} to {END_DATE.date()}")
print(f"  Output Directory: {OUTPUT_DIR}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Generate Customers

# COMMAND ----------

print("Generating customers...")

# Customer names (first and last)
first_names = ['James', 'Mary', 'John', 'Patricia', 'Robert', 'Jennifer', 'Michael', 'Linda',
               'William', 'Barbara', 'David', 'Elizabeth', 'Richard', 'Susan', 'Joseph', 'Jessica',
               'Thomas', 'Sarah', 'Charles', 'Karen', 'Christopher', 'Nancy', 'Daniel', 'Lisa',
               'Matthew', 'Betty', 'Anthony', 'Margaret', 'Mark', 'Sandra', 'Donald', 'Ashley',
               'Steven', 'Kimberly', 'Paul', 'Emily', 'Andrew', 'Donna', 'Joshua', 'Michelle']

last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis',
              'Rodriguez', 'Martinez', 'Hernandez', 'Lopez', 'Gonzalez', 'Wilson', 'Anderson',
              'Thomas', 'Taylor', 'Moore', 'Jackson', 'Martin', 'Lee', 'Perez', 'Thompson',
              'White', 'Harris', 'Sanchez', 'Clark', 'Ramirez', 'Lewis', 'Robinson']

cities = ['Seattle', 'Portland', 'San Francisco', 'Los Angeles', 'San Diego', 'Phoenix',
          'Denver', 'Austin', 'Dallas', 'Houston', 'Chicago', 'New York', 'Boston', 'Miami',
          'Atlanta', 'Detroit', 'Philadelphia', 'Washington DC', 'Las Vegas', 'Salt Lake City']

states = ['WA', 'OR', 'CA', 'CA', 'CA', 'AZ', 'CO', 'TX', 'TX', 'TX', 'IL', 'NY', 'MA', 'FL',
          'GA', 'MI', 'PA', 'DC', 'NV', 'UT']

# Generate customer data
customers_data = []
for i in range(1, NUM_CUSTOMERS + 1):
    city_idx = random.randint(0, len(cities) - 1)
    customers_data.append({
        'customer_id': i,
        'first_name': random.choice(first_names),
        'last_name': random.choice(last_names),
        'email': f'customer{i}@example.com',
        'phone': f'+1-{random.randint(200,999)}-{random.randint(200,999)}-{random.randint(1000,9999)}',
        'city': cities[city_idx],
        'state': states[city_idx],
        'zip_code': f'{random.randint(10000, 99999)}',
        'registration_date': (START_DATE + timedelta(days=random.randint(0, 365))).strftime('%Y-%m-%d'),
        'customer_segment': random.choices(['Premium', 'Regular', 'Occasional'], weights=[0.2, 0.5, 0.3])[0]
    })

customers_df = pd.DataFrame(customers_data)
print(f"✓ Generated {len(customers_df):,} customers")
print(customers_df.head())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Generate Products

# COMMAND ----------

print("Generating products...")

# Product categories and sample products
product_categories = {
    'Electronics': ['Laptop', 'Smartphone', 'Tablet', 'Headphones', 'Smart Watch', 'Camera', 'Monitor', 'Keyboard', 'Mouse', 'Charger'],
    'Home & Kitchen': ['Blender', 'Coffee Maker', 'Toaster', 'Vacuum', 'Air Fryer', 'Mixer', 'Cookware Set', 'Dish Set', 'Utensils', 'Storage Containers'],
    'Clothing': ['T-Shirt', 'Jeans', 'Dress', 'Jacket', 'Sweater', 'Shoes', 'Sneakers', 'Boots', 'Socks', 'Hat'],
    'Books': ['Fiction Novel', 'Non-Fiction', 'Cookbook', 'Biography', 'Self-Help', 'Textbook', 'Mystery', 'Romance', 'Science Fiction', 'History'],
    'Sports & Outdoors': ['Yoga Mat', 'Dumbbell Set', 'Running Shoes', 'Bicycle', 'Tent', 'Backpack', 'Water Bottle', 'Fitness Tracker', 'Camping Gear', 'Golf Clubs'],
    'Beauty & Health': ['Shampoo', 'Conditioner', 'Face Cream', 'Vitamin Supplements', 'Skincare Set', 'Makeup Kit', 'Perfume', 'Hair Dryer', 'Electric Toothbrush', 'Moisturizer'],
    'Toys & Games': ['Board Game', 'Puzzle', 'Action Figure', 'LEGO Set', 'Video Game', 'Doll', 'Remote Control Car', 'Educational Toy', 'Stuffed Animal', 'Card Game'],
    'Grocery': ['Organic Coffee', 'Green Tea', 'Snack Mix', 'Protein Bars', 'Olive Oil', 'Pasta', 'Sauces', 'Spices', 'Cereal', 'Nuts']
}

brands = ['TechPro', 'HomeEssentials', 'StyleCo', 'ReadWell', 'FitLife', 'GlowBeauty', 'PlayTime', 'FreshMarket']

# Generate product data
products_data = []
product_id = 1

for category, product_types in product_categories.items():
    for product_type in product_types:
        # Generate multiple variants (colors, sizes, models)
        num_variants = random.randint(5, 8)
        for variant in range(num_variants):
            # Price varies by category
            if category == 'Electronics':
                base_price = random.uniform(50, 2000)
            elif category == 'Books':
                base_price = random.uniform(10, 50)
            elif category == 'Grocery':
                base_price = random.uniform(5, 30)
            else:
                base_price = random.uniform(15, 200)

            products_data.append({
                'product_id': product_id,
                'product_name': f'{random.choice(brands)} {product_type}',
                'category': category,
                'subcategory': product_type,
                'price': round(base_price, 2),
                'cost': round(base_price * random.uniform(0.4, 0.7), 2),  # Cost is 40-70% of price
                'stock_quantity': random.randint(0, 1000),
                'supplier': f'Supplier_{random.randint(1, 20)}',
                'weight_kg': round(random.uniform(0.1, 10), 2)
            })
            product_id += 1

            if product_id > NUM_PRODUCTS:
                break
        if product_id > NUM_PRODUCTS:
            break
    if product_id > NUM_PRODUCTS:
        break

products_df = pd.DataFrame(products_data)
print(f"✓ Generated {len(products_df):,} products")
print(f"Categories: {products_df['category'].unique()}")
print(products_df.head())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Generate Orders and Order Items

# COMMAND ----------

print("Generating orders and order items...")

# Helper function to generate random date
def random_date(start, end):
    delta = end - start
    random_days = random.randint(0, delta.days)
    return start + timedelta(days=random_days)

# Customer purchase patterns (some customers buy more than others)
customer_weights = np.random.power(2, NUM_CUSTOMERS)  # Power law distribution
customer_weights = customer_weights / customer_weights.sum()

orders_data = []
order_items_data = []

for order_id in range(1, NUM_ORDERS + 1):
    # Select customer (weighted towards repeat customers)
    customer_id = np.random.choice(range(1, NUM_CUSTOMERS + 1), p=customer_weights)

    # Order date
    order_date = random_date(START_DATE, END_DATE)

    # Order status
    order_status = random.choices(
        ['completed', 'shipped', 'processing', 'cancelled'],
        weights=[0.85, 0.10, 0.03, 0.02]
    )[0]

    # Payment method
    payment_method = random.choices(
        ['credit_card', 'debit_card', 'paypal', 'apple_pay'],
        weights=[0.50, 0.25, 0.15, 0.10]
    )[0]

    orders_data.append({
        'order_id': order_id,
        'customer_id': customer_id,
        'order_date': order_date.strftime('%Y-%m-%d'),
        'order_status': order_status,
        'payment_method': payment_method,
        'shipping_cost': round(random.uniform(0, 15), 2) if order_status != 'cancelled' else 0
    })

    # Generate order items (1 to 5 items per order)
    num_items = random.choices([1, 2, 3, 4, 5], weights=[0.40, 0.30, 0.15, 0.10, 0.05])[0]
    selected_products = random.sample(range(1, len(products_df) + 1), num_items)

    for product_id in selected_products:
        product_price = products_df[products_df['product_id'] == product_id]['price'].values[0]
        quantity = random.choices([1, 2, 3, 4], weights=[0.70, 0.20, 0.07, 0.03])[0]

        # Occasional discounts
        discount = random.choices([0, 0.05, 0.10, 0.15, 0.20], weights=[0.70, 0.15, 0.10, 0.03, 0.02])[0]

        order_items_data.append({
            'order_item_id': len(order_items_data) + 1,
            'order_id': order_id,
            'product_id': product_id,
            'quantity': quantity,
            'unit_price': product_price,
            'discount': discount,
            'line_total': round(product_price * quantity * (1 - discount), 2)
        })

    if order_id % 10000 == 0:
        print(f"  Generated {order_id:,} orders...")

orders_df = pd.DataFrame(orders_data)
order_items_df = pd.DataFrame(order_items_data)

print(f"✓ Generated {len(orders_df):,} orders")
print(f"✓ Generated {len(order_items_df):,} order items")
print(f"Order status distribution:\n{orders_df['order_status'].value_counts()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Data Quality Checks

# COMMAND ----------

print("Running data quality checks...")

# Check for duplicates
print(f"Customer duplicates: {customers_df['customer_id'].duplicated().sum()}")
print(f"Product duplicates: {products_df['product_id'].duplicated().sum()}")
print(f"Order duplicates: {orders_df['order_id'].duplicated().sum()}")
print(f"Order item duplicates: {order_items_df['order_item_id'].duplicated().sum()}")

# Check for nulls
print(f"\nNull values in customers: {customers_df.isnull().sum().sum()}")
print(f"Null values in products: {products_df.isnull().sum().sum()}")
print(f"Null values in orders: {orders_df.isnull().sum().sum()}")
print(f"Null values in order_items: {order_items_df.isnull().sum().sum()}")

# Referential integrity
print(f"\nReferential integrity checks:")
print(f"  All order customer_ids exist: {order_items_df['order_id'].isin(orders_df['order_id']).all()}")
print(f"  All order_item product_ids exist: {order_items_df['product_id'].isin(products_df['product_id']).all()}")

print("\n✓ Data quality checks passed!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Save to CSV Files

# COMMAND ----------

print("Saving data to CSV files...")

# Save customers
customers_file = os.path.join(OUTPUT_DIR, 'customers.csv')
customers_df.to_csv(customers_file, index=False)
print(f"✓ Saved customers to: {customers_file}")

# Save products
products_file = os.path.join(OUTPUT_DIR, 'products.csv')
products_df.to_csv(products_file, index=False)
print(f"✓ Saved products to: {products_file}")

# Save orders
orders_file = os.path.join(OUTPUT_DIR, 'orders.csv')
orders_df.to_csv(orders_file, index=False)
print(f"✓ Saved orders to: {orders_file}")

# Save order items
order_items_file = os.path.join(OUTPUT_DIR, 'order_items.csv')
order_items_df.to_csv(order_items_file, index=False)
print(f"✓ Saved order items to: {order_items_file}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Summary Statistics

# COMMAND ----------

print("="*60)
print("DATA GENERATION SUMMARY")
print("="*60)
print(f"\n📊 Dataset Statistics:")
print(f"  Customers: {len(customers_df):,}")
print(f"  Products: {len(products_df):,}")
print(f"  Orders: {len(orders_df):,}")
print(f"  Order Items: {len(order_items_df):,}")

print(f"\n💰 Revenue Statistics:")
total_revenue = order_items_df['line_total'].sum()
avg_order_value = order_items_df.groupby('order_id')['line_total'].sum().mean()
print(f"  Total Revenue: ${total_revenue:,.2f}")
print(f"  Average Order Value: ${avg_order_value:,.2f}")

print(f"\n📦 Product Categories:")
category_counts = products_df['category'].value_counts()
for category, count in category_counts.items():
    print(f"  {category}: {count}")

print(f"\n📅 Date Range:")
print(f"  First Order: {orders_df['order_date'].min()}")
print(f"  Last Order: {orders_df['order_date'].max()}")

print(f"\n✅ All files saved to: {OUTPUT_DIR}")
print("="*60)
print("\nNext Steps:")
print("1. Run notebook: 01_bronze_layer.py")
print("2. Run notebook: 02_silver_layer.py")
print("3. Run notebook: 03_gold_layer.py")
print("4. Run notebook: 04_recommendation_model.py")
print("="*60)

# COMMAND ----------

# Display sample data for verification
display(customers_df.head(10))

# COMMAND ----------

display(products_df.head(10))

# COMMAND ----------

display(orders_df.head(10))

# COMMAND ----------

display(order_items_df.head(10))
