# Databricks notebook source
# MAGIC %md
# MAGIC # Data Quality Utilities
# MAGIC
# MAGIC Reusable functions for data quality validation and monitoring.

# COMMAND ----------

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count, when, isnan, isnull, sum as sql_sum
from typing import Dict, List, Tuple
import pandas as pd

# COMMAND ----------

def check_null_counts(df: DataFrame, columns: List[str] = None) -> pd.DataFrame:
    """
    Check null counts for specified columns or all columns.

    Args:
        df: Input DataFrame
        columns: List of column names to check (default: all columns)

    Returns:
        Pandas DataFrame with null counts and percentages
    """
    if columns is None:
        columns = df.columns

    total_rows = df.count()

    null_counts = []
    for column in columns:
        null_count = df.filter(col(column).isNull()).count()
        null_percentage = (null_count / total_rows) * 100 if total_rows > 0 else 0

        null_counts.append({
            'column': column,
            'null_count': null_count,
            'null_percentage': round(null_percentage, 2),
            'total_rows': total_rows
        })

    return pd.DataFrame(null_counts)


def check_duplicates(df: DataFrame, key_columns: List[str]) -> Dict:
    """
    Check for duplicate records based on key columns.

    Args:
        df: Input DataFrame
        key_columns: List of columns that form the primary key

    Returns:
        Dictionary with duplicate statistics
    """
    total_rows = df.count()
    distinct_rows = df.select(key_columns).distinct().count()
    duplicate_count = total_rows - distinct_rows
    duplicate_percentage = (duplicate_count / total_rows) * 100 if total_rows > 0 else 0

    return {
        'total_rows': total_rows,
        'distinct_rows': distinct_rows,
        'duplicate_count': duplicate_count,
        'duplicate_percentage': round(duplicate_percentage, 2)
    }


def check_referential_integrity(child_df: DataFrame,
                                parent_df: DataFrame,
                                child_key: str,
                                parent_key: str) -> Dict:
    """
    Check referential integrity between child and parent tables.

    Args:
        child_df: Child DataFrame (e.g., orders)
        parent_df: Parent DataFrame (e.g., customers)
        child_key: Foreign key column in child table
        parent_key: Primary key column in parent table

    Returns:
        Dictionary with integrity check results
    """
    child_count = child_df.count()

    # Find orphaned records (child records without parent)
    orphaned = child_df.join(
        parent_df.select(parent_key),
        child_df[child_key] == parent_df[parent_key],
        'left_anti'
    ).count()

    orphaned_percentage = (orphaned / child_count) * 100 if child_count > 0 else 0

    return {
        'child_records': child_count,
        'orphaned_records': orphaned,
        'orphaned_percentage': round(orphaned_percentage, 2),
        'integrity_ok': orphaned == 0
    }


def check_value_ranges(df: DataFrame,
                       column: str,
                       min_value: float = None,
                       max_value: float = None) -> Dict:
    """
    Check if values in a column are within expected range.

    Args:
        df: Input DataFrame
        column: Column name to check
        min_value: Minimum expected value
        max_value: Maximum expected value

    Returns:
        Dictionary with range check results
    """
    stats = df.select(column).summary("min", "max", "mean", "stddev").collect()

    actual_min = float(stats[0][1]) if stats[0][1] else None
    actual_max = float(stats[1][1]) if stats[1][1] else None

    violations = 0
    if min_value is not None:
        violations += df.filter(col(column) < min_value).count()
    if max_value is not None:
        violations += df.filter(col(column) > max_value).count()

    return {
        'column': column,
        'actual_min': actual_min,
        'actual_max': actual_max,
        'expected_min': min_value,
        'expected_max': max_value,
        'violations': violations,
        'range_ok': violations == 0
    }


def profile_dataframe(df: DataFrame) -> pd.DataFrame:
    """
    Generate a comprehensive data profile for a DataFrame.

    Args:
        df: Input DataFrame

    Returns:
        Pandas DataFrame with profile statistics
    """
    total_rows = df.count()

    profile_data = []
    for column in df.columns:
        col_type = df.schema[column].dataType.simpleString()

        # Calculate null count
        null_count = df.filter(col(column).isNull()).count()
        null_percentage = (null_count / total_rows) * 100 if total_rows > 0 else 0

        # Calculate distinct count
        distinct_count = df.select(column).distinct().count()
        distinct_percentage = (distinct_count / total_rows) * 100 if total_rows > 0 else 0

        profile_data.append({
            'column': column,
            'data_type': col_type,
            'null_count': null_count,
            'null_pct': round(null_percentage, 2),
            'distinct_count': distinct_count,
            'distinct_pct': round(distinct_percentage, 2),
            'total_rows': total_rows
        })

    return pd.DataFrame(profile_data)


def validate_schema(df: DataFrame, expected_schema: Dict[str, str]) -> List[str]:
    """
    Validate that DataFrame has expected schema.

    Args:
        df: Input DataFrame
        expected_schema: Dictionary of column_name: data_type

    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []

    # Check for missing columns
    actual_columns = set(df.columns)
    expected_columns = set(expected_schema.keys())

    missing_columns = expected_columns - actual_columns
    if missing_columns:
        errors.append(f"Missing columns: {missing_columns}")

    extra_columns = actual_columns - expected_columns
    if extra_columns:
        errors.append(f"Extra columns: {extra_columns}")

    # Check data types for matching columns
    for col_name in expected_columns.intersection(actual_columns):
        actual_type = df.schema[col_name].dataType.simpleString()
        expected_type = expected_schema[col_name]

        if actual_type != expected_type:
            errors.append(f"Column '{col_name}': expected {expected_type}, got {actual_type}")

    return errors


def calculate_data_quality_score(df: DataFrame, key_columns: List[str]) -> float:
    """
    Calculate overall data quality score (0-100).

    Score components:
    - Completeness (no nulls): 40%
    - Uniqueness (no duplicates): 30%
    - Validity (all values valid): 30%

    Args:
        df: Input DataFrame
        key_columns: Primary key columns for duplicate check

    Returns:
        Data quality score (0-100)
    """
    total_rows = df.count()
    if total_rows == 0:
        return 0.0

    # Completeness score (40 points)
    total_cells = total_rows * len(df.columns)
    null_cells = sum([df.filter(col(c).isNull()).count() for c in df.columns])
    completeness_score = ((total_cells - null_cells) / total_cells) * 40

    # Uniqueness score (30 points)
    distinct_rows = df.select(key_columns).distinct().count()
    uniqueness_score = (distinct_rows / total_rows) * 30

    # Validity score (30 points) - assuming all non-null values are valid
    validity_score = 30.0

    total_score = completeness_score + uniqueness_score + validity_score
    return round(total_score, 2)


def add_data_quality_flags(df: DataFrame,
                           null_check_columns: List[str] = None) -> DataFrame:
    """
    Add data quality flag columns to DataFrame.

    Args:
        df: Input DataFrame
        null_check_columns: Columns to check for nulls

    Returns:
        DataFrame with added quality flag columns
    """
    if null_check_columns is None:
        null_check_columns = df.columns

    # Add has_null flag
    null_condition = None
    for column in null_check_columns:
        if null_condition is None:
            null_condition = col(column).isNull()
        else:
            null_condition = null_condition | col(column).isNull()

    df_with_flags = df.withColumn("has_null_value", null_condition)

    return df_with_flags


# COMMAND ----------

print("Data Quality utilities loaded successfully!")
print("\nAvailable functions:")
print("  - check_null_counts()")
print("  - check_duplicates()")
print("  - check_referential_integrity()")
print("  - check_value_ranges()")
print("  - profile_dataframe()")
print("  - validate_schema()")
print("  - calculate_data_quality_score()")
print("  - add_data_quality_flags()")
