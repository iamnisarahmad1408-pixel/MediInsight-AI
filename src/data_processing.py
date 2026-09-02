"""
MediInsight AI - Data Processing Module

Handles data loading, validation, and cleaning for healthcare datasets.
"""

import warnings
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd


def get_string_columns(df: pd.DataFrame) -> list:
    """
    Return columns that hold string/text data.

    Compatible with both pandas 2.x (object dtype) and pandas 3.x
    (dedicated string dtype).

    Args:
        df: Input dataframe

    Returns:
        list: Column names with string-like content
    """
    columns = []
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == object or isinstance(dtype, pd.StringDtype):
            columns.append(col)
    return columns


def load_data(uploaded_file) -> pd.DataFrame:
    """
    Load data from uploaded CSV or Excel file.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        
    Returns:
        pd.DataFrame: Loaded dataframe
        
    Raises:
        ValueError: If file format is unsupported or data cannot be loaded
    """
    if uploaded_file is None:
        raise ValueError("No file uploaded")
    
    try:
        file_name = uploaded_file.name.lower()
        
        if file_name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif file_name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        else:
            raise ValueError(f"Unsupported file format: {uploaded_file.name}. Please upload CSV or Excel files.")
        
        if df.empty:
            raise ValueError("The uploaded file is empty")
        
        return df
    
    except ValueError as e:
        # Re-raise our own messages unchanged; wrap library errors
        msg = str(e)
        if any(tag in msg for tag in (
            "Unsupported file format", "No file uploaded",
            "The uploaded file is empty")):
            raise
        raise ValueError(f"Error loading file: {msg}") from e
    except Exception as e:
        raise ValueError(f"Error loading file: {e}") from e


def validate_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate dataframe and generate validation report.
    
    Args:
        df: Input dataframe to validate
        
    Returns:
        dict: Validation report with various metrics
    """
    if df is None or df.empty:
        return {
            "is_valid": False,
            "error": "DataFrame is empty"
        }
    
    # Detect column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = get_string_columns(df)
    date_cols = detect_date_columns(df)
    
    # Calculate metrics
    missing_values = df.isnull().sum().to_dict()
    missing_percentage = (df.isnull().sum() / len(df) * 100).to_dict()
    duplicate_rows = df.duplicated().sum()
    
    mostly_empty_cols = [col for col in df.columns if df[col].isnull().sum() / len(df) > 0.9]
    
    report = {
        "is_valid": True,
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "date_columns": date_cols,
        "missing_values": missing_values,
        "missing_percentage": missing_percentage,
        "duplicate_rows": duplicate_rows,
        "mostly_empty_columns": mostly_empty_cols,
        "column_names": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict()
    }
    
    return report


def detect_date_columns(df: pd.DataFrame) -> list:
    """
    Detect columns that likely contain date/time data.

    A string column qualifies when at least 70% of a sample of its
    non-null values can be parsed as dates. The 70% bar keeps detection
    robust for real-world hospital exports that mix date formats or
    contain a few unparseable cells.

    Args:
        df: Input dataframe

    Returns:
        list: Column names that appear to be dates
    """
    date_cols = []

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            date_cols.append(col)
            continue
        if not (series.dtype == object or isinstance(series.dtype, pd.StringDtype)):
            continue

        sample = series.dropna().astype(str).head(100)
        if sample.empty:
            continue

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(sample, errors='coerce', format='mixed')
        except (ValueError, TypeError):
            continue

        if parsed.notna().mean() >= 0.7:
            date_cols.append(col)

    return list(dict.fromkeys(date_cols))


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean and preprocess data safely.
    
    Args:
        df: Input dataframe
        
    Returns:
        tuple: (cleaned_dataframe, cleaning_report)
    """
    df_clean = df.copy()
    report = {
        "original_rows": len(df),
        "original_missing_values": int(df.isnull().sum().sum()),
        "original_duplicates": int(df.duplicated().sum())
    }
    
    # Remove completely empty rows
    df_clean = df_clean.dropna(how='all')
    
    # Remove duplicate rows
    df_clean = df_clean.drop_duplicates()
    
    # Standardize column names (lowercase, underscores) and resolve collisions
    normalized = (df_clean.columns
                  .astype(str)
                  .str.lower()
                  .str.strip()
                  .str.replace(' ', '_')
                  .str.replace('[^a-z0-9_]', '', regex=True))
    seen = {}
    new_columns = []
    for col in normalized:
        occurrences = seen.get(col, 0)
        seen[col] = occurrences + 1
        new_columns.append(col if occurrences == 0 else f"{col}_{occurrences}")
    if list(new_columns) != list(df_clean.columns):
        df_clean.columns = new_columns
    
    # Attempt safe conversion of date columns
    date_cols = detect_date_columns(df_clean)
    converted_date_cols = []
    for col in date_cols:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce', format='mixed')
            converted_date_cols.append(col)
        except (ValueError, TypeError):
            continue
    
    # Report cleaning actions
    report["cleaned_rows"] = len(df_clean)
    report["rows_removed"] = len(df) - len(df_clean)
    report["cleaned_missing_values"] = int(df_clean.isnull().sum().sum())
    actions = []
    if report["rows_removed"] > 0:
        actions.append(f"Removed {report['rows_removed']} duplicate/empty rows")
    else:
        actions.append("No duplicate or empty rows found")
    actions.append("Standardized column names")
    if converted_date_cols:
        actions.append(f"Detected and converted {len(converted_date_cols)} date columns")
    report["actions"] = actions
    
    return df_clean, report


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get comprehensive data summary.
    
    Args:
        df: Input dataframe
        
    Returns:
        dict: Summary statistics
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = get_string_columns(df)
    date_cols = detect_date_columns(df)
    
    summary = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "total_missing_values": df.isnull().sum().sum(),
        "duplicate_rows": df.duplicated().sum(),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "date_columns": date_cols,
        "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024)
    }
    
    return summary


def detect_column_types(df: pd.DataFrame) -> Dict[str, list]:
    """
    Use heuristics to identify column types and purposes.
    
    Args:
        df: Input dataframe
        
    Returns:
        dict: Categorized column information
    """
    columns_lower = [col.lower() for col in df.columns]
    
    id_cols = [df.columns[i] for i, col in enumerate(columns_lower) 
               if any(x in col for x in ['id', 'identifier', 'code'])]
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    categorical_cols = get_string_columns(df)
    
    date_cols = detect_date_columns(df)
    
    return {
        "id_columns": id_cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "date_columns": date_cols
    }
