"""
MediInsight AI - Analytics Module

Provides analytics functions for healthcare data insights.
"""

import re

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple


def calculate_basic_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate basic healthcare KPIs dynamically from available columns.
    
    Args:
        df: Input dataframe
        
    Returns:
        dict: Dictionary of KPIs
    """
    kpis = {}
    
    # Record counts
    kpis["total_records"] = len(df)
    
    if df.empty:
        return kpis
    
    # Identify healthcare-related columns
    healthcare_cols = identify_healthcare_columns(df)
    
    # Patient-related KPIs
    if healthcare_cols.get("patient_id"):
        patient_col = healthcare_cols["patient_id"]
        kpis["unique_patients"] = df[patient_col].nunique()
    
    # Length of stay
    if healthcare_cols.get("admission_date") and healthcare_cols.get("discharge_date"):
        admission_col = healthcare_cols["admission_date"]
        discharge_col = healthcare_cols["discharge_date"]
        
        df_temp = df.copy()
        for col in (admission_col, discharge_col):
            if not pd.api.types.is_datetime64_any_dtype(df_temp[col]):
                df_temp[col] = pd.to_datetime(df_temp[col], errors='coerce', format='mixed')
        
        los = (df_temp[discharge_col] - df_temp[admission_col]).dt.days
        if los.notna().any():
            kpis["average_length_of_stay"] = round(float(los.mean()), 2)
            kpis["median_length_of_stay"] = round(float(los.median()), 2)
    
    # Department analysis
    if healthcare_cols.get("department"):
        dept_col = healthcare_cols["department"]
        kpis["unique_departments"] = df[dept_col].nunique()
        kpis["top_department"] = df[dept_col].value_counts().index[0] if not df[dept_col].empty else None
    
    # Readmission rate
    if healthcare_cols.get("readmission"):
        readmit_col = healthcare_cols["readmission"]
        readmit_rate = (df[readmit_col].astype(str).str.lower().isin(['yes', 'true', '1'])).sum() / len(df) * 100
        kpis["readmission_rate_percent"] = round(readmit_rate, 2)
    
    # Age statistics
    if healthcare_cols.get("age"):
        age_col = healthcare_cols["age"]
        age_data = pd.to_numeric(df[age_col], errors='coerce')
        if age_data.notna().any():
            kpis["average_age"] = round(float(age_data.mean()), 2)
            kpis["median_age"] = round(float(age_data.median()), 2)
    
    # Gender distribution
    if healthcare_cols.get("gender"):
        gender_col = healthcare_cols["gender"]
        kpis["gender_distribution"] = df[gender_col].value_counts().to_dict()
    
    # Numeric column statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        kpis["numeric_summary"] = {}
        for col in numeric_cols[:5]:  # Limit to first 5 to avoid clutter
            stats = {
                "mean": df[col].mean(),
                "median": df[col].median(),
                "min": df[col].min(),
                "max": df[col].max()
            }
            kpis["numeric_summary"][col] = {
                key: (round(float(value), 2) if pd.notna(value) else None)
                for key, value in stats.items()
            }
    
    return kpis


def identify_healthcare_columns(df: pd.DataFrame) -> Dict[str, str]:
    """
    Identify healthcare-related columns using flexible pattern matching.
    
    Args:
        df: Input dataframe
        
    Returns:
        dict: Mapping of healthcare column types to actual column names
    """
    # Normalize the same way clean_data does so the matcher works both
    # standalone ("Patient ID") and inside the app pipeline ("patient_id")
    columns_lower = {}
    for col in df.columns:
        normalized = re.sub(r'[^a-z0-9_]', '',
                            str(col).lower().strip().replace(' ', '_'))
        if normalized and normalized not in columns_lower:
            columns_lower[normalized] = col
    
    healthcare_cols = {}
    
    # Patient ID patterns
    patient_patterns = ['patient_id', 'patientid', 'patient', 'mrn', 'medical_record']
    for pattern in patient_patterns:
        if pattern in columns_lower:
            healthcare_cols["patient_id"] = columns_lower[pattern]
            break
    
    # Department patterns
    dept_patterns = ['department', 'dept', 'ward', 'unit', 'section']
    for pattern in dept_patterns:
        if pattern in columns_lower:
            healthcare_cols["department"] = columns_lower[pattern]
            break
    
    # Admission date patterns
    admission_patterns = ['admission_date', 'admit_date', 'admission', 'admission_datetime']
    for pattern in admission_patterns:
        if pattern in columns_lower:
            healthcare_cols["admission_date"] = columns_lower[pattern]
            break
    
    # Discharge date patterns
    discharge_patterns = ['discharge_date', 'discharge', 'discharge_datetime']
    for pattern in discharge_patterns:
        if pattern in columns_lower:
            healthcare_cols["discharge_date"] = columns_lower[pattern]
            break
    
    # Diagnosis patterns
    diagnosis_patterns = ['diagnosis', 'disease', 'condition', 'diagnosis_category', 'primary_diagnosis']
    for pattern in diagnosis_patterns:
        if pattern in columns_lower:
            healthcare_cols["diagnosis"] = columns_lower[pattern]
            break
    
    # Age patterns
    age_patterns = ['age', 'patient_age', 'age_at_admission']
    for pattern in age_patterns:
        if pattern in columns_lower:
            healthcare_cols["age"] = columns_lower[pattern]
            break
    
    # Gender patterns
    gender_patterns = ['gender', 'sex', 'patient_gender']
    for pattern in gender_patterns:
        if pattern in columns_lower:
            healthcare_cols["gender"] = columns_lower[pattern]
            break
    
    # Readmission patterns
    readmit_patterns = ['readmission', 'readmit', 'readmitted', 'readmission_flag']
    for pattern in readmit_patterns:
        if pattern in columns_lower:
            healthcare_cols["readmission"] = columns_lower[pattern]
            break
    
    # Treatment cost patterns
    cost_patterns = ['cost', 'treatment_cost', 'total_cost', 'charge', 'amount']
    for pattern in cost_patterns:
        if pattern in columns_lower:
            healthcare_cols["cost"] = columns_lower[pattern]
            break
    
    # Length of stay patterns
    los_patterns = ['length_of_stay', 'los', 'duration', 'stay_duration']
    for pattern in los_patterns:
        if pattern in columns_lower:
            healthcare_cols["length_of_stay"] = columns_lower[pattern]
            break
    
    return healthcare_cols


def category_distribution(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Get distribution of categorical column.
    
    Args:
        df: Input dataframe
        column: Column name
        
    Returns:
        pd.Series: Value counts
    """
    if column not in df.columns:
        return pd.Series()
    
    return df[column].value_counts()


def time_based_trends(df: pd.DataFrame, date_column: str, metric_column: Optional[str] = None) -> pd.DataFrame:
    """
    Analyze trends over time.
    
    Args:
        df: Input dataframe
        date_column: Name of date column
        metric_column: Optional numeric column to aggregate
        
    Returns:
        pd.DataFrame: Time-based aggregation
    """
    if date_column not in df.columns:
        return pd.DataFrame()
    
    df_temp = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_temp[date_column]):
        df_temp[date_column] = pd.to_datetime(df_temp[date_column], errors='coerce', format='mixed')
    
    if metric_column and metric_column in df.columns:
        return df_temp.groupby(df_temp[date_column].dt.date)[metric_column].agg(['mean', 'sum', 'count'])
    else:
        return df_temp.groupby(df_temp[date_column].dt.date).size().to_frame('count')


def numeric_summary(df: pd.DataFrame, column: str) -> Dict[str, float]:
    """
    Get summary statistics for numeric column.
    
    Args:
        df: Input dataframe
        column: Column name
        
    Returns:
        dict: Summary statistics
    """
    if column not in df.columns:
        return {}
    
    data = pd.to_numeric(df[column], errors='coerce').dropna()
    
    if data.empty:
        return {}
    
    stats = {
        "count": int(data.count()),
        "mean": round(float(data.mean()), 2),
        "std": round(float(data.std()), 2),
        "min": round(float(data.min()), 2),
        "25%": round(float(data.quantile(0.25)), 2),
        "50%": round(float(data.median()), 2),
        "75%": round(float(data.quantile(0.75)), 2),
        "max": round(float(data.max()), 2)
    }
    # Report None instead of NaN for statistics that cannot be computed
    return {
        key: (None if isinstance(value, float) and np.isnan(value) else value)
        for key, value in stats.items()
    }


def missing_data_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze missing data patterns.
    
    Args:
        df: Input dataframe
        
    Returns:
        dict: Missing data analysis
    """
    missing = df.isnull().sum()
    missing_percent = (missing / len(df) * 100).round(2)
    
    analysis = {
        "total_missing": int(missing.sum()),
        "columns_with_missing": missing[missing > 0].to_dict(),
        "missing_percentage": missing_percent[missing_percent > 0].to_dict(),
        "missing_by_column": missing.to_dict()
    }
    
    return analysis


def correlation_analysis(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Calculate correlation matrix for numeric columns.
    
    Args:
        df: Input dataframe
        
    Returns:
        pd.DataFrame: Correlation matrix or None if insufficient numeric columns
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 2:
        return None
    
    return df[numeric_cols].corr()


def get_column_statistics(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """
    Get comprehensive statistics for a column.
    
    Args:
        df: Input dataframe
        column: Column name
        
    Returns:
        dict: Column statistics
    """
    if column not in df.columns:
        return {}
    
    col_data = df[column]
    
    stats = {
        "column": column,
        "dtype": str(col_data.dtype),
        "non_null_count": int(col_data.count()),
        "null_count": int(col_data.isnull().sum()),
        "null_percentage": round(col_data.isnull().sum() / len(df) * 100, 2),
        "unique_values": int(col_data.nunique())
    }
    
    if pd.api.types.is_numeric_dtype(col_data):
        numeric_data = pd.to_numeric(col_data, errors='coerce').dropna()
        stats.update({
            "mean": round(float(numeric_data.mean()), 2),
            "median": round(float(numeric_data.median()), 2),
            "std": round(float(numeric_data.std()), 2),
            "min": round(float(numeric_data.min()), 2),
            "max": round(float(numeric_data.max()), 2)
        })
    else:
        top_values = col_data.value_counts().head(5)
        stats["top_values"] = top_values.to_dict()
    
    return stats
