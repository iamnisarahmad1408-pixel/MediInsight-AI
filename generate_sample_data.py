"""
MediInsight AI - Synthetic Healthcare Data Generator

Generates a realistic hospital admissions dataset for demos and testing.

Realistic signal:
- Seasonal admissions (winter surge, monsoon bump) and slow growth over 2 years
- Fewer elective admissions on weekends
- Diagnosis, age, and admission type linked to department
- Length of stay driven by department, age, and admission type
- Treatment cost driven by department daily rates and length of stay
- Readmission risk driven by age, length of stay, and admission type

Realistic imperfections (to exercise the cleaning/quality pipeline):
- Scattered missing values in non-critical columns
- Exact duplicate rows and fully empty rows
- Mixed date formats (ISO plus "15 Mar 2024" style)
- A few implausible outliers (data-entry errors) for anomaly detection demos
"""

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(42)
random.seed(42)

N_RECORDS = 3000
N_PATIENTS = 2200
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 12, 31)
TOTAL_DAYS = (END_DATE - START_DATE).days + 1

# Department profiles: diagnoses, age range, base length of stay, daily cost (PKR)
DEPARTMENTS = {
    'Emergency':        {'diagnoses': ['Trauma/Injury', 'Respiratory', 'Cardiovascular'],  'age': (18, 90), 'los_base': 4, 'daily_cost': 9000},
    'Cardiology':       {'diagnoses': ['Cardiovascular'],                                  'age': (45, 92), 'los_base': 6, 'daily_cost': 13000},
    'Neurology':        {'diagnoses': ['Neurological'],                                    'age': (25, 88), 'los_base': 7, 'daily_cost': 15000},
    'Orthopedics':      {'diagnoses': ['Orthopedic'],                                      'age': (20, 85), 'los_base': 8, 'daily_cost': 12000},
    'Pediatrics':       {'diagnoses': ['Respiratory', 'Infectious'],                       'age': (1, 15),  'los_base': 3, 'daily_cost': 6000},
    'General Medicine': {'diagnoses': ['Infectious', 'Respiratory', 'Endocrine', 'Other'], 'age': (18, 90), 'los_base': 5, 'daily_cost': 8000},
}
DEPT_WEIGHTS = [0.22, 0.15, 0.12, 0.15, 0.18, 0.18]

# Admission type mix per department: [Emergency, Urgent, Elective]
TYPE_PROFILES = {
    'Emergency':        [0.80, 0.15, 0.05],
    'Cardiology':       [0.40, 0.30, 0.30],
    'Neurology':        [0.45, 0.30, 0.25],
    'Orthopedics':      [0.25, 0.20, 0.55],
    'Pediatrics':       [0.50, 0.30, 0.20],
    'General Medicine': [0.45, 0.30, 0.25],
}

# Male share per department
GENDER_PROFILES = {
    'Emergency': 0.56,
    'Cardiology': 0.62,
    'Neurology': 0.52,
    'Orthopedics': 0.54,
    'Pediatrics': 0.56,
    'General Medicine': 0.50,
}


def generate_admission_dates(n: int) -> list:
    """Sample admission dates with seasonality, weekday effects, and growth."""
    weights = []
    for i in range(TOTAL_DAYS):
        date = START_DATE + timedelta(days=i)
        weight = 1.0
        if date.month in (12, 1, 2):
            weight *= 1.35  # winter respiratory season
        elif date.month in (7, 8):
            weight *= 1.20  # monsoon season
        if date.weekday() >= 5:
            weight *= 0.65  # fewer elective admissions on weekends
        weight *= 1.0 + 0.15 * (i / TOTAL_DAYS)  # gradual growth across 2 years
        weights.append(weight)
    probabilities = np.array(weights) / sum(weights)
    offsets = np.random.choice(TOTAL_DAYS, size=n, p=probabilities)
    return [START_DATE + timedelta(days=int(offset)) for offset in offsets]


def sample_admission_type(department: str, is_weekend: bool) -> str:
    """Pick admission type, shifting toward emergency on weekends."""
    emergency, urgent, elective = TYPE_PROFILES[department]
    if is_weekend:
        emergency = min(0.90, emergency + 0.15)
        scale = (1.0 - emergency) / (urgent + elective)
        urgent, elective = urgent * scale, elective * scale
    return np.random.choice(['Emergency', 'Urgent', 'Elective'], p=[emergency, urgent, elective])


def sample_age(department: str) -> int:
    """Sample an age consistent with the department's patient population."""
    low, high = DEPARTMENTS[department]['age']
    mode = low + (high - low) * 0.6
    return int(np.random.triangular(low, mode, high))


def sample_length_of_stay(department: str, age: int, admission_type: str) -> int:
    """Sample length of stay driven by department, age, and admission type."""
    base = DEPARTMENTS[department]['los_base']
    age_factor = 1 + max(0, age - 60) * 0.012  # elderly patients stay longer
    type_factor = {'Emergency': 1.25, 'Urgent': 1.10, 'Elective': 0.85}[admission_type]
    los = base * age_factor * type_factor * np.random.lognormal(0, 0.40)
    return int(max(1, min(los, 45)))


def sample_treatment_cost(department: str, los: int, admission_type: str) -> int:
    """Sample treatment cost driven by daily rates, length of stay, and urgency."""
    daily_cost = DEPARTMENTS[department]['daily_cost']
    type_factor = {'Emergency': 1.20, 'Urgent': 1.05, 'Elective': 1.00}[admission_type]
    cost = daily_cost * los * type_factor * np.random.lognormal(0, 0.20)
    return int(cost)


def readmission_probability(department: str, age: int, los: int,
                            admission_type: str, diagnosis: str) -> float:
    """Readmission risk driven by age, length of stay, urgency, and diagnosis."""
    probability = 0.03
    probability += 0.003 * max(0, age - 50)
    probability += 0.03 if los > 10 else 0.0
    probability += 0.05 if admission_type == 'Emergency' else 0.0
    probability += {'Cardiovascular': 0.06, 'Respiratory': 0.04, 'Neurological': 0.03}.get(diagnosis, 0.0)
    return min(probability, 0.70)


def build_records() -> pd.DataFrame:
    """Assemble the base admission records with realistic correlations."""
    departments = list(DEPARTMENTS)
    dates = generate_admission_dates(N_RECORDS)

    # Patient pool where chronic patients appear multiple times
    patient_ids = [f'PAT{str(i).zfill(5)}' for i in range(1, N_PATIENTS + 1)]
    frequencies = np.minimum(np.random.pareto(1.8, N_PATIENTS) + 1.0, 6.0)
    patient_weights = frequencies / frequencies.sum()

    records = []
    for admission_date in dates:
        department = np.random.choice(departments, p=DEPT_WEIGHTS)
        profile = DEPARTMENTS[department]
        diagnosis = random.choice(profile['diagnoses'])
        age = sample_age(department)
        admission_type = sample_admission_type(department, admission_date.weekday() >= 5)
        gender = 'Male' if random.random() < GENDER_PROFILES[department] else 'Female'
        los = sample_length_of_stay(department, age, admission_type)
        discharge_date = admission_date + timedelta(days=los)
        cost = sample_treatment_cost(department, los, admission_type)
        readmitted = random.random() < readmission_probability(
            department, age, los, admission_type, diagnosis)

        records.append({
            'patient_id': np.random.choice(patient_ids, p=patient_weights),
            'admission_date': admission_date,
            'discharge_date': discharge_date,
            'department': department,
            'age': age,
            'gender': gender,
            'diagnosis_category': diagnosis,
            'length_of_stay': los,
            'admission_type': admission_type,
            'readmission': 'Yes' if readmitted else 'No',
            'treatment_cost': cost,
        })

    return pd.DataFrame(records).sort_values('admission_date').reset_index(drop=True)


def apply_mixed_date_formats(df: pd.DataFrame) -> pd.DataFrame:
    """Write dates as ISO strings for most rows, "15 Mar 2024" style for the rest."""
    df = df.copy()
    styles = np.random.choice(['iso', 'text'], size=len(df), p=[0.88, 0.12])

    def format_date(value, style):
        if isinstance(value, str) or pd.isna(value):
            return value
        return value.strftime('%Y-%m-%d') if style == 'iso' else value.strftime('%d %b %Y')

    df['admission_date'] = [format_date(v, s) for v, s in zip(df['admission_date'], styles)]
    df['discharge_date'] = [format_date(v, s) for v, s in zip(df['discharge_date'], styles)]
    return df


def inject_imperfections(df: pd.DataFrame) -> pd.DataFrame:
    """Add realistic data-quality problems the app can detect and clean."""
    df = df.copy()

    # Scattered missing values in non-critical columns
    missing_fractions = {
        'age': 0.03,
        'gender': 0.025,
        'diagnosis_category': 0.02,
        'length_of_stay': 0.04,
        'treatment_cost': 0.05,
    }
    for column, fraction in missing_fractions.items():
        indices = df.sample(frac=fraction, random_state=42).index
        df.loc[indices, column] = np.nan

    # A few implausible outliers (data-entry errors) for anomaly detection
    age_outliers = df.sample(6, random_state=7).index
    df.loc[age_outliers, 'age'] = np.random.randint(130, 181, size=len(age_outliers))
    cost_outliers = df.sample(4, random_state=8).index
    df.loc[cost_outliers, 'treatment_cost'] = df.loc[cost_outliers, 'treatment_cost'] * 12

    # Exact duplicate rows and fully empty rows
    df = pd.concat([df, df.sample(25, random_state=1)], ignore_index=True)
    empty_rows = pd.DataFrame(np.nan, index=range(5), columns=df.columns)
    df = pd.concat([df, empty_rows], ignore_index=True)

    # Shuffle so problems are scattered like a real export
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def main() -> None:
    df = build_records()
    date_min = df['admission_date'].min()
    date_max = df['admission_date'].max()
    los_cost_correlation = df['length_of_stay'].corr(df['treatment_cost'])

    df = apply_mixed_date_formats(df)
    df = inject_imperfections(df)

    # Nullable integer types keep the CSV clean (no "50.0" artifacts)
    for column in ('age', 'length_of_stay', 'treatment_cost'):
        df[column] = df[column].round().astype('Int64')

    df = df[['patient_id', 'admission_date', 'discharge_date', 'department', 'age', 'gender',
             'diagnosis_category', 'length_of_stay', 'admission_type', 'readmission', 'treatment_cost']]

    output_path = Path(__file__).parent / 'data' / 'sample_data' / 'healthcare_sample.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Sample data generated: {output_path}")
    print(f"Records: {len(df)} | Unique patients: {df['patient_id'].nunique()}")
    print(f"Date range: {date_min:%Y-%m-%d} to {date_max:%Y-%m-%d}")
    print(f"Missing cells: {int(df.isnull().sum().sum())} | Duplicate rows: {int(df.duplicated().sum())}")
    print(f"Readmission rate: {(df['readmission'] == 'Yes').mean() * 100:.1f}%")
    print(f"Correlation (length of stay vs treatment cost): {los_cost_correlation:.2f}")
    print(f"\nFirst 5 rows:")
    print(df.head())


if __name__ == '__main__':
    main()
