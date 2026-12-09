"""Feature engineering shared by the training notebook and the Streamlit app.

Keeping this in a module (instead of inside the notebook) means the saved
model pipeline can be loaded anywhere that can `import car_features`.
"""
import numpy as np
import pandas as pd

# Fixed reference year so the "age" feature is identical at train and predict time.
REFERENCE_YEAR = 2026

# Car models found in the dataset -> brand. Everything else is treated as a motorcycle/scooter.
CAR_MODEL_TO_BRAND = {
    # Maruti Suzuki
    "ritz": "Maruti Suzuki", "sx4": "Maruti Suzuki", "ciaz": "Maruti Suzuki",
    "wagon r": "Maruti Suzuki", "swift": "Maruti Suzuki", "vitara brezza": "Maruti Suzuki",
    "s cross": "Maruti Suzuki", "alto 800": "Maruti Suzuki", "alto k10": "Maruti Suzuki",
    "ertiga": "Maruti Suzuki", "dzire": "Maruti Suzuki", "ignis": "Maruti Suzuki",
    "800": "Maruti Suzuki", "baleno": "Maruti Suzuki", "omni": "Maruti Suzuki",
    # Toyota
    "fortuner": "Toyota", "innova": "Toyota", "corolla altis": "Toyota",
    "etios cross": "Toyota", "etios g": "Toyota", "etios liva": "Toyota",
    "etios gd": "Toyota", "corolla": "Toyota", "camry": "Toyota", "land cruiser": "Toyota",
    # Hyundai
    "i20": "Hyundai", "grand i10": "Hyundai", "i10": "Hyundai", "eon": "Hyundai",
    "xcent": "Hyundai", "elantra": "Hyundai", "creta": "Hyundai", "verna": "Hyundai",
    # Honda (cars)
    "city": "Honda", "brio": "Honda", "amaze": "Honda", "jazz": "Honda",
}

# Prefixes for two-wheelers, checked in order (longest / most specific first).
BIKE_PREFIX_TO_BRAND = [
    ("hero honda", "Hero"), ("hero", "Hero"), ("royal enfield", "Royal Enfield"),
    ("bajaj", "Bajaj"), ("yamaha", "Yamaha"), ("tvs", "TVS"), ("ktm", "KTM"),
    ("honda", "Honda"), ("activa", "Honda"), ("um ", "UM"), ("hyosung", "Hyosung"),
    ("mahindra", "Mahindra"), ("suzuki", "Suzuki"),
]


def _clean(name: str) -> str:
    return " ".join(str(name).lower().split())


def get_brand(car_name: str) -> str:
    n = _clean(car_name)
    if n in CAR_MODEL_TO_BRAND:
        return CAR_MODEL_TO_BRAND[n]
    for prefix, brand in BIKE_PREFIX_TO_BRAND:
        if n.startswith(prefix):
            return brand
    return "Other"


def get_vehicle_type(car_name: str) -> str:
    return "Car" if _clean(car_name) in CAR_MODEL_TO_BRAND else "Bike"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw CSV columns into model-ready features."""
    out = df.copy()
    out["Brand"] = out["Car_Name"].map(get_brand)
    out["Vehicle_Type"] = out["Car_Name"].map(get_vehicle_type)
    out["Car_Age"] = REFERENCE_YEAR - out["Year"]
    out["Log_Kms"] = np.log1p(out["Driven_kms"])  # tames the 500,000 km outlier
    out["Log_Present_Price"] = np.log1p(out["Present_Price"])  # prices span 0.3 to 92 lakhs
    return out


NUMERIC_FEATURES = ["Log_Present_Price", "Log_Kms", "Car_Age", "Owner"]
CATEGORICAL_FEATURES = ["Brand", "Vehicle_Type", "Fuel_Type", "Selling_type", "Transmission"]
RAW_FEATURES = ["Car_Name", "Year", "Present_Price", "Driven_kms",
                "Fuel_Type", "Selling_type", "Transmission", "Owner"]
TARGET = "Selling_Price"
