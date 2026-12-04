
import pandas as pd
import re

# ==========================================
# 1. LOAD ORIGINAL KOLKATA DATA
# ==========================================

df = pd.read_csv("dataset/processed/kolkata_investigation.csv")

print("Original records:", len(df))

# ==========================================
# 2. CONVERT PRICE INTO NUMERIC INR
# ==========================================

def convert_price_to_inr(price):
    if pd.isna(price):
        return None

    price = str(price).replace(",", "").strip()

    match = re.search(
        r"([\d.]+)\s*(Cr|Crore|L|Lakh|Lakhs)\b",
        price,
        re.IGNORECASE
    )

    if not match:
        return None

    amount = float(match.group(1))
    unit = match.group(2).lower()

    if unit in ["cr", "crore"]:
        return amount * 10000000

    if unit in ["l", "lakh", "lakhs"]:
        return amount * 100000

    return None


df["Price_INR"] = df["Price"].apply(convert_price_to_inr)

# ==========================================
# 3. EXTRACT PROPERTY CONFIGURATION
# ==========================================

def extract_configuration(title):
    if pd.isna(title):
        return "Unknown"

    title = str(title).strip()

    patterns = [
        (r"5\+\s*BHK", "5+ BHK"),
        (r"\d+\s*BHK", None),
        (r"\d+\s*RK", None),
        (r"\d+\s*BH\b", None),
        (r"\d+\s*R\b", None),
        (r"\bStudio\b", "Studio")
    ]

    for pattern, fixed_value in patterns:
        match = re.search(pattern, title, re.IGNORECASE)

        if match:
            if fixed_value:
                return fixed_value

            return re.sub(r"\s+", " ", match.group()).upper()

    return "Unknown"


df["Configuration"] = df["Property Title"].apply(
    extract_configuration
)

# Extract numeric BHK only when explicitly labelled BHK.
# For 5+ BHK, use 5 as a lower-bound numeric value.
def extract_bhk(configuration):
    match = re.search(r"(\d+)\s*\+?\s*BHK", configuration)

    if match:
        return int(match.group(1))

    return None


df["BHK"] = df["Configuration"].apply(extract_bhk)

# ==========================================
# 4. EXTRACT PROPERTY TYPE
# ==========================================

def extract_property_type(title):
    if pd.isna(title):
        return "Unknown"

    title = str(title).lower()

    if "independent house" in title:
        return "Independent House"

    if "villa" in title:
        return "Villa"

    if "flat" in title:
        return "Flat"

    return "Other"


df["Property_Type"] = df["Property Title"].apply(
    extract_property_type
)

# ==========================================
# 5. CLEAN NUMERIC AND CATEGORICAL COLUMNS
# ==========================================

df["Total_Area"] = pd.to_numeric(
    df["Total_Area"], errors="coerce"
)

df["Baths"] = pd.to_numeric(
    df["Baths"], errors="coerce"
)

df["Balcony"] = (
    df["Balcony"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({
        "yes": "Yes",
        "no": "No",
        "nan": "Unknown",
        "": "Unknown"
    })
)

df["Location"] = df["Location"].astype(str).str.strip()

# ==========================================
# 6. REMOVE EXACT DUPLICATES
# ==========================================

before_duplicates = len(df)

df = df.drop_duplicates().copy()

duplicates_removed = before_duplicates - len(df)

print("\nExact duplicates removed:", duplicates_removed)

# ==========================================
# 7. REMOVE INVALID ESSENTIAL RECORDS
# ==========================================

before_validation = len(df)

df = df[
    df["Price_INR"].notna() &
    df["Total_Area"].notna() &
    (df["Total_Area"] > 0) &
    (df["Price_INR"] > 0) &
    df["Location"].notna() &
    (df["Location"] != "")
].copy()

invalid_removed = before_validation - len(df)

print("Invalid essential records removed:", invalid_removed)

# ==========================================
# 8. CALCULATE OUR OWN PRICE PER SQFT
# ==========================================

df["Calculated_Price_per_SQFT"] = (
    df["Price_INR"] / df["Total_Area"]
)

# Do not use original Price_per_SQFT as a model input.
# It is retained only for data-quality investigation.

# ==========================================
# 9. SELECT MODEL-RELEVANT COLUMNS
# ==========================================

cleaned = df[
    [
        "Location",
        "Property_Type",
        "Configuration",
        "BHK",
        "Total_Area",
        "Baths",
        "Balcony",
        "Price_INR",
        "Calculated_Price_per_SQFT"
    ]
].copy()

# ==========================================
# 10. SAVE CLEANED DATASET
# ==========================================

cleaned.to_csv(
    "dataset/processed/kolkata_cleaned.csv",
    index=False
)

print("\n========== CLEANING SUMMARY ==========")

print("Final records:", len(cleaned))
print("Columns:", list(cleaned.columns))

print("\nMissing values:")
print(cleaned.isnull().sum())

print("\nProperty type distribution:")
print(cleaned["Property_Type"].value_counts())

print("\nConfiguration distribution:")
print(cleaned["Configuration"].value_counts())

print("\nPrice summary:")
print(cleaned["Price_INR"].describe())

print("\nArea summary:")
print(cleaned["Total_Area"].describe())

print("\nSaved: dataset/processed/kolkata_cleaned.csv")
print("\nDATA CLEANING COMPLETED!")
