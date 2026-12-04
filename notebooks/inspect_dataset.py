
import pandas as pd

# Dataset location
file_path = "dataset/raw/Real Estate Data V21.csv"

# Load dataset
df = pd.read_csv(file_path)

print("\n========== DATASET OVERVIEW ==========")

# Dataset dimensions
print("\nTotal rows and columns:", df.shape)

# First five records
print("\nFirst five records:")
print(df.head())

# Column names
print("\nColumn names:")
for column in df.columns:
    print("-", column)

# Data types
print("\nData types:")
print(df.dtypes)

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# Statistical summary
print("\nStatistical summary:")
print(df.describe(include="all").T)

# Search for Kolkata
print("\nSearching for Kolkata:")
for column in df.columns:
    if df[column].dtype == "object":
        matches = df[column].astype(str).str.contains(
            "Kolkata", case=False, na=False
        )
        if matches.any():
            print(f"Kolkata found in column: {column}")
            print("Matching records:", matches.sum())

print("\n========== LOCATION INVESTIGATION ==========")

# Display 30 different location examples
print("\nLocation examples:")
print(df["Location"].drop_duplicates().head(30).to_string(index=False))

# Most frequent locations
print("\nMost frequent locations:")
print(df["Location"].value_counts().head(30).to_string())

# Search all text columns for Kolkata
print("\nSearching every text column for Kolkata:")
for column in df.select_dtypes(include=["object", "str"]).columns:
    count = df[column].astype(str).str.contains(
        "Kolkata", case=False, na=False
    ).sum()
    print(f"{column}: {count} matches")

print("\n========== KOLKATA DATA INVESTIGATION ==========")

# Search Location directly, regardless of its data type
kolkata_mask = df["Location"].str.contains(
    "Kolkata", case=False, na=False
)

kolkata_df = df[kolkata_mask].copy()

print("\nKolkata records:", len(kolkata_df))

# Show different Kolkata locations
print("\nUnique Kolkata locations:")
print(
    kolkata_df["Location"]
    .value_counts()
    .head(40)
    .to_string()
)

# Display sample Kolkata properties
print("\nSample Kolkata properties:")
print(
    kolkata_df[
        ["Name", "Property Title", "Price",
         "Location", "Total_Area", "Price_per_SQFT",
         "Baths", "Balcony"]
    ].head(15).to_string(index=False)
)

# Check whether Kolkata appears in other columns
print("\nKolkata matches by column:")
for column in df.columns:
    matches = df[column].astype(str).str.contains(
        "Kolkata", case=False, na=False
    )
    print(f"{column}: {matches.sum()}")

# Save preliminary Kolkata records for investigation
kolkata_df.to_csv(
    "dataset/processed/kolkata_investigation.csv",
    index=False
)

print("\nPreliminary Kolkata data saved successfully!")

