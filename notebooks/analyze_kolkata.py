
import pandas as pd

# Load original dataset
df = pd.read_csv("dataset/raw/Real Estate Data V21.csv")

# Extract Kolkata-labelled records
kolkata = df[
    df["Location"].str.contains("Kolkata", case=False, na=False)
].copy()

print("\n========== KOLKATA DATA QUALITY ANALYSIS ==========")

# 1. Price formats
print("\n1. MOST COMMON PRICE FORMATS:")
print(kolkata["Price"].value_counts().head(30))

# 2. Property title patterns
print("\n2. PROPERTY TITLE EXAMPLES:")
print(kolkata["Property Title"].value_counts().head(25))

# 3. Extract BHK counts
kolkata["BHK"] = kolkata["Property Title"].str.extract(
    r"(\d+)\s*BHK",
    expand=False
)

print("\n3. BHK DISTRIBUTION:")
print(kolkata["BHK"].value_counts(dropna=False).sort_index())

# 4. Property types
print("\n4. PROPERTY TYPES:")
print(
    kolkata["Property Title"]
    .str.extract(
        r"(Flat|Independent House|Villa|Plot|Apartment)",
        expand=False
    )
    .value_counts(dropna=False)
)

# 5. Area statistics
print("\n5. TOTAL AREA STATISTICS:")
print(kolkata["Total_Area"].describe())

# 6. Price per square foot statistics
print("\n6. PRICE PER SQFT STATISTICS:")
print(kolkata["Price_per_SQFT"].describe())

# 7. Duplicate records
print("\n7. DUPLICATE KOLKATA RECORDS:")
print(kolkata.duplicated().sum())

# 8. Save analysis dataset
kolkata.to_csv(
    "dataset/processed/kolkata_investigation.csv",
    index=False
)

print("\nAnalysis completed!")
