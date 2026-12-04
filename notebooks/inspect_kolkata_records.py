
import pandas as pd
import re

# Load Kolkata investigation dataset
df = pd.read_csv("dataset/processed/kolkata_investigation.csv")

# -----------------------------------------
# 1. Convert listing prices into numeric INR
# -----------------------------------------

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

print("\n========== PRICE CONVERSION ==========")
print("Successfully converted:", df["Price_INR"].notna().sum())
print("Failed conversions:", df["Price_INR"].isna().sum())

print("\nUnconverted price values:")
print(df.loc[df["Price_INR"].isna(), "Price"].value_counts().head(20))


# -----------------------------------------
# 2. Extract BHK values
# -----------------------------------------

df["BHK"] = pd.to_numeric(
    df["Property Title"].str.extract(r"(\d+)\s*BHK", expand=False),
    errors="coerce"
)

print("\n========== MISSING BHK RECORDS ==========")
print(
    df.loc[
        df["BHK"].isna(),
        ["Property Title", "Location", "Price", "Total_Area"]
    ].to_string(index=False)
)


# -----------------------------------------
# 3. Inspect unusually large properties
# -----------------------------------------

print("\n========== LARGEST PROPERTIES ==========")

print(
    df.nlargest(15, "Total_Area")[
        ["Property Title", "Location", "Price",
         "Total_Area", "Price_per_SQFT"]
    ].to_string(index=False)
)


# -----------------------------------------
# 4. Inspect unusually high price per sqft
# -----------------------------------------

print("\n========== HIGHEST PRICE PER SQFT ==========")

print(
    df.nlargest(15, "Price_per_SQFT")[
        ["Property Title", "Location", "Price",
         "Total_Area", "Price_per_SQFT"]
    ].to_string(index=False)
)


# -----------------------------------------
# 5. Compare listed price with price per sqft
# -----------------------------------------

df["Calculated_Price_per_SQFT"] = (
    df["Price_INR"] / df["Total_Area"]
)

df["Price_SQFT_Ratio"] = (
    df["Price_per_SQFT"] / df["Calculated_Price_per_SQFT"]
)

print("\n========== PRICE/SQFT CONSISTENCY CHECK ==========")

print(
    df[
        (df["Price_SQFT_Ratio"] > 2) |
        (df["Price_SQFT_Ratio"] < 0.5)
    ][
        ["Location", "Price", "Total_Area",
         "Price_per_SQFT", "Calculated_Price_per_SQFT",
         "Price_SQFT_Ratio"]
    ].head(30).to_string(index=False)
)


# -----------------------------------------
# 6. Summary
# -----------------------------------------

print("\n========== NUMERIC PRICE SUMMARY ==========")
print(df["Price_INR"].describe())

print("\n========== COMPLETED ==========")
