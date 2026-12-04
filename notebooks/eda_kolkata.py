
import os
import pandas as pd
import matplotlib

# Use non-interactive backend to save charts without popup windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD CLEANED DATA
# ==========================================

df = pd.read_csv("dataset/processed/kolkata_cleaned.csv")

# Create folder for charts
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n========== DATASET INFORMATION ==========")
print("Dataset shape:", df.shape)
df.info()


# ==========================================
# 2. PRICE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Price_INR",
    bins=40,
    kde=True
)

plt.title("Distribution of Property Prices in Kolkata")
plt.xlabel("Property Price (INR)")
plt.ylabel("Number of Properties")
plt.ticklabel_format(style="plain", axis="x")
plt.tight_layout()

plt.savefig("reports/figures/01_price_distribution.png", dpi=300)
plt.close()


# ==========================================
# 3. AREA VS PRICE
# ==========================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Total_Area",
    y="Price_INR",
    hue="Property_Type",
    alpha=0.65
)

plt.title("Property Area vs Property Price")
plt.xlabel("Total Area (sq ft)")
plt.ylabel("Property Price (INR)")
plt.ticklabel_format(style="plain", axis="y")
plt.tight_layout()

plt.savefig("reports/figures/02_area_vs_price.png", dpi=300)
plt.close()


# ==========================================
# 4. PRICE BY PROPERTY TYPE
# ==========================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="Property_Type",
    y="Price_INR"
)

plt.yscale("log")

plt.title("Property Price by Property Type")
plt.xlabel("Property Type")
plt.ylabel("Property Price (INR, log scale)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("reports/figures/03_price_by_property_type.png", dpi=300)
plt.close()


# ==========================================
# 5. PRICE BY CONFIGURATION
# ==========================================

configuration_order = [
    "1 RK", "1 R", "Studio",
    "1 BHK", "2 BH", "2 BHK",
    "3 RK", "3 BHK", "4 RK", "4 BHK",
    "5 BHK", "5+ BHK", "6 BHK",
    "7 BHK", "8 BHK", "9 BHK", "10 BHK"
]

available_order = [
    item for item in configuration_order
    if item in df["Configuration"].unique()
]

plt.figure(figsize=(13, 7))

sns.boxplot(
    data=df,
    x="Configuration",
    y="Price_INR",
    order=available_order
)

plt.yscale("log")

plt.title("Property Price by Configuration")
plt.xlabel("Property Configuration")
plt.ylabel("Property Price (INR, log scale)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/figures/04_price_by_configuration.png", dpi=300)
plt.close()


# ==========================================
# 6. TOP LOCALITY RECORD COUNTS
# ==========================================

top_locations = df["Location"].value_counts().head(15)

plt.figure(figsize=(12, 7))

sns.barplot(
    x=top_locations.values,
    y=top_locations.index
)

plt.title("Top 15 Most Frequently Listed Locations")
plt.xlabel("Number of Listings")
plt.ylabel("Location")
plt.tight_layout()

plt.savefig("reports/figures/05_top_locations.png", dpi=300)
plt.close()


# ==========================================
# 7. MEDIAN PRICE BY LOCATION
# ==========================================

location_summary = (
    df.groupby("Location")
    .agg(
        Median_Price=("Price_INR", "median"),
        Listing_Count=("Price_INR", "count")
    )
    .reset_index()
)

# Only locations with at least 5 listings
reliable_locations = location_summary[
    location_summary["Listing_Count"] >= 5
]

top_median_locations = reliable_locations.nlargest(
    15, "Median_Price"
)

print("\n========== TOP LOCALITIES BY MEDIAN PRICE ==========")

print(
    top_median_locations.to_string(index=False)
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=top_median_locations,
    x="Median_Price",
    y="Location"
)

plt.title("15 Locations with Highest Median Listing Prices")
plt.xlabel("Median Price (INR)")
plt.ylabel("Location")
plt.ticklabel_format(style="plain", axis="x")
plt.tight_layout()

plt.savefig("reports/figures/06_locality_median_price.png", dpi=300)
plt.close()


# ==========================================
# 8. CORRELATION ANALYSIS
# ==========================================

numeric_columns = [
    "Price_INR",
    "Total_Area",
    "Baths",
    "BHK",
    "Calculated_Price_per_SQFT"
]

correlation = df[numeric_columns].corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation)

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Numeric Features")
plt.tight_layout()

plt.savefig("reports/figures/07_correlation_heatmap.png", dpi=300)
plt.close()


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n========== EDA SUMMARY ==========")

print("Total properties:", len(df))

print("\nMedian property price:")
print(f"₹{df['Price_INR'].median():,.0f}")

print("\nMean property price:")
print(f"₹{df['Price_INR'].mean():,.0f}")

print("\nMedian property area:")
print(f"{df['Total_Area'].median():,.0f} sq ft")

print("\nProperty type counts:")
print(df["Property_Type"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nAll 7 charts saved inside reports/figures/")

print("\n========== EDA COMPLETED SUCCESSFULLY ==========")
