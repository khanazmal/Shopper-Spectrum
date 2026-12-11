
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE = Path(__file__).parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"
OUTPUT.mkdir(exist_ok=True)

print("Loading dataset...")

# Load dataset
df = pd.read_csv(DATA / "online_retail.csv")

print("Original dataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove missing CustomerID
df.dropna(subset=["CustomerID"], inplace=True)

# Remove cancelled invoices
df["InvoiceNo"] = df["InvoiceNo"].astype(str)
df = df[~df["InvoiceNo"].str.startswith("C")]

# Remove invalid quantity and price
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

# Convert dates
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Calculate total amount
df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

# Save cleaned dataset
df.to_csv(OUTPUT / "clean_transactions.csv", index=False)

print("\nCleaned dataset shape:", df.shape)

# ---------------- EDA ----------------

# Top 10 countries
country_sales = df.groupby("Country")["TotalAmount"].sum().nlargest(10)

plt.figure(figsize=(10, 5))
country_sales.plot(kind="bar")
plt.title("Top 10 Countries by Sales")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig(OUTPUT / "country_sales.png")
plt.close()

# Top 10 products
top_products = df.groupby("Description")["Quantity"].sum().nlargest(10)

plt.figure(figsize=(10, 5))
top_products.plot(kind="bar")
plt.title("Top 10 Selling Products")
plt.tight_layout()
plt.savefig(OUTPUT / "top_products.png")
plt.close()

# Monthly sales trend
df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)
monthly_sales = df.groupby("Month")["TotalAmount"].sum()

plt.figure(figsize=(12, 5))
monthly_sales.plot(kind="line", marker="o")
plt.title("Monthly Sales Trend")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT / "monthly_sales.png")
plt.close()

# ---------------- RFM ANALYSIS ----------------

snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalAmount", "sum")
).reset_index()

rfm.to_csv(OUTPUT / "rfm.csv", index=False)

print("\nRFM Analysis completed!")
print(rfm.head())

print("\nTotal Customers:", len(rfm))
print("Total Sales:", round(df["TotalAmount"].sum(), 2))

print("\nAll files saved in outputs folder!")
