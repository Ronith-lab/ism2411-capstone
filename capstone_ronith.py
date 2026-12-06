"""
ISM2411 Capstone — Retail Store Sales Analysis
Author: Ronith Pottigari
Date:   December 6, 2026

Business Questions:
  1. Which product category generates the highest net revenue, and does that
     category remain the top performer across all four regions, or do
     different categories lead in different regions?
  2. How do the four regions compare in average order revenue and quantity
     sold, and does the region with the highest average order revenue also
     sell the highest quantity?
  3. How does monthly net revenue change throughout 2025, which month has the
     highest and lowest net revenue, and how do those months compare with the
     average monthly net revenue?
"""

import os
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

# Git does not save empty folders, so create charts/ if it is missing.
os.makedirs("charts", exist_ok=True)
money = StrMethodFormatter("${x:,.0f}")
DARK, LIGHT = "#1f4e79", "#9dc3e6"

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Data quality issues observed during inspection:
# 1. Column names have spaces and capitals ("Order Date", "Unit Price").
# 2. Unit Price is text, not a number: "$6.99", "$1,040.99" with a thousands
#    comma, and returns written as "-$106.99".
# 3. Order Date is text and mixes formats: 2025-01-01, 01/14/2025, and
#    "January 5 2025", plus junk (pending, unknown, TBD, 00/00/0000, 2025-13-01)
#    and some blanks.
# 4. Product Category has typos: wrong capitals (ELECTRONICS, toys), extra
#    spaces ("Sporting Goods "), and two misspellings (Electronix, furnitu re).
# 5. Region and Quantity Sold have blank cells.
# 6. Quantity Sold has impossible values: a 9999 placeholder and some 0s.
# 7. Some rows are exact duplicates.

# ── 2. CLEAN ──────────────────────────────────────────────────
df.columns = df.columns.str.lower().str.replace(" ", "_")

print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()

df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)
print(df["product_category"].value_counts())

df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
print("Unreadable or missing dates:", df["order_date"].isna().sum())

df = df.dropna(subset=["order_date"])

df["unit_price"] = (
    df["unit_price"].astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

df["is_return"] = df["unit_price"] < 0

df["quantity_sold"] = pd.to_numeric(df["quantity_sold"], errors="coerce")
df = df[df["quantity_sold"] != 9999]
df = df[df["quantity_sold"] != 0]

df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median()).astype(int)
df["region"] = df["region"].fillna("Unknown")

print("Clean shape:", df.shape)
print(df.isnull().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
cat_rev = df.groupby("product_category")["revenue"].sum().sort_values()
total_net = cat_rev.sum()
print("\nQ1 - Net revenue by category:")
print(cat_rev.sort_values(ascending=False).round(2))
print(f"Top category: {cat_rev.idxmax()} = ${cat_rev.max():,.2f} "
      f"({cat_rev.max() / total_net * 100:.1f}% of total net revenue)")

colors = [LIGHT] * (len(cat_rev) - 1) + [DARK]
plt.figure(figsize=(9, 5))
plt.barh(cat_rev.index, cat_rev.values, color=colors)
plt.gca().xaxis.set_major_formatter(money)
plt.title("Net Revenue by Product Category")
plt.xlabel("Net Revenue ($)")
plt.ylabel("Product Category")
plt.tight_layout()
plt.savefig("charts/q1_category_revenue.png", dpi=150, bbox_inches="tight")
plt.close()

four_regions = df[df["region"] != "Unknown"]
cat_by_region = four_regions.pivot_table(
    index="product_category", columns="region", values="revenue", aggfunc="sum"
)
print("\nQ1 - Net revenue by category and region:")
print(cat_by_region.round(0))
print("\nTop category in each region:")
print(cat_by_region.idxmax())

plt.figure(figsize=(10, 6))
sns.heatmap(cat_by_region, annot=True, fmt=",.0f", cmap="Blues",
            cbar_kws={"label": "Net Revenue ($)"})
plt.title("Net Revenue by Product Category and Region ($)")
plt.xlabel("Region")
plt.ylabel("Product Category")
plt.tight_layout()
plt.savefig("charts/q1_category_by_region.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: Electronics had the highest net revenue at $823,584.22 (41.4% of
#  total net revenue), while Toys had the lowest at $48,773.52. Electronics
#  was the top-performing category in all four regions: East, North, South,
#  and West.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
region_stats = four_regions.groupby("region").agg(
    avg_order_revenue=("revenue", "mean"),
    total_quantity=("quantity_sold", "sum"),
    order_count=("revenue", "count"),
)
print("\nQ2 - Region comparison:")
print(region_stats.round(2))
top_value = region_stats["avg_order_revenue"].idxmax()
top_volume = region_stats["total_quantity"].idxmax()
print(f"Highest average order revenue: {top_value}")
print(f"Highest total quantity sold:   {top_volume}")
print("Same region?", top_value == top_volume)

by_value = region_stats["avg_order_revenue"].sort_values(ascending=False)
by_volume = region_stats["total_quantity"].sort_values(ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(by_value.index, by_value.values,
            color=[DARK if r == top_value else LIGHT for r in by_value.index])
axes[0].yaxis.set_major_formatter(money)
axes[0].set_title("Average Net Revenue per Order")
axes[0].set_xlabel("Region")
axes[0].set_ylabel("Average Net Revenue per Order ($)")
axes[1].bar(by_volume.index, by_volume.values,
            color=[DARK if r == top_volume else LIGHT for r in by_volume.index])
axes[1].set_title("Total Quantity Sold")
axes[1].set_xlabel("Region")
axes[1].set_ylabel("Units Sold")
fig.suptitle("Order Value vs. Sales Volume by Region")
plt.tight_layout()
plt.savefig("charts/q2_region_value_vs_volume.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: The West had the highest average order revenue at $459.67 per
#  order, 29.3% higher than the East's $355.39. However, the South had the
#  highest total quantity sold at 5,348 units, so the region with the highest
#  average order revenue was not the region with the highest sales volume.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
print("\nQ3 - Date range:", df["order_date"].min().date(), "to", df["order_date"].max().date())
monthly = df.groupby("month")["revenue"].sum().reindex(range(1, 13), fill_value=0)
avg_month = monthly.mean()
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
vs_avg = (monthly / avg_month - 1) * 100
print("\nQ3 - Monthly net revenue and % vs. average:")
print(pd.DataFrame({"net_revenue": monthly.round(2), "pct_vs_avg": vs_avg.round(1)}))
best, worst = monthly.idxmax(), monthly.idxmin()
print(f"Monthly average: ${avg_month:,.2f}")
print(f"Best month:  {month_names[best - 1]} ${monthly[best]:,.2f} ({vs_avg[best]:+.1f}% vs. average)")
print(f"Worst month: {month_names[worst - 1]} ${monthly[worst]:,.2f} ({vs_avg[worst]:+.1f}% vs. average)")

plt.figure(figsize=(10, 5))
plt.plot(monthly.index, monthly.values, marker="o", color=DARK, label="Monthly net revenue")
plt.axhline(avg_month, linestyle="--", color="gray", label="Monthly average")
plt.scatter([best], [monthly[best]], color="green", s=120, zorder=3, label="Best month")
plt.scatter([worst], [monthly[worst]], color="red", s=120, zorder=3, label="Worst month")
plt.xticks(range(1, 13), month_names)
plt.gca().yaxis.set_major_formatter(money)
plt.title("Monthly Net Revenue, 2025")
plt.xlabel("Month")
plt.ylabel("Net Revenue ($)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_monthly_revenue.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: December had the highest net revenue at $210,190.29 (26.9% above
#  the monthly average), while January had the lowest at $121,595.78 (26.6%
#  below). October (+14.4%), November (+24.9%), and December all performed
#  above average, and December's revenue was 72.9% higher than January's.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
