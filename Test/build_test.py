import pandas as pd

# -------------------------
# LOAD BUILT DATA
# -------------------------
print("Loading built dataset...")

df = pd.read_csv("data/final_interactions.csv")

# -------------------------
# BASIC CHECKS
# -------------------------
print("\n========== BASIC ==========")
print(df.head())
print(df.tail())
print("Shape:", df.shape)

# -------------------------
# RANGE CHECK
# -------------------------
print("\n========== RANGE ==========")
print("Min user_id:", df["user_id"].min())
print("Max user_id:", df["user_id"].max())

print("Min item_id:", df["item_id"].min())
print("Max item_id:", df["item_id"].max())

# -------------------------
# NaN CHECK
# -------------------------
print("\n========== NaN CHECK ==========")
print(df.isna().sum())

# -------------------------
# DUPLICATE CHECK
# -------------------------
print("\n========== DUPLICATES ==========")
duplicates = df.duplicated().sum()
print("Duplicate rows:", duplicates)

# -------------------------
# DOMAIN DISTRIBUTION (ROUGH)
# -------------------------
print("\n========== ITEM DISTRIBUTION ==========")
print("Unique users:", df["user_id"].nunique())
print("Unique items interacted:", df["item_id"].nunique())

# -------------------------
# INTERACTION VALUES
# -------------------------
print("\n========== INTERACTION ==========")
print(df["rating"].describe())

print("\nDONE ✅")