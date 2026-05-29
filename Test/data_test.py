import numpy as np
import pandas as pd
import torch

from data import (
    load_movielens,
    build_item_pool,
    generate_synthetic,
    RecommenderDataset
)

# -------------------------
# CONFIG
# -------------------------
DATA_PATH = "data/u.data"

# -------------------------
# LOAD REAL DATA
# -------------------------
print("Loading Real Data...")
df_real = load_movielens(DATA_PATH)
num_users = df_real["user_id"].nunique()

# -------------------------
# BUILD GLOBAL SPACE
# -------------------------
print("Building Global Item Space...")
item_map, movie_to_global, book_to_global, music_to_global, item_to_domain = build_item_pool(num_movies=0)
num_items = len(item_map)

# -------------------------
# GENERATE FULL DATA (REAL + SYNTH INSIDE)
# -------------------------
print("Generating Synthetic Universe...")
df = generate_synthetic(
    df_real,
    num_users,
    num_items,
    item_to_domain,
    movie_to_global,
    interactions_per_user=20
)

print("\n========== BASIC STRUCTURE ==========")
print(df.head())
print("\nColumns mapped:", df.columns.tolist())
print("Shape:", df.shape)
print("Is 'time_state' present?:", "time_state" in df.columns)

# -------------------------
# TIME BIAS VERIFICATION (NEW)
# -------------------------
print("\n========== TIME BIAS CHECK ==========")
print("Verifying if Domains respect the Time Matrix...")
# Map the item_ids in the dataframe back to their domains
df['domain'] = df['item_id'].map(item_to_domain)

# Create a cross-tabulation of Domain vs. Time State (as percentages)
bias_check = pd.crosstab(df['domain'], df['time_state'], normalize='index') * 100
print("\nPercentage of interactions per time state (Columns 0-4) for each Domain (Rows 0-4):")
print(bias_check.round(1))
print("\n(Domain 0 = Movies, 1 = Sports, 2 = Activities, 3 = Books, 4 = Music)")
print("(Time 0 = Morning, 1 = Noon, 2 = Afternoon, 3 = Evening, 4 = Midnight)")

# -------------------------
# BUILD DATASET
# -------------------------
print("\nBuilding PyTorch Dataset...")
dataset = RecommenderDataset(df, num_items)

# -------------------------
# CAUSALITY / LEAKAGE TEST (NEW)
# -------------------------
print("\n========== MULTI SAMPLE CHECK (CAUSALITY) ==========")
# We test a specific user to ensure their history is being sliced correctly
u_test = 0
history = dataset.user_history.get(u_test, [])
print(f"User {u_test} total history length: {len(history)}")
print(f"First 8 items in history: {list(history)[:8]}\n")

# Let's look at the first few interactions for User 0
for i in range(5):
    user, item, context, time, interaction = dataset[i]
    
    # We only care about User 0 for this test
    if user.item() != u_test:
        continue

    print(f"Sample Index {i} | Target Item to Predict: {item.item()}")
    print(f"-> Context (Past 5 items): {context.tolist()}")
    print(f"-> Time Vector (One-Hot):  {time.tolist()}\n")

print("========== FINAL SANITY ==========")
print("Total interactions:", len(df))
print("Unique items interacted:", df["item_id"].nunique())
print("\nALL SYSTEMS GO ✅")