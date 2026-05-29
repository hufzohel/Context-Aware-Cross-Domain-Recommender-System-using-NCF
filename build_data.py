import pandas as pd

from data import (
    load_movielens,
    build_item_pool,
    generate_synthetic
)


# -------------------------
# CONFIG
# -------------------------
MOVIELENS_PATH = "data/u.data"
OUTPUT_PATH = "data/final_interactions.csv"


# -------------------------
# LOAD RAW DATA
# -------------------------
print("Loading MovieLens...")

df = load_movielens(MOVIELENS_PATH)

num_users = df["user_id"].max() + 1


# -------------------------
# BUILD ITEM POOL
# -------------------------
print("Building item pool...")

item_map, movie_to_global, book_to_global, music_to_global, item_to_domain = build_item_pool()

num_items = len(item_map)

print("Users:", num_users)
print("Items:", num_items)


# -------------------------
# GENERATE FULL DATASET
# -------------------------
print("Generating synthetic data...")

full_df = generate_synthetic(
    df,
    num_users,
    num_items,
    item_to_domain,
    movie_to_global,
    interactions_per_user=50
)


# -------------------------
# SAVE
# -------------------------
print("Saving dataset...")

full_df.to_csv(OUTPUT_PATH, index=False)

print("Saved to:", OUTPUT_PATH)
print("Final size:", len(full_df))

print("\nDONE ✅")