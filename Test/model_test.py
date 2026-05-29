import torch
from torch.utils.data import DataLoader

from data import (
    load_movielens,
    build_item_pool,
    generate_synthetic,
    RecommenderDataset
)

from model import NCFModel


# -------------------------
# LOAD DATA
# -------------------------
print("Loading data...")

df = load_movielens("data/u.data")

item_map, movie_to_global, book_to_global, music_to_global, item_to_domain = build_item_pool(
    num_movies=1682
)

num_users = df["user_id"].nunique()
num_items = len(item_map)

print("Users:", num_users)
print("Items:", num_items)


# -------------------------
# GENERATE DATA
# -------------------------
print("\nGenerating synthetic data...")

full_df = generate_synthetic(
    df,
    num_users,
    num_items,
    item_to_domain,
    movie_to_global,
    interactions_per_user=20
)

print("Final dataset size:", len(full_df))


# -------------------------
# DATASET + DATALOADER
# -------------------------
dataset = RecommenderDataset(full_df, num_items)

loader = DataLoader(dataset, batch_size=32, shuffle=True)


# -------------------------
# MODEL
# -------------------------
print("\nInitializing model...")

model = NCFModel(num_users, num_items, embed_dim=32)


# -------------------------
# TEST FORWARD PASS
# -------------------------
print("\nTesting forward pass...")

batch = next(iter(loader))

user, item, context, time, interaction = batch

print("User shape:", user.shape)
print("Item shape:", item.shape)
print("Context shape:", context.shape)
print("Time shape:", time.shape)

output = model(user, item, context, time)

print("Output shape:", output.shape)
print("Output sample:", output[:5])


# -------------------------
# SANITY CHECKS
# -------------------------
print("\nSanity checks:")

assert output.shape[0] == user.shape[0], "Batch mismatch"
assert not torch.isnan(output).any(), "NaN detected in output"

print("All checks passed ✅")