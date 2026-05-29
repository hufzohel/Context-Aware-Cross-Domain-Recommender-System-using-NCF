# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader
# import random

# from data import load_movielens, RecommenderDataset
# from model import NCFModel


# # -------------------------
# # LOAD DATA
# # -------------------------
# print("Loading data...")
# df = load_movielens("data/u.data")

# num_users = df["user_id"].max() + 1
# num_items = df["item_id"].max() + 1

# print(f"Users: {num_users}")
# print(f"Items: {num_items}")
# print(f"Interactions: {len(df)}")


# def sample_negative(user, user_history, num_items):
#     while True:
#         neg = random.randint(0, num_items - 1)
#         if neg not in user_history[user]:
#             return neg
# # -------------------------
# # DATASET
# # -------------------------
# dataset = RecommenderDataset(df, num_items)
# loader = DataLoader(dataset, batch_size=256, shuffle=True)


# # -------------------------
# # MODEL
# # -------------------------
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model = NCFModel(num_users, num_items).to(device)


# # -------------------------
# # LOSS (IMPORTANT FIX)
# # -------------------------
# criterion = nn.BCEWithLogitsLoss()


# optimizer = optim.Adam(model.parameters(), lr=1e-3)


# # -------------------------
# # TRAIN
# # -------------------------
# print("\nTraining...")

# epochs = 10

# for epoch in range(epochs):
#     model.train()
#     total_loss = 0

#     for user, item, context, time, rating in loader:

#         user = user.to(device)
#         item = item.to(device)
#         context = context.to(device)
#         time = time.to(device)

#         batch_size = user.shape[0]

#         # -------------------------
#         # POSITIVE PASS
#         # -------------------------
#         pos_logits = model(user, item, context, time)

#         # -------------------------
#         # NEGATIVE SAMPLING
#         # -------------------------
#         neg_items = []

#         for u in user.cpu().tolist():
#             neg_items.append(sample_negative(u, dataset.user_history, num_items))

#         neg_items = torch.tensor(neg_items, dtype=torch.long).to(device)

#         neg_logits = model(user, neg_items, context, time)

#         # -------------------------
#         # LOSS (BPR-style via BCE)
#         # -------------------------
#         pos_labels = torch.ones_like(pos_logits)
#         neg_labels = torch.zeros_like(neg_logits)

#         loss = criterion(pos_logits, pos_labels) + criterion(neg_logits, neg_labels)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#     print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f}")

# print("Training complete ✅")




import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import random
import pandas as pd
from data import RecommenderDataset
from model import NCFModel
import wandb

# Change the name="" for each of the 3 runs!
wandb.init(
    project="ctx-crd-ncf-recommender",
    name="9-epoch15-embed32-lr0.0005-wd1e-5-yescontext", 
    config={"epochs": 15, "embed_dim": 32, "learning_rate": 0.0005, "weight_decay": 1e-5, "use_context": False}
)


# -------------------------
# LOAD DATA
# -------------------------
print("Loading data...")
# df = load_movielens("data/u.data")
df = pd.read_csv("data/final_interactions.csv")

num_users = df["user_id"].max() + 1
num_items = df["item_id"].max() + 1

print(f"Users: {num_users}")
print(f"Items: {num_items}")
print(f"Interactions: {len(df)}")


# -------------------------
# DATASET
# -------------------------
dataset = RecommenderDataset(df, num_items)


# -------------------------
# SPLIT DATA
# -------------------------
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_ds, val_ds, test_ds = random_split(
    dataset,
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)


# -------------------------
# MODEL
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = NCFModel(num_users, num_items, embed_dim = wandb.config.embed_dim).to(device)


# -------------------------
# LOSS
# -------------------------
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=wandb.config.learning_rate, weight_decay=wandb.config.weight_decay)


# -------------------------
# NEGATIVE SAMPLER
# -------------------------
def sample_negative(user, user_history, num_items):
    while True:
        neg = random.randint(0, num_items - 1)
        if neg not in user_history[user]:
            return neg


# -------------------------
# TRAIN LOOP
# -------------------------
def run_epoch(loader, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0

    with torch.set_grad_enabled(train):

        for user, item, context, time, rating in loader:

            user = user.to(device)
            item = item.to(device)
            context = context.to(device)
            time = time.to(device)

            if not wandb.config.get("use_context", True):
                context = torch.zeros_like(context).to(device)
                time = torch.zeros_like(time).to(device)
            # -------------------------
            # POSITIVE
            # -------------------------
            pos_logits = model(user, item, context, time)

            # -------------------------
            # NEGATIVE
            # -------------------------
            neg_items = torch.tensor(
                [sample_negative(u.item(), dataset.user_history, num_items) for u in user],
                dtype=torch.long
            ).to(device)

            neg_logits = model(user, neg_items, context, time)

            # -------------------------
            # LOSS
            # -------------------------
            pos_labels = torch.ones_like(pos_logits)
            neg_labels = torch.zeros_like(neg_logits)

            loss = criterion(pos_logits, pos_labels) + criterion(neg_logits, neg_labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

    return total_loss / len(loader)


# -------------------------
# TRAINING
# -------------------------
print("\nTraining...")

epochs = wandb.config.epochs
best_val_loss = float("inf")
best_model_path = "best_model.pth"

for epoch in range(epochs):

    train_loss = run_epoch(train_loader, train=True)
    val_loss = run_epoch(val_loader, train=False)

    print(f"Epoch {epoch+1}/{epochs}")
    print(f"  Train Loss: {train_loss:.4f}")
    print(f"  Val Loss:   {val_loss:.4f}")

    wandb.log({
            "epoch": epoch + 1,
            "Train Loss": train_loss,
            "Validation Loss": val_loss
        })
    # -------------------------
    # SAVE BEST MODEL
    # -------------------------
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)
        print("Best model saved")

print("\nTesting best model...")

model.load_state_dict(torch.load(best_model_path))
model.eval()

test_loss = run_epoch(test_loader, train=False)

print(f"Test Loss: {test_loss:.4f}")
print("Training done")

wandb.save(best_model_path)
wandb.finish()