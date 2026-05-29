import torch
import numpy as np
import pandas as pd
import math

from model import NCFModel
from data import build_item_pool

# -------------------------
# CONFIG
# -------------------------
TOP_K = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# LOAD DATA & MODEL
# -------------------------
print("Loading data and setting up environment...")
item_map, _, _, _, item_to_domain = build_item_pool()

df = pd.read_csv("data/final_interactions.csv")
num_users = df["user_id"].max() + 1
num_items = df["item_id"].max() + 1

model = NCFModel(num_users, num_items, embed_dim=32).to(DEVICE)
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model.eval()

# -------------------------
# BUILD LEAVE-ONE-OUT TEST SET
# -------------------------
print("Building Leave-One-Out Test Set...")
user_history = {}
test_set = {}

for u, group in df.groupby("user_id"):
    items = group["item_id"].tolist()
    times = group["time_state"].tolist()
    
    if len(items) < 6:
        continue # Skip users with virtually no history
        
    # The last item is the test target
    test_item = items[-1]
    test_time = times[-1]
    
    # Everything before the last item is the training history (Context)
    history = items[:-1]
    
    user_history[u] = history
    test_set[u] = (test_item, test_time)

# -------------------------
# EVALUATION METRICS
# -------------------------
def get_ndcg(rank):
    return math.log(2) / math.log(rank + 2)

hits = 0
ndcg_score = 0
total_users = 0

print(f"Evaluating HR@{TOP_K} and NDCG@{TOP_K}...")

for user, (target_item, target_time) in test_set.items():
    history = user_history[user]
    
    # 1. BUILD CONTEXT
    recent_items = history[-5:] if len(history) >= 5 else history + [history[0]] * (5 - len(history))
    
    # 2. BUILD TIME
    time_vec = torch.zeros(5)
    time_vec[target_time] = 1.0
    
    # 3. TENSORS
    user_tensor = torch.full((num_items,), user, dtype=torch.long).to(DEVICE)
    item_tensor = torch.arange(num_items, dtype=torch.long).to(DEVICE)
    context_tensor = torch.tensor(recent_items, dtype=torch.long).unsqueeze(0).repeat(num_items, 1).to(DEVICE)
    time_tensor = time_vec.unsqueeze(0).repeat(num_items, 1).to(DEVICE)
    
    # 4. FORWARD PASS
    with torch.no_grad():
        scores = model(user_tensor, item_tensor, context_tensor, time_tensor).squeeze(-1).cpu().numpy()
        
    # Remove seen items (We don't want to recommend things they already consumed)
    seen = set(history)
    scores[list(seen)] = -np.inf
    
    # 5. GET TOP K
    top_indices = np.argsort(scores)[-TOP_K:][::-1]
    
    # 6. CALCULATE HR and NDCG
    if target_item in top_indices:
        hits += 1
        rank = np.where(top_indices == target_item)[0][0]
        ndcg_score += get_ndcg(rank)
        
    total_users += 1

# -------------------------
# RESULTS
# -------------------------
hr = (hits / total_users) * 100
ndcg = (ndcg_score / total_users) * 100

print("\n========== FINAL EVALUATION ==========")
print(f"Total Test Users: {total_users}")
print(f"Hit Ratio (HR@{TOP_K}): {hr:.2f}%")
print(f"NDCG@{TOP_K}: {ndcg:.2f}%")
print("======================================")

import datetime

# Change this string to match whatever you named your WandB run!
run_name = "15-64-0.0005-1e-5-false" 

log_filename = "Ablation_Results_Log.txt"
timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

with open(log_filename, "a", encoding="utf-8") as f:
    f.write(f"[{timestamp}] Run Name: {run_name}\n")
    f.write(f"  -> HR@{TOP_K}: {hr:.2f}%\n")
    f.write(f"  -> NDCG@{TOP_K}: {ndcg:.2f}%\n")
    f.write("-" * 50 + "\n")

print(f"\n✅ Automatically appended HR and NDCG to {log_filename}")