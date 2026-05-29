import torch
import numpy as np
import pandas as pd

from model import NCFModel
from data import build_item_pool

# -------------------------
# REBUILD GLOBAL ITEM MAP
# -------------------------
# We need the exact same pool builder to get Sports, Books, Music, etc.
print("Loading Global Item Space...")
item_map, _, _, _, item_to_domain = build_item_pool()
print("Loading Interactions...")
df = pd.read_csv("data/final_interactions.csv")

num_users = df["user_id"].max() + 1
num_items = df["item_id"].max() + 1

# -------------------------
# LOAD DATA (To get user histories)
# -------------------------

# -------------------------
# BUILD USER HISTORY
# -------------------------
user_history = {}
for _, row in df.iterrows():
    u = int(row["user_id"])
    i = int(row["item_id"])
    if u not in user_history:
        user_history[u] = []
    user_history[u].append(i)

# -------------------------
# LOAD MODEL
# -------------------------
print("Loading Model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = NCFModel(num_users, num_items, embed_dim=64).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

# -------------------------
# RECOMMEND FUNCTION
# -------------------------
# def recommend(user_id, target_time_state, top_k=10):
#     history = user_history.get(user_id, [])

#     # 1. BUILD CONTEXT (Exact same logic as data.py)
#     if len(history) >= 5:
#         recent_items = history[-5:]
#     elif len(history) > 0:
#         recent_items = history + [history[0]] * (5 - len(history))
#     else:
#         recent_items = [0] * 5

#     # 2. BUILD TIME VECTOR (One-hot based on input)
#     time_vec = torch.zeros(5)
#     time_vec[target_time_state] = 1.0

#     # 3. PREPARE BATCH TENSORS
#     # We want to score every single item in the universe at the exact same time
#     user_tensor = torch.full((num_items,), user_id, dtype=torch.long).to(device)
#     item_tensor = torch.arange(num_items, dtype=torch.long).to(device)

#     # Expand the context and time to match the size of all items
#     context_tensor = torch.tensor(recent_items, dtype=torch.long).unsqueeze(0).repeat(num_items, 1).to(device)
#     time_tensor = time_vec.unsqueeze(0).repeat(num_items, 1).to(device)

#     # 4. FORWARD PASS
#     with torch.no_grad():
#         # Squeeze(-1) prevents weird shape bugs
#         scores = model(user_tensor, item_tensor, context_tensor, time_tensor).squeeze(-1).cpu().numpy()

#     # 5. REMOVE ALREADY SEEN ITEMS
#     seen = set(history)
#     scores[list(seen)] = -np.inf

#     # 6. GET TOP K INDICES
#     top_indices = np.argsort(scores)[-top_k:][::-1]
    
#     return top_indices

def recommend(user_id, target_time_state, top_k=10, max_per_domain=2):
    history = user_history.get(user_id, [])

    # 1. BUILD CONTEXT
    if len(history) >= 5:
        recent_items = history[-5:]
    elif len(history) > 0:
        recent_items = history + [history[0]] * (5 - len(history))
    else:
        recent_items = [0] * 5

    # 2. BUILD TIME VECTOR
    time_vec = torch.zeros(5)
    time_vec[target_time_state] = 1.0

    # 3. PREPARE BATCH TENSORS
    user_tensor = torch.full((num_items,), user_id, dtype=torch.long).to(device)
    item_tensor = torch.arange(num_items, dtype=torch.long).to(device)
    context_tensor = torch.tensor(recent_items, dtype=torch.long).unsqueeze(0).repeat(num_items, 1).to(device)
    time_tensor = time_vec.unsqueeze(0).repeat(num_items, 1).to(device)

    # 4. FORWARD PASS
    past_interacted_items = df[df['user_id'] == user_id]['item_id'].tolist()
    with torch.no_grad():
        logits = model(user_tensor, item_tensor, context_tensor, time_tensor).squeeze(-1)
        logits[past_interacted_items] = -float('inf')
        scores = logits.cpu().numpy()

    # 5. DIVERSITY FILTERING (NEW LOGIC)
    seen = set(history)
    
    # Sort ALL items from highest score to lowest
    sorted_indices = np.argsort(scores)[::-1]
    
    final_recs = []
    domain_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0} # Track how many of each domain we picked
    
    for item_idx in sorted_indices:
        if item_idx in seen:
            continue
            
        # Get the domain (Fallback to 0 if the ID is one of those 8 unclicked items)
        domain = item_to_domain.get(item_idx, 0)
        
        # If we haven't hit the cap for this domain, add it to the list!
        if domain_counts[domain] < max_per_domain:
            final_recs.append(item_idx)
            domain_counts[domain] += 1
            
        # Stop once we have exactly top_k items
        if len(final_recs) == top_k:
            break

    if len(final_recs) < top_k:
        for item_idx in sorted_indices:
            if item_idx in seen or item_idx in final_recs:
                continue
                
            final_recs.append(item_idx)
            
            if len(final_recs) == top_k:
                break
            
    return final_recs

# -------------------------
# INTERACTIVE LOOP
# -------------------------
if __name__ == "__main__":
    
    time_names = {0: "Morning", 1: "Noon", 2: "Afternoon", 3: "Evening", 4: "Midnight"}
    domain_names = {0: "Movie", 1: "Sport", 2: "Activity", 3: "Book", 4: "Music"}

    print("\n✅ System Ready. Let's test the Context-Aware Inference.")
    
    while True:
        try:
            u_input = input("\nEnter User ID (0 to 942) or -1 to exit: ")
            u = int(u_input)
            if u == -1: 
                break
            if u < 0 or u >= num_users:
                print("Invalid user ID. Must be between 0 and 942.")
                continue

            t_input = input("Enter Time State (0:Morning, 1:Noon, 2:Afternoon, 3:Evening, 4:Midnight): ")
            t = int(t_input)
            if t not in time_names:
                print("Invalid time state. Must be 0, 1, 2, 3, or 4.")
                continue

            print(f"\nGenerating recommendations for User {u} at {time_names[t]}...")
            recs = recommend(u, t, top_k=10)

            print("\n========== TOP 10 RECOMMENDATIONS ==========")
            for rank, r in enumerate(recs, 1):
                item_name = item_map.get(r, 'Unknown')
                domain_id = item_to_domain.get(r, 0) # Fallback to 0 if missing
                print(f"{rank}. [{domain_names[domain_id]}] {item_name}")
                
        except ValueError:
            print("Please enter valid integers.")