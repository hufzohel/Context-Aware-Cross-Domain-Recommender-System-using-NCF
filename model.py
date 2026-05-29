# import torch
# import torch.nn as nn


# class NCFModel(nn.Module):
#     def __init__(self, num_users, num_items, embed_dim=32):
#         super().__init__()

#         self.user_emb = nn.Embedding(num_users, embed_dim)
#         self.item_emb = nn.Embedding(num_items, embed_dim)

#         self.context_fc = nn.Linear(num_items, embed_dim)
#         self.time_fc = nn.Linear(5, embed_dim)  # morning/afternoon/night

#         self.mlp = nn.Sequential(
#             nn.Linear(embed_dim * 4, 128),
#             nn.ReLU(),
#             nn.Linear(128, 64),
#             nn.ReLU(),
#             nn.Linear(64, 1)   # NO SIGMOID
#         )

#     def forward(self, user, item, context, time):

#         u = self.user_emb(user)
#         v = self.item_emb(item)
#         c = self.context_fc(context)
#         t = self.time_fc(time)

#         x = torch.cat([u, v, c, t], dim=-1)

#         out = self.mlp(x)

#         return out.squeeze()  # logits

# import torch
# import torch.nn as nn


# class NCFModel(nn.Module):
#     def __init__(self, num_users, num_items, embed_dim=32):
#         super().__init__()

#         self.num_items = num_items

#         # -------------------------
#         # ITEM EMBEDDING
#         # -------------------------
#         self.item_emb = nn.Embedding(num_items, embed_dim)

#         # -------------------------
#         # USER = HISTORY ENCODER (IMPORTANT)
#         # -------------------------
#         self.user_fc = nn.Linear(num_items, embed_dim)

#         # -------------------------
#         # CONTEXT + TIME
#         # -------------------------
#         self.context_fc = nn.Linear(num_items, embed_dim)
#         self.time_fc = nn.Linear(5, embed_dim)

#         # -------------------------
#         # MLP
#         # -------------------------
#         self.mlp = nn.Sequential(
#             nn.Linear(embed_dim * 4, 128),
#             nn.ReLU(),
#             nn.Linear(128, 64),
#             nn.ReLU(),
#             nn.Linear(64, 1)
#         )

#     def forward(self, user_vec, item, context, time):
#         """
#         user_vec: (batch, num_items)
#         item: (batch,)
#         context: (batch, num_items)
#         time: (batch, 5)
#         """

#         # USER (from history)
#         u = self.user_fc(user_vec)

#         # ITEM
#         v = self.item_emb(item)

#         # CONTEXT
#         c = self.context_fc(context)

#         # TIME
#         t = self.time_fc(time)

#         x = torch.cat([u, v, c, t], dim=-1)

#         return self.mlp(x).squeeze()

import torch
import torch.nn as nn


class NCFModel(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=64):
        super().__init__()

        # core embeddings
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.item_emb = nn.Embedding(num_items, embed_dim)

        # context from last K items (already embedded → no Linear(num_items))
        self.context_fc = nn.Linear(embed_dim, embed_dim)

        # time embedding (FIXED: simple projection from small vector)
        self.time_fc = nn.Linear(5, embed_dim)

        # final MLP
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user, item, context, time):

        u = self.user_emb(user)
        v = self.item_emb(item)

        # context is already embed-sized → just project
        c_emb = self.item_emb(context) 
        c_mean = c_emb.mean(dim=1)  # (batch, embed_dim)
        c = self.context_fc(c_mean)
        # context_fc = Linear(embed_dim → embed_dim)

        # ensure time is float tensor shaped correctly
        t = self.time_fc(time)

        x = torch.cat([u, v, c, t], dim=-1)

        return self.mlp(x).squeeze(-1)