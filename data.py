import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

np.random.seed(42)
GENRE_TO_DOMAIN = np.random.rand(19, 5)

# -------------------------
# Load MovieLens
# -------------------------
def load_movielens(path):
    df = pd.read_csv(
        path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"]
    )
    df["user_id"] -= 1
    df["item_id"] -= 1
    return df

def load_movies_uitem(path):
    df = pd.read_csv(
        path,
        sep="|",
        encoding="latin-1",
        header=None
    )

    df = df[[0, 1]]
    df.columns = ["item_id", "title"]

    return df["title"].dropna().tolist()

def load_movie_genres(path):
    df = pd.read_csv(
        path,
        sep="|",
        encoding="latin-1",
        header=None
    )

    genre_cols = list(range(5, 24))  # MovieLens genre flags

    movie_genres = {}

    for _, row in df.iterrows():
        movie_id = int(row[0])
        genres = row[genre_cols].values.astype(int)  # multi-hot
        movie_genres[movie_id] = genres

    return movie_genres

# -------------------------
# Build item pools
# -------------------------
def build_item_pool():
    # Load Movies (MovieLens)
    movies = load_movies_uitem("data/u.item")

    # Load Books (Goodreads)
    books_df = pd.read_csv(
        "data/books.csv",
        engine="python",
        on_bad_lines="skip"
    )
    books = books_df["title"].dropna().tolist()


    # Load Music (Spotify)
    music_df = pd.read_csv(
        "data/spotify.csv",
        engine="python",
        on_bad_lines="skip"
    )
    music = music_df["track_name"].dropna().tolist()

    # Manual domains
    sports = [
        "Football", "Basketball", "Tennis",
        "Swimming", "Running", "Cycling",
        "Fishing", "Gym"
    ]

    activities = [
        "Cooking", "Baking", "Gardening",
        "Painting", "Photography",
        "Reading", "Yoga"
    ]

    # -------------------------
    # Build unified item map
    # -------------------------
    item_map = {}
    movie_to_global = {}
    book_to_global = {}
    music_to_global = {}
    item_to_domain = {}

    idx = 0

    # Movies
    for movie_id, title in enumerate(movies):
        item_map[idx] = title
        item_to_domain[idx] = 0
        movie_to_global[movie_id] = idx
        idx += 1

    # Sports
    for s in sports:
        item_map[idx] = s
        item_to_domain[idx] = 1
        idx += 1

    # Activities
    for a in activities:
        item_map[idx] = a
        item_to_domain[idx] = 2
        idx += 1

    # Books
    for book_id, title in enumerate(books):
        item_map[idx] = title
        item_to_domain[idx] = 3
        book_to_global[book_id] = idx
        idx += 1

    # Music
    for track_id, name in enumerate(music):
        item_map[idx] = name
        item_to_domain[idx] = 4
        music_to_global[track_id] = idx
        idx += 1

    return item_map, movie_to_global, book_to_global, music_to_global, item_to_domain

# -------------------------
# Build user preference θ_u
# -------------------------

#Using genre as proxy for user preference for better initial bias 
def build_user_genre_profile(df, movie_genres, num_users):
    num_genres = len(next(iter(movie_genres.values())))
    user_genre = np.zeros((num_users, num_genres))

    for _, row in df.iterrows():
        u = row["user_id"]
        m = row["item_id"]

        if m in movie_genres:
            user_genre[u] += movie_genres[m]

    return user_genre

def genre_to_domain_weights(user_genre_vector):
    alpha = user_genre_vector @ GENRE_TO_DOMAIN
    return alpha + 1.0

DOMAIN_TO_TIME_BIAS = np.array([
    [0.05, 0.10, 0.15, 0.50, 0.20], # Movies -> Heavy Evening (50%) & Midnight (20%)
    [0.40, 0.10, 0.30, 0.15, 0.05], # Sports -> Heavy Morning (40%) & Afternoon (30%)
    [0.20, 0.30, 0.30, 0.15, 0.05], # Activities -> Noon/Afternoon biased
    [0.30, 0.05, 0.15, 0.30, 0.20], # Books -> Morning/Evening split
    [0.20, 0.20, 0.20, 0.20, 0.20], # Music -> Completely uniform (can happen anytime)
])

# def build_user_preferences(df, num_users, num_items, movie_to_global):

#     user_pref = np.zeros((num_users, num_items))

#     for _, row in df.iterrows():
#         global_item = movie_to_global[row["item_id"]]
#         user_pref[row["user_id"], global_item] = 1

#     # normalize
#     # user_pref = user_pref / (user_pref.sum(axis=1, keepdims=True) + 1e-8)

#     return user_pref

# def build_user_domain_counts(user_pref, item_to_domain, num_users, num_domains=5):

#     domain_counts = np.zeros((num_users, num_domains))

#     for u in range(num_users):
#         for item in range(user_pref.shape[1]):
#             if user_pref[u, item] > 0:
#                 d = item_to_domain[item]
#                 domain_counts[u, d] += 1

#     return domain_counts

# -------------------------
# Dirichlet domain bias
# -------------------------
# def sample_domain_bias(user_domain_counts, user_id, epsilon=1.0):

#     alpha_u = user_domain_counts[user_id] + epsilon

#     return np.random.dirichlet(alpha_u)

def sample_domain_bias_from_genre(user_genre, user_id):
    alpha_u = genre_to_domain_weights(user_genre[user_id])
    return np.random.dirichlet(alpha_u)

# -------------------------
# Generate synthetic interactions
# -------------------------
def generate_synthetic(df, num_users, num_items,
                       item_to_domain,
                       movie_to_global,
                       interactions_per_user):

    data = []

    # -------------------------
    # 0. ADD REAL DATA (FIX)
    # -------------------------
    for _, row in df.iterrows():
        user = int(row["user_id"])
        movie_id = int(row["item_id"])

        global_item = movie_to_global[movie_id]
        t_state = np.random.choice(5, p=DOMAIN_TO_TIME_BIAS[0])
        # binary interaction (ignore rating scale)
        data.append([user, global_item, t_state, 1])

    # -------------------------
    # 1. build user_pref (from REAL only)
    # -------------------------
    # user_pref = build_user_preferences(df, num_users, num_items, movie_to_global)
    user_genre = build_user_genre_profile(df, load_movie_genres("data/u.item"), num_users)

    # -------------------------
    # 2. build domain counts
    # -------------------------
    # user_domain_counts = build_user_domain_counts(
    #     user_pref, item_to_domain, num_users
    # )
    # -------------------------
    # 3. build domain → items
    # -------------------------
    domain_to_items = {i: [] for i in range(5)}

    for item_id, domain_id in item_to_domain.items():
        domain_to_items[domain_id].append(item_id)

    # -------------------------
    # 4. GENERATE SYNTHETIC
    # -------------------------
    for user in range(num_users):

        # domain_prob = sample_domain_bias(user_domain_counts, user)
        domain_prob = sample_domain_bias_from_genre(user_genre, user)

        for _ in range(interactions_per_user):

            domain = np.random.choice(5, p=domain_prob)

            items = domain_to_items[domain]

            if len(items) == 0:
                continue

            item = np.random.choice(items)
            t_state = np.random.choice(5, p=DOMAIN_TO_TIME_BIAS[domain])
            data.append([user, item, t_state, 1])
            # skip if already real interaction
            # if user_genre[user, item] == 1:
            #     continue
            # freq = np.random.poisson(2.0)
            # if freq > 0:
            #     data.append([user, item, freq])
            # if np.random.rand() < 0.2:  # add some negative samples
            #     # neg_item = np.random.choice(num_items)
            #     data.append([user, item, 0])

    # -------------------------
    # FINAL DF
    # -------------------------
    synth_df = pd.DataFrame(
        data,
        columns=["user_id", "item_id", "time_state", "rating"]
    )

    return synth_df

# -------------------------
# Final Dataset
# -------------------------
class RecommenderDataset(Dataset):
    def __init__(self, df, num_items):
        self.df = df
        self.num_items = num_items

        # build ordered user history
        self.user_history = {}

        for _, row in df.iterrows():
            u = int(row["user_id"])
            i = int(row["item_id"])

            if u not in self.user_history:
                self.user_history[u] = []

            self.user_history[u].append(i)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        user = int(row["user_id"])
        item = int(row["item_id"])
        rating = float(row["rating"])

        # -------------------------
        # LAST 5 INTERACTIONS
        # -------------------------
        history = self.user_history[user]

        try:
            current_pos = history.index(item)
        except ValueError:
            current_pos = len(history)

        # 2. Isolate ONLY the history that happened BEFORE this item
        past_history = history[:current_pos]

        # 3. Grab the last 5 items from that safely isolated past
        if len(past_history) >= 5:
            recent_items = past_history[-5:]
        elif len(past_history) > 0:
            # Pad with the first item if history is short
            recent_items = past_history + [past_history[0]] * (5 - len(past_history))
        else:
            # If this is their very first interaction ever, context is blank (0s)
            recent_items = [0] * 5

        context = torch.tensor(recent_items, dtype=torch.long)  

        # -------------------------
        # TIME CONTEXT (5-dim)
        # -------------------------
        t_state = int(row["time_state"]) 
        
        time = torch.zeros(5)
        time[t_state] = 1.0

        # -------------------------
        # FINAL CONTEXT
        # -------------------------
        # context = torch.cat([recent_vec, time])
        time = time  # keep separate

        return (
            torch.tensor(user, dtype=torch.long),
            torch.tensor(item, dtype=torch.long),
            context,
            time,
            torch.tensor(rating, dtype=torch.float32)
        )