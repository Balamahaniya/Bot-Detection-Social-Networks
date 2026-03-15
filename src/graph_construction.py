"""
Heterogeneous Graph Construction Module for TwiBot-22 Pipeline.

Builds a PyTorch Geometric HeteroData graph with:
    Node types: user, tweet
    Edge types: follows, retweets, mentions, posts
    
Train / validation / test masks are assigned to user nodes.
"""

import os
import re
import numpy as np
import torch
from torch_geometric.data import HeteroData


# ──────────────────────────────────────────────────────────────────────
# 1. Build Node-ID Mappings
# ──────────────────────────────────────────────────────────────────────

def build_user_id_map(train_users, val_users, test_users) -> dict:
    """
    Create a unified mapping from user ID string → contiguous integer index.
    
    All users across splits are assigned indices in order:
        train[0..N_train-1], val[N_train..N_train+N_val-1], test[...]
    """
    id_to_idx = {}
    for user in train_users + val_users + test_users:
        uid = str(user['ID']).strip()
        if uid not in id_to_idx:
            id_to_idx[uid] = len(id_to_idx)
    
    print(f"  User ID map: {len(id_to_idx)} unique users")
    return id_to_idx


# ──────────────────────────────────────────────────────────────────────
# 2. Edge Construction
# ──────────────────────────────────────────────────────────────────────

def build_follow_edges(all_users: list, id_to_idx: dict) -> torch.Tensor:
    """
    Build (user, follows, user) edges from neighbor 'following' lists.
    
    Edge: user_A --follows--> user_B means A follows B.
    """
    src, dst = [], []
    for user in all_users:
        uid = str(user['ID']).strip()
        if uid not in id_to_idx:
            continue
        src_idx = id_to_idx[uid]
        
        neighbor = user.get('neighbor') or {}
        following = neighbor.get('following', []) or []
        
        for target_id in following:
            target_id = str(target_id).strip()
            if target_id in id_to_idx and target_id != uid:
                src.append(src_idx)
                dst.append(id_to_idx[target_id])
    
    if not src:
        # Return empty edge index with correct shape
        return torch.zeros((2, 0), dtype=torch.long)
    
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    print(f"  Follow edges: {edge_index.shape[1]}")
    return edge_index


def build_follower_edges(all_users: list, id_to_idx: dict) -> torch.Tensor:
    """
    Build reverse follow edges from 'follower' lists.
    These are treated as additional follow edges (B follows A).
    """
    src, dst = [], []
    for user in all_users:
        uid = str(user['ID']).strip()
        if uid not in id_to_idx:
            continue
        
        neighbor = user.get('neighbor') or {}
        followers = neighbor.get('follower', []) or []
        
        for follower_id in followers:
            follower_id = str(follower_id).strip()
            if follower_id in id_to_idx and follower_id != uid:
                # follower_id follows this user
                src.append(id_to_idx[follower_id])
                dst.append(id_to_idx[uid])
    
    if not src:
        return torch.zeros((2, 0), dtype=torch.long)
    
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    print(f"  Follower (reverse follow) edges: {edge_index.shape[1]}")
    return edge_index


def build_mention_edges(all_users: list, id_to_idx: dict) -> torch.Tensor:
    """
    Extract (user, mentions, user) edges from tweet text @-mention patterns.
    """
    src, dst = [], []
    all_ids = set(id_to_idx.keys())
    
    for user in all_users:
        uid = str(user['ID']).strip()
        if uid not in id_to_idx:
            continue
        src_idx = id_to_idx[uid]
        
        tweets = user.get('tweet', []) or []
        mentioned = set()
        for tweet in tweets:
            if not tweet:
                continue
            # Find @mentions
            mentions = re.findall(r'@(\w+)', str(tweet))
            for m in mentions:
                if m in all_ids and m != uid:
                    mentioned.add(m)
        
        for target_id in mentioned:
            src.append(src_idx)
            dst.append(id_to_idx[target_id])
    
    if not src:
        return torch.zeros((2, 0), dtype=torch.long)
    
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    print(f"  Mention edges: {edge_index.shape[1]}")
    return edge_index


def build_retweet_edges(all_users: list, id_to_idx: dict) -> torch.Tensor:
    """
    Extract (user, retweets, user) edges from tweets starting with 'RT @'.
    """
    src, dst = [], []
    all_ids = set(id_to_idx.keys())
    
    for user in all_users:
        uid = str(user['ID']).strip()
        if uid not in id_to_idx:
            continue
        src_idx = id_to_idx[uid]
        
        tweets = user.get('tweet', []) or []
        retweeted = set()
        for tweet in tweets:
            if not tweet:
                continue
            t = str(tweet).strip()
            if t.startswith('RT @'):
                match = re.match(r'RT @(\w+)', t)
                if match:
                    rt_user = match.group(1)
                    if rt_user in all_ids and rt_user != uid:
                        retweeted.add(rt_user)
        
        for target_id in retweeted:
            src.append(src_idx)
            dst.append(id_to_idx[target_id])
    
    if not src:
        return torch.zeros((2, 0), dtype=torch.long)
    
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    print(f"  Retweet edges: {edge_index.shape[1]}")
    return edge_index


def build_post_edges(all_users: list, id_to_idx: dict) -> tuple:
    """
    Build (user, posts, tweet) edges and collect tweet embeddings.
    
    Each user's tweets are represented as separate tweet nodes.
    Returns edge_index and the starting tweet index for mapping.
    """
    src, dst = [], []
    tweet_idx = 0
    
    for user in all_users:
        uid = str(user['ID']).strip()
        if uid not in id_to_idx:
            continue
        src_idx = id_to_idx[uid]
        
        tweets = user.get('tweet', []) or []
        num_tweets = min(len(tweets), 5)  # Cap at 5 tweets per user for memory
        
        for i in range(num_tweets):
            if tweets[i]:
                src.append(src_idx)
                dst.append(tweet_idx)
                tweet_idx += 1
    
    if not src:
        return torch.zeros((2, 0), dtype=torch.long), 0
    
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    print(f"  Post edges: {edge_index.shape[1]} ({tweet_idx} tweet nodes)")
    return edge_index, tweet_idx


# ──────────────────────────────────────────────────────────────────────
# 3. Tweet Node Feature Generation
# ──────────────────────────────────────────────────────────────────────

def generate_tweet_node_features(all_users: list,
                                  user_embeddings: np.ndarray,
                                  id_to_idx: dict,
                                  max_tweets_per_user: int = 5) -> torch.Tensor:
    """
    Generate tweet node features by reusing the per-user tweet embeddings.
    
    Each tweet node inherits its parent user's aggregated tweet embedding.
    This avoids re-encoding 200K+ individual tweets which would take hours
    on CPU. The user embeddings already capture the semantic content.
    """
    all_tweet_features = []
    
    for i, user in enumerate(all_users):
        uid = str(user['ID']).strip()
        if uid not in id_to_idx:
            continue
        
        user_idx = id_to_idx[uid]
        user_emb = user_embeddings[user_idx]  # 384-dim
        
        tweets = user.get('tweet', []) or []
        num_tweets = min(len(tweets), max_tweets_per_user)
        
        for j in range(num_tweets):
            if tweets[j]:
                all_tweet_features.append(user_emb)
    
    if not all_tweet_features:
        return torch.zeros((0, 384), dtype=torch.float)
    
    print(f"  Generated features for {len(all_tweet_features)} tweet nodes (reusing user embeddings)")
    return torch.tensor(np.array(all_tweet_features), dtype=torch.float)


# ──────────────────────────────────────────────────────────────────────
# 4. Master Graph Construction
# ──────────────────────────────────────────────────────────────────────

def build_heterogeneous_graph(processed_data: dict, device: str = 'cpu') -> HeteroData:
    """
    Construct a PyTorch Geometric HeteroData graph from processed data.
    
    Node types:
        - user: profile features + tweet embeddings (390-dim)
        - tweet: sentence embeddings (384-dim)
    
    Edge types:
        - (user, follows, user)
        - (user, retweets, user)
        - (user, mentions, user)
        - (user, posts, tweet)
    
    Masks:
        - data['user'].train_mask
        - data['user'].val_mask
        - data['user'].test_mask

    Args:
        processed_data: Output from data_processing.process_dataset()
        device: Torch device string

    Returns:
        HeteroData graph object
    """
    print("\n" + "="*70)
    print("STAGE 1.5: HETEROGENEOUS GRAPH CONSTRUCTION")
    print("="*70)
    
    train_users = processed_data['train_users']
    val_users = processed_data['val_users']
    test_users = processed_data['test_users']
    all_users = train_users + val_users + test_users
    
    n_train = len(train_users)
    n_val = len(val_users)
    n_test = len(test_users)
    n_total = n_train + n_val + n_test
    
    # Step 1: Build user ID mapping
    print("\n[1/5] Building user ID mapping...")
    id_to_idx = build_user_id_map(train_users, val_users, test_users)
    
    # Step 2: Construct user node features
    print("\n[2/5] Constructing user node features...")
    train_feats = processed_data['train_feats']
    val_feats = processed_data['val_feats']
    test_feats = processed_data['test_feats']
    
    train_embeds = processed_data['train_embeds']
    val_embeds = processed_data['val_embeds']
    test_embeds = processed_data['test_embeds']
    
    # Concatenate profile features + tweet embeddings → 390-dim
    user_features = np.concatenate([
        np.vstack([train_feats, val_feats, test_feats]),
        np.vstack([train_embeds, val_embeds, test_embeds])
    ], axis=1)
    
    user_x = torch.tensor(user_features, dtype=torch.float)
    print(f"  User features shape: {user_x.shape}")
    
    # Step 3: Build labels
    all_labels = []
    for user in all_users:
        all_labels.append(int(str(user.get('label', 0)).strip()))
    user_y = torch.tensor(all_labels, dtype=torch.long)
    
    # Step 4: Build all edge types
    print("\n[3/5] Building edges...")
    follows_ei = build_follow_edges(all_users, id_to_idx)
    follower_ei = build_follower_edges(all_users, id_to_idx)
    mention_ei = build_mention_edges(all_users, id_to_idx)
    retweet_ei = build_retweet_edges(all_users, id_to_idx)
    post_ei, num_tweet_nodes = build_post_edges(all_users, id_to_idx)
    
    # Merge follow + follower edges into a single follows relation
    if follows_ei.shape[1] > 0 or follower_ei.shape[1] > 0:
        all_follow_edges = torch.cat([follows_ei, follower_ei], dim=1)
    else:
        all_follow_edges = torch.zeros((2, 0), dtype=torch.long)
    print(f"  Total follow edges (merged): {all_follow_edges.shape[1]}")
    
    # Step 5: Build tweet node features (reuse user embeddings for speed)
    print("\n[4/5] Generating tweet node features...")
    # Combine all user embeddings for lookup
    all_user_embeddings = np.vstack([train_embeds, val_embeds, test_embeds])
    tweet_x = generate_tweet_node_features(all_users, all_user_embeddings, id_to_idx)
    if tweet_x.shape[0] == 0:
        tweet_x = torch.zeros((max(1, num_tweet_nodes), 384), dtype=torch.float)
    
    # Ensure tweet node count matches edges
    if num_tweet_nodes > tweet_x.shape[0]:
        padding = torch.zeros((num_tweet_nodes - tweet_x.shape[0], 384), dtype=torch.float)
        tweet_x = torch.cat([tweet_x, padding], dim=0)
    elif num_tweet_nodes < tweet_x.shape[0]:
        tweet_x = tweet_x[:num_tweet_nodes]
    
    # Step 6: Assemble HeteroData
    print("\n[5/5] Assembling HeteroData graph...")
    data = HeteroData()
    
    # User nodes
    data['user'].x = user_x
    data['user'].y = user_y
    data['user'].num_nodes = n_total
    
    # Tweet nodes
    data['tweet'].x = tweet_x
    data['tweet'].num_nodes = num_tweet_nodes if num_tweet_nodes > 0 else 1
    
    # Edge types — only add non-empty edges
    if all_follow_edges.shape[1] > 0:
        data['user', 'follows', 'user'].edge_index = all_follow_edges
    else:
        data['user', 'follows', 'user'].edge_index = torch.zeros((2, 0), dtype=torch.long)
    
    if mention_ei.shape[1] > 0:
        data['user', 'mentions', 'user'].edge_index = mention_ei
    else:
        data['user', 'mentions', 'user'].edge_index = torch.zeros((2, 0), dtype=torch.long)
    
    if retweet_ei.shape[1] > 0:
        data['user', 'retweets', 'user'].edge_index = retweet_ei
    else:
        data['user', 'retweets', 'user'].edge_index = torch.zeros((2, 0), dtype=torch.long)
    
    if post_ei.shape[1] > 0:
        data['user', 'posts', 'tweet'].edge_index = post_ei
    else:
        data['user', 'posts', 'tweet'].edge_index = torch.zeros((2, 0), dtype=torch.long)
    
    # Train / Val / Test masks
    train_mask = torch.zeros(n_total, dtype=torch.bool)
    val_mask = torch.zeros(n_total, dtype=torch.bool)
    test_mask = torch.zeros(n_total, dtype=torch.bool)
    
    train_mask[:n_train] = True
    val_mask[n_train:n_train + n_val] = True
    test_mask[n_train + n_val:] = True
    
    data['user'].train_mask = train_mask
    data['user'].val_mask = val_mask
    data['user'].test_mask = test_mask
    
    print("\n✓ Graph construction complete!")
    print(f"  User nodes: {data['user'].num_nodes}")
    print(f"  Tweet nodes: {data['tweet'].num_nodes}")
    print(f"  Edge types: {data.edge_types}")
    for et in data.edge_types:
        print(f"    {et}: {data[et].edge_index.shape[1]} edges")
    print(f"  Train mask: {train_mask.sum().item()} users")
    print(f"  Val mask: {val_mask.sum().item()} users")
    print(f"  Test mask: {test_mask.sum().item()} users")
    
    return data, id_to_idx


def save_graph(data: HeteroData, id_to_idx: dict, save_dir: str):
    """Save the constructed graph and ID mapping to disk."""
    os.makedirs(save_dir, exist_ok=True)
    torch.save(data, os.path.join(save_dir, 'hetero_graph.pt'))
    torch.save(id_to_idx, os.path.join(save_dir, 'id_to_idx.pt'))
    print(f"  Graph saved to {save_dir}/")


def load_graph(save_dir: str) -> tuple:
    """Load a previously saved graph and ID mapping."""
    data = torch.load(os.path.join(save_dir, 'hetero_graph.pt'), weights_only=False)
    id_to_idx = torch.load(os.path.join(save_dir, 'id_to_idx.pt'), weights_only=False)
    print(f"  Graph loaded from {save_dir}/")
    return data, id_to_idx
