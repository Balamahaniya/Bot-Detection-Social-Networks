"""
Data Processing Module for TwiBot-22 Bot Detection Pipeline.

Handles JSON parsing, feature extraction, normalization, and tweet embedding
generation using sentence-transformers.
"""

# Workaround for TF/Keras 3 compatibility issue
import os
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ.setdefault('USE_TF', '0')  # Force transformers to skip TF

import json
import re
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer


# ──────────────────────────────────────────────────────────────────────
# 1. JSON Parsing & Feature Extraction
# ──────────────────────────────────────────────────────────────────────

def load_json(filepath: str) -> list:
    """Load a TwiBot-22 JSON file and return the list of user records."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"  Loaded {len(data)} users from {filepath}")
    return data


def safe_float(value, default=0.0) -> float:
    """Safely convert a value to float, handling None / whitespace / non-numeric."""
    if value is None:
        return default
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return default


def safe_bool(value, default=0.0) -> float:
    """Convert boolean-like strings ('True'/'False') to 0/1 float."""
    if value is None:
        return default
    s = str(value).strip().lower()
    if s in ('true', '1', 'yes'):
        return 1.0
    return 0.0


def parse_created_at(value, reference_date=None) -> float:
    """
    Parse Twitter's created_at string and return account age in days.
    
    Twitter format: 'Tue Nov 18 10:27:25 +0000 2008'
    """
    if reference_date is None:
        reference_date = datetime(2022, 6, 1)  # TwiBot-22 collection approx date

    if value is None:
        return 0.0
    try:
        s = str(value).strip()
        dt = datetime.strptime(s, "%a %b %d %H:%M:%S %z %Y")
        age_days = (reference_date - dt.replace(tzinfo=None)).days
        return max(age_days, 0.0)
    except (ValueError, TypeError):
        return 0.0


def extract_user_features(users: list) -> pd.DataFrame:
    """
    Extract numerical profile features from a list of user records.

    Features extracted:
        - followers_count
        - friends_count
        - statuses_count
        - favourites_count
        - verified (binary)
        - account_age_days (computed from created_at)

    Returns:
        DataFrame with columns: ID, label, + 6 feature columns
    """
    records = []
    for user in users:
        profile = user.get('profile', {}) or {}
        record = {
            'ID': str(user['ID']).strip(),
            'label': int(str(user.get('label', 0)).strip()),
            'followers_count': safe_float(profile.get('followers_count')),
            'friends_count': safe_float(profile.get('friends_count')),
            'statuses_count': safe_float(profile.get('statuses_count')),
            'favourites_count': safe_float(profile.get('favourites_count')),
            'verified': safe_bool(profile.get('verified')),
            'account_age_days': parse_created_at(profile.get('created_at')),
        }
        records.append(record)

    df = pd.DataFrame(records)
    print(f"  Extracted features for {len(df)} users "
          f"(humans={int((df['label']==0).sum())}, bots={int((df['label']==1).sum())})")
    return df


FEATURE_COLS = [
    'followers_count', 'friends_count', 'statuses_count',
    'favourites_count', 'verified', 'account_age_days'
]


def normalize_features(train_df: pd.DataFrame,
                        val_df: pd.DataFrame,
                        test_df: pd.DataFrame) -> tuple:
    """
    Normalize numerical features using StandardScaler (fit on train only).

    Returns:
        (train_features, val_features, test_features) as numpy arrays
    """
    scaler = StandardScaler()
    train_feats = scaler.fit_transform(train_df[FEATURE_COLS].values)
    val_feats = scaler.transform(val_df[FEATURE_COLS].values)
    test_feats = scaler.transform(test_df[FEATURE_COLS].values)

    print(f"  Normalized features: train={train_feats.shape}, "
          f"val={val_feats.shape}, test={test_feats.shape}")
    return train_feats, val_feats, test_feats, scaler


# ──────────────────────────────────────────────────────────────────────
# 2. Tweet Text Embeddings
# ──────────────────────────────────────────────────────────────────────

def get_user_tweets(user: dict) -> str:
    """
    Concatenate all tweets for a user into a single text string.
    Returns empty string if no tweets are available.
    """
    tweets = user.get('tweet', []) or []
    # Filter out None/empty tweets and join
    valid_tweets = [str(t).strip() for t in tweets if t]
    if not valid_tweets:
        return ""
    # Concatenate with separator (truncate to avoid excessive length)
    combined = " [SEP] ".join(valid_tweets[:50])  # Use first 50 tweets max
    return combined[:5000]  # Limit total length for embedding


def generate_tweet_embeddings(users: list,
                               model_name: str = 'all-MiniLM-L6-v2',
                               batch_size: int = 64,
                               device: str = None) -> np.ndarray:
    """
    Generate sentence embeddings for each user's concatenated tweets.

    Uses the sentence-transformers library with the all-MiniLM-L6-v2 model.
    Produces a 384-dimensional embedding per user.

    Args:
        users: List of user dictionaries
        model_name: Sentence transformer model name
        batch_size: Encoding batch size
        device: Device string ('cuda' / 'cpu')

    Returns:
        numpy array of shape (num_users, 384)
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"  Loading sentence-transformer model: {model_name}")
    model = SentenceTransformer(model_name, device=device)

    # Gather all user texts
    texts = []
    for user in users:
        text = get_user_tweets(user)
        if not text:
            text = "no tweets available"  # Placeholder for users without tweets
        texts.append(text)

    print(f"  Encoding {len(texts)} user tweet texts (batch_size={batch_size})...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print(f"  Tweet embeddings shape: {embeddings.shape}")
    return embeddings


# ──────────────────────────────────────────────────────────────────────
# 3. Edge Extraction from Tweets
# ──────────────────────────────────────────────────────────────────────

def extract_mention_edges(users: list, id_to_idx: dict) -> list:
    """
    Extract mention edges from tweet texts containing @username patterns.
    Since we only have user IDs (not screen_names), we look for @<user_id> 
    patterns and also try to resolve mentions against the user set.
    
    Falls back to creating mention edges from any @-pattern that matches
    a known user ID in the dataset.
    
    Returns list of (source_idx, target_idx) tuples.
    """
    mention_edges = []
    # Build a reverse lookup: gather all user IDs
    all_ids = set(id_to_idx.keys())
    
    for user in users:
        src_id = str(user['ID']).strip()
        if src_id not in id_to_idx:
            continue
        src_idx = id_to_idx[src_id]
        
        tweets = user.get('tweet', []) or []
        mentioned_ids = set()
        for tweet in tweets:
            if not tweet:
                continue
            # Extract @mentions — look for @<word> patterns
            mentions = re.findall(r'@(\w+)', str(tweet))
            for m in mentions:
                if m in all_ids:
                    mentioned_ids.add(m)
        
        for target_id in mentioned_ids:
            if target_id != src_id:
                mention_edges.append((src_idx, id_to_idx[target_id]))
    
    return mention_edges


def extract_retweet_edges(users: list, id_to_idx: dict) -> list:
    """
    Extract retweet edges from tweets starting with 'RT @username'.
    
    Returns list of (source_idx, target_idx) tuples where source retweeted target.
    """
    retweet_edges = []
    all_ids = set(id_to_idx.keys())
    
    for user in users:
        src_id = str(user['ID']).strip()
        if src_id not in id_to_idx:
            continue
        src_idx = id_to_idx[src_id]
        
        tweets = user.get('tweet', []) or []
        retweeted_ids = set()
        for tweet in tweets:
            if not tweet:
                continue
            t = str(tweet).strip()
            if t.startswith('RT @'):
                match = re.match(r'RT @(\w+)', t)
                if match:
                    rt_user = match.group(1)
                    if rt_user in all_ids:
                        retweeted_ids.add(rt_user)
        
        for target_id in retweeted_ids:
            if target_id != src_id:
                retweet_edges.append((src_idx, id_to_idx[target_id]))
    
    return retweet_edges


# ──────────────────────────────────────────────────────────────────────
# 4. Master Processing Function
# ──────────────────────────────────────────────────────────────────────

def process_dataset(data_dir: str, device: str = None) -> dict:
    """
    Full dataset processing pipeline.

    Args:
        data_dir: Path to directory containing train.json, dev.json, test.json
        device: Torch device string

    Returns:
        Dictionary with all processed data:
            - train_users, val_users, test_users: raw user lists
            - train_df, val_df, test_df: feature DataFrames
            - train_feats, val_feats, test_feats: normalized feature arrays
            - train_embeds, val_embeds, test_embeds: tweet embeddings
            - scaler: fitted StandardScaler
    """
    import os

    print("\n" + "="*70)
    print("STAGE 1: DATA PROCESSING")
    print("="*70)

    # Step 1: Load JSON files
    print("\n[1/4] Loading dataset files...")
    train_users = load_json(os.path.join(data_dir, 'train.json'))
    val_users = load_json(os.path.join(data_dir, 'dev.json'))
    test_users = load_json(os.path.join(data_dir, 'test.json'))

    # Step 2: Extract profile features
    print("\n[2/4] Extracting user profile features...")
    train_df = extract_user_features(train_users)
    val_df = extract_user_features(val_users)
    test_df = extract_user_features(test_users)

    # Step 3: Normalize features
    print("\n[3/4] Normalizing features...")
    train_feats, val_feats, test_feats, scaler = normalize_features(
        train_df, val_df, test_df
    )

    # Step 4: Generate tweet embeddings
    print("\n[4/4] Generating tweet embeddings...")
    all_users = train_users + val_users + test_users
    all_embeddings = generate_tweet_embeddings(all_users, device=device)
    
    n_train = len(train_users)
    n_val = len(val_users)
    train_embeds = all_embeddings[:n_train]
    val_embeds = all_embeddings[n_train:n_train + n_val]
    test_embeds = all_embeddings[n_train + n_val:]

    print("\n✓ Data processing complete!")
    print(f"  Train: {train_feats.shape[0]} users, "
          f"Val: {val_feats.shape[0]} users, "
          f"Test: {test_feats.shape[0]} users")

    return {
        'train_users': train_users,
        'val_users': val_users,
        'test_users': test_users,
        'train_df': train_df,
        'val_df': val_df,
        'test_df': test_df,
        'train_feats': train_feats,
        'val_feats': val_feats,
        'test_feats': test_feats,
        'train_embeds': train_embeds,
        'val_embeds': val_embeds,
        'test_embeds': test_embeds,
        'scaler': scaler,
    }


if __name__ == '__main__':
    import os
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'TwiBot-22')
    result = process_dataset(data_dir)
    print(f"\nKeys: {list(result.keys())}")
