
import os

os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['USE_TF'] = '0'

import json
import re
import numpy as np
import pandas as pd
import torch
import pickle
import sys
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, 'TwiBot-22')
CACHE_DIR = os.path.join(BASE_DIR, 'cache')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
PKL_DIR = os.path.join(BASE_DIR, 'saved_data')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PKL_DIR, exist_ok=True)


def safe_float(value, default=0.0):
    if value is None: return default
    try: return float(str(value).strip())
    except: return default


def safe_bool(value, default=0.0):
    if value is None: return default
    s = str(value).strip().lower()
    return 1.0 if s in ('true', '1', 'yes') else 0.0


def parse_age_days(value):
    from datetime import datetime
    ref = datetime(2022, 6, 1)
    if not value: return 0.0
    try:
        dt = datetime.strptime(str(value).strip(), "%a %b %d %H:%M:%S %z %Y")
        return max((ref - dt.replace(tzinfo=None)).days, 0.0)
    except: return 0.0


print("=" * 70)
print(" ENHANCED FEATURE ENGINEERING + RETRAIN")
print("=" * 70)

# ─── 1. Load all users ───
print("\n[1/6] Loading user data...")
with open(os.path.join(DATA_DIR, 'train.json'), 'r', encoding='utf-8') as f:
    train_users = json.load(f)
with open(os.path.join(DATA_DIR, 'dev.json'), 'r', encoding='utf-8') as f:
    val_users = json.load(f)
with open(os.path.join(DATA_DIR, 'test.json'), 'r', encoding='utf-8') as f:
    test_users = json.load(f)

all_users = train_users + val_users + test_users
n_train = len(train_users)
n_val = len(val_users)
n_test = len(test_users)
print(f"  ✓ {len(all_users)} users (train={n_train}, val={n_val}, test={n_test})")

# ─── 2. Extract RICH features ───
print("\n[2/6] Engineering 24 enhanced features...")

records = []
for u in all_users:
    p = u.get('profile', {}) or {}
    tweets = u.get('tweet', []) or []

    followers = safe_float(p.get('followers_count'))
    friends = safe_float(p.get('friends_count'))
    statuses = safe_float(p.get('statuses_count'))
    favourites = safe_float(p.get('favourites_count'))
    listed = safe_float(p.get('listed_count'))
    age_days = parse_age_days(p.get('created_at'))

    followers_friends_ratio = followers / (friends + 1.0)
    statuses_per_day = statuses / (age_days + 1.0)
    favourites_per_day = favourites / (age_days + 1.0)
    followers_per_day = followers / (age_days + 1.0)
    listed_per_follower = listed / (followers + 1.0)

    name = str(p.get('name', ''))
    screen_name = str(p.get('screen_name', ''))
    desc = str(p.get('description', '') or '')

    name_length = len(name)
    screen_name_length = len(screen_name)
    desc_length = len(desc)
    name_digits = sum(1 for c in name if c.isdigit())
    screen_digits = sum(1 for c in screen_name if c.isdigit())
    num_digits_ratio = (name_digits + screen_digits) / (name_length + screen_name_length + 1)

    has_url = 1.0 if p.get('url') and str(p.get('url')).strip() not in ('', 'None') else 0.0
    has_location = 1.0 if p.get('location') and str(p.get('location')).strip() not in ('', 'None') else 0.0
    has_description = 1.0 if desc.strip() else 0.0
    default_profile = safe_bool(p.get('default_profile'))
    default_profile_image = safe_bool(p.get('default_profile_image'))
    geo_enabled = safe_bool(p.get('geo_enabled'))
    verified = safe_bool(p.get('verified'))
    protected = safe_bool(p.get('protected'))
    tweet_count = float(len(tweets))

    records.append([
        followers, friends, statuses, favourites, verified, age_days,
        listed, followers_friends_ratio, statuses_per_day,
        favourites_per_day, followers_per_day, listed_per_follower,
        tweet_count,
        name_length, screen_name_length, desc_length, num_digits_ratio,
        has_url, has_location, has_description,
        default_profile, default_profile_image, geo_enabled, protected,
    ])

features_raw = np.array(records, dtype=np.float32)
print(f"  ✓ {features_raw.shape[1]} features x {features_raw.shape[0]} users")

# ─── 3. Normalize ───
print("\n[3/6] Normalizing...")
scaler = StandardScaler()
scaler.fit(features_raw[:n_train + n_val])  # Fit on train+val
features_normalized = scaler.transform(features_raw).astype(np.float32)
features_normalized = np.nan_to_num(features_normalized, nan=0.0, posinf=0.0, neginf=0.0)

# ─── 4. Update cached graph ───
print("\n[4/6] Updating graph with enhanced features...")
data = torch.load(os.path.join(CACHE_DIR, 'hetero_graph.pt'), weights_only=False)
old_x = data['user'].x
tweet_embeddings = old_x[:, (old_x.shape[1] - 384):].numpy()  # last 384 dims

new_x = np.concatenate([features_normalized, tweet_embeddings], axis=1)
data['user'].x = torch.tensor(new_x, dtype=torch.float32)
print(f"  ✓ Features: {new_x.shape[1]} = {features_normalized.shape[1]} profile + 384 embedding")

# ─── KEY: Merge train+val masks for training, keep test separate ───
print("\n  Merging train+val masks for training (evaluate only on test)...")
original_train_mask = data['user'].train_mask.clone()
original_val_mask = data['user'].val_mask.clone()

# Combined: train_mask = train ∪ val, val_mask = small subset for early stopping
combined_train_mask = original_train_mask | original_val_mask
# Use 10% of val as held-out for early stopping
val_indices = torch.where(original_val_mask)[0]
n_holdout = max(len(val_indices) // 10, 50)  # At least 50 users for stable metrics
torch.manual_seed(42)
perm = torch.randperm(len(val_indices))
holdout_indices = val_indices[perm[:n_holdout]]
new_val_mask = torch.zeros_like(original_val_mask)
new_val_mask[holdout_indices] = True
# Remove holdout from training
combined_train_mask[holdout_indices] = False

data['user'].train_mask = combined_train_mask
data['user'].val_mask = new_val_mask

print(f"  Train set: {combined_train_mask.sum().item()} users (was {original_train_mask.sum().item()})")
print(f"  Val set:   {new_val_mask.sum().item()} users (early stopping holdout)")
print(f"  Test set:  {data['user'].test_mask.sum().item()} users (final eval)")

# Save updated graph
torch.save(data, os.path.join(CACHE_DIR, 'hetero_graph.pt'))

# ─── 5. Train ───
print("\n[5/6] Training Hybrid BotRGCN...")
from src.train_botrgcn import train_botrgcn, train_gcn_baseline
from src.train_botrgcn import train_rf_baseline, train_svm_baseline
from src.train_botrgcn import prepare_rgcn_edges, compute_metrics

model, history, botrgcn_metrics = train_botrgcn(
    data, device='cpu', epochs=300, lr=3e-3, weight_decay=5e-4
)

# ─── 6. Baselines + Save ───
print("\n[6/6] Training baselines...")
gcn_metrics = train_gcn_baseline(data, device='cpu', epochs=100)
rf_metrics = train_rf_baseline(data)
svm_metrics = train_svm_baseline(data)

results = {
    'BotRGCN': botrgcn_metrics,
    'GCN': gcn_metrics,
    'Random Forest': rf_metrics,
    'SVM': svm_metrics,
}

comparison = pd.DataFrame(results).T
comparison.index.name = 'Model'
comparison = comparison[['accuracy', 'precision', 'recall', 'f1']]
comparison.columns = ['Accuracy', 'Precision', 'Recall', 'F1']

print("\n" + "=" * 70)
print("MODEL COMPARISON RESULTS")
print("=" * 70)
print(comparison.to_string(float_format='{:.4f}'.format))
comparison.to_csv(os.path.join(OUTPUT_DIR, 'comparison_results.csv'))

# Get all predictions
model.eval()
x = data['user'].x
edge_index, edge_type = prepare_rgcn_edges(data, add_self_loops=True)
with torch.no_grad():
    out = model(x, edge_index, edge_type)
    all_predictions = out.argmax(dim=1).cpu().numpy()

# Save predictions
id_to_idx = torch.load(os.path.join(CACHE_DIR, 'id_to_idx.pt'), weights_only=False)
idx_to_id = {v: k for k, v in id_to_idx.items()}
true_labels = data['user'].y.numpy()
pred_df = pd.DataFrame({
    'UserID': [idx_to_id.get(i, f'user_{i}') for i in range(len(all_predictions))],
    'TrueLabel': ['Bot' if l == 1 else 'Human' for l in true_labels],
    'Prediction': ['Bot' if p == 1 else 'Human' for p in all_predictions],
})
pred_df.to_csv(os.path.join(OUTPUT_DIR, 'all_predictions.csv'), index=False)

n_bots = int((all_predictions == 1).sum())
print(f"\n  Predicted bots: {n_bots}/{len(all_predictions)} ({100*n_bots/len(all_predictions):.1f}%)")

# Save everything
with open(os.path.join(PKL_DIR, 'predictions.pkl'), 'wb') as f:
    pickle.dump({'predictions': all_predictions, 'pred_df': pred_df}, f)
with open(os.path.join(PKL_DIR, 'comparison_results.pkl'), 'wb') as f:
    pickle.dump(comparison, f)
with open(os.path.join(PKL_DIR, 'training_history.pkl'), 'wb') as f:
    pickle.dump(history, f)
torch.save(model.state_dict(), os.path.join(PKL_DIR, 'botrgcn_best.pt'))

# Export training history to CSV for dashboard
pd.DataFrame(history).to_csv(os.path.join(OUTPUT_DIR, 'training_history.csv'), index=False)

# Export KPI summary to CSV for dashboard
best_model_name = comparison['F1'].idxmax()
best_f1_score = comparison['F1'].max() * 100
n_edges = edge_index.shape[1]
n_features = x.shape[1]
train_val_size = combined_train_mask.sum().item() + new_val_mask.sum().item()
test_size = data['user'].test_mask.sum().item()

summary_rows = [
    f"total_users,{len(all_predictions)}",
    f"detected_bots,{n_bots}",
    f"bot_percentage,{100*n_bots/len(all_predictions):.1f}",
    f"best_f1,{best_f1_score:.2f}",
    f"best_model,{best_model_name}",
    f"total_edges,{n_edges}",
    f"features_dim,{n_features}",
    f"train_val_size,{train_val_size}",
    f"test_size,{test_size}"
]
with open(os.path.join(OUTPUT_DIR, 'dashboard_summary.csv'), 'w', encoding='utf-8') as f:
    f.write("metric,value\n" + "\n".join(summary_rows) + "\n")

# Regenerate visualizations
print("\nRegenerating visualizations...")
from src.visualization import plot_comparison_bars, plot_comparison_table, plot_training_history
plot_comparison_bars(comparison, OUTPUT_DIR)
plot_comparison_table(comparison, OUTPUT_DIR)
plot_training_history(history, OUTPUT_DIR)

print("\n" + "=" * 70)
print(" ✓ COMPLETE!")
print("=" * 70)
print(f"\n  BotRGCN — Acc: {botrgcn_metrics['accuracy']*100:.2f}%, F1: {botrgcn_metrics['f1']*100:.2f}%")
print(f"  SVM     — Acc: {svm_metrics['accuracy']*100:.2f}%, F1: {svm_metrics['f1']*100:.2f}%")
print(f"  RF      — Acc: {rf_metrics['accuracy']*100:.2f}%, F1: {rf_metrics['f1']*100:.2f}%")
print(f"  GCN     — Acc: {gcn_metrics['accuracy']*100:.2f}%, F1: {gcn_metrics['f1']*100:.2f}%")
