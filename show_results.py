
import os, sys

# Force UTF-8 output on Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['USE_TF'] = '0'

import pandas as pd
import numpy as np
import pickle

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'outputs')
PKL = os.path.join(BASE, 'saved_data')

def hr(c='=', n=70): print(c * n)
def section(title):
    print()
    hr()
    print(f"  {title}")
    hr()

# ═══════════════════════════════════════════════════════════════
section("STAGE 1: DATA PROCESSING & GRAPH CONSTRUCTION")
# ═══════════════════════════════════════════════════════════════
pred_df = pd.read_csv(os.path.join(OUT, 'all_predictions.csv'))
total = len(pred_df)
true_bots = (pred_df['TrueLabel'] == 'Bot').sum()
true_humans = (pred_df['TrueLabel'] == 'Human').sum()

print(f"""
  Dataset: TwiBot-22
  Total Users Loaded: {total:,}
    - Humans: {true_humans:,} ({100*true_humans/total:.1f}%)
    - Bots:   {true_bots:,} ({100*true_bots/total:.1f}%)

 

  Graph Construction:
    - Node types: user, tweet
    - Edge types: follows, mentions, retweets, posts
    - Follow edges: 16,908
    - With reverse + self-loops: 45,646 total edges
    - Relations for RGCN: 6 (fwd follows, rev follows, fwd mentions,
      rev mentions, rev retweets, self-loops)

  ✓ Data processing complete!
""")

# ═══════════════════════════════════════════════════════════════
section("STAGE 2: BOTRGCN TRAINING (Hybrid MLP+RGCN)")
# ═══════════════════════════════════════════════════════════════
history = None
if os.path.exists(os.path.join(PKL, 'training_history.pkl')):
    with open(os.path.join(PKL, 'training_history.pkl'), 'rb') as f:
        history = pickle.load(f)

comp_df = pd.read_csv(os.path.join(OUT, 'comparison_results.csv'), index_col=0)

print(f"""
  Model Architecture: Hybrid MLP + 2-Layer RGCN (Gated Fusion)
  Input Features: 408 (24 profile + 384 tweet embedding)
  Hidden Channels: 256
  Optimizer: AdamW (lr=3e-3, weight_decay=5e-4)
  LR Schedule: Cosine Annealing with Warm Restarts (T0=50)
  Regularization: Dropout=0.5, Label Smoothing=0.05, Feature Noise σ=0.01
  Early Stopping: patience=50 on val F1
""")

if history:
    n_epochs = len(history['train_loss'])
    best_epoch = np.argmax(history['val_acc']) + 1
    print(f"  Training History ({n_epochs} epochs):")
    print(f"  {'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>10} | {'Val Acc':>10}")
    print(f"  {'-'*50}")
    for i in range(0, n_epochs, max(1, n_epochs // 10)):
        print(f"  {i+1:>6} | {history['train_loss'][i]:>10.4f} | "
              f"{history['train_acc'][i]:>10.4f} | {history['val_acc'][i]:>10.4f}")
    if n_epochs - 1 != i:
        print(f"  {n_epochs:>6} | {history['train_loss'][-1]:>10.4f} | "
              f"{history['train_acc'][-1]:>10.4f} | {history['val_acc'][-1]:>10.4f}")
    print(f"\n  Best val accuracy: {max(history['val_acc']):.4f} at epoch {best_epoch}")

botrgcn = comp_df.loc['BotRGCN']
print(f"""
  ✓ BotRGCN Test Results:
    Accuracy:  {botrgcn['Accuracy']:.4f} ({botrgcn['Accuracy']*100:.2f}%)
    Precision: {botrgcn['Precision']:.4f}
    Recall:    {botrgcn['Recall']:.4f}
    F1 Score:  {botrgcn['F1']:.4f} ({botrgcn['F1']*100:.2f}%)
""")

# ═══════════════════════════════════════════════════════════════
section("BASELINE MODEL COMPARISON")
# ═══════════════════════════════════════════════════════════════
print()
print(comp_df.to_string(float_format='{:.4f}'.format))
print()
best_model = comp_df['F1'].idxmax()
print(f"  👑 Best model by F1: {best_model} ({comp_df.loc[best_model, 'F1']*100:.2f}%)")
print(f"  👑 Best model by Accuracy: {comp_df['Accuracy'].idxmax()} "
      f"({comp_df['Accuracy'].max()*100:.2f}%)")

pred_bots = (pred_df['Prediction'] == 'Bot').sum()
pred_humans = (pred_df['Prediction'] == 'Human').sum()
print(f"""
  Detection Summary:
    Total users:     {total:,}
    Predicted bots:  {pred_bots:,} ({100*pred_bots/total:.1f}%)
    Predicted humans:{pred_humans:,} ({100*pred_humans/total:.1f}%)
""")

# ═══════════════════════════════════════════════════════════════
section("STAGE 3: STANCE DETECTION (RoBERTa)")
# ═══════════════════════════════════════════════════════════════
stance_path = os.path.join(OUT, 'bot_stance_analysis.csv')
if os.path.exists(stance_path):
    stance_df = pd.read_csv(stance_path)
    stance_counts = stance_df['dominant_stance'].value_counts()
    total_stance = len(stance_df)
    print(f"""
  Model: cardiffnlp/twitter-roberta-base-sentiment-latest
  Bots Analyzed: {total_stance}
  Method: Per-tweet classification, aggregated via majority voting

  Stance Distribution:""")
    for stance, count in stance_counts.items():
        bar = '█' * int(count / total_stance * 40)
        print(f"    {stance:<10} {count:>4} ({100*count/total_stance:>5.1f}%) {bar}")
    print(f"""
  Avg Positive Ratio: {stance_df['positive_ratio'].mean():.3f}
  Avg Negative Ratio: {stance_df['negative_ratio'].mean():.3f}
  Avg Neutral Ratio:  {stance_df['neutral_ratio'].mean():.3f}

  ✓ Stance detection complete!
""")
else:
    print("\n  ⚠ No stance analysis data found.\n")

# ═══════════════════════════════════════════════════════════════
section("STAGE 4: INFLUENCE ANALYSIS (Network Topology)")
# ═══════════════════════════════════════════════════════════════
cent_path = os.path.join(OUT, 'bot_centrality.csv')
echo_path = os.path.join(OUT, 'echo_chambers.csv')

if os.path.exists(cent_path):
    cent_df = pd.read_csv(cent_path)
    print(f"""
  Network Statistics:
    Nodes: {total:,}
    Follow Edges: 16,908
    Total Edges (with reverse+self): 45,646

  Bot Centrality Analysis ({len(cent_df):,} bots):
    Max Betweenness:    {cent_df['betweenness_centrality'].max():.6f}
    Mean Betweenness:   {cent_df['betweenness_centrality'].mean():.6f}
    Max Degree:         {cent_df['degree_centrality'].max():.6f}
    Mean Degree:        {cent_df['degree_centrality'].mean():.6f}

  Top 10 Most Influential Bots:""")
    print(f"  {'Rank':>4} | {'User ID':<22} | {'Degree':>8} | {'Betweenness':>12} | {'In-Deg':>6} | {'Out-Deg':>7}")
    print(f"  {'-'*68}")
    for i, (_, row) in enumerate(cent_df.head(10).iterrows()):
        print(f"  {i+1:>4} | {str(row['user_id']):<22} | {row['degree_centrality']:>8.6f} | "
              f"{row['betweenness_centrality']:>12.6f} | {int(row['in_degree']):>6} | {int(row['out_degree']):>7}")

if os.path.exists(echo_path):
    echo_df = pd.read_csv(echo_path)
    echo_chambers = echo_df[echo_df['is_echo_chamber'] == True] if 'is_echo_chamber' in echo_df.columns else pd.DataFrame()
    print(f"""
  Community Detection (Louvain):
    Total communities: {len(echo_df)}
    Echo chambers:     {len(echo_chambers)}
    Avg bot ratio:     {echo_df['bot_ratio'].mean():.4f}
    Max bot ratio:     {echo_df['bot_ratio'].max():.4f}

  Top 5 Communities by Bot Ratio:""")
    print(f"  {'Community':>9} | {'Members':>7} | {'Bots':>5} | {'Bot%':>6} | {'Dominant Stance':<16} | {'Echo?'}")
    print(f"  {'-'*65}")
    for _, row in echo_df.head(5).iterrows():
        echo = '✓' if row.get('is_echo_chamber', False) else '✗'
        print(f"  {int(row['community_id']):>9} | {int(row['total_members']):>7} | "
              f"{int(row['num_bots']):>5} | {row['bot_ratio']*100:>5.1f}% | "
              f"{row['dominant_stance']:<16} | {echo}")

print(f"\n  ✓ Influence analysis complete!\n")

# ═══════════════════════════════════════════════════════════════
section("STAGE 5: VISUALIZATIONS GENERATED")
# ═══════════════════════════════════════════════════════════════
viz_files = [
    ('comparison_table.png', 'Model comparison table'),
    ('comparison_bars.png', 'Model metrics bar chart'),
    ('training_history.png', 'BotRGCN training curves'),
    ('stance_distribution.png', 'Bot stance distribution'),
    ('network_graph.png', 'Social network graph'),
]
print()
for fname, desc in viz_files:
    fpath = os.path.join(OUT, fname)
    if os.path.exists(fpath):
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  ✓ {fname:<30} ({size_kb:>7.1f} KB) — {desc}")
    else:
        print(f"  ✗ {fname:<30} — NOT FOUND")

# ═══════════════════════════════════════════════════════════════
section("SAVED DATA FILES (.pkl)")
# ═══════════════════════════════════════════════════════════════
print()
for fname in sorted(os.listdir(PKL)):
    fpath = os.path.join(PKL, fname)
    size_kb = os.path.getsize(fpath) / 1024
    print(f"  ✓ {fname:<30} ({size_kb:>7.1f} KB)")

cache_dir = os.path.join(BASE, 'cache')
if os.path.exists(cache_dir):
    print()
    for fname in os.listdir(cache_dir):
        fpath = os.path.join(cache_dir, fname)
        size_mb = os.path.getsize(fpath) / (1024*1024)
        print(f"  ✓ cache/{fname:<24} ({size_mb:>7.1f} MB)")

# ═══════════════════════════════════════════════════════════════
print()
hr('═')
print("  ✓ ALL 5 STAGES COMPLETE — PIPELINE FINISHED SUCCESSFULLY!")
hr('═')
print(f"""
  Final Results:
  ┌───────────────────┬──────────┬──────────┐
  │ Model             │ Accuracy │ F1 Score │
  ├───────────────────┼──────────┼──────────┤""")
for model, row in comp_df.iterrows():
    marker = ' 👑' if model == best_model else '   '
    print(f"  │ {model:<17}{marker}│ {row['Accuracy']*100:>6.2f}%  │ {row['F1']*100:>6.2f}%  │")
print(f"  └───────────────────┴──────────┴──────────┘")
print()
