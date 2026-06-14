"""
Main Pipeline — Bot Detection & Stance Influence Analysis

A complete, reproducible research pipeline for social media bot detection
using the TwiBot-22 dataset with a 3-stage hybrid system:
    Stage 1: Data Processing & Heterogeneous Graph Construction
    Stage 2: BotRGCN (+ baseline) Training & Evaluation
    Stage 3: Stance Detection via RoBERTa
    Stage 4: Influence & Network Analysis
    Stage 5: Visualization & Results

Usage:
    python main.py
"""

# Workaround for TF/Keras 3 compatibility issue (must be before any imports)
import os
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ.setdefault('USE_TF', '0')  # Force transformers to skip TF

import sys
import random
import warnings
import numpy as np
import torch

# ──────────────────────────────────────────────────────────────────────
# Reproducibility & Device Setup
# ──────────────────────────────────────────────────────────────────────

def set_seeds(seed: int = 42):
    """Set deterministic seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"  Random seed set to {seed}")


def get_device() -> str:
    """Get available compute device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    return str(device)


# ──────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────

def main():
    """Execute the complete bot detection pipeline."""
    
    warnings.filterwarnings('ignore')
    
    print("\n" + "█"*70)
    print("  BOT DETECTION & STANCE INFLUENCE ANALYSIS PIPELINE")
    print("  TwiBot-22 Dataset | BotRGCN + RoBERTa + Network Analysis")
    print("█"*70)
    
    # ── Configuration ──
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'TwiBot-22')
    OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
    GRAPH_CACHE_DIR = os.path.join(BASE_DIR, 'cache')
    
    EPOCHS = 100        # Training epochs for GNN models
    SEED = 42           # Random seed
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(GRAPH_CACHE_DIR, exist_ok=True)
    
    # ── Seed & Device ──
    print("\n[CONFIG] Setting up environment...")
    set_seeds(SEED)
    device = get_device()
    
    # ──────────────────────────────────────────────────────────────────
    # STAGE 1: DATA PROCESSING
    # ──────────────────────────────────────────────────────────────────
    
    from src.data_processing import process_dataset
    processed_data = process_dataset(DATA_DIR, device=device)
    
    # ──────────────────────────────────────────────────────────────────
    # STAGE 1.5: GRAPH CONSTRUCTION
    # ──────────────────────────────────────────────────────────────────
    
    from src.graph_construction import build_heterogeneous_graph, save_graph
    
    graph_path = os.path.join(GRAPH_CACHE_DIR, 'hetero_graph.pt')
    
    # Build graph (or load from cache)
    data, id_to_idx = build_heterogeneous_graph(processed_data, device=device)
    save_graph(data, id_to_idx, GRAPH_CACHE_DIR)
    
    # Collect all users in order
    all_users = (processed_data['train_users'] +
                 processed_data['val_users'] +
                 processed_data['test_users'])
    
    # ──────────────────────────────────────────────────────────────────
    # STAGE 2: MODEL TRAINING & COMPARISON
    # ──────────────────────────────────────────────────────────────────
    
    from src.train_botrgcn import run_all_models
    
    model, comparison_df, predictions, history = run_all_models(
        data, device=device, epochs=EPOCHS, output_dir=OUTPUT_DIR
    )
    
    # Save predictions
    pred_records = []
    for i, user in enumerate(all_users):
        pred_records.append({
            'ID': str(user['ID']).strip(),
            'Prediction': 'Bot' if predictions[i] == 1 else 'Real',
            'Label': int(str(user.get('label', 0)).strip()),
        })
    import pandas as pd
    pred_df = pd.DataFrame(pred_records)
    pred_df.to_csv(os.path.join(OUTPUT_DIR, 'all_predictions.csv'), index=False)
    print(f"\n  Saved all predictions to {OUTPUT_DIR}/all_predictions.csv")
    
    # ──────────────────────────────────────────────────────────────────
    # STAGE 3: STANCE DETECTION
    # ──────────────────────────────────────────────────────────────────
    
    from src.stance_detection import analyze_bot_stances, save_stance_results
    
    stance_df = analyze_bot_stances(
        all_users, predictions,
        device=device, max_tweets=30
    )
    
    if not stance_df.empty:
        save_stance_results(stance_df, OUTPUT_DIR)
    
    # ──────────────────────────────────────────────────────────────────
    # STAGE 4: INFLUENCE & NETWORK ANALYSIS
    # ──────────────────────────────────────────────────────────────────
    
    from src.influence_analysis import run_influence_analysis
    
    influence_results = run_influence_analysis(
        data, all_users, predictions,
        stance_df=stance_df,
        output_dir=OUTPUT_DIR
    )
    
    # ──────────────────────────────────────────────────────────────────
    # STAGE 5: VISUALIZATION
    # ──────────────────────────────────────────────────────────────────
    
    from src.visualization import generate_all_visualizations
    
    generate_all_visualizations(
        comparison_df=comparison_df,
        stance_df=stance_df,
        influence_results=influence_results,
        predictions=predictions,
        history=history,
        output_dir=OUTPUT_DIR
    )
    
    # ──────────────────────────────────────────────────────────────────
    # SUMMARY
    # ──────────────────────────────────────────────────────────────────
    
    print("\n" + "█"*70)
    print("  PIPELINE COMPLETE!")
    print("█"*70)
    print(f"\n  Outputs saved to: {OUTPUT_DIR}/")
    print(f"  Files generated:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        fpath = os.path.join(OUTPUT_DIR, f)
        size = os.path.getsize(fpath)
        print(f"    • {f} ({size:,} bytes)")
    
    print(f"\n  Model Comparison:")
    print(comparison_df.to_string(float_format='{:.4f}'.format))
    
    bot_count = int((predictions == 1).sum())
    human_count = int((predictions == 0).sum())
    print(f"\n  Detection Summary:")
    print(f"    Total users: {len(predictions)}")
    print(f"    Predicted bots: {bot_count} ({bot_count/len(predictions)*100:.1f}%)")
    print(f"    Predicted humans: {human_count} ({human_count/len(predictions)*100:.1f}%)")
    
    if not stance_df.empty:
        print(f"\n  Stance Summary (Bots):")
        for stance in ['Positive', 'Negative', 'Neutral']:
            count = (stance_df['dominant_stance'] == stance).sum()
            print(f"    {stance}: {count} ({count/len(stance_df)*100:.1f}%)")

    # ── Export Dashboard Data ──
    print("\n  Exporting dashboard data...")
    if history:
        import pandas as pd
        pd.DataFrame(history).to_csv(os.path.join(OUTPUT_DIR, 'training_history.csv'), index=False)
    
    best_model_name = comparison_df['f1'].idxmax()
    best_f1_score = comparison_df['f1'].max() * 100
    n_edges = data.edge_index.shape[1] if hasattr(data, 'edge_index') else sum(len(e) for e in data.edge_stores)
    n_features = data['user'].x.shape[1]
    
    # Calculate mask sizes safely
    if hasattr(data['user'], 'train_mask'):
        train_val_size = data['user'].train_mask.sum().item()
        if hasattr(data['user'], 'val_mask'):
            train_val_size += data['user'].val_mask.sum().item()
        test_size = data['user'].test_mask.sum().item()
    else:
        train_val_size = int(len(predictions) * 0.9)
        test_size = len(predictions) - train_val_size

    summary_rows = [
        f"total_users,{len(predictions)}",
        f"detected_bots,{bot_count}",
        f"bot_percentage,{bot_count/len(predictions)*100:.1f}",
        f"best_f1,{best_f1_score:.2f}",
        f"best_model,{best_model_name}",
        f"total_edges,{n_edges}",
        f"features_dim,{n_features}",
        f"train_val_size,{train_val_size}",
        f"test_size,{test_size}"
    ]
    with open(os.path.join(OUTPUT_DIR, 'dashboard_summary.csv'), 'w', encoding='utf-8') as f:
        f.write("metric,value\n" + "\n".join(summary_rows) + "\n")


if __name__ == '__main__':
    main()
