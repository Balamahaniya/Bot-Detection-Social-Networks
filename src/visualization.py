"""
Visualization Module for Bot Detection Pipeline.

Generates publication-ready plots:
    1. Model comparison table
    2. Stance distribution bar chart
    3. Network graph visualization with bot highlighting
    4. Training history curves
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx


# Configure matplotlib for publication quality
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (10, 6),
})


# ──────────────────────────────────────────────────────────────────────
# 1. Model Comparison Table
# ──────────────────────────────────────────────────────────────────────

def plot_comparison_table(comparison_df: pd.DataFrame, output_dir: str = 'outputs'):
    """
    Generate a formatted comparison table as an image.
    
    Args:
        comparison_df: DataFrame with Model as index and metric columns
        output_dir: Directory to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    ax.set_title('Model Performance Comparison on TwiBot-22',
                 fontsize=16, fontweight='bold', pad=20)
    
    # Format values
    cell_text = []
    for idx, row in comparison_df.iterrows():
        cell_text.append([f"{v:.4f}" for v in row.values])
    
    table = ax.table(
        cellText=cell_text,
        rowLabels=comparison_df.index.tolist(),
        colLabels=comparison_df.columns.tolist(),
        cellLoc='center',
        rowLoc='center',
        loc='center',
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.8)
    
    # Style header
    for j, col in enumerate(comparison_df.columns):
        table[0, j].set_facecolor('#2C3E50')
        table[0, j].set_text_props(color='white', fontweight='bold')
    
    # Style rows with alternating colors
    colors = ['#ECF0F1', '#D5DBDB']
    for i, model in enumerate(comparison_df.index):
        for j in range(len(comparison_df.columns)):
            table[i+1, j].set_facecolor(colors[i % 2])
        table[i+1, -1].set_facecolor(colors[i % 2])
    
    # Highlight best values in each column
    for j, col in enumerate(comparison_df.columns):
        best_idx = comparison_df[col].idxmax()
        row_idx = list(comparison_df.index).index(best_idx) + 1
        table[row_idx, j].set_text_props(fontweight='bold', color='#27AE60')
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'comparison_table.png')
    plt.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved comparison table to {filepath}")


def plot_comparison_bars(comparison_df: pd.DataFrame, output_dir: str = 'outputs'):
    """Generate grouped bar chart comparing model metrics."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = comparison_df.index.tolist()
    metrics = comparison_df.columns.tolist()
    x = np.arange(len(models))
    width = 0.2
    
    colors = ['#3498DB', '#E74C3C', '#2ECC71', '#F39C12']
    
    for i, metric in enumerate(metrics):
        bars = ax.bar(x + i * width, comparison_df[metric].values,
                      width, label=metric, color=colors[i], edgecolor='white')
        # Add value labels on bars
        for bar, val in zip(bars, comparison_df[metric].values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Model', fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Bot Detection Model Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.15)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'comparison_bars.png')
    plt.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved comparison bar chart to {filepath}")


# ──────────────────────────────────────────────────────────────────────
# 2. Stance Distribution
# ──────────────────────────────────────────────────────────────────────

def plot_stance_distribution(stance_df: pd.DataFrame, output_dir: str = 'outputs'):
    """
    Generate stance distribution bar chart for detected bots.
    
    Args:
        stance_df: DataFrame from stance detection module
        output_dir: Where to save the plot
    """
    if stance_df is None or stance_df.empty:
        print("  No stance data to plot.")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Dominant stance distribution
    ax1 = axes[0]
    stance_counts = stance_df['dominant_stance'].value_counts()
    colors_map = {
        'Positive': '#2ECC71',
        'Negative': '#E74C3C',
        'Neutral': '#95A5A6',
        'Unknown': '#BDC3C7',
    }
    bar_colors = [colors_map.get(s, '#3498DB') for s in stance_counts.index]
    
    bars = ax1.bar(stance_counts.index, stance_counts.values,
                   color=bar_colors, edgecolor='white', linewidth=1.5)
    
    for bar, val in zip(bars, stance_counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                 str(val), ha='center', va='bottom', fontweight='bold')
    
    ax1.set_xlabel('Dominant Stance', fontweight='bold')
    ax1.set_ylabel('Number of Bot Users', fontweight='bold')
    ax1.set_title('Dominant Stance Distribution\nAmong Detected Bots',
                  fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Average stance ratios
    ax2 = axes[1]
    avg_ratios = {
        'Positive': stance_df['positive_ratio'].mean(),
        'Negative': stance_df['negative_ratio'].mean(),
        'Neutral': stance_df['neutral_ratio'].mean(),
    }
    
    bars2 = ax2.bar(avg_ratios.keys(), avg_ratios.values(),
                    color=[colors_map[k] for k in avg_ratios.keys()],
                    edgecolor='white', linewidth=1.5)
    
    for bar, val in zip(bars2, avg_ratios.values()):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                 f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    ax2.set_xlabel('Stance Type', fontweight='bold')
    ax2.set_ylabel('Average Ratio', fontweight='bold')
    ax2.set_title('Average Stance Ratios\nAcross Bot Tweets',
                  fontsize=14, fontweight='bold')
    ax2.set_ylim(0, max(avg_ratios.values()) * 1.3)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'stance_distribution.png')
    plt.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved stance distribution to {filepath}")


# ──────────────────────────────────────────────────────────────────────
# 3. Network Visualization
# ──────────────────────────────────────────────────────────────────────

def plot_network_graph(G: nx.DiGraph, centrality_df: pd.DataFrame,
                       predictions: np.ndarray, output_dir: str = 'outputs',
                       max_nodes: int = 500):
    """
    Visualize the social network graph with spring layout.
    
    - Node color: bot (red) vs human (blue)
    - Node size proportional to betweenness centrality
    - Top-influence bots highlighted with gold border
    
    Args:
        G: NetworkX DiGraph
        centrality_df: Bot centrality metrics
        predictions: All user predictions
        output_dir: Where to save
        max_nodes: Max nodes to display (subsample for readability)
    """
    fig, ax = plt.subplots(figsize=(16, 12))
    
    # Subsample if graph is too large
    if G.number_of_nodes() > max_nodes:
        # Prioritize: top-influence bots + their neighbors + sample of others
        top_bots = set()
        if not centrality_df.empty:
            top_bot_indices = centrality_df.head(20)['node_idx'].values
            top_bots = set(int(i) for i in top_bot_indices)
        
        # Get neighbors of top bots
        selected = set(top_bots)
        for bot in top_bots:
            if bot in G:
                selected.update(list(G.neighbors(bot))[:10])
                selected.update(list(G.predecessors(bot))[:10])
        
        # Fill remaining slots with random sample
        remaining = max_nodes - len(selected)
        if remaining > 0:
            other_nodes = [n for n in G.nodes() if n not in selected]
            sample_size = min(remaining, len(other_nodes))
            np.random.seed(42)
            sampled = np.random.choice(other_nodes, sample_size, replace=False)
            selected.update(sampled)
        
        G_vis = G.subgraph(list(selected)[:max_nodes]).copy()
    else:
        G_vis = G
    
    # Layout
    pos = nx.spring_layout(G_vis, k=2.0, iterations=50, seed=42)
    
    # Node colors and sizes
    node_colors = []
    node_sizes = []
    bc_dict = {}
    if not centrality_df.empty:
        for _, row in centrality_df.iterrows():
            bc_dict[int(row['node_idx'])] = row['betweenness_centrality']
    
    max_bc = max(bc_dict.values()) if bc_dict else 1.0
    
    for node in G_vis.nodes():
        pred = predictions[node] if node < len(predictions) else 0
        if pred == 1:
            node_colors.append('#E74C3C')  # Red for bots
            bc = bc_dict.get(node, 0)
            node_sizes.append(100 + 500 * (bc / max_bc if max_bc > 0 else 0))
        else:
            node_colors.append('#3498DB')  # Blue for humans
            node_sizes.append(30)
    
    # Draw edges
    nx.draw_networkx_edges(G_vis, pos, alpha=0.1, edge_color='#BDC3C7',
                            arrows=True, arrowsize=5, ax=ax)
    
    # Draw nodes
    nx.draw_networkx_nodes(G_vis, pos, node_color=node_colors,
                            node_size=node_sizes, alpha=0.7, ax=ax)
    
    # Highlight top-influence bots with gold border
    if not centrality_df.empty:
        top_bots = centrality_df.head(5)['node_idx'].values
        top_in_graph = [int(n) for n in top_bots if int(n) in G_vis]
        if top_in_graph:
            top_sizes = [bc_dict.get(n, 0) / max_bc * 500 + 100 for n in top_in_graph]
            nx.draw_networkx_nodes(
                G_vis, pos,
                nodelist=top_in_graph,
                node_color='#F39C12',
                node_size=top_sizes,
                edgecolors='#2C3E50',
                linewidths=2,
                alpha=0.9,
                ax=ax
            )
    
    # Legend
    bot_patch = mpatches.Patch(color='#E74C3C', label='Bot')
    human_patch = mpatches.Patch(color='#3498DB', label='Human')
    top_patch = mpatches.Patch(color='#F39C12', label='Top-Influence Bot')
    ax.legend(handles=[bot_patch, human_patch, top_patch],
              loc='upper right', fontsize=12)
    
    ax.set_title('Social Network Graph: Bot vs Human Users\n'
                 '(Node size ∝ betweenness centrality)',
                 fontsize=16, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'network_graph.png')
    plt.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved network visualization to {filepath}")


# ──────────────────────────────────────────────────────────────────────
# 4. Training History
# ──────────────────────────────────────────────────────────────────────

def plot_training_history(history: dict, output_dir: str = 'outputs'):
    """Plot training/validation loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('Loss', fontweight='bold')
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontweight='bold')
    ax2.set_ylabel('Accuracy', fontweight='bold')
    ax2.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'training_history.png')
    plt.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved training history to {filepath}")


# ──────────────────────────────────────────────────────────────────────
# 5. Generate All Plots
# ──────────────────────────────────────────────────────────────────────

def generate_all_visualizations(comparison_df: pd.DataFrame,
                                 stance_df: pd.DataFrame,
                                 influence_results: dict,
                                 predictions: np.ndarray,
                                 history: dict,
                                 output_dir: str = 'outputs'):
    """
    Generate all visualization plots.
    
    Args:
        comparison_df: Model comparison DataFrame
        stance_df: Stance analysis DataFrame
        influence_results: Dict from influence_analysis.run_influence_analysis()
        predictions: All user predictions array
        history: Training history dict
        output_dir: Output directory
    """
    print("\n" + "="*70)
    print("STAGE 5: VISUALIZATION")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Comparison table & bars
    print("\n[1/4] Generating model comparison plots...")
    plot_comparison_table(comparison_df, output_dir)
    plot_comparison_bars(comparison_df, output_dir)
    
    # 2. Stance distribution
    print("\n[2/4] Generating stance distribution plot...")
    plot_stance_distribution(stance_df, output_dir)
    
    # 3. Network visualization
    print("\n[3/4] Generating network graph visualization...")
    G = influence_results.get('graph')
    centrality_df = influence_results.get('centrality_df', pd.DataFrame())
    if G is not None:
        plot_network_graph(G, centrality_df, predictions, output_dir)
    
    # 4. Training history
    print("\n[4/4] Generating training history plots...")
    if history:
        plot_training_history(history, output_dir)
    
    print("\n✓ All visualizations saved to {}/".format(output_dir))
