"""
Training & Evaluation Module for Bot Detection Models.

Provides training loops, evaluation metrics, and baseline comparisons
for BotRGCN, GCN, Random Forest, and SVM models.
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from .botrgcn_model import BotRGCN, GCNBaseline


# ──────────────────────────────────────────────────────────────────────
# 1. Metrics
# ──────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred) -> dict:
    """
    Compute classification metrics.
    
    Returns:
        Dictionary with accuracy, precision, recall, f1
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='binary', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='binary', zero_division=0),
    }


# ──────────────────────────────────────────────────────────────────────
# 2. Homogeneous Edge Preparation for RGCN
# ──────────────────────────────────────────────────────────────────────

def prepare_rgcn_edges(data, add_self_loops: bool = True) -> tuple:
    """
    Merge all user-user edge types into a single edge_index + edge_type tensor
    for the RGCN model.  Adds reverse edges (bidirectional) and self-loops.
    
    Relation mapping:
        0 = follows
        1 = mentions
        2 = retweets
        3 = follows_reverse (A←B if A→B exists)
        4 = self-loop
    
    By adding reverse edges, nodes receive messages from both directions,
    which is critical when graph edges are sparse (<17K one-directional follows).
    
    Returns:
        (edge_index, edge_type, num_relations) tuple
    """
    relation_map = {
        ('user', 'follows', 'user'): 0,
        ('user', 'mentions', 'user'): 1,
        ('user', 'retweets', 'user'): 2,
    }
    
    all_edges = []
    all_types = []
    next_rel = len(relation_map)  # 3
    
    for rel, rel_idx in relation_map.items():
        if rel in data.edge_types:
            ei = data[rel].edge_index
            if ei.shape[1] > 0:
                # Forward edges
                all_edges.append(ei)
                all_types.append(torch.full((ei.shape[1],), rel_idx, dtype=torch.long))
                
                # Reverse edges (as a new relation type)
                rev_ei = torch.stack([ei[1], ei[0]])  # Flip src↔dst
                all_edges.append(rev_ei)
                all_types.append(torch.full((rev_ei.shape[1],), next_rel, dtype=torch.long))
                next_rel += 1
    
    # Add self-loops as the final relation type
    if add_self_loops:
        num_users = data['user'].x.shape[0]
        idx = torch.arange(num_users, dtype=torch.long)
        all_edges.append(torch.stack([idx, idx]))
        all_types.append(torch.full((num_users,), next_rel, dtype=torch.long))
        next_rel += 1
    
    if not all_edges:
        num_users = data['user'].x.shape[0]
        idx = torch.arange(num_users, dtype=torch.long)
        all_edges.append(torch.stack([idx, idx]))
        all_types.append(torch.zeros(num_users, dtype=torch.long))
    
    edge_index = torch.cat(all_edges, dim=1)
    edge_type = torch.cat(all_types)
    
    return edge_index, edge_type


def prepare_homogeneous_edges(data) -> torch.Tensor:
    """
    Merge all user-user edges into a single homogeneous edge_index for GCN.
    
    Returns:
        edge_index tensor [2, num_edges]
    """
    all_edges = []
    
    for et in data.edge_types:
        if et[0] == 'user' and et[2] == 'user':
            ei = data[et].edge_index
            if ei.shape[1] > 0:
                all_edges.append(ei)
    
    if not all_edges:
        num_users = data['user'].x.shape[0]
        idx = torch.arange(num_users, dtype=torch.long)
        all_edges.append(torch.stack([idx, idx]))
    
    return torch.cat(all_edges, dim=1)


# ──────────────────────────────────────────────────────────────────────
# 3. BotRGCN Training Loop
# ──────────────────────────────────────────────────────────────────────

def train_botrgcn(data, device: str = 'cpu', epochs: int = 300,
                  lr: float = 3e-3, weight_decay: float = 5e-4) -> tuple:
    """
    Train the hybrid BotRGCN model (MLP + RGCN branches with gated fusion).
    
    Improvements over vanilla RGCN:
      - Reverse edges (bidirectional message passing)
      - Self-loops (separate relation type)
      - Feature noise augmentation during training
      - Cosine annealing LR with warm restarts
      - Gradient clipping + patient early stopping
    
    Args:
        data: HeteroData graph
        device: torch device
        epochs: Number of training epochs
        lr: Learning rate
        weight_decay: L2 regularization
    
    Returns:
        (model, history_dict, test_metrics)
    """
    print("\n" + "="*70)
    print("STAGE 2: BOTRGCN TRAINING (Hybrid MLP+RGCN)")
    print("="*70)
    
    # Prepare data
    x = data['user'].x.to(device)
    y = data['user'].y.to(device)
    train_mask = data['user'].train_mask.to(device)
    val_mask = data['user'].val_mask.to(device)
    test_mask = data['user'].test_mask.to(device)
    
    # Build edges with reverse + self-loops
    edge_index, edge_type = prepare_rgcn_edges(data, add_self_loops=True)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)
    
    num_relations = int(edge_type.max().item()) + 1
    in_channels = x.shape[1]
    
    # Class weights for imbalanced data
    train_labels = y[train_mask]
    n_class0 = (train_labels == 0).sum().float()
    n_class1 = (train_labels == 1).sum().float()
    total = n_class0 + n_class1
    w0 = total / (2.0 * n_class0) if n_class0 > 0 else 1.0
    w1 = total / (2.0 * n_class1) if n_class1 > 0 else 1.0
    class_weights = torch.tensor([w0, w1], dtype=torch.float).to(device)
    
    print(f"\n  Input features: {in_channels}")
    print(f"  Edges: {edge_index.shape[1]} (incl. reverse + self-loops)")
    print(f"  Number of relations: {num_relations}")
    print(f"  Train/Val/Test: {train_mask.sum()}/{val_mask.sum()}/{test_mask.sum()}")
    print(f"  Class weights: [{w0:.3f}, {w1:.3f}]")
    print(f"  LR: {lr}, Dropout: 0.5, Epochs: {epochs}")
    
    # Initialize hybrid model (MLP + 2-layer RGCN with gated fusion)
    model = BotRGCN(
        in_channels=in_channels,
        hidden_channels=256,
        out_channels=2,
        num_relations=num_relations,
        dropout=0.5,
        num_layers=2,
    ).to(device)
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {param_count:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-5
    )
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_f1 = 0.0
    best_state = None
    patience = 50
    patience_counter = 0
    noise_std = 0.01  # Feature noise for regularization
    
    print(f"\n  Training for up to {epochs} epochs (early stop patience={patience})...")
    print(f"  {'Epoch':>6} | {'Train Loss':>10} | {'Val Loss':>10} | {'Train Acc':>10} | {'Val Acc':>10} | {'Val F1':>8} | {'LR':>10}")
    print("  " + "-"*80)
    
    for epoch in range(1, epochs + 1):
        # ── Training step (with feature noise augmentation) ──
        model.train()
        optimizer.zero_grad()
        
        # Add small Gaussian noise to features during training for regularization
        x_noisy = x + torch.randn_like(x) * noise_std
        
        out = model(x_noisy, edge_index, edge_type)
        loss = criterion(out[train_mask], y[train_mask])
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step(epoch)
        
        # ── Evaluation step (no noise) ──
        model.eval()
        with torch.no_grad():
            out = model(x, edge_index, edge_type)
            
            train_loss = criterion(out[train_mask], y[train_mask]).item()
            val_loss = criterion(out[val_mask], y[val_mask]).item()
            
            train_pred = out[train_mask].argmax(dim=1).cpu().numpy()
            train_true = y[train_mask].cpu().numpy()
            train_acc = accuracy_score(train_true, train_pred)
            
            val_pred = out[val_mask].argmax(dim=1).cpu().numpy()
            val_true = y[val_mask].cpu().numpy()
            val_metrics = compute_metrics(val_true, val_pred)
            val_acc = val_metrics['accuracy']
            val_f1 = val_metrics['f1']
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Print progress every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            marker = ' *' if patience_counter == 0 else ''
            print(f"  {epoch:>6} | {train_loss:>10.4f} | {val_loss:>10.4f} | "
                  f"{train_acc:>10.4f} | {val_acc:>10.4f} | {val_f1:>8.4f} | {current_lr:>10.6f}{marker}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n  ⚡ Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break
    
    # Load best model and evaluate on test
    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)
    
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index, edge_type)
        test_pred = out[test_mask].argmax(dim=1).cpu().numpy()
        test_true = y[test_mask].cpu().numpy()
        test_metrics = compute_metrics(test_true, test_pred)
    
    print(f"\n  ✓ BotRGCN Test Results:")
    print(f"    Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"    Precision: {test_metrics['precision']:.4f}")
    print(f"    Recall:    {test_metrics['recall']:.4f}")
    print(f"    F1 Score:  {test_metrics['f1']:.4f}")
    
    return model, history, test_metrics


# ──────────────────────────────────────────────────────────────────────
# 4. GCN Baseline Training
# ──────────────────────────────────────────────────────────────────────

def train_gcn_baseline(data, device: str = 'cpu', epochs: int = 100,
                       lr: float = 1e-3, weight_decay: float = 5e-4) -> dict:
    """Train GCN baseline model and return test metrics."""
    print("\n  Training GCN Baseline...")
    
    x = data['user'].x.to(device)
    y = data['user'].y.to(device)
    train_mask = data['user'].train_mask.to(device)
    val_mask = data['user'].val_mask.to(device)
    test_mask = data['user'].test_mask.to(device)
    
    edge_index = prepare_homogeneous_edges(data).to(device)
    
    model = GCNBaseline(
        in_channels=x.shape[1],
        hidden_channels=256,
        out_channels=2,
        dropout=0.3
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    
    best_val_f1 = 0.0
    best_state = None
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = criterion(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                out = model(x, edge_index)
                val_pred = out[val_mask].argmax(dim=1).cpu().numpy()
                val_true = y[val_mask].cpu().numpy()
                val_f1 = f1_score(val_true, val_pred, average='binary', zero_division=0)
                
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)
    
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index)
        test_pred = out[test_mask].argmax(dim=1).cpu().numpy()
        test_true = y[test_mask].cpu().numpy()
        metrics = compute_metrics(test_true, test_pred)
    
    print(f"  ✓ GCN Test — Acc: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
    return metrics


# ──────────────────────────────────────────────────────────────────────
# 5. Traditional ML Baselines
# ──────────────────────────────────────────────────────────────────────

def train_rf_baseline(data) -> dict:
    """Train Random Forest baseline using user features only."""
    print("\n  Training Random Forest Baseline...")
    
    x = data['user'].x.numpy()
    y = data['user'].y.numpy()
    train_mask = data['user'].train_mask.numpy()
    test_mask = data['user'].test_mask.numpy()
    
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(x[train_mask], y[train_mask])
    
    test_pred = clf.predict(x[test_mask])
    test_true = y[test_mask]
    metrics = compute_metrics(test_true, test_pred)
    
    print(f"  ✓ Random Forest Test — Acc: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
    return metrics


def train_svm_baseline(data) -> dict:
    """Train SVM baseline using user features only."""
    print("\n  Training SVM Baseline...")
    
    x = data['user'].x.numpy()
    y = data['user'].y.numpy()
    train_mask = data['user'].train_mask.numpy()
    test_mask = data['user'].test_mask.numpy()
    
    clf = SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        random_state=42,
        max_iter=5000
    )
    clf.fit(x[train_mask], y[train_mask])
    
    test_pred = clf.predict(x[test_mask])
    test_true = y[test_mask]
    metrics = compute_metrics(test_true, test_pred)
    
    print(f"  ✓ SVM Test — Acc: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
    return metrics


# ──────────────────────────────────────────────────────────────────────
# 6. Run All Models & Comparison
# ──────────────────────────────────────────────────────────────────────

def run_all_models(data, device: str = 'cpu', epochs: int = 100,
                   output_dir: str = 'outputs') -> tuple:
    """
    Train all models and produce a comparison table.
    
    Returns:
        (botrgcn_model, comparison_df, botrgcn_predictions)
    """
    results = {}
    
    # 1. BotRGCN
    model, history, botrgcn_metrics = train_botrgcn(
        data, device=device, epochs=epochs
    )
    results['BotRGCN'] = botrgcn_metrics
    
    # 2. GCN Baseline
    gcn_metrics = train_gcn_baseline(data, device=device, epochs=epochs)
    results['GCN'] = gcn_metrics
    
    # 3. Random Forest
    rf_metrics = train_rf_baseline(data)
    results['Random Forest'] = rf_metrics
    
    # 4. SVM
    svm_metrics = train_svm_baseline(data)
    results['SVM'] = svm_metrics
    
    # Build comparison table
    comparison = pd.DataFrame(results).T
    comparison.index.name = 'Model'
    comparison = comparison[['accuracy', 'precision', 'recall', 'f1']]
    comparison.columns = ['Accuracy', 'Precision', 'Recall', 'F1']
    
    print("\n" + "="*70)
    print("MODEL COMPARISON RESULTS")
    print("="*70)
    print(comparison.to_string(float_format='{:.4f}'.format))
    
    # Save comparison
    os.makedirs(output_dir, exist_ok=True)
    comparison.to_csv(os.path.join(output_dir, 'comparison_results.csv'))
    print(f"\n  Saved to {output_dir}/comparison_results.csv")
    
    # Get BotRGCN predictions for all users
    model.eval()
    x = data['user'].x.to(device)
    edge_index, edge_type = prepare_rgcn_edges(data)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)
    
    with torch.no_grad():
        out = model(x, edge_index, edge_type)
        all_predictions = out.argmax(dim=1).cpu().numpy()
    
    return model, comparison, all_predictions, history
