"""
Influence & Network Analysis Module.

Converts PyG graph to NetworkX for topology analysis.
Computes centrality metrics, Louvain community detection,
and echo chamber analysis for detected bot accounts.
"""

import os
import numpy as np
import pandas as pd
import networkx as nx
from collections import Counter


# ──────────────────────────────────────────────────────────────────────
# 1. Graph Conversion
# ──────────────────────────────────────────────────────────────────────

def pyg_to_networkx(data, all_users: list) -> nx.DiGraph:
    """
    Convert PyG HeteroData user-user edges to a NetworkX DiGraph.
    
    Node attributes:
        - label: 0 (human) or 1 (bot) — ground truth
        - user_id: original user ID string
    
    Args:
        data: PyG HeteroData graph
        all_users: List of user dictionaries
    
    Returns:
        NetworkX DiGraph
    """
    G = nx.DiGraph()
    
    num_users = data['user'].num_nodes
    labels = data['user'].y.numpy()
    
    # Add nodes with attributes
    for i in range(num_users):
        user_id = str(all_users[i]['ID']).strip() if i < len(all_users) else str(i)
        G.add_node(i, label=int(labels[i]), user_id=user_id)
    
    # Add edges from all user-user relations
    for et in data.edge_types:
        if et[0] == 'user' and et[2] == 'user':
            ei = data[et].edge_index.numpy()
            relation = et[1]  # e.g., 'follows', 'mentions', 'retweets'
            for j in range(ei.shape[1]):
                src, dst = int(ei[0, j]), int(ei[1, j])
                if G.has_edge(src, dst):
                    # Add relation type to existing edge
                    existing = G[src][dst].get('relations', [])
                    existing.append(relation)
                    G[src][dst]['relations'] = existing
                else:
                    G.add_edge(src, dst, relations=[relation])
    
    print(f"  NetworkX graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


# ──────────────────────────────────────────────────────────────────────
# 2. Centrality Metrics
# ──────────────────────────────────────────────────────────────────────

def compute_centrality_metrics(G: nx.DiGraph, bot_indices: np.ndarray) -> pd.DataFrame:
    """
    Compute network centrality metrics for detected bot nodes.
    
    Metrics:
        - degree_centrality
        - betweenness_centrality (sampled for performance)
        - in_degree
        - out_degree
    
    Args:
        G: NetworkX DiGraph
        bot_indices: Array of node indices predicted as bots
    
    Returns:
        DataFrame with centrality metrics per bot
    """
    print("\n  Computing centrality metrics...")
    
    # Degree centrality (fast)
    dc = nx.degree_centrality(G)
    
    # Betweenness centrality (sampled for performance on large graphs)
    num_nodes = G.number_of_nodes()
    k_sample = min(500, num_nodes)  # Sample for approximation
    bc = nx.betweenness_centrality(G, k=k_sample, normalized=True)
    
    records = []
    for idx in bot_indices:
        idx = int(idx)
        if idx not in G:
            continue
        records.append({
            'node_idx': idx,
            'user_id': G.nodes[idx].get('user_id', str(idx)),
            'degree_centrality': round(dc.get(idx, 0.0), 6),
            'betweenness_centrality': round(bc.get(idx, 0.0), 6),
            'in_degree': G.in_degree(idx),
            'out_degree': G.out_degree(idx),
        })
    
    df = pd.DataFrame(records)
    
    if not df.empty:
        df = df.sort_values('betweenness_centrality', ascending=False)
        print(f"  ✓ Computed centrality for {len(df)} bot nodes")
        print(f"    Top betweenness: {df['betweenness_centrality'].max():.6f}")
        print(f"    Avg degree centrality: {df['degree_centrality'].mean():.6f}")
        print(f"    Avg in-degree: {df['in_degree'].mean():.1f}")
    
    return df


# ──────────────────────────────────────────────────────────────────────
# 3. Community Detection (Louvain)
# ──────────────────────────────────────────────────────────────────────

def detect_communities(G: nx.DiGraph) -> dict:
    """
    Perform Louvain community detection on the graph.
    
    Converts to undirected for Louvain algorithm compatibility.
    
    Returns:
        Dictionary mapping node_index → community_id
    """
    print("\n  Running Louvain community detection...")
    
    # Convert to undirected for community detection
    G_undirected = G.to_undirected()
    
    # Use networkx's built-in Louvain
    try:
        communities = nx.community.louvain_communities(
            G_undirected, resolution=1.0, seed=42
        )
        # Convert to node → community_id mapping
        node_to_community = {}
        for comm_id, members in enumerate(communities):
            for node in members:
                node_to_community[node] = comm_id
        
        print(f"  ✓ Found {len(communities)} communities")
        
        # Community size statistics
        sizes = [len(c) for c in communities]
        print(f"    Largest community: {max(sizes)} nodes")
        print(f"    Smallest community: {min(sizes)} nodes")
        print(f"    Average community size: {np.mean(sizes):.1f} nodes")
        
        return node_to_community
    
    except Exception as e:
        print(f"  ⚠ Louvain failed: {e}. Using connected components instead.")
        components = list(nx.connected_components(G_undirected))
        node_to_community = {}
        for comm_id, members in enumerate(components):
            for node in members:
                node_to_community[node] = comm_id
        return node_to_community


# ──────────────────────────────────────────────────────────────────────
# 4. Echo Chamber Detection
# ──────────────────────────────────────────────────────────────────────

def detect_echo_chambers(G: nx.DiGraph, node_to_community: dict,
                          bot_indices: np.ndarray,
                          stance_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Analyze echo chambers by examining stance distribution within
    communities that contain bot accounts.
    
    An echo chamber is defined as a community where:
        - Contains bot accounts
        - Has dominant stance > 60% (low diversity)
    
    Args:
        G: NetworkX DiGraph
        node_to_community: Node → community mapping
        bot_indices: Predicted bot node indices
        stance_df: Stance analysis results DataFrame
    
    Returns:
        DataFrame with community-level echo chamber analysis
    """
    print("\n  Detecting echo chambers...")
    
    bot_set = set(int(i) for i in bot_indices)
    
    # Group bots by community
    community_bots = {}
    for bot_idx in bot_set:
        if bot_idx in node_to_community:
            comm_id = node_to_community[bot_idx]
            if comm_id not in community_bots:
                community_bots[comm_id] = []
            community_bots[comm_id].append(bot_idx)
    
    # Build user_id → stance mapping from stance_df
    stance_map = {}
    if stance_df is not None and not stance_df.empty:
        for _, row in stance_df.iterrows():
            stance_map[str(row['user_id'])] = row['dominant_stance']
    
    records = []
    for comm_id, bots in community_bots.items():
        # Get all nodes in this community
        comm_members = [n for n, c in node_to_community.items() if c == comm_id]
        num_total = len(comm_members)
        num_bots = len(bots)
        bot_ratio = num_bots / num_total if num_total > 0 else 0
        
        # Analyze stance distribution among bots in this community
        stances = []
        for bot_idx in bots:
            user_id = G.nodes[bot_idx].get('user_id', '')
            if user_id in stance_map:
                stances.append(stance_map[user_id])
        
        stance_counts = Counter(stances)
        total_with_stance = len(stances)
        
        dominant_stance = stance_counts.most_common(1)[0][0] if stance_counts else 'Unknown'
        dominant_ratio = (stance_counts.most_common(1)[0][1] / total_with_stance
                          if total_with_stance > 0 else 0)
        
        is_echo = dominant_ratio > 0.6 and total_with_stance >= 3
        
        records.append({
            'community_id': comm_id,
            'total_members': num_total,
            'num_bots': num_bots,
            'bot_ratio': round(bot_ratio, 4),
            'bots_with_stance': total_with_stance,
            'dominant_stance': dominant_stance,
            'dominant_ratio': round(dominant_ratio, 4),
            'is_echo_chamber': is_echo,
        })
    
    echo_df = pd.DataFrame(records)
    
    if not echo_df.empty:
        echo_df = echo_df.sort_values('num_bots', ascending=False)
        n_echo = echo_df['is_echo_chamber'].sum()
        print(f"  ✓ Communities with bots: {len(echo_df)}")
        print(f"    Echo chambers detected: {n_echo}")
    
    return echo_df


# ──────────────────────────────────────────────────────────────────────
# 5. Master Influence Analysis
# ──────────────────────────────────────────────────────────────────────

def run_influence_analysis(data, all_users: list, predictions: np.ndarray,
                            stance_df: pd.DataFrame = None,
                            output_dir: str = 'outputs') -> dict:
    """
    Full influence analysis pipeline.
    
    Args:
        data: PyG HeteroData graph
        all_users: List of user dictionaries
        predictions: Bot predictions (0/1) for all users
        stance_df: Stance results DataFrame (optional)
        output_dir: Where to save outputs
    
    Returns:
        Dictionary with analysis results
    """
    print("\n" + "="*70)
    print("STAGE 4: INFLUENCE & NETWORK ANALYSIS")
    print("="*70)
    
    bot_indices = np.where(predictions == 1)[0]
    print(f"\n  Analyzing influence of {len(bot_indices)} detected bots")
    
    # Step 1: Convert to NetworkX
    print("\n[1/4] Converting graph to NetworkX...")
    G = pyg_to_networkx(data, all_users)
    
    # Step 2: Centrality metrics
    print("\n[2/4] Computing centrality metrics...")
    centrality_df = compute_centrality_metrics(G, bot_indices)
    
    # Step 3: Community detection
    print("\n[3/4] Running community detection...")
    node_to_community = detect_communities(G)
    
    # Step 4: Echo chamber analysis
    print("\n[4/4] Analyzing echo chambers...")
    echo_df = detect_echo_chambers(G, node_to_community, bot_indices, stance_df)
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    if not centrality_df.empty:
        centrality_df.to_csv(os.path.join(output_dir, 'bot_centrality.csv'), index=False)
    if not echo_df.empty:
        echo_df.to_csv(os.path.join(output_dir, 'echo_chambers.csv'), index=False)
    
    print(f"\n  ✓ Influence analysis results saved to {output_dir}/")
    
    return {
        'graph': G,
        'centrality_df': centrality_df,
        'node_to_community': node_to_community,
        'echo_df': echo_df,
        'bot_indices': bot_indices,
    }
